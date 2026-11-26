"""Espacio en disco y tiempo de MMC contra el RAG plano, con N recuerdos.

Los dos sistemas reciben exactamente los mismos textos y los mismos vectores. Los
vectores se calculan una vez con el modelo real (y se guardan en caché) y, durante la
medición, ambos sistemas los toman de un diccionario: así el tiempo medido es el del
almacén y la búsqueda, sin el modelo. El tiempo del modelo se mide aparte.

    python -m banco_pruebas.rendimiento                    # N = 100, 1000, 10000, 50000
    python -m banco_pruebas.rendimiento --n 100 1000       # otros N
    python -m banco_pruebas.rendimiento --rapido           # prueba de humo, sin modelo
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from banco_pruebas.generador import EventoEscenario, generar_recuerdos
from baselines.rag_vectorial import RAGVectorial
from mmc.consulta import a_tercera_persona
from mmc.embeddings import SIN_CALIBRAR, Calibracion
from mmc.modelos import Episodio, Hecho
from mmc.motor import MotorMemoria

N_DEFECTO = [100, 1000, 10000, 50000]
CARPETA_DEFECTO = Path("resultados") / "disco_tiempo"
FECHA_BASE = datetime(2024, 1, 1)
DIAS = 180  # los recuerdos se reparten en seis meses, como las personas de ejemplo

# Preguntas con que se mide la búsqueda (en tercera y en primera persona).
CONSULTAS = [
    "¿En qué ciudad vive el usuario?",
    "¿En qué trabaja el usuario?",
    "¿Qué mascota tiene el usuario?",
    "¿Qué deporte practica la hermana del usuario?",
    "¿Dónde vive mi mamá?",
    "¿Qué cocinó el usuario?",
    "¿Con quién fue al cine el usuario?",
    "¿Qué hice el fin de semana?",
    "¿Cuándo fue al dentista el usuario?",
    "¿Qué comida le gusta a mi pareja?",
    "¿Qué teléfono usa el usuario?",
    "¿Fui al gimnasio esta semana?",
]


class ProveedorPrecalculado:
    """Devuelve vectores ya calculados. Si un sistema pide el vector de un texto que no
    está, falla (KeyError): así se garantiza que nadie calcula vectores por su cuenta."""

    def __init__(
        self,
        nombre_modelo: str,
        calibracion: Calibracion,
        pasajes: dict[str, np.ndarray],
        consultas: dict[str, np.ndarray],
    ):
        self.nombre_modelo = nombre_modelo
        self.calibracion = calibracion
        self._pasajes = pasajes
        self._consultas = consultas

    def codificar(self, texto: str) -> np.ndarray:
        return self._pasajes[texto]

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self._consultas[texto]

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        tabla = self._consultas if consulta else self._pasajes
        return np.asarray([tabla[t] for t in textos], dtype=np.float32)


class ProveedorFalso:
    """Vectores pseudoaleatorios a partir de un hash del texto (para --rapido y pruebas):
    misma dimensión que e5-small, sin descargar ningún modelo."""

    nombre_modelo = "falso-hash-384"
    calibracion = SIN_CALIBRAR

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def codificar(self, texto: str) -> np.ndarray:
        semilla = int.from_bytes(hashlib.sha256(texto.encode("utf-8")).digest()[:4], "big")
        vector = np.random.RandomState(semilla).normal(size=self.dimension).astype(np.float32)
        return vector / np.linalg.norm(vector)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self.codificar("consulta: " + texto)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        codificar = self.codificar_consulta if consulta else self.codificar
        return np.asarray([codificar(t) for t in textos], dtype=np.float32)


@dataclass
class Datos:
    recuerdos: list[EventoEscenario]  # los que se cargan (los N son un prefijo)
    nuevos_episodios: list[EventoEscenario]  # para medir la escritura; no están cargados
    nuevos_hechos: list[EventoEscenario]
    consultas: list[str]
    proveedor: ProveedorPrecalculado
    segundos_vectorizar: float  # cuánto tardó el modelo en vectorizar (0 si vino de caché)
    textos_vectorizados: int
    desde_cache: bool


def _ms(segundos: list[float]) -> dict:
    """Mediana, p95, mínimo y máximo, en milisegundos."""
    if not segundos:
        return {}
    ms = np.asarray(segundos) * 1000
    return {
        "mediana_ms": float(statistics.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "min_ms": float(ms.min()),
        "max_ms": float(ms.max()),
        "muestras": len(ms),
    }


def _cronometrar(funcion: Callable[[], object]) -> float:
    inicio = time.perf_counter()
    funcion()
    return time.perf_counter() - inicio


def preparar_datos(
    n_max: int,
    escrituras: int,
    proveedor_real,
    semilla: int = 42,
    carpeta_cache: Path | None = None,
) -> Datos:
    """Genera los recuerdos y calcula (o lee de caché) un vector por texto distinto.

    A un hecho, MMC normalmente le antepone el nombre de su atributo antes de
    vectorizarlo; aquí ese texto apunta al mismo vector que el contenido, para que los
    dos sistemas guarden vectores idénticos."""
    # Sobran recuerdos al final para sacar episodios y hechos nuevos que no estén cargados.
    todos = generar_recuerdos(n_max + 40 * escrituras + 200, semilla=semilla)
    recuerdos, resto = todos[:n_max], todos[n_max:]
    nuevos_episodios = [r for r in resto if r.tipo == "episodio"][:escrituras]
    nuevos_hechos = [r for r in resto if r.tipo == "hecho"][:escrituras]
    consultas = [a_tercera_persona(c) for c in CONSULTAS]

    textos = list(dict.fromkeys(r.texto for r in [*recuerdos, *nuevos_episodios, *nuevos_hechos]))
    huella = hashlib.sha256(
        "\n".join([proveedor_real.nombre_modelo, *textos, "--", *consultas]).encode("utf-8")
    ).hexdigest()[:16]
    archivo = None
    if carpeta_cache is not None:
        nombre = proveedor_real.nombre_modelo.replace("/", "_")
        archivo = carpeta_cache / f"vectores_{nombre}_{len(textos)}_{huella}.npz"

    desde_cache = archivo is not None and archivo.exists()
    segundos = 0.0
    if desde_cache:
        guardado = np.load(archivo)
        vectores, vectores_consulta = guardado["pasajes"], guardado["consultas"]
    else:
        print(f"  Vectorizando {len(textos)} textos con {proveedor_real.nombre_modelo}...")
        inicio = time.perf_counter()
        partes = [
            proveedor_real.codificar_lote(textos[i : i + 512]) for i in range(0, len(textos), 512)
        ]
        vectores = np.concatenate(partes).astype(np.float32)
        segundos = time.perf_counter() - inicio
        vectores_consulta = proveedor_real.codificar_lote(consultas, consulta=True)
        if archivo is not None:
            archivo.parent.mkdir(parents=True, exist_ok=True)
            # Se escribe aparte y luego se renombra: si se interrumpe, no queda una caché a medias.
            temporal = archivo.with_suffix(".tmp")
            with open(temporal, "wb") as salida:
                np.savez(salida, pasajes=vectores, consultas=vectores_consulta)
            os.replace(temporal, archivo)

    pasajes = {t: v for t, v in zip(textos, vectores)}
    for r in [*recuerdos, *nuevos_hechos]:
        if r.tipo == "hecho":
            pasajes[MotorMemoria.texto_a_vectorizar(r.texto, "hecho", r.clave)] = pasajes[r.texto]
    proveedor = ProveedorPrecalculado(
        proveedor_real.nombre_modelo,
        getattr(proveedor_real, "calibracion", SIN_CALIBRAR),
        pasajes,
        {c: np.asarray(v, dtype=np.float32) for c, v in zip(consultas, vectores_consulta)},
    )
    return Datos(
        recuerdos,
        nuevos_episodios,
        nuevos_hechos,
        consultas,
        proveedor,
        segundos,
        len(textos),
        desde_cache,
    )


def medir_embeddings(proveedor_real, textos: list[str], consultas: list[str], repeticiones: int):
    """Tiempo del modelo por texto (uno a la vez, como lo llaman MMC y el RAG)."""
    for texto in textos[:3]:  # calentamiento
        proveedor_real.codificar(texto)
    pasaje = [_cronometrar(lambda t=t: proveedor_real.codificar(t)) for t in textos]
    consulta = [
        _cronometrar(lambda c=c: proveedor_real.codificar_consulta(c))
        for _ in range(repeticiones)
        for c in consultas
    ]
    return {"pasaje": _ms(pasaje), "consulta": _ms(consulta)}


def _fecha(i: int, n: int) -> datetime:
    return FECHA_BASE + timedelta(days=1 + i * DIAS // max(n, 1))


def cargar_mmc(motor: MotorMemoria, recuerdos: list[EventoEscenario], proveedor) -> None:
    """Carga directa en los almacenes, sin el filtro de saliencia: así MMC guarda los
    mismos N recuerdos que el RAG (con el filtro, armar 50 000 tomaría horas, porque
    cada escritura se compara con todos los episodios)."""
    n = len(recuerdos)
    for i, r in enumerate(recuerdos):
        fecha = _fecha(i, n)
        vector = proveedor.codificar(r.texto).tolist()
        if r.tipo == "hecho":
            motor.semantica.escribir(
                Hecho(
                    contenido=r.texto,
                    fecha=fecha,
                    fuente="usuario",
                    embedding=vector,
                    clave=r.clave,
                )
            )
        else:
            motor.episodica.agregar(
                Episodio(
                    contenido=r.texto,
                    fecha=fecha,
                    fuente="usuario",
                    embedding=vector,
                    ultimo_acceso=fecha,
                )
            )


def medir_disco(con: sqlite3.Connection, ruta: str, n: int) -> dict:
    """Tamaño del archivo antes y después de VACUUM, y cuánto ocupa cada tabla e índice."""
    con.commit()
    sin_vacuum = os.path.getsize(ruta)
    con.execute("VACUUM")
    total = os.path.getsize(ruta)
    por_objeto = dict(
        con.execute("SELECT name, SUM(pgsize) FROM dbstat GROUP BY name ORDER BY name").fetchall()
    )
    return {
        "bytes_sin_vacuum": sin_vacuum,
        "bytes": total,
        "bytes_por_recuerdo": total / n if n else None,
        "por_objeto": por_objeto,
    }


def _medir_busquedas(
    sistemas: dict[str, Callable[[str], object]],
    consultas: list[str],
    repeticiones: int,
    calentamiento: int,
) -> dict[str, list[float]]:
    """Alterna los sistemas en cada consulta (y rota el orden en cada vuelta) para que
    el ruido de la máquina les toque a todos por igual."""
    nombres = list(sistemas)
    for consulta in consultas[:calentamiento]:
        for nombre in nombres:
            sistemas[nombre](consulta)
    tiempos: dict[str, list[float]] = {nombre: [] for nombre in nombres}
    for vuelta in range(repeticiones):
        orden = nombres[vuelta % len(nombres) :] + nombres[: vuelta % len(nombres)]
        gc.collect()
        for consulta in consultas:
            for nombre in orden:
                funcion = sistemas[nombre]
                tiempos[nombre].append(_cronometrar(lambda f=funcion, c=consulta: f(c)))
    return tiempos


def _memoria_pico(funcion: Callable[[], object]) -> int:
    """Bytes de memoria pico de Python durante una llamada (aparte; no se cronometra)."""
    gc.collect()
    tracemalloc.start()
    try:
        funcion()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def medir_n(n: int, datos: Datos, carpeta: Path, opciones: argparse.Namespace) -> dict:
    proveedor = datos.proveedor
    recuerdos = datos.recuerdos[:n]
    ahora = FECHA_BASE + timedelta(days=DIAS + 1)
    ruta_mmc, ruta_rag = str(carpeta / f"mmc_{n}.db"), str(carpeta / f"rag_{n}.db")
    for ruta in (ruta_mmc, ruta_rag):
        if os.path.exists(ruta):
            os.remove(ruta)

    motor = MotorMemoria(proveedor, ruta_db=ruta_mmc)
    rag = RAGVectorial(proveedor, ruta_db=ruta_rag)
    rag_ram = RAGVectorial(proveedor)
    carga = {
        "mmc": _cronometrar(lambda: cargar_mmc(motor, recuerdos, proveedor)),
        "rag_sqlite": _cronometrar(lambda: [rag.indexar_documento(r.texto) for r in recuerdos]),
        "rag_ram": _cronometrar(lambda: [rag_ram.indexar_documento(r.texto) for r in recuerdos]),
    }

    # El MMC privado (_con) se usa solo aquí, para medir; no hay API pública para eso.
    disco = {
        "mmc": medir_disco(motor._con, ruta_mmc, n),
        "rag_sqlite": medir_disco(rag._con, ruta_rag, n),
    }

    consultas = datos.consultas[: opciones.consultas]
    sistemas = {
        "mmc": lambda c: motor.recordar(c, ahora=ahora),
        "rag_sqlite": lambda c: rag.recuperar(c),
        "rag_ram": lambda c: rag_ram.recuperar(c),
    }
    busqueda = _medir_busquedas(sistemas, consultas, opciones.repeticiones, opciones.calentamiento)
    memoria = {nombre: _memoria_pico(lambda f=f: f(consultas[0])) for nombre, f in sistemas.items()}

    # Escritura de un recuerdo nuevo con N ya guardados. Los primeros `calentamiento`
    # no se cuentan. El motor sí pasa por su filtro de saliencia aquí.
    escritura: dict[str, list[float]] = {
        "mmc_episodio": [],
        "mmc_hecho": [],
        "rag_sqlite": [],
        "rag_ram": [],
    }
    guardados = 0
    gc.collect()
    for i, (ep, he) in enumerate(zip(datos.nuevos_episodios, datos.nuevos_hechos)):
        inicio = time.perf_counter()
        traza = motor.escribir(ep.texto, fecha=ahora)
        t_ep = time.perf_counter() - inicio
        inicio = time.perf_counter()
        motor.escribir(he.texto, tipo="hecho", clave=he.clave, fecha=ahora)
        t_he = time.perf_counter() - inicio
        inicio = time.perf_counter()
        rag.indexar_documento(ep.texto)
        t_rag = time.perf_counter() - inicio
        inicio = time.perf_counter()
        rag_ram.indexar_documento(ep.texto)
        t_ram = time.perf_counter() - inicio
        if i < opciones.calentamiento:
            continue
        guardados += traza.guardado
        escritura["mmc_episodio"].append(t_ep)
        escritura["mmc_hecho"].append(t_he)
        escritura["rag_sqlite"].append(t_rag)
        escritura["rag_ram"].append(t_ram)

    # Olvido: los episodios sin uso en 14 días pasan al almacén frío (misma base).
    olvidados = motor.olvidar(ahora=ahora)
    # Tras las escrituras ya hay algo más que N; se divide entre lo que hay de verdad.
    n_mmc = sum(
        motor._con.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
        for tabla in ("episodios", "hechos", "frio")
    )
    disco["mmc_tras_olvido"] = medir_disco(motor._con, ruta_mmc, n_mmc)
    busqueda_olvido = _medir_busquedas(
        {"mmc_tras_olvido": sistemas["mmc"]},
        consultas,
        opciones.repeticiones,
        opciones.calentamiento,
    )
    episodios_activos = len(motor.episodica.todos())
    hechos = motor._con.execute("SELECT vigente, COUNT(*) FROM hechos GROUP BY vigente").fetchall()

    motor._con.close()
    rag.cerrar()
    if not opciones.conservar_db:
        for ruta in (ruta_mmc, ruta_rag):
            os.remove(ruta)

    crudos = {"busqueda": {**busqueda, **busqueda_olvido}, "escritura": escritura}
    return {
        "n": n,
        "episodios": sum(r.tipo == "episodio" for r in recuerdos),
        "hechos": sum(r.tipo == "hecho" for r in recuerdos),
        "bytes_texto": sum(len(r.texto.encode("utf-8")) for r in recuerdos),
        "bytes_vectores": n * len(proveedor.codificar(recuerdos[0].texto)) * 4,
        "carga_s": carga,
        "disco": disco,
        "busqueda": {nombre: _ms(t) for nombre, t in crudos["busqueda"].items()},
        "memoria_pico_busqueda_bytes": memoria,
        "escritura": {nombre: _ms(t) for nombre, t in escritura.items()},
        "mmc_episodios_nuevos_guardados": guardados,
        "mmc_episodios_nuevos_medidos": len(escritura["mmc_episodio"]),
        "olvido": {
            "congelados": olvidados,
            "episodios_activos": episodios_activos,
            "hechos_por_vigencia": {("vigentes" if v else "superados"): c for v, c in hechos},
        },
        "_crudos": crudos,
    }


def _exponente(ns: list[int], valores: list[float]) -> float | None:
    """Pendiente de log(tiempo) contra log(N): ~1 es lineal, ~0 es constante."""
    pares = [(n, v) for n, v in zip(ns, valores) if v and v > 0]
    if len(pares) < 2:
        return None
    x, y = np.log([p[0] for p in pares]), np.log([p[1] for p in pares])
    return float(np.polyfit(x, y, 1)[0])


def escalamiento(resultados: list[dict]) -> dict:
    ns = [r["n"] for r in resultados]
    salida = {}
    for grupo in ("busqueda", "escritura"):
        for nombre in resultados[0][grupo]:
            medianas = [r[grupo].get(nombre, {}).get("mediana_ms") for r in resultados]
            salida[f"{grupo}.{nombre}"] = _exponente(ns, medianas)
    return salida


def _kb(b: float) -> str:
    return f"{b / 1024:,.1f}"


def imprimir_tablas(resumen: dict) -> None:
    print()
    print("Disco (después de VACUUM)")
    print(
        f"{'N':>7} | {'MMC KB':>11} {'B/rec':>7} | {'RAG KB':>11} {'B/rec':>7} | "
        f"{'MMC/RAG':>7} | {'MMC tras olvido KB':>18} {'frío KB':>10}"
    )
    for r in resumen["resultados"]:
        m, g, o = r["disco"]["mmc"], r["disco"]["rag_sqlite"], r["disco"]["mmc_tras_olvido"]
        frio = o["por_objeto"].get("frio", 0) + o["por_objeto"].get("sqlite_autoindex_frio_1", 0)
        print(
            f"{r['n']:>7} | {_kb(m['bytes']):>11} {m['bytes_por_recuerdo']:>7.0f} | "
            f"{_kb(g['bytes']):>11} {g['bytes_por_recuerdo']:>7.0f} | "
            f"{m['bytes'] / g['bytes']:>7.2f} | {_kb(o['bytes']):>18} {_kb(frio):>10}"
        )

    def celda(est: dict) -> str:
        return f"{est['mediana_ms']:.3f} / {est['p95_ms']:.3f}" if est else "-"

    for grupo, titulo, columnas in (
        (
            "busqueda",
            "Búsqueda, sin el modelo (ms, mediana / p95)",
            ["mmc", "mmc_tras_olvido", "rag_sqlite", "rag_ram"],
        ),
        (
            "escritura",
            "Escritura de un recuerdo más, sin el modelo (ms, mediana / p95)",
            ["mmc_episodio", "mmc_hecho", "rag_sqlite", "rag_ram"],
        ),
    ):
        print()
        print(titulo)
        print(f"{'N':>7} | " + " | ".join(f"{c:>19}" for c in columnas))
        for r in resumen["resultados"]:
            print(
                f"{r['n']:>7} | "
                + " | ".join(f"{celda(r[grupo].get(c, {})):>19}" for c in columnas)
            )

    emb = resumen["embeddings"]
    print()
    print(
        f"Modelo de embeddings ({resumen['config']['modelo']}), por texto, mediana / p95 ms: "
        f"pasaje {celda(emb['pasaje'])}, consulta {celda(emb['consulta'])}"
    )
    print("Exponente de escalamiento (pendiente log-log de la mediana contra N; 1 = lineal):")
    for nombre, valor in resumen["escalamiento"].items():
        print(f"  {nombre:<28} {'-' if valor is None else f'{valor:.2f}'}")


def _guardar(resumen: dict, crudos: dict, carpeta: Path, sufijo: str) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"resumen{sufijo}.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (carpeta / f"crudos{sufijo}.json").write_text(json.dumps(crudos), encoding="utf-8")
    with open(carpeta / f"resumen{sufijo}.csv", "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["n", "sistema", "metrica", "valor"])
        for r in resumen["resultados"]:
            for sistema, d in r["disco"].items():
                escritor.writerow([r["n"], sistema, "bytes", d["bytes"]])
                escritor.writerow(
                    [r["n"], sistema, "bytes_por_recuerdo", round(d["bytes_por_recuerdo"], 1)]
                )
            for grupo in ("busqueda", "escritura"):
                for sistema, est in r[grupo].items():
                    for clave in ("mediana_ms", "p95_ms"):
                        escritor.writerow(
                            [r["n"], sistema, f"{grupo}_{clave}", round(est[clave], 4)]
                        )


def _argumentos(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, nargs="+", help="cuántos recuerdos (varios valores)")
    parser.add_argument("--repeticiones", type=int, help="vueltas por todas las consultas")
    parser.add_argument("--calentamiento", type=int, help="consultas/escrituras que no se cuentan")
    parser.add_argument("--escrituras", type=int, help="escrituras nuevas medidas por N")
    parser.add_argument(
        "--consultas", type=int, default=len(CONSULTAS), help="cuántas consultas usar"
    )
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--salida", type=Path, default=CARPETA_DEFECTO)
    parser.add_argument("--embeddings-falsos", action="store_true", help="sin modelo real")
    parser.add_argument("--sin-cache", action="store_true", help="no leer ni guardar vectores")
    parser.add_argument("--conservar-db", action="store_true", help="dejar los .db en <salida>/db")
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="prueba de humo: N chicos, pocas vueltas, embeddings falsos",
    )
    opciones = parser.parse_args(argv)
    rapido = opciones.rapido
    opciones.n = sorted(opciones.n or ([50, 200] if rapido else N_DEFECTO))
    opciones.repeticiones = opciones.repeticiones or (2 if rapido else 5)
    opciones.calentamiento = (
        1
        if rapido and opciones.calentamiento is None
        else (2 if opciones.calentamiento is None else opciones.calentamiento)
    )
    opciones.escrituras = opciones.escrituras or (3 if rapido else 12)
    opciones.embeddings_falsos = opciones.embeddings_falsos or rapido
    return opciones


def main(argv: list[str] | None = None) -> dict:
    opciones = _argumentos(argv)
    if opciones.embeddings_falsos:
        proveedor_real = ProveedorFalso()
    else:
        print("Cargando modelo de embeddings (puede tardar la primera vez)...")
        from mmc.embeddings import ProveedorEmbeddings

        proveedor_real = ProveedorEmbeddings()

    print(f"Preparando {max(opciones.n)} recuerdos y sus vectores...")
    cache = None if opciones.sin_cache else opciones.salida / "cache"
    datos = preparar_datos(
        max(opciones.n),
        opciones.escrituras + opciones.calentamiento,
        proveedor_real,
        opciones.semilla,
        cache,
    )
    muestra = [r.texto for r in datos.recuerdos[:: max(1, len(datos.recuerdos) // 40)]][:40]
    embeddings = medir_embeddings(proveedor_real, muestra, CONSULTAS, 3)
    if datos.segundos_vectorizar:
        embeddings["lote_ms_por_texto"] = (
            1000 * datos.segundos_vectorizar / datos.textos_vectorizados
        )

    resultados, crudos = [], {}
    with tempfile.TemporaryDirectory() as temporal:
        carpeta = opciones.salida / "db" if opciones.conservar_db else Path(temporal)
        carpeta.mkdir(parents=True, exist_ok=True)
        for n in opciones.n:
            print(f"Midiendo N = {n}...")
            inicio = time.perf_counter()
            resultado = medir_n(n, datos, carpeta, opciones)
            crudos[str(n)] = resultado.pop("_crudos")
            resultados.append(resultado)
            print(f"  listo en {time.perf_counter() - inicio:.1f} s")

    resumen = {
        "config": {
            "n": opciones.n,
            "repeticiones": opciones.repeticiones,
            "calentamiento": opciones.calentamiento,
            "escrituras": opciones.escrituras,
            "consultas": CONSULTAS[: opciones.consultas],
            "semilla": opciones.semilla,
            "modelo": proveedor_real.nombre_modelo,
            "vectores_desde_cache": datos.desde_cache,
        },
        "entorno": {
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "plataforma": platform.platform(),
            "procesador": platform.processor() or platform.machine(),
            "nucleos": os.cpu_count(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "numpy": np.__version__,
        },
        "embeddings": embeddings,
        "resultados": resultados,
        "escalamiento": escalamiento(resultados),
    }
    _guardar(resumen, crudos, opciones.salida, "_rapido" if opciones.rapido else "")
    imprimir_tablas(resumen)
    return resumen


if __name__ == "__main__":
    main()
