"""RAM de MMC y del RAG plano con N recuerdos, cada medición en un proceso nuevo.

Cada configuración (sistema, N) corre en su propio subproceso (`python -m
banco_pruebas.consumo.ram --trabajador '<json>'`), para que lo que cargó una medición no
contamine a la siguiente. Dentro del proceso se toman puntos en orden:

1. inicio: intérprete + numpy (antes de importar mmc).
2. importes: después de importar mmc, baselines y torch/sentence-transformers.
3. modelo: con el modelo de embeddings cargado y una consulta codificada.
   (a) RAM del modelo = modelo - inicio. Es la misma para los dos sistemas.
4. carga: con los N recuerdos dentro del sistema.
   (b) RAM de los datos = carga - modelo.
5. búsqueda: después de buscar Q consultas (el pico incluye lo que la búsqueda materializa).
6. LLM local (opcional, sistema "llm"): (c) = RSS con el LLM cargado - modelo.

La RSS actual sale de psutil; el pico, de `resource.getrusage` (ru_maxrss viene en bytes en
macOS y en KiB en Linux). Con `trazar=True` se usa además tracemalloc (solo cuenta lo que
asigna Python y numpy, no lo que SQLite reserva en C) y se hace en otra corrida, porque
tracemalloc infla la RSS y alenta la carga.

Todos los sistemas reciben los mismos textos y los mismos vectores, en el mismo orden."""

from __future__ import annotations

import gc
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

MB = 1024 * 1024
DIMENSION = 384
TAMANOS_DEFECTO = (100, 1_000, 10_000, 50_000)
TAMANOS_RAPIDO = (100, 1_000)
CONSULTAS_DEFECTO = 10
FRACCION_HECHOS = 0.02  # el resto son episodios
CLAVES_HECHOS = 40  # los hechos se reparten en estas claves (las demás versiones, superadas)
SEMILLA_VECTORES = 1234

SISTEMAS = ("rag", "rag_sqlite", "mmc_memoria", "mmc_archivo")


# --------------------------------------------------------------------- mediciones


def rss_actual() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss


def rss_pico() -> int:
    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return pico if sys.platform == "darwin" else pico * 1024


_CAMPOS_RUSAGE_V4 = (
    "user_time",
    "system_time",
    "pkg_idle_wkups",
    "interrupt_wkups",
    "pageins",
    "wired_size",
    "resident_size",
    "phys_footprint",
    "proc_start_abstime",
    "proc_exit_abstime",
    "child_user_time",
    "child_system_time",
    "child_pkg_idle_wkups",
    "child_interrupt_wkups",
    "child_pageins",
    "child_elapsed_abstime",
    "diskio_bytesread",
    "diskio_byteswritten",
    "qos_default",
    "qos_maintenance",
    "qos_background",
    "qos_utility",
    "qos_legacy",
    "qos_user_initiated",
    "qos_user_interactive",
    "billed_system_time",
    "serviced_system_time",
    "logical_writes",
    "lifetime_max_phys_footprint",
    "instructions",
    "cycles",
    "billed_energy",
    "serviced_energy",
    "interval_max_phys_footprint",
    "runnable_time",
)


def huella_macos() -> tuple[int, int] | None:
    """(huella física actual, máxima de toda la vida del proceso) en bytes, de
    `proc_pid_rusage` (la "Memoria" del Monitor de Actividad). A diferencia de la RSS,
    cuenta también lo comprimido y lo mandado a swap, así que no baja cuando la Mac está
    corta de memoria. None fuera de macOS."""
    if sys.platform != "darwin":
        return None
    import ctypes

    # Campos de rusage_info_v4 (sys/resource.h), en orden: v2 + v3 + v4.
    campos = [("uuid", ctypes.c_uint8 * 16)] + [
        (nombre, ctypes.c_uint64) for nombre in _CAMPOS_RUSAGE_V4
    ]

    class RusageInfoV4(ctypes.Structure):
        _fields_ = campos

    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        info = RusageInfoV4()
        if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
            return None
    except OSError:
        return None
    return info.phys_footprint, info.lifetime_max_phys_footprint


def _punto() -> dict:
    gc.collect()
    actual = rss_actual()
    punto = {"rss_mb": None if actual is None else actual / MB, "pico_mb": rss_pico() / MB}
    huella = huella_macos()
    if huella is not None:
        punto["huella_mb"], punto["huella_pico_mb"] = huella[0] / MB, huella[1] / MB
    return punto


def bytes_sqlite(conexion) -> int:
    """Lo que ocupa la base (páginas x tamaño de página). Con ':memory:' todo eso está en
    RAM; con archivo, en disco (en RAM solo queda la caché de páginas, 2 MiB por defecto)."""
    paginas = conexion.execute("PRAGMA page_count").fetchone()[0]
    return paginas * conexion.execute("PRAGMA page_size").fetchone()[0]


# --------------------------------------------------------------------- datos


def textos_sinteticos(n: int) -> list[str]:
    """N textos con la longitud y el estilo de los recuerdos de las personas: sus
    episodios y episodios de plantilla, con un número para que no se repitan."""
    from banco_pruebas.consumo.conversacion import _ACCIONES, _COMPANIAS, _DIAS, _LUGARES
    from banco_pruebas.personas import EJEMPLOS

    base = [e.contenido for p in EJEMPLOS.values() for e in p.entradas if e.tipo == "episodio"]
    textos = []
    for i in range(n):
        if i % 3 == 0:
            textos.append(f"{base[i % len(base)]} (vez {i // len(base) + 1})")
        else:
            textos.append(
                f"{_DIAS[i % len(_DIAS)]} fui a {_LUGARES[(i // 7) % len(_LUGARES)]} con "
                f"{_COMPANIAS[(i // 3) % len(_COMPANIAS)]} y {_ACCIONES[(i // 11) % len(_ACCIONES)]}"
                f" (nota {i})"
            )
    return textos


def lotes_sinteticos(n: int, lote: int = 1000, semilla: int = SEMILLA_VECTORES):
    """Vectores al azar de dimensión 384, float32 y normalizados, por lotes (no se
    guardan todos a la vez, para no contarlos dos veces)."""
    rng = np.random.default_rng(semilla)
    for inicio in range(0, n, lote):
        bloque = rng.standard_normal((min(lote, n - inicio), DIMENSION)).astype(np.float32)
        yield bloque / np.linalg.norm(bloque, axis=1, keepdims=True)


def lotes_de_archivo(ruta: str | Path, n: int, lote: int = 1000):
    """Lee un .npy por lotes con lecturas normales (sin memmap: las páginas mapeadas de un
    archivo cuentan en la RSS y se sumarían a los datos del sistema)."""
    with open(ruta, "rb") as archivo:
        version = np.lib.format.read_magic(archivo)
        leer = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        forma, _, tipo = leer(archivo)
        if forma[0] < n:
            raise ValueError(f"{ruta} tiene {forma[0]} vectores y se piden {n}")
        dim = forma[1]
        for inicio in range(0, n, lote):
            filas = min(lote, n - inicio)
            datos = archivo.read(filas * dim * tipo.itemsize)
            yield np.frombuffer(datos, dtype=tipo).reshape(filas, dim).astype(np.float32)


def preparar_vectores_reales(n: int, carpeta: str | Path, modelo: str | None = None) -> Path:
    """Codifica los N textos con el modelo real y los guarda en `carpeta` (ignorada por
    git). Si ya existe un archivo con al menos N vectores, lo reutiliza."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    nombre = (modelo or os.environ.get("MMC_EMBEDDINGS", "e5")).replace("/", "_")
    ruta = carpeta / f"vectores_{nombre}_{n}.npy"
    if ruta.exists():
        return ruta
    from mmc.embeddings import ProveedorEmbeddings

    proveedor = ProveedorEmbeddings(modelo)
    vectores = proveedor.codificar_lote(textos_sinteticos(n))
    np.save(ruta, vectores.astype(np.float32))
    return ruta


class ProveedorPrecalculado:
    """Envuelve al proveedor real: `codificar` devuelve el vector que se le dio con
    `poner` (así los dos sistemas reciben el mismo vector sin recalcularlo); las
    consultas sí se codifican con el modelo, o con el falso si no hay modelo."""

    def __init__(self, base):
        self._base = base
        self._siguiente: np.ndarray | None = None
        self.calibracion = getattr(base, "calibracion", None)
        if self.calibracion is None:
            from mmc.embeddings import SIN_CALIBRAR

            self.calibracion = SIN_CALIBRAR

    def poner(self, vector: np.ndarray) -> None:
        self._siguiente = vector

    def codificar(self, texto: str) -> np.ndarray:
        if self._siguiente is not None:
            vector, self._siguiente = self._siguiente, None
            return np.array(vector, dtype=np.float32)  # copia propia, como la del modelo
        return self._base.codificar(texto)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self._base.codificar_consulta(texto)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        return self._base.codificar_lote(textos, consulta=consulta)


def _consultas(q: int) -> list[str]:
    from banco_pruebas.personas import EJEMPLOS

    todas = [p.primera_persona or p.pregunta for e in EJEMPLOS.values() for p in e.preguntas]
    return [todas[i % len(todas)] for i in range(q)]


# --------------------------------------------------------------------- sistemas


def _crear_rag(proveedor, sistema: str, carpeta: str):
    from baselines.rag_vectorial import RAGVectorial

    if sistema == "rag":
        return RAGVectorial(proveedor)
    # Modo persistente (otro agente lo está agregando): solo si el RAG lo acepta.
    return RAGVectorial(proveedor, ruta_db=os.path.join(carpeta, "rag.db"))


def rag_tiene_sqlite() -> bool:
    import inspect

    from baselines.rag_vectorial import RAGVectorial

    return "ruta_db" in inspect.signature(RAGVectorial.__init__).parameters


def _cargar(sistema: str, n: int, proveedor, lotes, textos, carpeta: str):
    from datetime import datetime, timedelta

    from mmc.modelos import Episodio, Hecho
    from mmc.motor import MotorMemoria

    fecha0 = datetime(2024, 1, 1)
    cada_hechos = max(1, round(1 / FRACCION_HECHOS))
    if sistema.startswith("rag"):
        rag = _crear_rag(proveedor, sistema, carpeta)
        i = 0
        for bloque in lotes:
            for vector in bloque:
                proveedor.poner(vector)
                rag.indexar_documento(textos[i])
                i += 1
        return rag

    ruta = ":memory:" if sistema == "mmc_memoria" else os.path.join(carpeta, "mmc.db")
    motor = MotorMemoria(proveedor, ruta_db=ruta)
    # Solo cambia la velocidad de los commits en disco, no lo que queda en RAM.
    motor._con.execute("PRAGMA synchronous = OFF")
    # Se escribe directo en los almacenes: `escribir` compara cada episodio contra todos
    # los anteriores (O(N²) para cargar N) y la saliencia descartaría parte de los datos,
    # y entonces los dos sistemas no tendrían lo mismo. Ver `escritura` en la medición.
    i = 0
    for bloque in lotes:
        for vector in bloque:
            fecha = fecha0 + timedelta(minutes=i)
            if i % cada_hechos == 0:
                motor.semantica.escribir(
                    Hecho(
                        contenido=textos[i],
                        fecha=fecha,
                        fuente="usuario",
                        clave=f"atributo_{(i // cada_hechos) % CLAVES_HECHOS}",
                        embedding=vector.tolist(),
                    )
                )
            else:
                motor.episodica.agregar(
                    Episodio(
                        contenido=textos[i],
                        fecha=fecha,
                        fuente="usuario",
                        embedding=vector.tolist(),
                        ultimo_acceso=fecha,
                    )
                )
            i += 1
    return motor


def _buscar(sistema: str, memoria, consultas: list[str], k: int = 5) -> int:
    from datetime import datetime

    ahora = datetime(2024, 6, 1)
    total = 0
    for consulta in consultas:
        if sistema.startswith("rag"):
            total += len(memoria.recuperar(consulta, k=k))
        else:
            total += len(memoria.recordar(consulta, k=k, ahora=ahora))
    return total


def _cargar_llm(especificacion: str):
    """`paquete.modulo:fabrica`: una función sin argumentos que devuelve un ClienteLLM."""
    import importlib

    modulo, _, nombre = especificacion.partition(":")
    if not nombre:
        raise ValueError("el LLM se indica como 'paquete.modulo:fabrica'")
    return getattr(importlib.import_module(modulo), nombre)()


def _crear_proveedor(embeddings: str):
    if embeddings == "real":
        from mmc.embeddings import ProveedorEmbeddings

        return ProveedorEmbeddings()
    from banco_pruebas.consumo.falsos import ProveedorFalso

    return ProveedorFalso(DIMENSION)


# --------------------------------------------------------------------- un proceso


def medir_configuracion(
    sistema: str,
    n: int,
    *,
    embeddings: str = "real",
    vectores: str | None = None,
    consultas: int = CONSULTAS_DEFECTO,
    trazar: bool = False,
    llm: str | None = None,
    fabrica_llm=None,
) -> dict:
    """Mide una configuración en el proceso actual (llamarla en un proceso nuevo: ver
    `medir_en_subproceso`). `sistema` es uno de SISTEMAS, "modelo" (solo el modelo de
    embeddings) o "llm" (modelo de embeddings + el LLM de `llm`/`fabrica_llm`).
    `vectores` es la ruta de un .npy con vectores reales; sin ella, son sintéticos."""
    puntos = {"inicio": _punto()}
    import baselines.rag_vectorial  # noqa: F401
    import mmc.agente
    import mmc.motor  # noqa: F401

    puntos["importes"] = _punto()
    base = _crear_proveedor(embeddings)
    base.codificar_consulta("¿Dónde vivo?")
    puntos["modelo"] = _punto()
    resultado = {
        "sistema": sistema,
        "n": n,
        "embeddings": embeddings,
        "vectores": "reales" if vectores else "sinteticos",
        "trazado": trazar,
        "pid": os.getpid(),
    }

    if sistema == "llm":
        cliente = fabrica_llm() if fabrica_llm is not None else _cargar_llm(llm or "")
        puntos["llm_cargado"] = _punto()
        inicio = time.perf_counter()
        cliente.generar("Hola, ¿cómo me llamo?", sistema="Responde breve.")
        resultado["t_generar_s"] = round(time.perf_counter() - inicio, 3)
        puntos["llm_generar"] = _punto()
        resultado["puntos"] = puntos
        return resultado
    if sistema == "modelo":
        resultado["puntos"] = puntos
        return resultado

    proveedor = ProveedorPrecalculado(base)
    textos = textos_sinteticos(n)
    lotes = lotes_de_archivo(vectores, n) if vectores else lotes_sinteticos(n)
    with tempfile.TemporaryDirectory() as carpeta:
        if trazar:
            tracemalloc.start()
        inicio = time.perf_counter()
        memoria = _cargar(sistema, n, proveedor, lotes, textos, carpeta)
        resultado["t_carga_s"] = round(time.perf_counter() - inicio, 2)
        puntos["carga"] = _punto()
        if sistema.startswith("mmc"):
            resultado["sqlite_mb"] = bytes_sqlite(memoria._con) / MB
        if trazar:
            actual, pico = tracemalloc.get_traced_memory()
            resultado["py_carga_mb"] = actual / MB
            resultado["py_pico_carga_mb"] = pico / MB
            tracemalloc.reset_peak()

        lista = _consultas(1 if trazar else consultas)
        inicio = time.perf_counter()
        _buscar(sistema, memoria, lista)
        resultado["t_busqueda_ms"] = round(1000 * (time.perf_counter() - inicio) / len(lista), 1)
        resultado["consultas"] = len(lista)
        puntos["busqueda"] = _punto()
        if trazar:
            resultado["py_pico_busqueda_mb"] = tracemalloc.get_traced_memory()[1] / MB

        if sistema.startswith("mmc") and not trazar:
            # Una escritura real de un episodio: compara contra todos los guardados.
            inicio = time.perf_counter()
            memoria.escribir("Hoy fui a correr al parque con mi perro")
            resultado["t_escritura_ms"] = round(1000 * (time.perf_counter() - inicio), 1)
            puntos["escritura"] = _punto()
        if trazar:
            tracemalloc.stop()
        for nombre in ("mmc.db", "rag.db"):
            ruta = os.path.join(carpeta, nombre)
            if os.path.exists(ruta):
                resultado["archivo_db_mb"] = os.path.getsize(ruta) / MB
    resultado["puntos"] = puntos
    return resultado


def derivar(resultado: dict) -> dict:
    """Las cantidades del reporte, a partir de los puntos medidos."""
    p = resultado["puntos"]

    def rss(nombre):
        return p[nombre]["rss_mb"] if nombre in p else None

    def resta(a, b):
        return None if a is None or b is None else round(a - b, 1)

    def huella(nombre, campo="huella_mb"):
        return p.get(nombre, {}).get(campo)

    fila = {
        "sistema": resultado["sistema"],
        "n": resultado["n"],
        "embeddings": resultado["embeddings"],
        "vectores": resultado["vectores"],
        "rss_inicio_mb": round(rss("inicio"), 1) if rss("inicio") else None,
        "importes_mb": resta(rss("importes"), rss("inicio")),
        "modelo_mb": resta(rss("modelo"), rss("inicio")),  # (a)
        "rss_modelo_mb": round(rss("modelo"), 1) if rss("modelo") else None,
        # Huella física (macOS): no baja cuando el sistema comprime o manda a swap.
        "huella_modelo_mb": resta(huella("modelo"), huella("inicio")),  # (a)
        # Cuánto subió la huella al cargar el modelo por encima de donde quedó: si una fase
        # posterior no supera este pico, su "pico sobre el modelo" es solo una cota inferior.
        "huella_pico_modelo_extra_mb": resta(huella("modelo", "huella_pico_mb"), huella("modelo")),
    }
    if "carga" in p:
        fila.update(
            {
                "rss_carga_mb": round(rss("carga"), 1),
                "datos_mb": resta(rss("carga"), rss("modelo")),  # (b)
                "pico_carga_mb": round(p["carga"]["pico_mb"], 1),
                "rss_busqueda_mb": round(rss("busqueda"), 1),
                "pico_busqueda_mb": round(p["busqueda"]["pico_mb"], 1),
                "pico_busqueda_sobre_modelo_mb": resta(p["busqueda"]["pico_mb"], rss("modelo")),
                "t_carga_s": resultado.get("t_carga_s"),
                "t_busqueda_ms": resultado.get("t_busqueda_ms"),
                "vectores_crudos_mb": round(resultado["n"] * DIMENSION * 4 / MB, 1),
                "huella_datos_mb": resta(huella("carga"), huella("modelo")),  # (b)
                "huella_pico_busqueda_sobre_modelo_mb": resta(
                    huella("busqueda", "huella_pico_mb"), huella("modelo")
                ),
            }
        )
    if "escritura" in p:
        fila["pico_escritura_mb"] = round(p["escritura"]["pico_mb"], 1)
        fila["t_escritura_ms"] = resultado.get("t_escritura_ms")
    if "llm_cargado" in p:
        fila["llm_mb"] = resta(rss("llm_cargado"), rss("modelo"))  # (c)
        fila["huella_llm_mb"] = resta(huella("llm_cargado"), huella("modelo"))
        fila["pico_llm_generar_mb"] = round(p["llm_generar"]["pico_mb"], 1)
        fila["t_generar_s"] = resultado.get("t_generar_s")
    for clave in (
        "py_carga_mb",
        "py_pico_carga_mb",
        "py_pico_busqueda_mb",
        "archivo_db_mb",
        "sqlite_mb",
    ):
        if clave in resultado:
            fila[clave] = round(resultado[clave], 1)
    return fila


# --------------------------------------------------------------------- orquestación


def medir_en_subproceso(sistema: str, n: int, **opciones) -> dict:
    """Corre `medir_configuracion` en un proceso nuevo de Python y devuelve su resultado."""
    parametros = json.dumps({"sistema": sistema, "n": n, **opciones})
    salida = subprocess.run(
        [sys.executable, "-m", "banco_pruebas.consumo.ram", "--trabajador", parametros],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
    )
    lineas = [ln for ln in salida.stdout.splitlines() if ln.startswith("{")]
    if salida.returncode != 0 or not lineas:
        raise RuntimeError(
            f"falló la medición {sistema} N={n}:\n{salida.stderr[-2000:] or salida.stdout[-2000:]}"
        )
    return json.loads(lineas[-1])


def medir_ram(
    tamanos=TAMANOS_DEFECTO,
    *,
    sistemas: tuple[str, ...] | None = None,
    embeddings: str = "real",
    vectores: str = "sinteticos",
    carpeta_cache: str | Path = "resultados/tokens_ram/cache",
    consultas: int = CONSULTAS_DEFECTO,
    trazar: bool = True,
    llm: str | None = None,
    progreso=print,
) -> list[dict]:
    """Todas las mediciones de RAM, cada una en su proceso. Devuelve las filas derivadas
    (ver `derivar`); las de tracemalloc se juntan con su medición de RSS."""
    if sistemas is None:
        sistemas = tuple(s for s in SISTEMAS if s != "rag_sqlite" or rag_tiene_sqlite())
    filas = []
    opciones = {"embeddings": embeddings, "consultas": consultas}
    progreso("RAM: solo el modelo de embeddings...")
    filas.append(derivar(medir_en_subproceso("modelo", 0, **opciones)))
    if llm:
        progreso(f"RAM: modelo de embeddings + LLM local ({llm})...")
        filas.append(derivar(medir_en_subproceso("llm", 0, llm=llm, **opciones)))
    for n in tamanos:
        ruta = None
        if vectores == "reales":
            progreso(f"RAM: preparando {n} vectores reales (cache en {carpeta_cache})...")
            ruta = str(preparar_vectores_reales(n, carpeta_cache))
        for sistema in sistemas:
            progreso(f"RAM: {sistema} con N={n}...")
            fila = derivar(medir_en_subproceso(sistema, n, vectores=ruta, **opciones))
            if trazar:
                traza = derivar(
                    medir_en_subproceso(sistema, n, vectores=ruta, trazar=True, **opciones)
                )
                for clave in ("py_carga_mb", "py_pico_carga_mb", "py_pico_busqueda_mb"):
                    fila[clave] = traza.get(clave)
            filas.append(fila)
    return filas


def _trabajador(parametros: str) -> None:
    opciones = json.loads(parametros)
    sistema, n = opciones.pop("sistema"), opciones.pop("n")
    print(json.dumps(medir_configuracion(sistema, n, **opciones)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--trabajador":
        _trabajador(sys.argv[2])
    else:
        sys.exit("uso interno: python -m banco_pruebas.consumo.ram --trabajador '<json>'")
