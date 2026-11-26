"""Tablas en consola, CSV/JSON y gráficas (si matplotlib está instalado)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from banco_pruebas.consumo.tokens import ENFOQUES, RegistroTurno, ResultadoTokens

NOMBRES = {"mmc": "MMC", "rag": "RAG plano", "sin_memoria": "Sin memoria"}


def _tabla(filas: list[tuple]) -> str:
    filas = [tuple("" if c is None else str(c) for c in f) for f in filas]
    anchos = [max(len(f[i]) for f in filas) for i in range(len(filas[0]))]
    lineas = [" | ".join(c.ljust(a) for c, a in zip(f, anchos)) for f in filas]
    lineas.insert(1, "-+-".join("-" * a for a in anchos))
    return "\n".join(lineas)


def tabla_tokens(resumen: dict) -> str:
    filas = [("Turnos", "Enfoque", "Promedio", "Máximo", "Total conversación")]
    for largo, por_enfoque in resumen["longitudes"].items():
        for enfoque in ENFOQUES:
            if enfoque not in por_enfoque:
                continue
            m = por_enfoque[enfoque]["media_personas"]
            filas.append((largo, NOMBRES[enfoque], m["promedio"], m["maximo"], int(m["total"])))
            if enfoque == "mmc":
                filas.append(
                    (
                        largo,
                        "MMC + clasificador",
                        m["con_clasificacion_promedio"],
                        m["con_clasificacion_maximo"],
                        int(m["con_clasificacion_total"]),
                    )
                )
    return _tabla(filas)


def tabla_desglose(resumen: dict) -> str:
    partes = ("sistema", "perfil", "recuerdos", "conversacion", "mensaje", "otros")
    filas = [("Turnos", "Persona", *partes, "hechos perfil máx", "clasificador prom.")]
    for largo, por_enfoque in resumen["longitudes"].items():
        for persona, datos in por_enfoque["mmc"]["por_persona"].items():
            d = datos["desglose_promedio"]
            filas.append(
                (
                    largo,
                    persona,
                    *(d[p] for p in partes),
                    datos["hechos_perfil_max"],
                    datos["clasificacion"]["promedio"],
                )
            )
    return _tabla(filas)


COLUMNAS_RAM = (
    "sistema",
    "n",
    "huella_modelo_mb",
    "huella_datos_mb",
    "huella_pico_busqueda_sobre_modelo_mb",
    "modelo_mb",
    "datos_mb",
    "py_carga_mb",
    "py_pico_busqueda_mb",
    "sqlite_mb",
    "t_busqueda_ms",
)


def tabla_ram(filas_ram: list[dict]) -> str:
    filas = [COLUMNAS_RAM] + [tuple(f.get(c) for c in COLUMNAS_RAM) for f in filas_ram]
    return _tabla(filas)


def guardar_tokens(resultado: ResultadoTokens, resumen: dict, carpeta: Path) -> list[Path]:
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta / "tokens_por_turno.csv"
    filas = [r.fila() for r in resultado.registros]
    with ruta_csv.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    ruta_json = carpeta / "tokens_resumen.json"
    ruta_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return [ruta_csv, ruta_json, *_graficar_tokens(resultado, carpeta)]


def guardar_ram(filas_ram: list[dict], meta: dict, carpeta: Path) -> list[Path]:
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_csv = carpeta / "ram.csv"
    columnas: list[str] = []
    for fila in filas_ram:
        columnas += [c for c in fila if c not in columnas]
    with ruta_csv.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas_ram)
    ruta_json = carpeta / "ram.json"
    ruta_json.write_text(
        json.dumps({"meta": meta, "mediciones": filas_ram}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return [ruta_csv, ruta_json, *_graficar_ram(filas_ram, carpeta)]


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _graficar_tokens(resultado: ResultadoTokens, carpeta: Path) -> list[Path]:
    plt = _pyplot()
    if plt is None:
        return []
    personas = sorted({r.persona for r in resultado.registros})
    figura, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for enfoque, color in zip(ENFOQUES, ("#1f3a5f", "#d08c1f", "#888888")):
        for i, persona in enumerate(personas):
            regs = [r for r in resultado.registros if r.persona == persona and r.enfoque == enfoque]
            ejes[0].plot(
                [r.turno for r in regs],
                [r.tokens for r in regs],
                color=color,
                lw=1,
                alpha=0.8,
                label=NOMBRES[enfoque] if i == 0 else None,
            )
    ejes[0].set(xlabel="Turno", ylabel="Tokens de entrada", title="Tokens por turno")
    ejes[0].legend()
    regs = [r for r in resultado.registros if r.persona == personas[0] and r.enfoque == "mmc"]
    partes = ("sistema", "perfil", "recuerdos", "conversacion", "mensaje", "otros")
    ejes[1].stackplot(
        [r.turno for r in regs], *[[getattr(r, p) for r in regs] for p in partes], labels=partes
    )
    ejes[1].set(xlabel="Turno", ylabel="Tokens", title=f"MMC, desglose ({personas[0]})")
    ejes[1].legend(loc="upper left", fontsize=8)
    figura.tight_layout()
    ruta = carpeta / "tokens_por_turno.png"
    figura.savefig(ruta, dpi=120)
    plt.close(figura)
    return [ruta]


def _graficar_ram(filas_ram: list[dict], carpeta: Path) -> list[Path]:
    plt = _pyplot()
    if plt is None:
        return []
    figura, eje = plt.subplots(figsize=(7, 4.5))
    for sistema in dict.fromkeys(f["sistema"] for f in filas_ram if f.get("datos_mb") is not None):
        filas = sorted((f for f in filas_ram if f["sistema"] == sistema), key=lambda f: f["n"])
        n = [f["n"] for f in filas]
        datos = "huella_datos_mb" if filas[0].get("huella_datos_mb") is not None else "datos_mb"
        pico = datos.replace("datos_mb", "pico_busqueda_sobre_modelo_mb")
        eje.plot(n, [f[datos] for f in filas], marker="o", label=f"{sistema}: datos")
        eje.plot(
            n,
            [f[pico] for f in filas],
            marker="x",
            ls="--",
            label=f"{sistema}: pico al buscar",
        )
    eje.set(xscale="log", xlabel="N recuerdos", ylabel="MB sobre el modelo cargado")
    eje.set_title("RAM atribuible a los datos")
    eje.legend(fontsize=8)
    figura.tight_layout()
    ruta = carpeta / "ram_vs_n.png"
    figura.savefig(ruta, dpi=120)
    plt.close(figura)
    return [ruta]


def graficar_desde_archivos(carpeta: Path) -> list[Path]:
    """Vuelve a dibujar las gráficas con los CSV/JSON ya guardados, sin medir otra vez."""
    rutas: list[Path] = []
    ruta_tokens = carpeta / "tokens_por_turno.csv"
    if ruta_tokens.exists():
        resultado = ResultadoTokens(tokenizador="", k=0, turnos=0)
        with ruta_tokens.open(encoding="utf-8") as archivo:
            for fila in csv.DictReader(archivo):
                datos = {
                    clave: (valor if clave in ("persona", "tipo", "enfoque") else int(valor))
                    for clave, valor in fila.items()
                }
                resultado.registros.append(RegistroTurno(**datos))
        rutas += _graficar_tokens(resultado, carpeta)
    ruta_ram = carpeta / "ram.json"
    if ruta_ram.exists():
        mediciones = json.loads(ruta_ram.read_text(encoding="utf-8"))["mediciones"]
        rutas += _graficar_ram(mediciones, carpeta)
    return rutas
