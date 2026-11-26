"""Mide tokens por turno y RAM de MMC, RAG plano y sin memoria.

    python -m banco_pruebas.consumo                 # tokens y RAM, tamaños completos
    python -m banco_pruebas.consumo --tokens        # solo tokens (50, 200 y 500 turnos)
    python -m banco_pruebas.consumo --ram --tamanos 100 1000 10000 50000
    python -m banco_pruebas.consumo --rapido        # tamaños chicos, para probar
    python -m banco_pruebas.consumo --graficas      # redibuja las PNG con lo ya guardado
    python -m banco_pruebas.consumo --ram --llm paquete.modulo:fabrica   # + LLM local

Resultados en resultados/tokens_ram/ (CSV, JSON y PNG si hay matplotlib)."""

from __future__ import annotations

import argparse
import platform
from datetime import datetime
from pathlib import Path

from banco_pruebas.consumo import ram, salida, tokens

TURNOS_DEFECTO = (50, 200, 500)
TURNOS_RAPIDO = (20, 50)


def _argumentos(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m banco_pruebas.consumo", description=__doc__)
    p.add_argument("--tokens", action="store_true", help="medir tokens por turno")
    p.add_argument("--ram", action="store_true", help="medir RAM")
    p.add_argument("--rapido", action="store_true", help="tamaños chicos y una persona")
    p.add_argument("--turnos", type=int, nargs="+", help="largos de conversación a reportar")
    p.add_argument("--tamanos", type=int, nargs="+", help="N recuerdos para la RAM")
    p.add_argument("--personas", nargs="+", help="ana, carlos, lucia (por defecto, las tres)")
    p.add_argument("--k", type=int, default=tokens.K_DEFECTO, help="recuerdos/fragmentos por turno")
    p.add_argument(
        "--tokenizador",
        default=tokens.MODELO_TOKENIZADOR_DEFECTO,
        help="modelo de Hugging Face, o 'estimado' para usar solo estimar_tokens",
    )
    p.add_argument("--respuesta", default=tokens.RESPUESTA_FIJA, help="respuesta fija del LLM")
    p.add_argument(
        "--embeddings",
        choices=("real", "falso"),
        default="real",
        help="modelo e5 real o embeddings falsos (rápido, para probar)",
    )
    p.add_argument(
        "--vectores",
        choices=("sinteticos", "reales"),
        default="sinteticos",
        help="RAM: vectores al azar de 384 dims o los del modelo (se cachean en .npy)",
    )
    p.add_argument("--consultas", type=int, default=ram.CONSULTAS_DEFECTO)
    p.add_argument("--sin-tracemalloc", action="store_true", help="no hacer la corrida trazada")
    p.add_argument("--llm", help="RAM del LLM local: 'paquete.modulo:fabrica' -> ClienteLLM")
    p.add_argument("--salida", default="resultados/tokens_ram")
    p.add_argument(
        "--graficas", action="store_true", help="solo redibujar las gráficas con lo ya guardado"
    )
    args = p.parse_args(argv)
    if not args.tokens and not args.ram and not args.graficas:
        args.tokens = args.ram = True
    return args


def _correr_tokens(args, carpeta: Path) -> None:
    turnos = sorted(args.turnos or (TURNOS_RAPIDO if args.rapido else TURNOS_DEFECTO))
    personas = args.personas or (["ana"] if args.rapido else None)
    if args.tokenizador == "estimado":
        contador = tokens.ContadorEstimado()
    else:
        print(f"Cargando tokenizador {args.tokenizador}...")
        contador = tokens.ContadorQwen(args.tokenizador)
    if args.embeddings == "real":
        print("Cargando modelo de embeddings...")
        from mmc.embeddings import ProveedorEmbeddings

        proveedor = ProveedorEmbeddings()
    else:
        from banco_pruebas.consumo.falsos import ProveedorFalso

        proveedor = ProveedorFalso()
    resultado = tokens.simular_tokens(
        max(turnos),
        proveedor,
        contador,
        personas=personas,
        k=args.k,
        respuesta=args.respuesta,
        progreso=print,
    )
    resumen = tokens.resumir_tokens(resultado, turnos)
    resumen["embeddings"] = args.embeddings
    resumen["respuesta_fija"] = args.respuesta
    print()
    print(f"Tokens de entrada por turno ({contador.nombre}; media de las personas)")
    print(salida.tabla_tokens(resumen))
    print()
    print("MMC: desglose promedio por turno")
    print(salida.tabla_desglose(resumen))
    for ruta in salida.guardar_tokens(resultado, resumen, carpeta):
        print(f"  -> {ruta}")


def _correr_ram(args, carpeta: Path) -> None:
    tamanos = args.tamanos or (ram.TAMANOS_RAPIDO if args.rapido else ram.TAMANOS_DEFECTO)
    filas = ram.medir_ram(
        tamanos,
        embeddings=args.embeddings,
        vectores=args.vectores,
        carpeta_cache=carpeta / "cache",
        consultas=args.consultas,
        trazar=not args.sin_tracemalloc,
        llm=args.llm,
    )
    meta = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "plataforma": platform.platform(),
        "python": platform.python_version(),
        "embeddings": args.embeddings,
        "vectores": args.vectores,
        "consultas": args.consultas,
        "rag_sqlite_disponible": ram.rag_tiene_sqlite(),
    }
    print()
    print("RAM en MB (cada fila en un proceso nuevo)")
    print(salida.tabla_ram(filas))
    for ruta in salida.guardar_ram(filas, meta, carpeta):
        print(f"  -> {ruta}")


def main(argv=None) -> None:
    args = _argumentos(argv)
    carpeta = Path(args.salida)
    if args.graficas:
        rutas = salida.graficar_desde_archivos(carpeta)
        for ruta in rutas:
            print(f"  -> {ruta}")
        if not rutas:
            print("No se dibujó nada: falta matplotlib o no hay resultados en", carpeta)
    if args.tokens:
        _correr_tokens(args, carpeta)
    if args.ram:
        _correr_ram(args, carpeta)


if __name__ == "__main__":
    main()
