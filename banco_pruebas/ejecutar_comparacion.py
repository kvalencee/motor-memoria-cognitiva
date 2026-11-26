from __future__ import annotations

import argparse

from banco_pruebas.evaluador import (
    ejecutar_escenario_mmc,
    ejecutar_escenario_rag,
    evaluar_personas_mmc,
    evaluar_personas_rag,
)
from banco_pruebas.generador import generar_escenario
from banco_pruebas.metricas import tabla_comparativa
from banco_pruebas.personas import EJEMPLOS, MemoriaEjemplo
from banco_pruebas.personas_validacion import EJEMPLOS_VALIDACION
from baselines.rag_vectorial import RAGVectorial
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria

# "original": las personas con que se ajustó el motor. "validacion": personas nuevas,
# escritas a ciegas, que no se usan para ajustar nada (ver personas_validacion.py).
BANCOS: dict[str, dict[str, MemoriaEjemplo]] = {
    "original": EJEMPLOS,
    "validacion": EJEMPLOS_VALIDACION,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compara MMC contra el RAG vectorial.")
    parser.add_argument(
        "--banco",
        choices=sorted(BANCOS),
        default="original",
        help="banco de personas a correr (por defecto, el original)",
    )
    args = parser.parse_args(argv)
    personas = BANCOS[args.banco]

    print("Generando escenario de 30 días (semilla fija)...")
    escenario = generar_escenario()

    print("Cargando modelo de embeddings (puede tardar la primera vez)...")
    proveedor = ProveedorEmbeddings()

    motor = MotorMemoria(proveedor, ruta_db=":memory:")
    rag = RAGVectorial(proveedor)

    print("Corriendo MMC...")
    resultados_mmc = ejecutar_escenario_mmc(motor, escenario)

    print("Corriendo baseline RAG vectorial...")
    resultados_rag = ejecutar_escenario_rag(rag, escenario)

    print()
    print("Escenario sintético de 30 días")
    print(tabla_comparativa(resultados_mmc, resultados_rag))

    print()
    if args.banco == "original":
        print("Personas de ejemplo (6 meses de memoria; cada pregunta en 3.ª y 1.ª persona; top 3)")
    else:
        print(
            "Banco de validación (personas nuevas, a ciegas; cada pregunta directa y "
            "parafraseada; top 3)"
        )
    print(
        tabla_comparativa(
            evaluar_personas_mmc(proveedor, personas=personas),
            evaluar_personas_rag(proveedor, personas=personas),
        )
    )


if __name__ == "__main__":
    main()
