from __future__ import annotations

from banco_pruebas.evaluador import ejecutar_escenario_mmc, ejecutar_escenario_rag
from banco_pruebas.generador import generar_escenario
from banco_pruebas.metricas import tabla_comparativa
from baselines.rag_vectorial import RAGVectorial
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria


def main() -> None:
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
    print(tabla_comparativa(resultados_mmc, resultados_rag))


if __name__ == "__main__":
    main()
