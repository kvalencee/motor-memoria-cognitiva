from __future__ import annotations

from banco_pruebas.evaluador import ResultadoEvaluacion


def precision(resultados: list[ResultadoEvaluacion]) -> float:
    if not resultados:
        return 0.0
    return sum(1 for r in resultados if r.acierto) / len(resultados)


def tokens_promedio(resultados: list[ResultadoEvaluacion]) -> float:
    if not resultados:
        return 0.0
    return sum(r.tokens_usados for r in resultados) / len(resultados)


def tabla_comparativa(
    resultados_mmc: list[ResultadoEvaluacion], resultados_rag: list[ResultadoEvaluacion]
) -> str:
    filas = [
        ("Sistema", "Preguntas", "Exactitud", "Tokens promedio"),
        (
            "MMC",
            str(len(resultados_mmc)),
            f"{precision(resultados_mmc):.1%}",
            f"{tokens_promedio(resultados_mmc):.1f}",
        ),
        (
            "RAG vectorial",
            str(len(resultados_rag)),
            f"{precision(resultados_rag):.1%}",
            f"{tokens_promedio(resultados_rag):.1f}",
        ),
    ]
    anchos = [max(len(fila[i]) for fila in filas) for i in range(len(filas[0]))]
    lineas = [
        " | ".join(celda.ljust(ancho) for celda, ancho in zip(fila, anchos)) for fila in filas
    ]
    lineas.insert(1, "-+-".join("-" * ancho for ancho in anchos))
    return "\n".join(lineas)
