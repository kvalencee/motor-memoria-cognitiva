from banco_pruebas.evaluador import ResultadoEvaluacion
from banco_pruebas.metricas import precision, tabla_comparativa, tokens_promedio


def _resultado(acierto, tokens):
    return ResultadoEvaluacion(
        sistema="mmc", pregunta="p", respuesta_esperada="r", acierto=acierto, tokens_usados=tokens
    )


def test_precision_con_resultados_mixtos():
    resultados = [
        _resultado(True, 10),
        _resultado(False, 10),
        _resultado(True, 10),
        _resultado(True, 10),
    ]
    assert precision(resultados) == 0.75


def test_precision_vacia_es_cero():
    assert precision([]) == 0.0


def test_tokens_promedio():
    resultados = [_resultado(True, 10), _resultado(True, 20)]
    assert tokens_promedio(resultados) == 15.0


def test_tabla_comparativa_incluye_ambos_sistemas():
    mmc = [_resultado(True, 10)]
    rag = [_resultado(False, 50)]

    tabla = tabla_comparativa(mmc, rag)

    assert "MMC" in tabla
    assert "RAG vectorial" in tabla
