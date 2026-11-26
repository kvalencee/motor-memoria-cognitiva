import pytest

from banco_pruebas.estadistica import (
    bootstrap_diferencia,
    bootstrap_proporcion,
    mcnemar_exacta,
)


def test_bootstrap_de_una_proporcion_constante_no_tiene_variacion():
    intervalo = bootstrap_proporcion([True] * 6, ["a", "a", "b", "b", "c", "c"], remuestreos=200)

    assert (intervalo.valor, intervalo.inferior, intervalo.superior) == (1.0, 1.0, 1.0)


def test_bootstrap_contiene_al_valor_y_es_reproducible():
    valores = [True, False, True, True, False, True, False, True]
    ids = ["a", "a", "b", "b", "c", "c", "d", "d"]

    uno = bootstrap_proporcion(valores, ids, remuestreos=500, semilla=1)
    otro = bootstrap_proporcion(valores, ids, remuestreos=500, semilla=1)

    assert uno == otro
    assert uno.valor == pytest.approx(5 / 8)
    assert uno.inferior <= uno.valor <= uno.superior


def test_bootstrap_remuestrea_preguntas_completas():
    # Cada pregunta acierta o falla en sus dos formas: toda remuestra da una proporción
    # con denominador par, nunca un número impar de aciertos.
    valores = [True, True, False, False]
    intervalo = bootstrap_proporcion(valores, ["a", "a", "b", "b"], remuestreos=500)

    assert intervalo.inferior in (0.0, 0.5, 1.0) and intervalo.superior in (0.0, 0.5, 1.0)


def test_bootstrap_diferencia_es_pareado():
    a = [True, True, False, True]
    intervalo = bootstrap_diferencia(a, a, ["x", "x", "y", "y"], remuestreos=200)

    assert (intervalo.valor, intervalo.inferior, intervalo.superior) == (0.0, 0.0, 0.0)


def test_bootstrap_diferencia_exige_el_mismo_largo():
    with pytest.raises(ValueError):
        bootstrap_diferencia([True], [True, False], ["a", "b"])


def test_mcnemar_exacta():
    a = [True] * 12 + [True] * 5
    b = [False] * 12 + [True] * 5

    prueba = mcnemar_exacta(a, b)

    assert (prueba.solo_a, prueba.solo_b) == (12, 0)
    assert prueba.p == pytest.approx(2 / 2**12)
    assert mcnemar_exacta([True, False], [True, False]).p == 1.0
    assert mcnemar_exacta([True, False], [False, True]).p == 1.0
