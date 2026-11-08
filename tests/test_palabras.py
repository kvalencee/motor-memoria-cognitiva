import pytest

from mmc.palabras import (
    aporte_a_la_coincidencia,
    palabras_compartidas,
    palabras_con_tema,
    palabras_de,
    peso_de_palabras,
)


def test_palabras_de_quita_la_puntuacion_y_conserva_el_orden():
    assert palabras_de("¿Dónde vives? En Monterrey.") == ["Dónde", "vives", "En", "Monterrey"]


def test_palabras_con_tema_ignora_vacias_mayusculas_y_acentos():
    assert palabras_con_tema("Fui al Cine con mi hermana") == {"cine", "hermana"}
    assert palabras_con_tema("película") == {"pelicula"}


def test_palabras_compartidas_entre_dos_textos():
    assert palabras_compartidas("fui al cine con mi hermana", "mi hermana ama el cine") == {
        "cine",
        "hermana",
    }


def test_peso_de_palabras_da_un_valor_por_palabra_y_el_maximo_vale_uno(proveedor_fake):
    pesos = peso_de_palabras(proveedor_fake, "fui al cine con mi hermana")

    assert [p for p, _ in pesos] == ["fui", "al", "cine", "con", "mi", "hermana"]
    assert max(peso for _, peso in pesos) == pytest.approx(1.0)
    assert all(0.0 <= peso <= 1.0 for _, peso in pesos)


def test_peso_de_una_sola_palabra_es_uno(proveedor_fake):
    assert peso_de_palabras(proveedor_fake, "Monterrey") == [("Monterrey", 1.0)]


def test_la_palabra_compartida_es_la_que_mas_aporta_a_la_coincidencia(proveedor_fake):
    aportes = dict(aporte_a_la_coincidencia(proveedor_fake, "perro grande azul", "perro"))

    assert aportes["perro"] > 0
    assert aportes["perro"] == max(aportes.values())
