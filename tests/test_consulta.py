import pytest

from mmc.consulta import a_tercera_persona


@pytest.mark.parametrize(
    ("pregunta", "esperada"),
    [
        ("Hola como me llamo", "como se llama"),
        ("¿Dónde vivo?", "¿Dónde vive?"),
        ("¿Cómo me fue en el maratón?", "¿Cómo le fue en el maratón?"),
        ("¿Cómo se llaman mis gatos?", "¿Cómo se llaman sus gatos?"),
        ("Oye ¿qué hice ayer?", "¿qué hizo ayer?"),
    ],
)
def test_pasa_la_pregunta_a_tercera_persona_y_quita_saludos(pregunta, esperada):
    assert a_tercera_persona(pregunta) == esperada


def test_no_toca_un_sustantivo_aunque_coincida_con_un_verbo():
    assert a_tercera_persona("¿Dónde queda mi trabajo?") == "¿Dónde queda su trabajo?"


def test_una_pregunta_en_tercera_persona_queda_igual():
    assert a_tercera_persona("¿Dónde vive?") == "¿Dónde vive?"


def test_un_saludo_solo_no_se_vacia():
    assert a_tercera_persona("hola") == "hola"
