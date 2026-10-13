from datetime import datetime

from mmc.modelos import Episodio
from mmc.olvido.retencion import identificar_candidatos_olvido


def _episodio(ultimo_acceso):
    return Episodio(
        contenido="algo",
        fecha=datetime(2024, 1, 1),
        fuente="usuario",
        ultimo_acceso=ultimo_acceso,
    )


def test_identifica_episodios_viejos():
    viejo = _episodio(datetime(2024, 1, 1))
    nuevo = _episodio(datetime(2024, 1, 25))
    ahora = datetime(2024, 1, 30)

    candidatos = identificar_candidatos_olvido([viejo, nuevo], dias_umbral=14, ahora=ahora)

    assert candidatos == [viejo]


def test_sin_candidatos_si_todo_se_uso_recientemente():
    nuevo = _episodio(datetime(2024, 1, 28))
    ahora = datetime(2024, 1, 30)

    candidatos = identificar_candidatos_olvido([nuevo], dias_umbral=14, ahora=ahora)

    assert candidatos == []


def test_ignora_episodios_sin_ultimo_acceso():
    sin_acceso = Episodio(contenido="x", fecha=datetime(2024, 1, 1), fuente="usuario")
    ahora = datetime(2024, 2, 1)

    candidatos = identificar_candidatos_olvido([sin_acceso], dias_umbral=14, ahora=ahora)

    assert candidatos == []
