import json
from datetime import datetime

import pytest

from mmc.agente import Agente, ErrorTurno
from mmc.llm import ErrorLLM
from mmc.motor import MotorMemoria


class LLMGuionado:
    """LLM falso: devuelve las memorias programadas cuando se le pide JSON
    (clasificador) y una respuesta fija cuando se le pide texto."""

    def __init__(self, memorias_por_turno: list[list[dict]]):
        self._memorias = iter(memorias_por_turno)
        self.prompts_respuesta: list[str] = []

    def generar(self, prompt, *, sistema=None, como_json=False):
        if como_json:
            return json.dumps({"memorias": next(self._memorias)})
        self.prompts_respuesta.append(prompt)
        return "respuesta del agente"


def _agente(proveedor_fake, memorias_por_turno):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")
    return Agente(motor, LLMGuionado(memorias_por_turno))


def _hecho(clave, contenido):
    return {"tipo": "hecho", "clave": clave, "contenido": contenido}


def test_conversar_guarda_hecho_y_episodio_detectados(proveedor_fake):
    agente = _agente(
        proveedor_fake,
        [
            [
                _hecho("ciudad_usuario", "El usuario vive en CDMX"),
                {"tipo": "episodio", "contenido": "El usuario fue al cine ayer"},
            ]
        ],
    )

    turno = agente.conversar("vivo en CDMX y ayer fui al cine", ahora=datetime(2024, 1, 3))

    assert turno.respuesta == "respuesta del agente"
    assert [e.tipo for e in turno.eventos] == ["hecho", "episodio"]
    assert all(e.resultado.guardado for e in turno.eventos)
    assert agente.motor.semantica.obtener_vigente("ciudad_usuario").contenido == (
        "El usuario vive en CDMX"
    )
    assert len(agente.motor.episodica.todos()) == 1


def test_conversar_versiona_el_hecho_cuando_cambia(proveedor_fake):
    agente = _agente(
        proveedor_fake,
        [
            [_hecho("ciudad_usuario", "El usuario vive en CDMX")],
            [_hecho("ciudad_usuario", "El usuario vive en Monterrey")],
        ],
    )
    agente.conversar("vivo en CDMX", ahora=datetime(2024, 1, 3))

    turno = agente.conversar("me mudé a Monterrey", ahora=datetime(2024, 1, 20))

    assert turno.eventos[0].reemplaza == "El usuario vive en CDMX"
    assert len(agente.motor.semantica.historial("ciudad_usuario")) == 2


def test_conversar_reporta_episodio_descartado_por_saliencia(proveedor_fake):
    episodio = {"tipo": "episodio", "contenido": "El usuario fue al cine ayer"}
    agente = _agente(proveedor_fake, [[episodio], [episodio]])
    agente.conversar("ayer fui al cine", ahora=datetime(2024, 1, 3))

    turno = agente.conversar("ayer fui al cine", ahora=datetime(2024, 1, 4))

    assert turno.eventos[0].resultado.guardado is False
    assert len(agente.motor.episodica.todos()) == 1


def test_conversar_sin_memorias_no_escribe_nada(proveedor_fake):
    agente = _agente(proveedor_fake, [[]])

    turno = agente.conversar("hola", ahora=datetime(2024, 1, 3))

    assert turno.eventos == []
    assert agente.motor.semantica.claves() == []


def test_la_respuesta_recibe_recuerdos_e_historial(proveedor_fake):
    agente = _agente(proveedor_fake, [[_hecho("ciudad_usuario", "El usuario vive en CDMX")], []])
    agente.conversar("vivo en CDMX", ahora=datetime(2024, 1, 3))

    agente.conversar("en qué ciudad vivo", ahora=datetime(2024, 1, 4))

    prompt = agente.llm.prompts_respuesta[-1]
    assert "ciudad_usuario: El usuario vive en CDMX" in prompt
    assert "Usuario: vivo en CDMX" in prompt


def test_repetir_un_hecho_no_crea_otra_version(proveedor_fake):
    hecho = _hecho("ciudad_usuario", "El usuario vive en CDMX")
    agente = _agente(proveedor_fake, [[hecho], [hecho]])
    agente.conversar("vivo en CDMX", ahora=datetime(2024, 1, 3))

    turno = agente.conversar("te repito: vivo en CDMX", ahora=datetime(2024, 1, 4))

    assert turno.eventos[0].resultado.guardado is False
    assert turno.eventos[0].resultado.motivo == "ya estaba en memoria"
    assert len(agente.motor.semantica.historial("ciudad_usuario")) == 1


class LLMQueFallaAlResponder(LLMGuionado):
    def generar(self, prompt, *, sistema=None, como_json=False):
        if not como_json:
            raise ErrorLLM("503 UNAVAILABLE")
        return super().generar(prompt, sistema=sistema, como_json=como_json)


def test_si_falla_la_respuesta_el_error_dice_que_se_guardo(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")
    agente = Agente(motor, LLMQueFallaAlResponder([[_hecho("ciudad_usuario", "Vive en CDMX")]]))

    with pytest.raises(ErrorTurno) as error:
        agente.conversar("vivo en CDMX", ahora=datetime(2024, 1, 3))

    assert [e.contenido for e in error.value.eventos] == ["Vive en CDMX"]
    assert isinstance(error.value, ErrorLLM)
    assert agente.historial == []
