"""Revisa que el banco de validación esté bien escrito (respuestas que existen, datos
viejos que de verdad están superados). Solo mira el texto del banco: no corre el motor."""

from datetime import datetime

import pytest

from banco_pruebas.personas import EJEMPLOS, cargar_memoria_ejemplo
from banco_pruebas.personas_validacion import EJEMPLOS_VALIDACION
from mmc.motor import MotorMemoria

AHORA = datetime(2026, 11, 3, 12, 0)


def _superados(persona):
    """Las entradas de hecho que una versión posterior reemplaza."""
    por_clave = {}
    for e in sorted(persona.entradas, key=lambda e: -e.dias_atras):
        if e.tipo == "hecho":
            por_clave.setdefault(e.clave, []).append(e)
    return [e for versiones in por_clave.values() for e in versiones[:-1]]


def test_tamano_del_banco():
    assert len(EJEMPLOS_VALIDACION) >= 3
    assert sum(len(p.preguntas) for p in EJEMPLOS_VALIDACION.values()) >= 40
    assert all(q.primera_persona for p in EJEMPLOS_VALIDACION.values() for q in p.preguntas)


def test_no_repite_personas_ni_preguntas_del_banco_original():
    assert not set(EJEMPLOS_VALIDACION) & set(EJEMPLOS)
    originales = {
        t for p in EJEMPLOS.values() for q in p.preguntas for t in (q.pregunta, q.primera_persona)
    }
    nuevas = {
        t
        for p in EJEMPLOS_VALIDACION.values()
        for q in p.preguntas
        for t in (q.pregunta, q.primera_persona)
    }
    assert not originales & nuevas


@pytest.mark.parametrize("clave", list(EJEMPLOS_VALIDACION))
def test_cada_respuesta_esta_en_algun_recuerdo_vigente(clave):
    persona = EJEMPLOS_VALIDACION[clave]
    superados = _superados(persona)
    for q in persona.preguntas:
        con_respuesta = [e for e in persona.entradas if q.esperada.lower() in e.contenido.lower()]
        assert con_respuesta, q.pregunta
        assert not any(e in superados for e in con_respuesta), q.pregunta


@pytest.mark.parametrize("clave", list(EJEMPLOS_VALIDACION))
def test_cada_dato_viejo_solo_aparece_en_una_version_superada(clave):
    persona = EJEMPLOS_VALIDACION[clave]
    superados = _superados(persona)
    for q in persona.preguntas:
        if q.obsoleta is None:
            continue
        con_viejo = [e for e in persona.entradas if q.obsoleta.lower() in e.contenido.lower()]
        assert con_viejo and all(e in superados for e in con_viejo), q.pregunta


@pytest.mark.parametrize("clave", list(EJEMPLOS_VALIDACION))
def test_cada_persona_es_grande_y_se_carga(proveedor_fake, clave):
    persona = EJEMPLOS_VALIDACION[clave]
    assert len(persona.entradas) >= 50
    assert max(e.dias_atras for e in persona.entradas) >= 150
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")

    resumen = cargar_memoria_ejemplo(motor, persona, ahora=AHORA)

    assert resumen.hechos == sum(e.tipo == "hecho" for e in persona.entradas)
    assert resumen.reemplazos > 0
