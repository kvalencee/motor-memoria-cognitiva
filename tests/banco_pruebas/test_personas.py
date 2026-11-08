from datetime import datetime

import pytest

from banco_pruebas.personas import EJEMPLOS, cargar_memoria_ejemplo
from mmc.motor import MotorMemoria

AHORA = datetime(2026, 11, 3, 12, 0)


@pytest.mark.parametrize("clave", list(EJEMPLOS))
def test_cada_entrada_queda_como_hecho_episodio_o_descartada(proveedor_fake, clave):
    ejemplo = EJEMPLOS[clave]
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")

    resumen = cargar_memoria_ejemplo(motor, ejemplo, ahora=AHORA)

    hechos = sum(e.tipo == "hecho" for e in ejemplo.entradas)
    assert resumen.hechos == hechos
    assert resumen.episodios + resumen.descartados == len(ejemplo.entradas) - hechos
    assert len(motor.episodica.todos()) == resumen.episodios
    assert len(motor.semantica.superados()) == resumen.reemplazos > 0


@pytest.mark.parametrize("clave", list(EJEMPLOS))
def test_cada_ejemplo_es_grande_y_cubre_meses(clave):
    entradas = EJEMPLOS[clave].entradas
    assert len(entradas) >= 50
    assert max(e.dias_atras for e in entradas) >= 150
    assert min(e.dias_atras for e in entradas) == 0


def test_el_hecho_vigente_es_la_version_mas_reciente(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")

    cargar_memoria_ejemplo(motor, EJEMPLOS["ana"], ahora=AHORA)

    assert "Monterrey" in motor.semantica.obtener_vigente("ciudad_usuario").contenido
    historial = motor.semantica.historial("ciudad_usuario")
    assert [h.vigente for h in historial] == [False, True]
    assert historial[0].valido_hasta == historial[1].valido_desde


def test_las_fechas_quedan_en_el_pasado_y_en_orden(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")

    cargar_memoria_ejemplo(motor, EJEMPLOS["carlos"], ahora=AHORA)

    fechas = [e.fecha for e in motor.episodica.todos()]
    assert fechas == sorted(fechas)
    assert all(f <= AHORA for f in fechas)
