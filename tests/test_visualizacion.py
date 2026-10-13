from datetime import datetime

from mmc.motor import MotorMemoria
from mmc.visualizacion import construir_grafo_memoria


def _motor(proveedor_fake):
    return MotorMemoria(proveedor_fake, ruta_db=":memory:")


def test_grafo_vacio_sin_memoria(proveedor_fake):
    motor = _motor(proveedor_fake)
    grafo = construir_grafo_memoria(motor)
    assert grafo.number_of_nodes() == 0


def test_grafo_incluye_entidad_y_version_de_hecho(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))

    grafo = construir_grafo_memoria(motor)

    assert "entidad:ciudad_usuario" in grafo.nodes
    hechos = [n for n, d in grafo.nodes(data=True) if d["tipo"] == "hecho"]
    assert len(hechos) == 1
    assert grafo.has_edge("entidad:ciudad_usuario", hechos[0])


def test_grafo_encadena_versiones_de_la_misma_entidad(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    motor.escribir(
        "vive en Monterrey", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 20)
    )

    grafo = construir_grafo_memoria(motor)

    hechos = {d["etiqueta"]: n for n, d in grafo.nodes(data=True) if d["tipo"] == "hecho"}
    assert grafo.has_edge(hechos["vive en CDMX"], hechos["vive en Monterrey"])
    assert grafo.nodes[hechos["vive en CDMX"]]["vigente"] is False
    assert grafo.nodes[hechos["vive en Monterrey"]]["vigente"] is True


def test_grafo_encadena_episodios_por_fecha(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:", umbral_saliencia=0.0)
    motor.escribir("el gato duerme", fecha=datetime(2024, 1, 1))
    motor.escribir("llovió toda la tarde", fecha=datetime(2024, 1, 2))

    grafo = construir_grafo_memoria(motor)

    episodios = {d["etiqueta"]: n for n, d in grafo.nodes(data=True) if d["tipo"] == "episodio"}
    assert grafo.has_edge(episodios["el gato duerme"], episodios["llovió toda la tarde"])
