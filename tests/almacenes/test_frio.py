from datetime import datetime

from mmc.almacenes.frio import AlmacenFrio
from mmc.modelos import Episodio


def test_congelar_y_obtener(conexion, proveedor_fake):
    almacen = AlmacenFrio(conexion)
    e = Episodio(
        contenido="algo viejo",
        fecha=datetime(2024, 1, 1),
        fuente="usuario",
        embedding=proveedor_fake.codificar("algo viejo").tolist(),
        ultimo_acceso=datetime(2024, 1, 1),
    )

    almacen.congelar(e, tabla_origen="episodica", motivo="sin uso reciente")
    congelado = almacen.obtener(e.id)

    assert congelado is not None
    assert congelado["tabla_origen"] == "episodica"
    assert congelado["motivo"] == "sin uso reciente"
    assert congelado["datos"]["contenido"] == "algo viejo"


def test_listar_filtra_por_tabla_origen(conexion, proveedor_fake):
    almacen = AlmacenFrio(conexion)
    e1 = Episodio(
        contenido="uno",
        fecha=datetime(2024, 1, 1),
        fuente="usuario",
        embedding=proveedor_fake.codificar("uno").tolist(),
    )
    almacen.congelar(e1, tabla_origen="episodica", motivo="sin uso")

    assert len(almacen.listar(tabla_origen="episodica")) == 1
    assert len(almacen.listar(tabla_origen="semantica")) == 0
    assert len(almacen.listar()) == 1
