from datetime import datetime

from mmc.almacenes.episodica import AlmacenEpisodico
from mmc.modelos import Episodio


def _episodio(proveedor_fake, texto, fecha, ultimo_acceso=None):
    return Episodio(
        contenido=texto,
        fecha=fecha,
        fuente="usuario",
        embedding=proveedor_fake.codificar(texto).tolist(),
        ultimo_acceso=ultimo_acceso or fecha,
    )


def test_agregar_y_obtener(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    e = _episodio(proveedor_fake, "se mudó a Monterrey", datetime(2024, 1, 20))

    almacen.agregar(e)
    recuperado = almacen.obtener(e.id)

    assert recuperado is not None
    assert recuperado.contenido == "se mudó a Monterrey"
    assert recuperado.embedding is not None


def test_todos_ordenado_por_fecha(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    tarde = _episodio(proveedor_fake, "evento tarde", datetime(2024, 1, 20))
    temprano = _episodio(proveedor_fake, "evento temprano", datetime(2024, 1, 1))

    almacen.agregar(tarde)
    almacen.agregar(temprano)

    resultado = almacen.todos()
    assert [e.contenido for e in resultado] == ["evento temprano", "evento tarde"]


def test_buscar_por_similitud_devuelve_mas_parecido_primero(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    almacen.agregar(_episodio(proveedor_fake, "el usuario vive en monterrey", datetime(2024, 1, 1)))
    almacen.agregar(_episodio(proveedor_fake, "el clima está nublado hoy", datetime(2024, 1, 2)))

    consulta = proveedor_fake.codificar("el usuario vive en monterrey")
    resultados = almacen.buscar_por_similitud(consulta, k=2)

    assert resultados[0][0].contenido == "el usuario vive en monterrey"
    assert resultados[0][1] >= resultados[1][1]


def test_marcar_acceso_incrementa_contador_y_actualiza_fecha(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    e = _episodio(proveedor_fake, "algo", datetime(2024, 1, 1))
    almacen.agregar(e)

    nueva_fecha = datetime(2024, 2, 1)
    almacen.marcar_acceso(e.id, ahora=nueva_fecha)

    recuperado = almacen.obtener(e.id)
    assert recuperado.veces_accedido == 1
    assert recuperado.ultimo_acceso == nueva_fecha


def test_eliminar(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    e = _episodio(proveedor_fake, "algo", datetime(2024, 1, 1))
    almacen.agregar(e)

    almacen.eliminar(e.id)

    assert almacen.obtener(e.id) is None


def test_no_usados_desde(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    viejo = _episodio(proveedor_fake, "viejo", datetime(2024, 1, 1))
    nuevo = _episodio(
        proveedor_fake, "nuevo", datetime(2024, 1, 1), ultimo_acceso=datetime(2024, 2, 1)
    )
    almacen.agregar(viejo)
    almacen.agregar(nuevo)

    corte = datetime(2024, 1, 15)
    resultado = almacen.no_usados_desde(corte)

    assert [e.contenido for e in resultado] == ["viejo"]
