from datetime import datetime

from mmc.almacenes.semantica import AlmacenSemantico
from mmc.modelos import Hecho


def _hecho(proveedor_fake, clave, texto, fecha):
    return Hecho(
        clave=clave,
        contenido=texto,
        fecha=fecha,
        fuente="usuario",
        embedding=proveedor_fake.codificar(texto).tolist(),
    )


def test_primer_hecho_queda_vigente(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    h = _hecho(proveedor_fake, "ciudad_usuario", "vive en CDMX", datetime(2024, 1, 3))

    almacen.escribir(h)
    vigente = almacen.obtener_vigente("ciudad_usuario")

    assert vigente is not None
    assert vigente.id == h.id
    assert vigente.vigente is True


def test_nuevo_hecho_marca_al_anterior_como_superado(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    viejo = _hecho(proveedor_fake, "ciudad_usuario", "vive en CDMX", datetime(2024, 1, 3))
    nuevo = _hecho(proveedor_fake, "ciudad_usuario", "vive en Monterrey", datetime(2024, 1, 20))

    almacen.escribir(viejo)
    almacen.escribir(nuevo)

    vigente = almacen.obtener_vigente("ciudad_usuario")
    assert vigente.id == nuevo.id

    viejo_actualizado = almacen.obtener(viejo.id)
    assert viejo_actualizado.vigente is False
    assert viejo_actualizado.superado_por == nuevo.id
    assert viejo_actualizado.valido_hasta == datetime(2024, 1, 20)


def test_historial_nunca_borra_versiones(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    v1 = _hecho(proveedor_fake, "ciudad_usuario", "vive en CDMX", datetime(2024, 1, 3))
    v2 = _hecho(proveedor_fake, "ciudad_usuario", "vive en Monterrey", datetime(2024, 1, 20))
    almacen.escribir(v1)
    almacen.escribir(v2)

    historial = almacen.historial("ciudad_usuario")

    assert [h.id for h in historial] == [v1.id, v2.id]


def test_claves_devuelve_claves_distintas(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    almacen.escribir(_hecho(proveedor_fake, "ciudad_usuario", "vive en CDMX", datetime(2024, 1, 3)))
    almacen.escribir(
        _hecho(proveedor_fake, "ciudad_usuario", "vive en Monterrey", datetime(2024, 1, 20))
    )
    almacen.escribir(
        _hecho(proveedor_fake, "color_favorito", "le gusta el azul", datetime(2024, 1, 5))
    )

    assert almacen.claves() == ["ciudad_usuario", "color_favorito"]


def test_buscar_por_similitud_solo_vigentes_por_defecto(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    v1 = _hecho(proveedor_fake, "ciudad_usuario", "vive en CDMX", datetime(2024, 1, 3))
    v2 = _hecho(proveedor_fake, "ciudad_usuario", "vive en Monterrey", datetime(2024, 1, 20))
    almacen.escribir(v1)
    almacen.escribir(v2)

    consulta = proveedor_fake.codificar("en qué ciudad vive")
    resultados = almacen.buscar_por_similitud(consulta, k=5)

    assert all(h.vigente for h, _ in resultados)
    assert v1.id not in [h.id for h, _ in resultados]


def test_vigentes_y_superados_separan_las_versiones(conexion, proveedor_fake):
    almacen = AlmacenSemantico(conexion)
    almacen.escribir(_hecho(proveedor_fake, "ciudad", "Vive en CDMX", datetime(2024, 1, 1)))
    almacen.escribir(_hecho(proveedor_fake, "ciudad", "Vive en Monterrey", datetime(2024, 2, 1)))
    almacen.escribir(_hecho(proveedor_fake, "mascota", "Perro Rocky", datetime(2024, 1, 5)))

    assert sorted(h.contenido for h in almacen.vigentes()) == ["Perro Rocky", "Vive en Monterrey"]
    assert [h.contenido for h in almacen.superados()] == ["Vive en CDMX"]
