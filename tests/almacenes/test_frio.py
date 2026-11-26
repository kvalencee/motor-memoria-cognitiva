import json
import sqlite3
from dataclasses import asdict
from datetime import datetime

import numpy as np

from mmc.almacenes.frio import VERSION_ESQUEMA_FRIO, AlmacenFrio
from mmc.modelos import Episodio, Hecho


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


def _episodio_viejo(proveedor_fake, contenido="algo viejo"):
    return Episodio(
        contenido=contenido,
        fecha=datetime(2024, 1, 1),
        fuente="usuario",
        embedding=proveedor_fake.codificar(contenido).tolist(),
        ultimo_acceso=datetime(2024, 1, 2),
    )


def test_congelar_y_leer_devuelve_el_mismo_contenido_y_vector(conexion, proveedor_fake):
    almacen = AlmacenFrio(conexion)
    e = _episodio_viejo(proveedor_fake)
    almacen.congelar(e, tabla_origen="episodica", motivo="sin uso reciente")

    datos = almacen.obtener(e.id)["datos"]

    assert datos["contenido"] == e.contenido
    assert datos["fuente"] == e.fuente
    assert datos["fecha"] == e.fecha.isoformat()
    assert datos["confianza"] == e.confianza
    assert datos["ultimo_acceso"] == e.ultimo_acceso.isoformat()
    assert isinstance(datos["embedding"], list)
    np.testing.assert_allclose(datos["embedding"], e.embedding, rtol=1e-6)
    assert list(datos) == list(asdict(e))  # mismos campos, mismo orden


def test_el_vector_va_como_blob_y_no_dentro_del_json(conexion, proveedor_fake):
    almacen = AlmacenFrio(conexion)
    e = _episodio_viejo(proveedor_fake)
    almacen.congelar(e, tabla_origen="episodica", motivo="sin uso")

    datos_json, blob = conexion.execute(
        "SELECT datos_json, embedding FROM frio WHERE id = ?", (e.id,)
    ).fetchone()

    assert "embedding" not in json.loads(datos_json)
    assert "contenido" not in json.loads(datos_json)
    np.testing.assert_array_equal(np.frombuffer(blob, dtype=np.float32), e.embedding)


def test_hecho_congelado_conserva_su_vector(conexion, proveedor_fake):
    almacen = AlmacenFrio(conexion)
    h = Hecho(
        contenido="vive en CDMX",
        fecha=datetime(2024, 1, 1),
        fuente="usuario",
        clave="ciudad_usuario",
        embedding=proveedor_fake.codificar("vive en CDMX").tolist(),
    )
    almacen.congelar(h, tabla_origen="semantica", motivo="prueba")

    datos = almacen.obtener(h.id)["datos"]
    np.testing.assert_allclose(datos["embedding"], h.embedding, rtol=1e-6)
    assert datos["clave"] == "ciudad_usuario"
    assert list(datos) == list(asdict(h))


# Así se creaba la tabla y se serializaba un registro antes del formato 2.
_TABLA_FORMATO_1 = """
CREATE TABLE frio (
    id TEXT PRIMARY KEY,
    tabla_origen TEXT NOT NULL,
    contenido TEXT NOT NULL,
    fecha TEXT NOT NULL,
    fuente TEXT NOT NULL,
    confianza REAL NOT NULL,
    datos_json TEXT NOT NULL,
    motivo TEXT NOT NULL,
    fecha_congelado TEXT NOT NULL
);
"""


def _congelar_formato_1(con, e: Episodio) -> None:
    datos = asdict(e)
    datos["fecha"] = e.fecha.isoformat()
    datos["ultimo_acceso"] = e.ultimo_acceso.isoformat()
    con.execute(
        "INSERT INTO frio VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            e.id,
            "episodica",
            e.contenido,
            e.fecha.isoformat(),
            e.fuente,
            e.confianza,
            json.dumps(datos, ensure_ascii=False),
            "sin uso reciente",
            "2024-02-01T00:00:00",
        ),
    )
    con.commit()


def test_base_con_formato_viejo_se_migra_y_se_lee_igual(tmp_path, proveedor_fake):
    ruta = tmp_path / "vieja.db"
    con = sqlite3.connect(ruta)
    con.executescript(_TABLA_FORMATO_1)
    episodios = [_episodio_viejo(proveedor_fake, t) for t in ("uno viejo", "dos viejo")]
    for e in episodios:
        _congelar_formato_1(con, e)
    antes = {
        e.id: json.loads(
            con.execute("SELECT datos_json FROM frio WHERE id = ?", (e.id,)).fetchone()[0]
        )
        for e in episodios
    }
    con.close()

    con = sqlite3.connect(ruta)
    con.row_factory = sqlite3.Row
    almacen = AlmacenFrio(con)

    for e in episodios:
        congelado = almacen.obtener(e.id)
        assert congelado["contenido"] == e.contenido
        assert congelado["motivo"] == "sin uso reciente"
        assert congelado["fecha_congelado"] == "2024-02-01T00:00:00"
        datos = congelado["datos"]
        assert list(datos) == list(antes[e.id])
        assert {k: v for k, v in datos.items() if k != "embedding"} == {
            k: v for k, v in antes[e.id].items() if k != "embedding"
        }
        np.testing.assert_allclose(datos["embedding"], antes[e.id]["embedding"], rtol=1e-6)
    # Los vectores quedaron en el BLOB y fuera del JSON.
    for datos_json, blob in con.execute("SELECT datos_json, embedding FROM frio"):
        assert "embedding" not in json.loads(datos_json)
        assert len(blob) == len(episodios[0].embedding) * 4
    assert con.execute("SELECT valor FROM meta WHERE clave = 'esquema_frio'").fetchone()[0] == str(
        VERSION_ESQUEMA_FRIO
    )
    # Abrirla otra vez no cambia nada y lo nuevo se guarda en el formato 2.
    AlmacenFrio(con)
    assert len(almacen.listar()) == 2
    nuevo = _episodio_viejo(proveedor_fake, "tres nuevo")
    almacen.congelar(nuevo, tabla_origen="episodica", motivo="sin uso")
    np.testing.assert_allclose(almacen.obtener(nuevo.id)["datos"]["embedding"], nuevo.embedding)
    con.close()


def test_fila_vieja_sin_migrar_tambien_se_lee(conexion, proveedor_fake):
    """Si una fila trae el vector en el JSON y la columna en null, se lee del JSON."""
    almacen = AlmacenFrio(conexion)
    e = _episodio_viejo(proveedor_fake)
    almacen.congelar(e, tabla_origen="episodica", motivo="sin uso")
    datos = asdict(e)
    datos["fecha"] = e.fecha.isoformat()
    datos["ultimo_acceso"] = e.ultimo_acceso.isoformat()
    conexion.execute(
        "UPDATE frio SET embedding = NULL, datos_json = ? WHERE id = ?",
        (json.dumps(datos), e.id),
    )

    np.testing.assert_allclose(almacen.obtener(e.id)["datos"]["embedding"], e.embedding)


def test_motor_abre_una_base_vieja_y_verifica_lo_congelado(tmp_path, proveedor_fake):
    from mmc.motor import MotorMemoria

    ruta = tmp_path / "vieja.db"
    con = sqlite3.connect(ruta)
    con.executescript(_TABLA_FORMATO_1)
    e = _episodio_viejo(proveedor_fake)
    _congelar_formato_1(con, e)
    con.close()

    motor = MotorMemoria(proveedor_fake, ruta_db=str(ruta))

    info = motor.verificar(e.id)
    assert info["almacen"] == "frio"
    assert info["motivo"] == "sin uso reciente"
    np.testing.assert_allclose(motor.frio.obtener(e.id)["datos"]["embedding"], e.embedding)
