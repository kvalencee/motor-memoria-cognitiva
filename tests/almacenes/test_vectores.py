"""La búsqueda con la matriz en memoria debe dar exactamente lo mismo que la búsqueda
de antes: leer todo, comparar uno por uno con `similitud_coseno` y ordenar."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np

from mmc.almacenes.episodica import AlmacenEpisodico
from mmc.almacenes.semantica import AlmacenSemantico
from mmc.controlador.saliencia import calcular_novedad
from mmc.modelos import Episodio, Hecho
from mmc.motor import MotorMemoria
from mmc.utilidades import similitud_coseno


def _referencia(recuerdos, consulta, k):
    """La implementación de antes, tal cual."""
    candidatos = [r for r in recuerdos if r.embedding is not None]
    puntuados = [
        (r, similitud_coseno(consulta, np.asarray(r.embedding, dtype=np.float32)))
        for r in candidatos
    ]
    puntuados.sort(key=lambda par: par[1], reverse=True)
    return [(r.id, s) for r, s in puntuados[:k]]


def _igual(obtenido, esperado):
    obtenido = [(getattr(r, "id", r), s) for r, s in obtenido]
    assert [id for id, _ in obtenido] == [id for id, _ in esperado]
    for (_, a), (_, b) in zip(obtenido, esperado):
        assert abs(a - b) < 1e-6


def _vectores(rng: np.random.RandomState, n: int, dim: int = 16) -> list[list[float] | None]:
    """Vectores con trampas: repetidos (empates exactos), múltiplos (coseno 1), ceros y
    sin vector."""
    base = rng.normal(size=(max(3, n // 4), dim)).astype(np.float32)
    salida: list[list[float] | None] = []
    for i in range(n):
        tipo = i % 7
        if tipo == 0:
            salida.append(None)
        elif tipo == 1:
            salida.append(np.zeros(dim, dtype=np.float32).tolist())
        elif tipo in (2, 3):
            salida.append(base[rng.randint(len(base))].tolist())
        elif tipo == 4:
            salida.append((base[rng.randint(len(base))] * 3).tolist())
        else:
            salida.append(rng.normal(size=dim).astype(np.float32).tolist())
    return salida


def test_episodica_igual_a_la_referencia_tras_escrituras_y_borrados(conexion):
    rng = np.random.RandomState(7)
    azar = random.Random(7)
    almacen = AlmacenEpisodico(conexion)
    fechas = [datetime(2024, 1, 1) + timedelta(days=d) for d in range(5)]
    ids: list[str] = []
    consultas = rng.normal(size=(6, 16)).astype(np.float32)

    for paso, vector in enumerate(_vectores(rng, 120)):
        # Fechas repetidas y desordenadas: el desempate es por fecha y luego por inserción.
        episodio = Episodio(
            contenido=f"e{paso}", fecha=azar.choice(fechas), fuente="u", embedding=vector
        )
        almacen.agregar(episodio)
        ids.append(episodio.id)
        if paso % 9 == 8:
            almacen.eliminar(ids.pop(azar.randrange(len(ids))))
        if paso % 20 == 19:
            nuevo = rng.normal(size=16).astype(np.float32).tolist()
            almacen.actualizar_embedding(azar.choice(ids), nuevo)
        if paso % 10 == 0:
            for consulta in consultas:
                for k in (1, 5, 20, 500):
                    _igual(
                        almacen.buscar_por_similitud(consulta, k=k),
                        _referencia(almacen.todos(), consulta, k),
                    )

    # Con un vector repetido como consulta hay empates exactos en 1.0.
    repetido = np.asarray(next(e.embedding for e in almacen.todos() if e.embedding), np.float32)
    _igual(almacen.buscar_por_similitud(repetido, k=10), _referencia(almacen.todos(), repetido, 10))
    existentes = [np.asarray(e.embedding, np.float32) for e in almacen.todos() if e.embedding]
    assert 1.0 - almacen.maxima_similitud(repetido) == calcular_novedad(repetido, existentes)


def test_episodica_nota_cambios_hechos_por_fuera_del_almacen(conexion, proveedor_fake):
    almacen = AlmacenEpisodico(conexion)
    almacen.agregar(Episodio(contenido="uno", fecha=datetime(2024, 1, 1), fuente="u"))
    consulta = proveedor_fake.codificar("perro")
    almacen.buscar_por_similitud(consulta)  # arma la caché
    otro = AlmacenEpisodico(conexion)  # escribe sin que el primero se entere
    otro.agregar(
        Episodio(
            contenido="perro",
            fecha=datetime(2024, 1, 2),
            fuente="u",
            embedding=proveedor_fake.codificar("perro").tolist(),
        )
    )
    assert [e.contenido for e, _ in almacen.buscar_por_similitud(consulta)] == ["perro"]
    otro.vaciar()
    assert almacen.buscar_por_similitud(consulta) == []


def _hechos_como_los_leia(conexion, almacen, solo_vigentes):
    """La consulta de antes: `SELECT * FROM hechos [WHERE vigente = 1]`, sin ORDER BY."""
    consulta = "SELECT * FROM hechos" + (" WHERE vigente = 1" if solo_vigentes else "")
    return [almacen.obtener(f["id"]) for f in conexion.execute(consulta)]


def test_semantica_igual_a_la_referencia_con_versiones(conexion):
    rng = np.random.RandomState(3)
    almacen = AlmacenSemantico(conexion)
    claves = [f"clave_{i}" for i in range(8)]
    for paso, vector in enumerate(_vectores(rng, 80)):
        almacen.escribir(
            Hecho(
                clave=claves[paso % len(claves)],
                contenido=f"h{paso}",
                fecha=datetime(2024, 1, 1) + timedelta(hours=paso),
                fuente="u",
                embedding=vector,
            )
        )
    for consulta in rng.normal(size=(5, 16)).astype(np.float32):
        for k in (1, 3, 20, 100):
            _igual(
                almacen.buscar_por_similitud(consulta, k=k, solo_vigentes=True),
                _referencia(_hechos_como_los_leia(conexion, almacen, True), consulta, k),
            )
            _igual(
                almacen.buscar_por_similitud(consulta, k=k, solo_vigentes=False),
                _referencia(_hechos_como_los_leia(conexion, almacen, False), consulta, k),
            )


def test_recordar_y_novedad_iguales_a_la_referencia(proveedor_fake):
    """Con umbral 0 se guardan los repetidos solo si la similitud no pasa de 1.0: un
    redondeo distinto cambiaría qué se guarda."""
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:", umbral_saliencia=0.0)
    textos = ["vive en cdmx", "le gusta nadar", "vive en cdmx", "tiene un perro", "nadar"]
    for i, texto in enumerate(textos * 3):
        fecha = datetime(2024, 1, 1) + timedelta(days=i % 4)
        antes = motor.episodica.todos()
        traza = motor.escribir_con_traza(texto, fecha=fecha)
        vector = proveedor_fake.codificar(texto)
        existentes = [np.asarray(e.embedding, np.float32) for e in antes]
        assert traza.novedad == calcular_novedad(vector, existentes)
        assert [(e.id, s) for e, s in traza.comparaciones] == _referencia(antes, vector, len(antes))
    motor.escribir("vive en monterrey", tipo="hecho", clave="ciudad", fecha=datetime(2024, 2, 1))
    motor.escribir("vive en cdmx", tipo="hecho", clave="ciudad", fecha=datetime(2024, 3, 1))

    traza = motor.recordar_con_traza("vive en cdmx", k=3, ahora=datetime(2024, 3, 2))
    consulta = proveedor_fake.codificar_consulta(traza.consulta_buscada)
    esperados = _referencia(motor.episodica.todos(), consulta, 20)
    _igual(motor.episodica.buscar_por_similitud(consulta, k=20), esperados)
    obtenidos = {c.recuerdo.id: c.similitud for c in traza.candidatos}
    assert {id: obtenidos[id] for id, _ in esperados} == dict(esperados)
    assert traza.episodios_comparados == len(motor.episodica.todos())
    assert traza.hechos_comparados == len(motor.semantica.vigentes())
    assert [h.id for h in traza.hechos_superados_omitidos] == [
        h.id for h in motor.semantica.superados()
    ]
