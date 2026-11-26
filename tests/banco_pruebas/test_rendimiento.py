import json
import sqlite3

import numpy as np
import pytest

from banco_pruebas import rendimiento
from banco_pruebas.rendimiento import ProveedorFalso, preparar_datos


def test_modo_rapido_escribe_resumen_y_mide_ambos_sistemas(tmp_path):
    resumen = rendimiento.main(["--rapido", "--n", "20", "60", "--salida", str(tmp_path)])

    assert (tmp_path / "resumen_rapido.json").exists()
    assert (tmp_path / "resumen_rapido.csv").exists()
    assert (tmp_path / "crudos_rapido.json").exists()
    guardado = json.loads((tmp_path / "resumen_rapido.json").read_text(encoding="utf-8"))
    assert [r["n"] for r in guardado["resultados"]] == [20, 60]
    for r in resumen["resultados"]:
        assert r["disco"]["mmc"]["bytes"] > 0
        assert r["disco"]["rag_sqlite"]["bytes"] > 0
        for sistema in ("mmc", "mmc_tras_olvido", "rag_sqlite", "rag_ram"):
            assert r["busqueda"][sistema]["mediana_ms"] >= 0
            assert r["busqueda"][sistema]["p95_ms"] >= r["busqueda"][sistema]["mediana_ms"]
        assert r["escritura"]["mmc_episodio"]["muestras"] == 3  # las de calentamiento no cuentan


def test_ambos_sistemas_guardan_los_mismos_textos_y_vectores(tmp_path):
    rendimiento.main(["--rapido", "--n", "40", "--salida", str(tmp_path), "--conservar-db"])

    datos = preparar_datos(40, 4, ProveedorFalso())
    vector = {r.texto: datos.proveedor.codificar(r.texto) for r in datos.recuerdos}

    # Los primeros 40 documentos del RAG son lo que se cargó en los dos sistemas.
    rag = sqlite3.connect(tmp_path / "db" / "rag_40.db")
    documentos = rag.execute("SELECT texto, embedding FROM documentos ORDER BY id LIMIT 40")
    assert [texto for texto, _ in documentos] == [r.texto for r in datos.recuerdos]

    # En MMC, tras las escrituras y el olvido, cada recuerdo cargado está en episodios o
    # en hechos con su vector en BLOB, o en frío con su vector dentro del JSON.
    mmc = sqlite3.connect(tmp_path / "db" / "mmc_40.db")
    filas = mmc.execute(
        "SELECT contenido, embedding FROM episodios UNION ALL SELECT contenido, embedding FROM hechos"
    ).fetchall()
    revisados = 0
    for contenido, blob in filas:
        if contenido in vector:
            np.testing.assert_array_equal(np.frombuffer(blob, dtype=np.float32), vector[contenido])
            revisados += 1
    for contenido, datos_json in mmc.execute("SELECT contenido, datos_json FROM frio"):
        guardado = np.asarray(json.loads(datos_json)["embedding"], dtype=np.float32)
        np.testing.assert_array_equal(guardado, vector[contenido])
        revisados += 1
    assert revisados >= 40


def test_mmc_recibe_el_mismo_vector_que_el_rag_para_cada_hecho():
    datos = preparar_datos(300, 2, ProveedorFalso())
    hechos = [r for r in datos.recuerdos if r.tipo == "hecho"]
    assert hechos
    for hecho in hechos:
        texto_mmc = rendimiento.MotorMemoria.texto_a_vectorizar(hecho.texto, "hecho", hecho.clave)
        assert datos.proveedor.codificar(texto_mmc) is datos.proveedor.codificar(hecho.texto)


def test_proveedor_precalculado_no_calcula_vectores_nuevos():
    datos = preparar_datos(10, 1, ProveedorFalso())
    with pytest.raises(KeyError):
        datos.proveedor.codificar("un texto que no se preparó")


def test_cache_de_vectores_se_reutiliza(tmp_path):
    primero = preparar_datos(30, 2, ProveedorFalso(), carpeta_cache=tmp_path)
    segundo = preparar_datos(30, 2, ProveedorFalso(), carpeta_cache=tmp_path)

    assert not primero.desde_cache
    assert segundo.desde_cache
    texto = primero.recuerdos[0].texto
    np.testing.assert_array_equal(
        primero.proveedor.codificar(texto), segundo.proveedor.codificar(texto)
    )


def test_exponente_de_escalamiento():
    assert rendimiento._exponente([10, 100, 1000], [1.0, 10.0, 100.0]) == pytest.approx(1.0)
    assert rendimiento._exponente([10], [1.0]) is None
