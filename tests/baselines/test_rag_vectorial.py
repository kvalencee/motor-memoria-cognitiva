from baselines.rag_vectorial import RAGVectorial


def test_recuperar_sin_documentos_devuelve_vacio(proveedor_fake):
    rag = RAGVectorial(proveedor_fake)
    assert rag.recuperar("algo") == []


def test_recuperar_devuelve_el_mas_parecido_primero(proveedor_fake):
    rag = RAGVectorial(proveedor_fake)
    rag.indexar_documento("el usuario vive en monterrey")
    rag.indexar_documento("el clima está nublado hoy")

    resultados = rag.recuperar("el usuario vive en monterrey", k=2)

    assert resultados[0] == "el usuario vive en monterrey"


def test_recuperar_respeta_presupuesto_de_tokens(proveedor_fake):
    rag = RAGVectorial(proveedor_fake)
    for texto in [
        "uno dos tres cuatro cinco seis siete ocho",
        "otro documento distinto largo también",
    ]:
        rag.indexar_documento(texto)

    resultados = rag.recuperar("algo", k=5, presupuesto_tokens=3)

    from mmc.utilidades import estimar_tokens

    assert sum(estimar_tokens(t) for t in resultados) <= 3


def test_modo_persistente_guarda_en_sqlite_y_sobrevive_al_reabrir(proveedor_fake, tmp_path):
    ruta = str(tmp_path / "rag.db")
    rag = RAGVectorial(proveedor_fake, ruta_db=ruta)
    rag.indexar_documento("el usuario vive en monterrey")
    rag.indexar_documento("el clima está nublado hoy")
    rag.cerrar()

    reabierto = RAGVectorial(proveedor_fake, ruta_db=ruta)

    assert len(reabierto) == 2
    assert reabierto.recuperar("el usuario vive en monterrey", k=1) == [
        "el usuario vive en monterrey"
    ]


def test_modo_persistente_guarda_vectores_float32_en_blob(proveedor_fake, tmp_path):
    import sqlite3

    import numpy as np

    ruta = str(tmp_path / "rag.db")
    rag = RAGVectorial(proveedor_fake, ruta_db=ruta)
    rag.indexar_documento("hola mundo")
    rag.cerrar()

    blob = sqlite3.connect(ruta).execute("SELECT embedding FROM documentos").fetchone()[0]
    vector = np.frombuffer(blob, dtype=np.float32)

    np.testing.assert_array_equal(vector, proveedor_fake.codificar("hola mundo"))


def test_modo_persistente_recupera_lo_mismo_que_en_ram(proveedor_fake, tmp_path):
    textos = [
        "el usuario vive en monterrey",
        "el usuario trabaja como contador",
        "hoy está nublado",
        "el usuario tiene un perro de mascota",
    ]
    en_ram = RAGVectorial(proveedor_fake)
    en_disco = RAGVectorial(proveedor_fake, ruta_db=str(tmp_path / "rag.db"))
    for texto in textos:
        en_ram.indexar_documento(texto)
        en_disco.indexar_documento(texto)

    for consulta in ["¿dónde vive el usuario?", "mascota del usuario", "clima"]:
        assert en_disco.recuperar(consulta, k=3) == en_ram.recuperar(consulta, k=3)
    assert len(en_ram) == len(en_disco) == 4
