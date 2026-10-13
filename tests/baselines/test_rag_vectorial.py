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
