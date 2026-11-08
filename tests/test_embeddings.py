import numpy as np
import pytest

from mmc.embeddings import ProveedorEmbeddings


@pytest.mark.slow
def test_proveedor_embeddings_real_codifica():
    proveedor = ProveedorEmbeddings()
    vector = proveedor.codificar("hola mundo")
    assert vector.shape == (proveedor.dimension,)


@pytest.mark.slow
def test_proveedor_embeddings_lote():
    proveedor = ProveedorEmbeddings()
    vectores = proveedor.codificar_lote(["hola", "mundo"])
    assert vectores.shape == (2, proveedor.dimension)


@pytest.mark.slow
def test_detallar_reproduce_el_vector_que_se_guarda():
    proveedor = ProveedorEmbeddings()

    detalle = proveedor.detallar("fui al cine con mi hermana")

    especiales = proveedor._modelo.tokenizer.all_special_tokens
    assert detalle.piezas[0] in especiales and detalle.piezas[-1] in especiales
    assert detalle.por_pieza.shape == (len(detalle.ids), proveedor.dimension)
    assert np.allclose(detalle.vector, proveedor.codificar("fui al cine con mi hermana"), atol=1e-4)


@pytest.mark.slow
def test_la_pregunta_se_codifica_distinto_que_el_recuerdo_con_e5():
    proveedor = ProveedorEmbeddings("intfloat/multilingual-e5-small")

    detalle = proveedor.detallar("¿dónde vive?", consulta=True)

    assert "query" in "".join(detalle.piezas)
    assert np.allclose(detalle.vector, proveedor.codificar_consulta("¿dónde vive?"), atol=1e-4)
    assert not np.allclose(proveedor.codificar("¿dónde vive?"), detalle.vector, atol=1e-3)
