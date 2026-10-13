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
