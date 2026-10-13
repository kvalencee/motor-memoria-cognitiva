import numpy as np

from mmc.utilidades import estimar_tokens, similitud_coseno


def test_similitud_coseno_vectores_identicos():
    v = np.array([1.0, 2.0, 3.0])
    assert similitud_coseno(v, v) == 1.0


def test_similitud_coseno_vectores_ortogonales():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert similitud_coseno(a, b) == 0.0


def test_similitud_coseno_vector_cero_no_falla():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 1.0])
    assert similitud_coseno(a, b) == 0.0


def test_estimar_tokens_crece_con_longitud():
    corto = estimar_tokens("hola")
    largo = estimar_tokens("hola " * 50)
    assert largo > corto
    assert estimar_tokens("") == 1
