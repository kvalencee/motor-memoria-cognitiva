from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime

import numpy as np
import pytest

from mmc.embeddings import SIN_CALIBRAR, DetalleVector
from mmc.modelos import Episodio, Hecho


class FakeProveedorEmbeddings:
    """Embeddings determinísticos sin descargar ningún modelo: cada palabra se
    mapea a un vector fijo vía un hash estable, y el texto es el promedio de
    sus palabras. Mismo texto -> mismo vector, siempre."""

    def __init__(self, dim: int = 32):
        self._dim = dim

    def _vector_palabra(self, palabra: str) -> np.ndarray:
        digest = hashlib.sha256(palabra.encode("utf-8")).digest()
        semilla = int.from_bytes(digest[:4], "big")
        return np.random.RandomState(semilla).normal(size=self._dim).astype(np.float32)

    def codificar(self, texto: str) -> np.ndarray:
        palabras = texto.lower().split()
        if not palabras:
            return np.zeros(self._dim, dtype=np.float32)
        vectores = [self._vector_palabra(p) for p in palabras]
        return np.mean(vectores, axis=0).astype(np.float32)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self.codificar(texto)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        return np.asarray([self.codificar(t) for t in textos], dtype=np.float32)

    def detallar(self, texto: str, *, consulta: bool = False) -> DetalleVector:
        piezas = texto.lower().split() or [""]
        por_pieza = np.asarray([self._vector_palabra(p) for p in piezas], dtype=np.float32)
        promedio = por_pieza.mean(axis=0)
        norma = float(np.linalg.norm(promedio)) or 1.0
        return DetalleVector(
            piezas=piezas,
            ids=list(range(len(piezas))),
            por_pieza=por_pieza,
            promedio=promedio,
            vector=promedio / norma,
        )

    calibracion = SIN_CALIBRAR
    tamano_vocabulario = 1000
    capas = 1

    @property
    def dimension(self) -> int:
        return self._dim


@pytest.fixture
def proveedor_fake() -> FakeProveedorEmbeddings:
    return FakeProveedorEmbeddings()


@pytest.fixture
def conexion():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    yield con
    con.close()


def fabricar_episodio(
    proveedor_fake, contenido: str = "El usuario dijo algo", **overrides
) -> Episodio:
    datos = {
        "contenido": contenido,
        "fecha": datetime(2024, 1, 1),
        "fuente": "usuario",
        "embedding": proveedor_fake.codificar(contenido).tolist(),
    }
    datos.update(overrides)
    return Episodio(**datos)


def fabricar_hecho(
    proveedor_fake, clave: str = "ciudad_usuario", contenido: str = "Vive en CDMX", **overrides
) -> Hecho:
    datos = {
        "clave": clave,
        "contenido": contenido,
        "fecha": datetime(2024, 1, 1),
        "fuente": "usuario",
        "embedding": proveedor_fake.codificar(contenido).tolist(),
    }
    datos.update(overrides)
    return Hecho(**datos)
