from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

MODELO_DEFECTO = "all-MiniLM-L6-v2"


class ProveedorEmbeddings:
    """Envuelve un modelo de sentence-transformers para codificar texto a vectores."""

    def __init__(self, nombre_modelo: str = MODELO_DEFECTO):
        self._modelo = SentenceTransformer(nombre_modelo)

    def codificar(self, texto: str) -> np.ndarray:
        return np.asarray(self._modelo.encode(texto), dtype=np.float32)

    def codificar_lote(self, textos: list[str]) -> np.ndarray:
        return np.asarray(self._modelo.encode(textos), dtype=np.float32)

    @property
    def dimension(self) -> int:
        return self._modelo.get_embedding_dimension()
