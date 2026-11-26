"""Embeddings y tokenizador falsos, para correr el script rápido y en las pruebas sin
descargar modelos. No importan torch ni mmc."""

from __future__ import annotations

import hashlib

import numpy as np

DIMENSION_E5 = 384  # la de intfloat/multilingual-e5-small


class ProveedorFalso:
    """Cada palabra va a un vector fijo (vía hash) y el texto es su promedio normalizado.
    Mismo texto, mismo vector. Misma dimensión que e5 por defecto."""

    nombre_modelo = None  # sin nombre: MotorMemoria no intenta revectorizar

    def __init__(self, dim: int = DIMENSION_E5):
        self._dim = dim
        self._cache: dict[str, np.ndarray] = {}

    def _vector_palabra(self, palabra: str) -> np.ndarray:
        if palabra not in self._cache:
            semilla = int.from_bytes(hashlib.sha256(palabra.encode()).digest()[:4], "big")
            self._cache[palabra] = (
                np.random.default_rng(semilla).standard_normal(self._dim).astype(np.float32)
            )
        return self._cache[palabra]

    def codificar(self, texto: str) -> np.ndarray:
        palabras = texto.lower().split() or [""]
        vector = np.mean([self._vector_palabra(p) for p in palabras], axis=0)
        return (vector / (np.linalg.norm(vector) or 1.0)).astype(np.float32)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self.codificar(texto)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        return np.asarray([self.codificar(t) for t in textos], dtype=np.float32)

    @property
    def dimension(self) -> int:
        return self._dim


class ContadorPalabras:
    """Tokenizador falso: un token por palabra, más 4 por mensaje de la plantilla de chat."""

    nombre = "palabras (falso)"

    def contar(self, texto: str) -> int:
        return len(texto.split())

    def contar_chat(self, sistema: str, usuario: str) -> int:
        return self.contar(sistema) + self.contar(usuario) + 8
