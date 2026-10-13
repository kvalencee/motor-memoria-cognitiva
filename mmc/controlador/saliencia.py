from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmc.utilidades import similitud_coseno

UMBRAL_SALIENCIA_DEFECTO = 0.15


@dataclass
class ResultadoSaliencia:
    novedad: float
    utilidad: float = 0.0  # no implementado en Fase 1 (llega con el clasificador LLM, Fase 2)
    prioridad: float = 0.0  # no implementado en Fase 1

    @property
    def total(self) -> float:
        return self.novedad + self.utilidad + self.prioridad


def calcular_novedad(embedding_nuevo: np.ndarray, embeddings_existentes: list[np.ndarray]) -> float:
    if not embeddings_existentes:
        return 1.0
    return 1.0 - max(similitud_coseno(embedding_nuevo, e) for e in embeddings_existentes)


def calcular_saliencia(
    embedding_nuevo: np.ndarray, embeddings_existentes: list[np.ndarray]
) -> ResultadoSaliencia:
    return ResultadoSaliencia(novedad=calcular_novedad(embedding_nuevo, embeddings_existentes))
