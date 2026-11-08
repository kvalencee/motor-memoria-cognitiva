from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmc.palabras import palabras_con_tema
from mmc.utilidades import similitud_coseno

UMBRAL_SALIENCIA_DEFECTO = 0.15
# Por debajo de esta utilidad (estimada por el clasificador LLM), un episodio no se guarda.
UTILIDAD_MINIMA = 0.3

# Palabras (ya normalizadas: minúsculas, sin acentos) que marcan algo importante de
# recordar. Lo prioritario se guarda aunque parezca poco útil y no pasa al almacén frío.
MARCADORES_PRIORIDAD = frozenset(
    {
        "alergia",
        "alergica",
        "alergico",
        "aniversario",
        "cumpleanos",
        "diagnostico",
        "emergencia",
        "importante",
        "olvides",
        "recuerdame",
        "urgente",
    }
)


@dataclass
class ResultadoSaliencia:
    novedad: float  # 1 − parecido con el episodio más cercano (la calcula el motor)
    utilidad: float | None = None  # qué tan útil es recordarlo (la estima el clasificador LLM)
    prioridad: float = 0.0  # 1 si trae un marcador de importancia

    @property
    def total(self) -> float:
        return self.novedad + (self.utilidad or 0.0) + self.prioridad


def calcular_novedad(embedding_nuevo: np.ndarray, embeddings_existentes: list[np.ndarray]) -> float:
    if not embeddings_existentes:
        return 1.0
    return 1.0 - max(similitud_coseno(embedding_nuevo, e) for e in embeddings_existentes)


def calcular_prioridad(texto: str) -> float:
    return 1.0 if palabras_con_tema(texto) & MARCADORES_PRIORIDAD else 0.0


def calcular_saliencia(
    embedding_nuevo: np.ndarray,
    embeddings_existentes: list[np.ndarray],
    texto: str = "",
    utilidad: float | None = None,
) -> ResultadoSaliencia:
    return ResultadoSaliencia(
        novedad=calcular_novedad(embedding_nuevo, embeddings_existentes),
        utilidad=utilidad,
        prioridad=calcular_prioridad(texto),
    )
