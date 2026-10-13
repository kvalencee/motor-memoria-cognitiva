from __future__ import annotations

import numpy as np


def similitud_coseno(a: np.ndarray, b: np.ndarray) -> float:
    norma_a = np.linalg.norm(a)
    norma_b = np.linalg.norm(b)
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norma_a * norma_b))


def estimar_tokens(texto: str) -> int:
    """Heurística simple (sin dependencias nuevas): ~4 caracteres por token."""
    return max(1, len(texto) // 4)
