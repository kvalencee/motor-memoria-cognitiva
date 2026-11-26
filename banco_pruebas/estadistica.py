"""Intervalos de confianza y prueba pareada para comparar MMC contra el RAG.

Las dos formas de una misma pregunta no son independientes (tratan del mismo dato), así
que el bootstrap remuestrea preguntas completas, no formas sueltas: si sale una pregunta,
entran sus dos formas. La prueba pareada es McNemar exacta sobre las mismas formas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

import numpy as np

REMUESTREOS_DEFECTO = 10_000
SEMILLA_DEFECTO = 20261125


@dataclass(frozen=True)
class Intervalo:
    valor: float  # lo medido en el banco completo
    inferior: float
    superior: float

    def __str__(self) -> str:
        return f"{self.valor:.1%} [{self.inferior:.1%}, {self.superior:.1%}]"


@dataclass(frozen=True)
class McNemar:
    solo_a: int  # formas que acierta A y falla B
    solo_b: int  # formas que acierta B y falla A
    p: float  # prueba exacta de dos colas


def _grupos(ids: Sequence[str]) -> list[np.ndarray]:
    """Índices de cada pregunta, en el orden en que aparece por primera vez."""
    orden: dict[str, list[int]] = {}
    for i, id_ in enumerate(ids):
        orden.setdefault(id_, []).append(i)
    return [np.asarray(v) for v in orden.values()]


def _remuestras(
    ids: Sequence[str], remuestreos: int, semilla: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    grupos = _grupos(ids)
    rng = np.random.default_rng(semilla)
    elegidos = rng.integers(0, len(grupos), size=(remuestreos, len(grupos)))
    return elegidos, grupos


def _sumas_por_grupo(
    valores: np.ndarray, grupos: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    sumas = np.asarray([valores[g].sum() for g in grupos], dtype=float)
    tamanos = np.asarray([len(g) for g in grupos], dtype=float)
    return sumas, tamanos


def bootstrap_proporcion(
    valores: Sequence[bool],
    ids: Sequence[str],
    *,
    remuestreos: int = REMUESTREOS_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    nivel: float = 0.95,
) -> Intervalo:
    """Intervalo percentil de la proporción de `valores` verdaderos, remuestreando
    preguntas (todas las formas con el mismo id juntas)."""
    v = np.asarray(valores, dtype=float)
    if len(v) == 0:
        return Intervalo(0.0, 0.0, 0.0)
    elegidos, grupos = _remuestras(ids, remuestreos, semilla)
    sumas, tamanos = _sumas_por_grupo(v, grupos)
    estimaciones = sumas[elegidos].sum(axis=1) / tamanos[elegidos].sum(axis=1)
    alfa = (1 - nivel) / 2
    return Intervalo(
        float(v.mean()),
        float(np.quantile(estimaciones, alfa)),
        float(np.quantile(estimaciones, 1 - alfa)),
    )


def bootstrap_diferencia(
    valores_a: Sequence[bool],
    valores_b: Sequence[bool],
    ids: Sequence[str],
    *,
    remuestreos: int = REMUESTREOS_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    nivel: float = 0.95,
) -> Intervalo:
    """Intervalo de la diferencia A − B sobre las mismas preguntas (pareado: cada
    remuestra toma las mismas preguntas para los dos sistemas)."""
    a = np.asarray(valores_a, dtype=float)
    b = np.asarray(valores_b, dtype=float)
    if len(a) != len(b) or len(a) != len(ids):
        raise ValueError("A, B e ids deben tener el mismo largo")
    if len(a) == 0:
        return Intervalo(0.0, 0.0, 0.0)
    elegidos, grupos = _remuestras(ids, remuestreos, semilla)
    sumas, tamanos = _sumas_por_grupo(a - b, grupos)
    estimaciones = sumas[elegidos].sum(axis=1) / tamanos[elegidos].sum(axis=1)
    alfa = (1 - nivel) / 2
    return Intervalo(
        float((a - b).mean()),
        float(np.quantile(estimaciones, alfa)),
        float(np.quantile(estimaciones, 1 - alfa)),
    )


def mcnemar_exacta(valores_a: Sequence[bool], valores_b: Sequence[bool]) -> McNemar:
    """McNemar exacta: con n formas en que los sistemas discrepan, ¿es creíble que cada
    discrepancia caiga de un lado o del otro con probabilidad 1/2?"""
    if len(valores_a) != len(valores_b):
        raise ValueError("A y B deben tener el mismo largo")
    solo_a = sum(1 for x, y in zip(valores_a, valores_b) if x and not y)
    solo_b = sum(1 for x, y in zip(valores_a, valores_b) if y and not x)
    n = solo_a + solo_b
    if n == 0:
        return McNemar(solo_a, solo_b, 1.0)
    cola = sum(comb(n, i) for i in range(min(solo_a, solo_b) + 1)) / 2**n
    return McNemar(solo_a, solo_b, min(1.0, 2 * cola))
