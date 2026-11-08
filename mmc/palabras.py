"""Explica, palabra por palabra, cómo el modelo de embeddings "lee" un texto:
en qué piezas lo parte, qué palabras pesan más en su significado, qué palabras
comparte con otro texto y cuáles hicieron que dos textos se parecieran.

El motor no usa nada de esto para decidir: guarda y recupera por similitud de
vectores. Esto sirve para mostrar por qué esos vectores se parecen."""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from mmc.embeddings import ProveedorEmbeddings
from mmc.utilidades import similitud_coseno

_PALABRA = re.compile(r"[^\W_]+", re.UNICODE)

# Palabras vacías: no aportan tema, así que no cuentan como "compartidas".
# Ya normalizadas (minúsculas, sin acentos), igual que las palabras con las que se comparan.
_VACIAS = frozenset(
    {
        "a",
        "al",
        "algo",
        "ante",
        "como",
        "con",
        "contra",
        "cual",
        "cuando",
        "de",
        "del",
        "desde",
        "donde",
        "el",
        "ella",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esa",
        "ese",
        "esta",
        "este",
        "esto",
        "fue",
        "fui",
        "ha",
        "han",
        "hasta",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "me",
        "mi",
        "mis",
        "muy",
        "nos",
        "o",
        "para",
        "pero",
        "por",
        "que",
        "se",
        "ser",
        "si",
        "sin",
        "sobre",
        "soy",
        "su",
        "sus",
        "te",
        "tu",
        "tus",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
        "ya",
        "yo",
    }
)


def palabras_de(texto: str) -> list[str]:
    """Las palabras del texto, en orden y sin puntuación."""
    return _PALABRA.findall(texto)


def _normalizar(palabra: str) -> str:
    sin_acentos = unicodedata.normalize("NFKD", palabra.casefold())
    return "".join(c for c in sin_acentos if not unicodedata.combining(c))


def palabras_con_tema(texto: str) -> set[str]:
    """Palabras normalizadas (minúsculas, sin acentos) que no son palabras vacías."""
    return {n for n in (_normalizar(p) for p in palabras_de(texto)) if n not in _VACIAS}


def palabras_compartidas(a: str, b: str) -> set[str]:
    return palabras_con_tema(a) & palabras_con_tema(b)


def _sin_palabra(palabras: list[str], indice: int) -> str:
    return " ".join(p for i, p in enumerate(palabras) if i != indice)


def peso_de_palabras(
    proveedor: ProveedorEmbeddings, texto: str, *, consulta: bool = False
) -> list[tuple[str, float]]:
    """Cuánto cambia el significado del texto si se le quita cada palabra.

    Se compara el vector del texto completo con el del texto sin esa palabra:
    entre más se aleja, más pesaba. Se normaliza para que la más importante
    valga 1."""
    palabras = palabras_de(texto)
    if len(palabras) <= 1:
        return [(p, 1.0) for p in palabras]
    vectores = proveedor.codificar_lote(
        [" ".join(palabras)] + [_sin_palabra(palabras, i) for i in range(len(palabras))],
        consulta=consulta,
    )
    completo = vectores[0]
    cambios = [max(0.0, 1.0 - similitud_coseno(completo, v)) for v in vectores[1:]]
    maximo = max(cambios) or 1.0
    return [(p, c / maximo) for p, c in zip(palabras, cambios)]


def aporte_a_la_coincidencia(
    proveedor: ProveedorEmbeddings, consulta: str, recuerdo: str
) -> list[tuple[str, float]]:
    """Cuánto ayudó cada palabra de la consulta a que se pareciera al recuerdo.

    Positivo: sin esa palabra la consulta se parecería menos (ayudó).
    Negativo: sin ella se parecería más (estorbó)."""
    palabras = palabras_de(consulta)
    if not palabras:
        return []
    variantes = proveedor.codificar_lote(
        [" ".join(palabras)] + [_sin_palabra(palabras, i) for i in range(len(palabras))],
        consulta=True,
    )
    objetivo = proveedor.codificar(recuerdo)
    base = similitud_coseno(variantes[0], objetivo)
    return [
        (p, float(base - similitud_coseno(np.asarray(v), objetivo)))
        for p, v in zip(palabras, variantes[1:])
    ]
