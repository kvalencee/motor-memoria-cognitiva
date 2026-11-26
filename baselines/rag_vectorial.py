from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import numpy as np

from mmc.consulta import a_tercera_persona
from mmc.embeddings import ProveedorEmbeddings
from mmc.utilidades import estimar_tokens, similitud_coseno

# Mismo formato que los almacenes de MMC: el vector va en un BLOB de float32.
_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS documentos (
    id INTEGER PRIMARY KEY,
    texto TEXT NOT NULL,
    embedding BLOB NOT NULL
);
"""


class RAGVectorial:
    """Baseline de RAG plano: indexa cada documento tal cual (sin jerarquía de
    memoria) y recupera por similitud coseno, con el mismo modelo de embeddings
    y el mismo presupuesto de tokens que MotorMemoria.recordar, para que la
    comparación sea justa.

    Por defecto guarda todo en listas en RAM. Con `ruta_db`, lo guarda en SQLite
    como MMC (un BLOB float32 por vector, commit por documento y lectura de la base
    en cada búsqueda), para poder comparar espacio en disco y tiempos."""

    def __init__(self, proveedor_embeddings: ProveedorEmbeddings, ruta_db: str | None = None):
        self.embeddings = proveedor_embeddings
        self._textos: list[str] = []
        self._vectores: list[np.ndarray] = []
        self.persistente = ruta_db is not None
        self._con: sqlite3.Connection | None = None
        if self.persistente:
            self._con = sqlite3.connect(ruta_db, check_same_thread=False)
            self._con.executescript(_CREAR_TABLA)
            self._con.commit()

    def indexar_documento(self, texto: str) -> None:
        vector = self.embeddings.codificar(texto)
        if not self.persistente:
            self._textos.append(texto)
            self._vectores.append(vector)
            return
        self._con.execute(
            "INSERT INTO documentos (texto, embedding) VALUES (?, ?)",
            (texto, np.asarray(vector, dtype=np.float32).tobytes()),
        )
        self._con.commit()

    def __len__(self) -> int:
        if not self.persistente:
            return len(self._textos)
        return self._con.execute("SELECT COUNT(*) FROM documentos").fetchone()[0]

    def _documentos(self) -> Iterator[tuple[str, np.ndarray]]:
        if not self.persistente:
            yield from zip(self._textos, self._vectores)
            return
        filas = self._con.execute("SELECT texto, embedding FROM documentos ORDER BY id")
        for texto, blob in filas:
            yield texto, np.frombuffer(blob, dtype=np.float32)

    def cerrar(self) -> None:
        """Cierra la base (solo en modo persistente)."""
        if self._con is not None:
            self._con.close()

    def recuperar(
        self, consulta: str, k: int = 5, presupuesto_tokens: int | None = None
    ) -> list[str]:
        if len(self) == 0:
            return []

        # Igual que MotorMemoria, para que la comparación siga siendo justa.
        embedding_consulta = self.embeddings.codificar_consulta(a_tercera_persona(consulta))
        puntuados = [
            (texto, similitud_coseno(embedding_consulta, vector))
            for texto, vector in self._documentos()
        ]
        puntuados.sort(key=lambda par: par[1], reverse=True)

        seleccionados: list[str] = []
        tokens_usados = 0
        for texto, _score in puntuados:
            if len(seleccionados) >= k:
                break
            costo = estimar_tokens(texto)
            if presupuesto_tokens is not None and tokens_usados + costo > presupuesto_tokens:
                continue
            seleccionados.append(texto)
            tokens_usados += costo

        return seleccionados
