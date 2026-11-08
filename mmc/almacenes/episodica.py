from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np

from mmc.modelos import Episodio
from mmc.utilidades import similitud_coseno

_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS episodios (
    id TEXT PRIMARY KEY,
    contenido TEXT NOT NULL,
    fecha TEXT NOT NULL,
    fuente TEXT NOT NULL,
    confianza REAL NOT NULL DEFAULT 1.0,
    embedding BLOB,
    ultimo_acceso TEXT NOT NULL,
    veces_accedido INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_episodios_fecha ON episodios(fecha);
"""


def _codificar_embedding(embedding: list[float] | None) -> bytes | None:
    if embedding is None:
        return None
    return np.asarray(embedding, dtype=np.float32).tobytes()


def _decodificar_embedding(blob: bytes | None) -> list[float] | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).tolist()


def _fila_a_episodio(fila: sqlite3.Row) -> Episodio:
    return Episodio(
        id=fila["id"],
        contenido=fila["contenido"],
        fecha=datetime.fromisoformat(fila["fecha"]),
        fuente=fila["fuente"],
        confianza=fila["confianza"],
        embedding=_decodificar_embedding(fila["embedding"]),
        ultimo_acceso=datetime.fromisoformat(fila["ultimo_acceso"]),
        veces_accedido=fila["veces_accedido"],
    )


class AlmacenEpisodico:
    """Memoria de qué pasó, cuándo y con qué contenido."""

    def __init__(self, conexion: sqlite3.Connection):
        self._con = conexion
        self._con.executescript(_CREAR_TABLA)
        self._con.commit()

    def agregar(self, episodio: Episodio) -> None:
        ultimo_acceso = episodio.ultimo_acceso or episodio.fecha
        self._con.execute(
            """INSERT INTO episodios
               (id, contenido, fecha, fuente, confianza, embedding, ultimo_acceso, veces_accedido)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                episodio.id,
                episodio.contenido,
                episodio.fecha.isoformat(),
                episodio.fuente,
                episodio.confianza,
                _codificar_embedding(episodio.embedding),
                ultimo_acceso.isoformat(),
                episodio.veces_accedido,
            ),
        )
        self._con.commit()

    def obtener(self, id: str) -> Episodio | None:
        fila = self._con.execute("SELECT * FROM episodios WHERE id = ?", (id,)).fetchone()
        return _fila_a_episodio(fila) if fila else None

    def todos(self) -> list[Episodio]:
        filas = self._con.execute("SELECT * FROM episodios ORDER BY fecha").fetchall()
        return [_fila_a_episodio(f) for f in filas]

    def buscar_por_similitud(
        self, embedding_consulta: np.ndarray, k: int = 5
    ) -> list[tuple[Episodio, float]]:
        candidatos = [e for e in self.todos() if e.embedding is not None]
        puntuados = [
            (e, similitud_coseno(embedding_consulta, np.asarray(e.embedding, dtype=np.float32)))
            for e in candidatos
        ]
        puntuados.sort(key=lambda par: par[1], reverse=True)
        return puntuados[:k]

    def marcar_acceso(self, id: str, ahora: datetime | None = None) -> None:
        ahora = ahora or datetime.now()
        self._con.execute(
            """UPDATE episodios
               SET ultimo_acceso = ?, veces_accedido = veces_accedido + 1
               WHERE id = ?""",
            (ahora.isoformat(), id),
        )
        self._con.commit()

    def eliminar(self, id: str) -> None:
        self._con.execute("DELETE FROM episodios WHERE id = ?", (id,))
        self._con.commit()

    def actualizar_embedding(self, id: str, embedding: list[float]) -> None:
        self._con.execute(
            "UPDATE episodios SET embedding = ? WHERE id = ?", (_codificar_embedding(embedding), id)
        )

    def vaciar(self) -> None:
        self._con.execute("DELETE FROM episodios")
        self._con.commit()

    def no_usados_desde(self, fecha_corte: datetime) -> list[Episodio]:
        filas = self._con.execute(
            "SELECT * FROM episodios WHERE ultimo_acceso < ?", (fecha_corte.isoformat(),)
        ).fetchall()
        return [_fila_a_episodio(f) for f in filas]
