from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np

from mmc.almacenes.vectores import IndiceVectores
from mmc.modelos import Episodio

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
        # Vectores en memoria para buscar; el orden de desempate es el de `todos()`.
        self._indice = IndiceVectores(conexion, "episodios", orden="fecha, rowid")

    def agregar(self, episodio: Episodio) -> None:
        ultimo_acceso = episodio.ultimo_acceso or episodio.fecha
        cursor = self._con.execute(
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
        self._indice.agregar(
            episodio.id, (episodio.fecha.isoformat(), cursor.lastrowid), episodio.embedding
        )

    def obtener(self, id: str) -> Episodio | None:
        fila = self._con.execute("SELECT * FROM episodios WHERE id = ?", (id,)).fetchone()
        return _fila_a_episodio(fila) if fila else None

    def todos(self) -> list[Episodio]:
        filas = self._con.execute("SELECT * FROM episodios ORDER BY fecha").fetchall()
        return [_fila_a_episodio(f) for f in filas]

    def contar(self) -> int:
        return self._indice.contar_filas()

    def buscar_por_similitud(
        self, embedding_consulta: np.ndarray, k: int = 5
    ) -> list[tuple[Episodio, float]]:
        """Los k episodios más parecidos, de mayor a menor similitud coseno. Solo se
        leen de la base los k elegidos."""
        mejores = self._indice.mejores(embedding_consulta, k)
        episodios = self._leer([id for id, _ in mejores])
        return [(e, s) for e, (_, s) in zip(episodios, mejores)]

    def maxima_similitud(self, embedding: np.ndarray) -> float | None:
        """Similitud con el episodio más parecido (None si no hay episodios con vector)."""
        return self._indice.maxima_similitud(embedding)

    def _leer(self, ids: list[str]) -> list[Episodio]:
        """Los episodios con esos ids, en el mismo orden."""
        if not ids:
            return []
        marcas = ", ".join("?" * len(ids))
        filas = self._con.execute(f"SELECT * FROM episodios WHERE id IN ({marcas})", ids)
        por_id = {f["id"]: _fila_a_episodio(f) for f in filas}
        return [por_id[id] for id in ids]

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
        cursor = self._con.execute("DELETE FROM episodios WHERE id = ?", (id,))
        self._con.commit()
        if cursor.rowcount:
            self._indice.quitar(id)

    def actualizar_embedding(self, id: str, embedding: list[float]) -> None:
        self._con.execute(
            "UPDATE episodios SET embedding = ? WHERE id = ?", (_codificar_embedding(embedding), id)
        )
        self._indice.invalidar()

    def vaciar(self) -> None:
        self._con.execute("DELETE FROM episodios")
        self._con.commit()
        self._indice.invalidar()

    def no_usados_desde(self, fecha_corte: datetime) -> list[Episodio]:
        filas = self._con.execute(
            "SELECT * FROM episodios WHERE ultimo_acceso < ?", (fecha_corte.isoformat(),)
        ).fetchall()
        return [_fila_a_episodio(f) for f in filas]
