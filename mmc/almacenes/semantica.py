from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np

from mmc.modelos import Hecho
from mmc.utilidades import similitud_coseno

_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS hechos (
    id TEXT PRIMARY KEY,
    clave TEXT NOT NULL,
    contenido TEXT NOT NULL,
    fecha TEXT NOT NULL,
    fuente TEXT NOT NULL,
    confianza REAL NOT NULL DEFAULT 1.0,
    embedding BLOB,
    vigente INTEGER NOT NULL DEFAULT 1,
    superado_por TEXT,
    valido_desde TEXT NOT NULL,
    valido_hasta TEXT
);
CREATE INDEX IF NOT EXISTS idx_hechos_clave ON hechos(clave);
"""


def _codificar_embedding(embedding: list[float] | None) -> bytes | None:
    if embedding is None:
        return None
    return np.asarray(embedding, dtype=np.float32).tobytes()


def _decodificar_embedding(blob: bytes | None) -> list[float] | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).tolist()


def _fila_a_hecho(fila: sqlite3.Row) -> Hecho:
    return Hecho(
        id=fila["id"],
        clave=fila["clave"],
        contenido=fila["contenido"],
        fecha=datetime.fromisoformat(fila["fecha"]),
        fuente=fila["fuente"],
        confianza=fila["confianza"],
        embedding=_decodificar_embedding(fila["embedding"]),
        vigente=bool(fila["vigente"]),
        superado_por=fila["superado_por"],
        valido_desde=datetime.fromisoformat(fila["valido_desde"]) if fila["valido_desde"] else None,
        valido_hasta=datetime.fromisoformat(fila["valido_hasta"]) if fila["valido_hasta"] else None,
    )


class AlmacenSemantico:
    """Diccionario llave -> valor con versiones; lo viejo se marca superado, no se borra."""

    def __init__(self, conexion: sqlite3.Connection):
        self._con = conexion
        self._con.executescript(_CREAR_TABLA)
        self._con.commit()

    def escribir(self, hecho: Hecho) -> Hecho:
        anterior = self.obtener_vigente(hecho.clave)
        if anterior is not None:
            self._con.execute(
                """UPDATE hechos SET vigente = 0, superado_por = ?, valido_hasta = ?
                   WHERE id = ?""",
                (hecho.id, hecho.fecha.isoformat(), anterior.id),
            )

        valido_desde = hecho.valido_desde or hecho.fecha
        self._con.execute(
            """INSERT INTO hechos
               (id, clave, contenido, fecha, fuente, confianza, embedding,
                vigente, superado_por, valido_desde, valido_hasta)
               VALUES (?, ?, ?, ?, ?, ?, ?, 1, NULL, ?, NULL)""",
            (
                hecho.id,
                hecho.clave,
                hecho.contenido,
                hecho.fecha.isoformat(),
                hecho.fuente,
                hecho.confianza,
                _codificar_embedding(hecho.embedding),
                valido_desde.isoformat(),
            ),
        )
        self._con.commit()
        return hecho

    def todos(self) -> list[Hecho]:
        """Todas las versiones de todos los hechos, vigentes y superadas."""
        filas = self._con.execute("SELECT * FROM hechos ORDER BY clave, valido_desde").fetchall()
        return [_fila_a_hecho(f) for f in filas]

    def claves(self) -> list[str]:
        filas = self._con.execute("SELECT DISTINCT clave FROM hechos ORDER BY clave").fetchall()
        return [f["clave"] for f in filas]

    def obtener_vigente(self, clave: str) -> Hecho | None:
        fila = self._con.execute(
            "SELECT * FROM hechos WHERE clave = ? AND vigente = 1", (clave,)
        ).fetchone()
        return _fila_a_hecho(fila) if fila else None

    def vigentes(self) -> list[Hecho]:
        filas = self._con.execute(
            "SELECT * FROM hechos WHERE vigente = 1 ORDER BY clave"
        ).fetchall()
        return [_fila_a_hecho(f) for f in filas]

    def superados(self) -> list[Hecho]:
        filas = self._con.execute(
            "SELECT * FROM hechos WHERE vigente = 0 ORDER BY clave, valido_desde"
        ).fetchall()
        return [_fila_a_hecho(f) for f in filas]

    def historial(self, clave: str) -> list[Hecho]:
        filas = self._con.execute(
            "SELECT * FROM hechos WHERE clave = ? ORDER BY valido_desde", (clave,)
        ).fetchall()
        return [_fila_a_hecho(f) for f in filas]

    def obtener(self, id: str) -> Hecho | None:
        fila = self._con.execute("SELECT * FROM hechos WHERE id = ?", (id,)).fetchone()
        return _fila_a_hecho(fila) if fila else None

    def actualizar_embedding(self, id: str, embedding: list[float]) -> None:
        self._con.execute(
            "UPDATE hechos SET embedding = ? WHERE id = ?", (_codificar_embedding(embedding), id)
        )

    def vaciar(self) -> None:
        self._con.execute("DELETE FROM hechos")
        self._con.commit()

    def buscar_por_similitud(
        self, embedding_consulta: np.ndarray, k: int = 5, solo_vigentes: bool = True
    ) -> list[tuple[Hecho, float]]:
        consulta = "SELECT * FROM hechos" + (" WHERE vigente = 1" if solo_vigentes else "")
        filas = self._con.execute(consulta).fetchall()
        candidatos = [_fila_a_hecho(f) for f in filas if f["embedding"] is not None]
        puntuados = [
            (h, similitud_coseno(embedding_consulta, np.asarray(h.embedding, dtype=np.float32)))
            for h in candidatos
        ]
        puntuados.sort(key=lambda par: par[1], reverse=True)
        return puntuados[:k]
