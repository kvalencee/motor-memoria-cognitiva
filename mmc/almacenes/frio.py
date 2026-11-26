from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime

import numpy as np

from mmc.modelos import Embedding, Episodio, Hecho

# Versión del formato de la tabla `frio`, guardada en `meta` con la clave
# `esquema_frio`. 1: el vector iba como lista de números dentro de `datos_json`, que
# además repetía las columnas (~9 KB por recuerdo). 2: el vector va como BLOB float32
# en la columna `embedding`, igual que en episodios y hechos, y `datos_json` guarda
# solo los campos que no tienen columna propia (~2 KB por recuerdo).
VERSION_ESQUEMA_FRIO = 2

# Campos del registro que ya tienen columna; `datos` los reconstruye de ahí, en este
# orden (el de `Recuerdo`), para que el diccionario sea el mismo que `asdict`.
_CAMPOS_EN_COLUMNAS = ("id", "contenido", "fecha", "fuente", "confianza", "embedding")

_CREAR_TABLA = """
CREATE TABLE IF NOT EXISTS frio (
    id TEXT PRIMARY KEY,
    tabla_origen TEXT NOT NULL,
    contenido TEXT NOT NULL,
    fecha TEXT NOT NULL,
    fuente TEXT NOT NULL,
    confianza REAL NOT NULL,
    datos_json TEXT NOT NULL,
    motivo TEXT NOT NULL,
    fecha_congelado TEXT NOT NULL,
    embedding BLOB
);
CREATE TABLE IF NOT EXISTS meta (clave TEXT PRIMARY KEY, valor TEXT);
"""


def _a_blob(embedding: Embedding | None) -> bytes | None:
    if embedding is None:
        return None
    return np.asarray(embedding, dtype=np.float32).tobytes()


def _de_blob(blob: bytes) -> Embedding:
    return np.frombuffer(blob, dtype=np.float32).tolist()


def _sin_columnas(datos: dict) -> str:
    return json.dumps(
        {k: v for k, v in datos.items() if k not in _CAMPOS_EN_COLUMNAS}, ensure_ascii=False
    )


def _serializar(registro: Episodio | Hecho) -> str:
    """El registro en JSON sin el vector (va en BLOB) ni lo que ya tiene columna.
    Guardar dos filas por página de SQLite depende de esto: con el contenido repetido
    la fila pasa de 2 KB y cabe una sola."""
    datos = asdict(registro)
    if isinstance(registro, Episodio) and registro.ultimo_acceso is not None:
        datos["ultimo_acceso"] = registro.ultimo_acceso.isoformat()
    if isinstance(registro, Hecho):
        datos["valido_desde"] = registro.valido_desde.isoformat() if registro.valido_desde else None
        datos["valido_hasta"] = registro.valido_hasta.isoformat() if registro.valido_hasta else None
    return _sin_columnas(datos)


def _fila_a_dict(fila: sqlite3.Row) -> dict:
    # Lo de las columnas primero; si la fila es del formato 1 sin migrar, su JSON trae
    # todo (vector incluido) y sus valores mandan.
    datos = {
        "id": fila["id"],
        "contenido": fila["contenido"],
        "fecha": fila["fecha"],
        "fuente": fila["fuente"],
        "confianza": fila["confianza"],
        "embedding": None,
        **json.loads(fila["datos_json"]),
    }
    if fila["embedding"] is not None:
        datos["embedding"] = _de_blob(fila["embedding"])
    return {
        "id": fila["id"],
        "tabla_origen": fila["tabla_origen"],
        "contenido": fila["contenido"],
        "fecha": fila["fecha"],
        "fuente": fila["fuente"],
        "confianza": fila["confianza"],
        "datos": datos,
        "motivo": fila["motivo"],
        "fecha_congelado": fila["fecha_congelado"],
    }


class AlmacenFrio:
    """Lo que ya no participa en búsquedas, pero se conserva para auditoría."""

    def __init__(self, conexion: sqlite3.Connection):
        self._con = conexion
        self._con.executescript(_CREAR_TABLA)
        self._migrar()
        self._con.commit()

    def _migrar(self) -> None:
        """Pasa una base del formato 1 al 2: agrega la columna `embedding` y mueve cada
        vector del JSON al BLOB (y quita del JSON lo que repite columnas), todo en una
        transacción. Es idempotente: solo toca filas que aún traen el vector en el JSON. El archivo no se encoge hasta un VACUUM.
        """
        fila = self._con.execute("SELECT valor FROM meta WHERE clave = 'esquema_frio'").fetchone()
        if fila is not None and int(fila[0]) >= VERSION_ESQUEMA_FRIO:
            return
        with self._con:
            columnas = {c[1] for c in self._con.execute("PRAGMA table_info(frio)")}
            if "embedding" not in columnas:
                self._con.execute("ALTER TABLE frio ADD COLUMN embedding BLOB")
            pendientes = self._con.execute(
                "SELECT id, datos_json FROM frio WHERE embedding IS NULL"
            ).fetchall()
            for id_, datos_json in pendientes:
                datos = json.loads(datos_json)
                vector = datos.get("embedding")
                if vector is None:
                    continue
                self._con.execute(
                    "UPDATE frio SET embedding = ?, datos_json = ? WHERE id = ?",
                    (_a_blob(vector), _sin_columnas(datos), id_),
                )
            self._con.execute(
                "INSERT OR REPLACE INTO meta (clave, valor) VALUES ('esquema_frio', ?)",
                (str(VERSION_ESQUEMA_FRIO),),
            )

    def congelar(
        self,
        registro: Episodio | Hecho,
        tabla_origen: str,
        motivo: str,
        ahora: datetime | None = None,
    ) -> None:
        ahora = ahora or datetime.now()
        self._con.execute(
            """INSERT INTO frio
               (id, tabla_origen, contenido, fecha, fuente, confianza, datos_json, motivo,
                fecha_congelado, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                registro.id,
                tabla_origen,
                registro.contenido,
                registro.fecha.isoformat(),
                registro.fuente,
                registro.confianza,
                _serializar(registro),
                motivo,
                ahora.isoformat(),
                _a_blob(registro.embedding),
            ),
        )
        self._con.commit()

    def obtener(self, id: str) -> dict | None:
        fila = self._con.execute("SELECT * FROM frio WHERE id = ?", (id,)).fetchone()
        return _fila_a_dict(fila) if fila else None

    def vaciar(self) -> None:
        self._con.execute("DELETE FROM frio")
        self._con.commit()

    def listar(self, tabla_origen: str | None = None) -> list[dict]:
        if tabla_origen is None:
            filas = self._con.execute("SELECT * FROM frio ORDER BY fecha_congelado").fetchall()
        else:
            filas = self._con.execute(
                "SELECT * FROM frio WHERE tabla_origen = ? ORDER BY fecha_congelado",
                (tabla_origen,),
            ).fetchall()
        return [_fila_a_dict(f) for f in filas]
