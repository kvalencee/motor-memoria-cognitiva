from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime

from mmc.modelos import Episodio, Hecho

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
    fecha_congelado TEXT NOT NULL
);
"""


def _serializar(registro: Episodio | Hecho) -> str:
    datos = asdict(registro)
    datos["fecha"] = registro.fecha.isoformat()
    if isinstance(registro, Episodio) and registro.ultimo_acceso is not None:
        datos["ultimo_acceso"] = registro.ultimo_acceso.isoformat()
    if isinstance(registro, Hecho):
        datos["valido_desde"] = registro.valido_desde.isoformat() if registro.valido_desde else None
        datos["valido_hasta"] = registro.valido_hasta.isoformat() if registro.valido_hasta else None
    return json.dumps(datos, ensure_ascii=False)


def _fila_a_dict(fila: sqlite3.Row) -> dict:
    return {
        "id": fila["id"],
        "tabla_origen": fila["tabla_origen"],
        "contenido": fila["contenido"],
        "fecha": fila["fecha"],
        "fuente": fila["fuente"],
        "confianza": fila["confianza"],
        "datos": json.loads(fila["datos_json"]),
        "motivo": fila["motivo"],
        "fecha_congelado": fila["fecha_congelado"],
    }


class AlmacenFrio:
    """Lo que ya no participa en búsquedas, pero se conserva para auditoría."""

    def __init__(self, conexion: sqlite3.Connection):
        self._con = conexion
        self._con.executescript(_CREAR_TABLA)
        self._con.commit()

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
               (id, tabla_origen, contenido, fecha, fuente, confianza, datos_json, motivo, fecha_congelado)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
