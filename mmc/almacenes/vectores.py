from __future__ import annotations

import sqlite3
from typing import Any

import numpy as np

from mmc.utilidades import similitud_coseno

# El producto matriz-vector puede diferir en ~1e-7 del cálculo uno por uno; todo lo que
# quede a menos de este margen del corte se vuelve a calcular exacto.
_MARGEN = 1e-4


def _normas(matriz: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", matriz, matriz))


class IndiceVectores:
    """Caché en memoria de los vectores de una tabla, para buscar sin pasar por listas.

    Guarda una matriz float32 (una fila por recuerdo con vector), la norma de cada fila,
    su id y la llave con que la tabla las ordenaría (para desempatar igual que antes).
    El almacén dueño de la tabla la mantiene al día en cada escritura; si la tabla
    cambió por otro lado (otra conexión, u otro código que agrega o borra filas), se
    nota al buscar y se vuelve a armar desde los BLOB.

    `orden` son las columnas que dan el orden de la tabla ("fecha, rowid" o "rowid") y
    `columna_activa`, si existe, marca las filas que cuentan como vigentes."""

    def __init__(self, conexion: sqlite3.Connection, tabla: str, orden: str, columna_activa=None):
        self._con = conexion
        self._tabla = tabla
        self._orden_sql = orden
        self._columna_activa = columna_activa
        self.invalidar()

    def invalidar(self) -> None:
        self._listo = False

    # --- Mantenimiento desde el almacén ---

    def agregar(self, id: str, orden: tuple, vector: Any, activo: bool = True) -> None:
        """Una fila nueva en la tabla (con o sin vector)."""
        if not self._listo:
            return
        self._filas += 1
        if vector is None:
            return
        vector = np.asarray(vector, dtype=np.float32).ravel()
        if self._matriz.shape[1] not in (0, vector.size):
            self.invalidar()  # vectores de otra dimensión: que se rearme al buscar
            return
        if self._n == 0 and self._matriz.shape[1] == 0:
            self._matriz = np.empty((16, vector.size), dtype=np.float32)
            self._normas = np.empty(16, dtype=np.float32)
            self._activos = np.empty(16, dtype=bool)
        if self._n == self._matriz.shape[0]:
            self._crecer()
        i = self._n
        self._matriz[i] = vector
        self._normas[i] = _normas(vector[None, :])[0]
        self._activos[i] = activo
        self._ids.append(id)
        self._llaves.append(orden)
        self._posicion[id] = i
        self._n += 1

    def quitar(self, id: str) -> None:
        """Se borró una fila de la tabla: se cambia por la última (el orden lo da la llave)."""
        if not self._listo:
            return
        self._filas -= 1
        i = self._posicion.pop(id, None)
        if i is None:
            return
        ultimo = self._n - 1
        if i != ultimo:
            self._matriz[i] = self._matriz[ultimo]
            self._normas[i] = self._normas[ultimo]
            self._activos[i] = self._activos[ultimo]
            self._ids[i] = self._ids[ultimo]
            self._llaves[i] = self._llaves[ultimo]
            self._posicion[self._ids[i]] = i
        self._ids.pop()
        self._llaves.pop()
        self._n = ultimo

    def marcar(self, id: str, activo: bool) -> None:
        if not self._listo:
            return
        i = self._posicion.get(id)
        if i is not None:
            self._activos[i] = activo

    # --- Búsqueda ---

    def contar_filas(self) -> int:
        """Filas de la tabla (con o sin vector), con `SELECT COUNT(*)`."""
        return self._con.execute(f"SELECT COUNT(*) FROM {self._tabla}").fetchone()[0]

    def mejores(
        self, consulta: np.ndarray, k: int, solo_activos: bool = False
    ) -> list[tuple[str, float]]:
        """Los k ids más parecidos a la consulta, con su similitud coseno, en el mismo
        orden en que los dejaría ordenar todas las filas por similitud (de mayor a menor,
        desempatando por el orden de la tabla)."""
        sims = self._similitudes(consulta)
        if sims is None or k <= 0:
            return []
        validos = np.flatnonzero(self._activos[: self._n]) if solo_activos else np.arange(self._n)
        if validos.size == 0:
            return []
        if k < validos.size:
            # Top-k sin ordenar todo: se quedan los que llegan al k-ésimo valor (con margen,
            # para no perder empates ni casi empates) y solo esos se ordenan.
            s = sims[validos]
            umbral = np.partition(s, s.size - k)[s.size - k]
            validos = validos[s >= umbral - _MARGEN]
        exactas = self._exactas(consulta, validos)
        elegidos = sorted(exactas, key=lambda i: (-exactas[i], self._llaves[i]))[:k]
        return [(self._ids[i], exactas[i]) for i in elegidos]

    def maxima_similitud(self, consulta: np.ndarray) -> float | None:
        """La similitud con el vector más parecido, o None si no hay vectores."""
        sims = self._similitudes(consulta)
        if sims is None or sims.size == 0:
            return None
        cercanos = np.flatnonzero(sims >= sims.max() - _MARGEN)
        return max(self._exactas(consulta, cercanos).values())

    def _exactas(self, consulta: np.ndarray, filas: np.ndarray) -> dict[int, float]:
        """La similitud de esas filas calculada una por una con `similitud_coseno`, para
        que el valor sea idéntico bit a bit al de antes (la matriz solo preselecciona)."""
        return {i: similitud_coseno(consulta, self._matriz[i]) for i in filas.tolist()}

    def _similitudes(self, consulta: np.ndarray) -> np.ndarray | None:
        self._asegurar()
        if self._n == 0:
            return np.empty(0, dtype=np.float32)
        consulta = np.asarray(consulta, dtype=np.float32).ravel()
        matriz = self._matriz[: self._n]
        if consulta.size != matriz.shape[1]:
            return None
        norma_consulta = np.linalg.norm(consulta)
        if norma_consulta == 0:
            return np.zeros(self._n, dtype=np.float32)
        normas = self._normas[: self._n]
        productos = matriz @ consulta
        with np.errstate(divide="ignore", invalid="ignore"):
            sims = productos / (normas * norma_consulta)
        # Igual que `similitud_coseno`: un vector de norma cero tiene similitud 0.
        sims[normas == 0] = 0.0
        return sims

    # --- Armado ---

    def _asegurar(self) -> None:
        version = self._con.execute("PRAGMA data_version").fetchone()[0]
        if self._listo and version == self._version and self.contar_filas() == self._filas:
            return
        self._reconstruir()

    def _reconstruir(self) -> None:
        activa = self._columna_activa or "1"
        filas = self._con.execute(
            f"SELECT id, {activa}, embedding, {self._orden_sql} FROM {self._tabla} "
            "WHERE embedding IS NOT NULL"
        ).fetchall()
        dim = len(filas[0][2]) // 4 if filas else 0
        filas = [f for f in filas if len(f[2]) == dim * 4]
        n = len(filas)
        self._matriz = np.empty((n, dim), dtype=np.float32)
        for i, fila in enumerate(filas):
            self._matriz[i] = np.frombuffer(fila[2], dtype=np.float32)
        self._normas = _normas(self._matriz)
        self._activos = np.array([bool(f[1]) for f in filas], dtype=bool)
        self._ids = [f[0] for f in filas]
        self._llaves = [tuple(f[3:]) for f in filas]
        self._posicion = {id: i for i, id in enumerate(self._ids)}
        self._n = n
        self._filas = self.contar_filas()
        self._version = self._con.execute("PRAGMA data_version").fetchone()[0]
        self._listo = True

    def _crecer(self) -> None:
        capacidad = max(16, self._matriz.shape[0] + self._matriz.shape[0] // 2)
        for nombre in ("_matriz", "_normas", "_activos"):
            viejo = getattr(self, nombre)
            nuevo = np.empty((capacidad, *viejo.shape[1:]), dtype=viejo.dtype)
            nuevo[: self._n] = viejo[: self._n]
            setattr(self, nombre, nuevo)
