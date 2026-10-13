from __future__ import annotations

from datetime import datetime, timedelta

from mmc.modelos import Episodio

DIAS_SIN_USO_DEFECTO = 14


def identificar_candidatos_olvido(
    episodios: list[Episodio], dias_umbral: int, ahora: datetime
) -> list[Episodio]:
    corte = ahora - timedelta(days=dias_umbral)
    return [e for e in episodios if e.ultimo_acceso is not None and e.ultimo_acceso < corte]
