from __future__ import annotations

from datetime import datetime, timedelta

from mmc.controlador.saliencia import calcular_prioridad
from mmc.modelos import Episodio

DIAS_SIN_USO_DEFECTO = 14


def identificar_candidatos_olvido(
    episodios: list[Episodio], dias_umbral: int, ahora: datetime
) -> list[Episodio]:
    """Episodios sin usar desde antes del corte. Los prioritarios no se olvidan."""
    corte = ahora - timedelta(days=dias_umbral)
    return [
        e
        for e in episodios
        if e.ultimo_acceso is not None
        and e.ultimo_acceso < corte
        and calcular_prioridad(e.contenido) == 0.0
    ]
