from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

Embedding = list[float]


def _nuevo_id() -> str:
    return str(uuid.uuid4())


@dataclass(kw_only=True)
class Recuerdo:
    """Contrato base de cualquier unidad de memoria almacenable."""

    id: str = field(default_factory=_nuevo_id)
    contenido: str
    fecha: datetime
    fuente: str
    confianza: float = 1.0
    embedding: Embedding | None = None


@dataclass(kw_only=True)
class Episodio(Recuerdo):
    ultimo_acceso: datetime | None = None
    veces_accedido: int = 0


@dataclass(kw_only=True)
class Hecho(Recuerdo):
    clave: str
    vigente: bool = True
    superado_por: str | None = None
    valido_desde: datetime | None = None
    valido_hasta: datetime | None = None


@dataclass(kw_only=True)
class ResultadoEscritura:
    guardado: bool
    id: str | None
    saliencia: float | None
    motivo: str


@dataclass(kw_only=True)
class CandidatoRecuperado:
    recuerdo: Recuerdo
    similitud: float
    seleccionado: bool
    motivo: str


@dataclass(kw_only=True)
class TrazaRecuperacion:
    """Cómo llegó `recordar` a sus resultados: con cuántas memorias comparó,
    qué candidatos salieron, con qué similitud y por qué se usó o descartó
    cada uno."""

    consulta: str
    candidatos: list[CandidatoRecuperado]
    episodios_comparados: int
    hechos_comparados: int
    hechos_superados_omitidos: list[Hecho]
    tokens_usados: int

    @property
    def seleccionados(self) -> list[Recuerdo]:
        return [c.recuerdo for c in self.candidatos if c.seleccionado]
