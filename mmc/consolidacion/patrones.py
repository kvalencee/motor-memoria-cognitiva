"""Consolidación: encontrar episodios que tratan de lo mismo y resumir el patrón en un
hecho ("corrí 15 km", "corrí 25 km", "volví a correr" -> "El usuario corre con frecuencia")."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from mmc.controlador.clasificador import extraer_json
from mmc.controlador.claves import CLAVES_COMUNES, resolver_clave
from mmc.llm import ClienteLLM, ErrorLLM
from mmc.modelos import Episodio
from mmc.palabras import palabras_con_tema

MINIMO_POR_GRUPO = 3

_SISTEMA = """Recibes episodios de la memoria de un usuario que tratan de lo mismo. Escribe \
UN hecho general y estable que resuma el patrón, en una frase corta en tercera persona \
(por ejemplo: "El usuario corre con frecuencia y entrena para maratones"), y una clave corta \
en snake_case para ese atributo. Si encaja, usa una de estas claves: {claves}.

Responde solo con JSON de la forma: {"clave": "...", "contenido": "..."}""".replace(
    "{claves}", ", ".join(CLAVES_COMUNES)
)


@dataclass
class Propuesta:
    clave: str
    contenido: str
    con_llm: bool


def _unitarios(episodios: list[Episodio]) -> np.ndarray:
    vectores = np.asarray([e.embedding for e in episodios], dtype=np.float32)
    return vectores / np.linalg.norm(vectores, axis=1, keepdims=True)


def agrupar_episodios(
    episodios: list[Episodio], umbral: float, minimo: int = MINIMO_POR_GRUPO
) -> list[list[Episodio]]:
    """Grupos de episodios que se parecen todos entre sí al menos `umbral` (coseno).

    Exigir parecido con todos los miembros, y no solo con el promedio del grupo, evita
    que un grupo se vaya estirando hasta juntar episodios que no tienen que ver."""
    episodios = [e for e in sorted(episodios, key=lambda e: e.fecha) if e.embedding is not None]
    if not episodios:
        return []
    vectores = _unitarios(episodios)
    grupos: list[list[int]] = []
    for i, vector in enumerate(vectores):
        compatibles = [g for g in grupos if min(float(vector @ vectores[j]) for j in g) >= umbral]
        if compatibles:
            mejor = max(
                compatibles, key=lambda g: np.mean([float(vector @ vectores[j]) for j in g])
            )
            mejor.append(i)
        else:
            grupos.append([i])
    return [[episodios[i] for i in g] for g in grupos if len(g) >= minimo]


def _representativo(grupo: list[Episodio]) -> Episodio:
    """El episodio más cercano al centro del grupo."""
    vectores = _unitarios(grupo)
    centro = vectores.mean(axis=0)
    return grupo[int(np.argmax(vectores @ centro))]


def _proponer_sin_llm(grupo: list[Episodio]) -> Propuesta:
    # Las dos palabras con contenido que aparecen en más episodios del grupo.
    conteo = Counter(p for e in grupo for p in palabras_con_tema(e.contenido))
    tema = "_".join(p for p, _ in conteo.most_common(2)) or "recurrente"
    primero, ultimo = grupo[0].fecha, grupo[-1].fecha
    return Propuesta(
        clave=f"patron_{tema}",
        contenido=(
            f"Se repite {len(grupo)} veces, del {primero:%d/%m/%Y} al {ultimo:%d/%m/%Y}: "
            f"«{_representativo(grupo).contenido}» y episodios parecidos"
        ),
        con_llm=False,
    )


def proponer_hecho(grupo: list[Episodio], llm: ClienteLLM | None) -> Propuesta:
    """El hecho que resume el grupo: lo redacta el LLM si lo hay; si no, o si falla,
    se describe el patrón con el episodio más representativo."""
    if llm is not None:
        lista = "\n".join(f"- {e.fecha:%Y-%m-%d}: {e.contenido}" for e in grupo)
        try:
            datos = extraer_json(
                llm.generar(f"Episodios:\n{lista}", sistema=_SISTEMA, como_json=True)
            )
        except ErrorLLM:
            datos = {}
        clave = str(datos.get("clave") or "").strip()
        contenido = str(datos.get("contenido") or "").strip()
        if clave and contenido:
            return Propuesta(clave=clave, contenido=contenido, con_llm=True)
    return _proponer_sin_llm(grupo)


def resolver_propuesta(propuesta: Propuesta, existentes: list[str]) -> Propuesta:
    return Propuesta(
        clave=resolver_clave(propuesta.clave, existentes),
        contenido=propuesta.contenido,
        con_llm=propuesta.con_llm,
    )
