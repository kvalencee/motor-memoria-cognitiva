from __future__ import annotations

import json
import re
from dataclasses import dataclass

from mmc.llm import ClienteLLM

_SISTEMA = """Eres el clasificador de memoria de un agente conversacional. Lees un mensaje \
del usuario y decides qué vale la pena guardar en la memoria a largo plazo.

Hay dos tipos de memoria:
- "hecho": un dato estable sobre el usuario o su mundo (nombre, ciudad, trabajo, gustos, \
relaciones). Lleva una "clave" corta en snake_case que identifica el atributo \
(ej. "ciudad_usuario", "mascota_nombre"). Si el mensaje actualiza un atributo que ya existe, \
reutiliza exactamente la misma clave.
- "episodio": algo que pasó en un momento concreto (un evento, una acción, una experiencia). \
No lleva clave.

Reglas:
- Escribe cada "contenido" como una frase corta en tercera persona ("El usuario ...").
- Un mismo mensaje puede traer varios hechos y episodios, o ninguno.
- No guardes saludos, preguntas ni plática sin información nueva.

Responde solo con JSON de la forma:
{"memorias": [{"tipo": "hecho", "clave": "ciudad_usuario", "contenido": "..."}, \
{"tipo": "episodio", "contenido": "..."}]}"""


@dataclass
class MemoriaDetectada:
    tipo: str
    contenido: str
    clave: str | None = None


def _normalizar_clave(clave: str) -> str:
    return re.sub(r"[^a-z0-9áéíóúñü]+", "_", clave.strip().lower()).strip("_")


def _extraer_json(texto: str) -> dict:
    inicio, fin = texto.find("{"), texto.rfind("}")
    if inicio == -1 or fin == -1:
        return {}
    try:
        datos = json.loads(texto[inicio : fin + 1])
    except json.JSONDecodeError:
        return {}
    return datos if isinstance(datos, dict) else {}


def clasificar_mensaje(
    llm: ClienteLLM, mensaje: str, hechos_vigentes: dict[str, str] | None = None
) -> list[MemoriaDetectada]:
    """Le pide al LLM los hechos y episodios que hay en `mensaje`.
    `hechos_vigentes` (clave -> contenido) le permite reutilizar claves, que es
    lo que dispara el versionado en la memoria semántica. Una respuesta mal
    formada se trata como "nada que guardar"."""
    conocidos = "\n".join(f"- {c}: {v}" for c, v in (hechos_vigentes or {}).items())
    prompt = (
        f"Hechos que ya están en memoria:\n{conocidos or '(ninguno)'}\n\n"
        f"Mensaje del usuario:\n{mensaje}"
    )
    datos = _extraer_json(llm.generar(prompt, sistema=_SISTEMA, como_json=True))

    memorias = datos.get("memorias")
    if not isinstance(memorias, list):
        return []

    detectadas: list[MemoriaDetectada] = []
    for item in memorias:
        if not isinstance(item, dict):
            continue
        tipo = str(item.get("tipo") or "").strip().lower()
        contenido = str(item.get("contenido") or "").strip()
        if not contenido:
            continue
        if tipo == "episodio":
            detectadas.append(MemoriaDetectada(tipo="episodio", contenido=contenido))
        elif tipo == "hecho":
            clave = _normalizar_clave(str(item.get("clave") or ""))
            if clave:
                detectadas.append(MemoriaDetectada(tipo="hecho", contenido=contenido, clave=clave))
    return detectadas
