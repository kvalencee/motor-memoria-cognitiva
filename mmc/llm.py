from __future__ import annotations

import os
import time
from typing import Protocol

MODELO_GEMINI_DEFECTO = "gemini-flash-lite-latest"
# Códigos que la API de Gemini devuelve de forma intermitente y se resuelven reintentando.
_CODIGOS_TRANSITORIOS = {403, 500, 503}
_ESPERAS_REINTENTO = (1.5, 3.0, 6.0)


class ErrorLLM(RuntimeError):
    """El proveedor del LLM no pudo responder (key inválida, cuota, red)."""


class ClienteLLM(Protocol):
    """Contrato mínimo que el agente y el clasificador le piden a un LLM."""

    def generar(
        self, prompt: str, *, sistema: str | None = None, como_json: bool = False
    ) -> str: ...


def clave_api_gemini() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


class ClienteGemini:
    """Envuelve la API de Gemini (SDK google-genai)."""

    def __init__(self, api_key: str | None = None, modelo: str | None = None):
        from google import genai

        api_key = api_key or clave_api_gemini()
        if not api_key:
            raise ValueError("falta la API key de Gemini (variable de entorno GEMINI_API_KEY)")
        self._cliente = genai.Client(api_key=api_key)
        self.modelo = modelo or os.environ.get("GEMINI_MODEL", MODELO_GEMINI_DEFECTO)

    def generar(self, prompt: str, *, sistema: str | None = None, como_json: bool = False) -> str:
        import httpx
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=sistema,
            response_mime_type="application/json" if como_json else None,
        )
        for espera in (*_ESPERAS_REINTENTO, None):
            try:
                respuesta = self._cliente.models.generate_content(
                    model=self.modelo, contents=prompt, config=config
                )
            except errors.APIError as error:
                if espera is None or error.code not in _CODIGOS_TRANSITORIOS:
                    raise ErrorLLM(str(error)) from error
                time.sleep(espera)
            except httpx.HTTPError as error:
                raise ErrorLLM(str(error)) from error
            else:
                return respuesta.text or ""
        raise ErrorLLM("sin respuesta de Gemini")
