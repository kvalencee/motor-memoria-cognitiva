from __future__ import annotations

import os
import time
from typing import Protocol

MODELO_GEMINI_DEFECTO = "gemini-flash-lite-latest"
# Cuántas veces se reintenta cada código de error de la API de Gemini. 429, 500 y 503 son
# transitorios. Un 403 suele ser permanente (permiso o key), pero con keys recién creadas
# lo vimos aparecer de forma intermitente, así que se le da un solo reintento corto.
_REINTENTOS_POR_CODIGO = {429: 3, 500: 3, 503: 3, 403: 1}
_ESPERAS_REINTENTO = (1.5, 3.0, 6.0)
# Un 429 que pide esperar más que esto es la cuota diaria agotada: reintentar no sirve.
_ESPERA_MAXIMA_429_S = 10.0


class ErrorLLM(RuntimeError):
    """El proveedor del LLM no pudo responder (key inválida, cuota, red)."""


class ClienteLLM(Protocol):
    """Contrato mínimo que el agente y el clasificador le piden a un LLM."""

    def generar(
        self, prompt: str, *, sistema: str | None = None, como_json: bool = False
    ) -> str: ...


def _espera_sugerida_s(detalles: object) -> float | None:
    """Lee el `retryDelay` (p. ej. "42s") que Gemini adjunta a un 429, si viene."""
    if not isinstance(detalles, dict):
        return None
    for detalle in detalles.get("error", {}).get("details", []):
        if isinstance(detalle, dict) and str(detalle.get("@type", "")).endswith("RetryInfo"):
            try:
                return float(str(detalle.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                return None
    return None


def _espera_antes_de_reintentar(codigo: int, detalles: object, intento: int) -> float | None:
    """Segundos a esperar antes del siguiente intento, o None si no hay que reintentar."""
    if intento >= _REINTENTOS_POR_CODIGO.get(codigo, 0):
        return None
    espera = _ESPERAS_REINTENTO[intento]
    if codigo == 429:
        sugerida = _espera_sugerida_s(detalles)
        if sugerida is not None:
            if sugerida > _ESPERA_MAXIMA_429_S:
                return None
            espera = max(espera, sugerida)
    return espera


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
        intento = 0
        while True:
            try:
                respuesta = self._cliente.models.generate_content(
                    model=self.modelo, contents=prompt, config=config
                )
            except errors.APIError as error:
                espera = _espera_antes_de_reintentar(error.code, error.details, intento)
                if espera is None:
                    raise ErrorLLM(str(error)) from error
                time.sleep(espera)
                intento += 1
            except httpx.HTTPError as error:
                raise ErrorLLM(str(error)) from error
            else:
                return respuesta.text or ""
