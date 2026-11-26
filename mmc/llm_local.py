"""Cliente LLM local con mlx-lm (Apple Silicon): un modelo abierto pequeño más, si se
le da, el adaptador LoRA que entrenamos para las dos tareas del agente (clasificar el
mensaje y redactar la respuesta). Cumple el mismo contrato que ClienteGemini.

mlx se importa hasta la primera llamada: el resto de la biblioteca y las pruebas
funcionan sin tenerlo instalado."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from mmc.llm import ErrorLLM

MODELO_LOCAL_DEFECTO = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
# Donde entrenamiento/entrenar.sh deja el adaptador (fuera del repo: pesa ~20 MB).
ADAPTADOR_DEFECTO = Path(
    os.environ.get(
        "MMC_ADAPTADOR",
        Path.home() / "Proyectos" / "tesia-modelos" / "adaptadores" / "mmc-qwen15-lora",
    )
)
MAX_TOKENS_DEFECTO = 400


@dataclass
class UsoLlamada:
    """Lo que costó la última llamada a `generar` (suma de intentos si hubo reintento)."""

    tokens_entrada: int = 0
    tokens_salida: int = 0
    segundos: float = 0.0
    intentos: int = 0
    memoria_pico_gb: float = 0.0

    @property
    def tokens_por_segundo(self) -> float:
        return self.tokens_salida / self.segundos if self.segundos else 0.0


def mlx_disponible() -> bool:
    """True si mlx-lm está instalado (no lo importa)."""
    import importlib.util

    return importlib.util.find_spec("mlx_lm") is not None


def adaptador_disponible(ruta: str | Path | None = None) -> bool:
    ruta = Path(ruta or ADAPTADOR_DEFECTO)
    return (ruta / "adapters.safetensors").exists()


def _reparar_json(texto: str) -> dict | None:
    """Reparación simple de lo que suelen romper los modelos chicos: texto alrededor
    del objeto, comas colgando y llaves o corchetes sin cerrar."""
    inicio = texto.find("{")
    if inicio == -1:
        return None
    candidato = texto[inicio:]
    fin = candidato.rfind("}")
    for intento in (candidato[: fin + 1] if fin != -1 else None, candidato):
        if intento is None:
            continue
        limpio = re.sub(r",\s*([}\]])", r"\1", intento.strip())
        # Cierra lo que quedó abierto, en orden inverso, ignorando lo que va entre comillas.
        pila: list[str] = []
        en_cadena = escape = False
        for c in limpio:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                en_cadena = not en_cadena
            elif not en_cadena and c in "{[":
                pila.append("}" if c == "{" else "]")
            elif not en_cadena and c in "}]" and pila:
                pila.pop()
        if en_cadena:
            limpio += '"'
        limpio = re.sub(r",\s*$", "", limpio) + "".join(reversed(pila))
        try:
            datos = json.loads(limpio)
        except json.JSONDecodeError:
            continue
        if isinstance(datos, dict):
            return datos
    return None


class ClienteLocal:
    """Modelo local con mlx-lm. `adaptador` es la carpeta del LoRA (None: modelo base).
    Decodifica en greedy (temperatura 0) para que la clasificación sea estable.

    Tras cada `generar`, `ultimo_uso` tiene los tokens de entrada/salida, el tiempo y
    la memoria pico de esa llamada."""

    def __init__(
        self,
        modelo: str = MODELO_LOCAL_DEFECTO,
        adaptador: str | Path | None = None,
        max_tokens: int = MAX_TOKENS_DEFECTO,
    ):
        self.modelo = modelo
        self.adaptador = str(adaptador) if adaptador else None
        self.max_tokens = max_tokens
        self.ultimo_uso = UsoLlamada()
        self.ultima_salida = ""  # el texto crudo del modelo, antes de reparar el JSON
        self._modelo = None
        self._tokenizador = None

    @property
    def tokens_entrada(self) -> int:
        return self.ultimo_uso.tokens_entrada

    @property
    def tokens_salida(self) -> int:
        return self.ultimo_uso.tokens_salida

    def _cargar(self) -> None:
        if self._modelo is not None:
            return
        try:
            from mlx_lm import load
        except ImportError as error:
            raise ErrorLLM("falta mlx-lm: pip install -e '.[local]'") from error
        try:
            self._modelo, self._tokenizador = load(self.modelo, adapter_path=self.adaptador)
        except Exception as error:  # red, ruta del adaptador, pesos dañados
            raise ErrorLLM(f"no se pudo cargar el modelo local: {error}") from error

    def _prompt(self, prompt: str, sistema: str | None, prefijo: str = "") -> str:
        mensajes = ([{"role": "system", "content": sistema}] if sistema else []) + [
            {"role": "user", "content": prompt}
        ]
        texto = self._tokenizador.apply_chat_template(
            mensajes, add_generation_prompt=True, tokenize=False
        )
        return texto + prefijo

    def _completar(self, texto: str) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        inicio = time.perf_counter()
        partes: list[str] = []
        ultima = None
        for ultima in stream_generate(
            self._modelo,
            self._tokenizador,
            prompt=texto,
            max_tokens=self.max_tokens,
            sampler=make_sampler(temp=0.0),
        ):
            partes.append(ultima.text)
        uso = self.ultimo_uso
        uso.segundos += time.perf_counter() - inicio
        uso.intentos += 1
        if ultima is not None:
            uso.tokens_entrada += ultima.prompt_tokens
            uso.tokens_salida += ultima.generation_tokens
            uso.memoria_pico_gb = max(uso.memoria_pico_gb, float(ultima.peak_memory))
        return "".join(partes)

    def generar(self, prompt: str, *, sistema: str | None = None, como_json: bool = False) -> str:
        self._cargar()
        self.ultimo_uso = UsoLlamada()
        try:
            salida = self.ultima_salida = self._completar(self._prompt(prompt, sistema))
            if not como_json:
                return salida.strip()
            datos = _reparar_json(salida)
            if datos is None:
                # Segundo intento: se le abre la llave para que empiece directo con el JSON.
                datos = _reparar_json("{" + self._completar(self._prompt(prompt, sistema, "{")))
        except ErrorLLM:
            raise
        except Exception as error:  # fallo de Metal, memoria, etc.
            raise ErrorLLM(f"el modelo local falló: {error}") from error
        if datos is None:
            raise ErrorLLM("el modelo local no devolvió JSON válido")
        return json.dumps(datos, ensure_ascii=False)
