"""Piezas compartidas por generar_datos.py y evaluar.py.

Los prompts NO se copian aquí: se capturan llamando al código real del agente
(`clasificar_mensaje` y `Agente.conversar`) con un LLM que graba lo que recibe. Así,
si cambian los prompts de mmc/, los datos nuevos salen con los prompts nuevos."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from banco_pruebas.personas import EJEMPLOS, Entrada, MemoriaEjemplo
from mmc.controlador.clasificador import clasificar_mensaje, extraer_json
from mmc.controlador.claves import resolver_clave
from mmc.llm import ClienteLLM, ErrorLLM, clave_api_gemini

DIR_MODELOS = Path(os.environ.get("MMC_DIR_MODELOS", Path.home() / "Proyectos" / "tesia-modelos"))
DIR_DATOS = Path(os.environ.get("MMC_DIR_DATOS", DIR_MODELOS / "datos"))
DIR_MLX = DIR_DATOS / "mlx"
DIR_ADAPTADORES = DIR_MODELOS / "adaptadores"


# --- Grabación de las llamadas del agente --------------------------------------------


@dataclass
class Llamada:
    sistema: str | None
    prompt: str
    como_json: bool
    salida: str
    segundos: float


@dataclass
class Grabadora:
    """Envuelve un ClienteLLM y guarda cada llamada (prompt exacto y salida)."""

    llm: ClienteLLM
    llamadas: list[Llamada] = field(default_factory=list)
    reintentos: int = 4
    pausa_s: float = 0.0  # espera (sin cronometrar) antes de cada llamada: cuota por minuto

    def generar(self, prompt: str, *, sistema: str | None = None, como_json: bool = False) -> str:
        for intento in range(self.reintentos + 1):
            time.sleep(self.pausa_s)
            inicio = time.perf_counter()
            try:
                salida = self.llm.generar(prompt, sistema=sistema, como_json=como_json)
            except ErrorLLM:
                if intento == self.reintentos:
                    raise
                time.sleep(15 * (intento + 1))  # cuota por minuto: esperar y reintentar
                continue
            self.llamadas.append(
                Llamada(sistema, prompt, como_json, salida, time.perf_counter() - inicio)
            )
            return salida
        raise AssertionError("inalcanzable")


class _SoloGraba:
    """LLM que no responde nada: sirve para obtener el prompt exacto del clasificador."""

    def __init__(self):
        self.ultima: tuple[str | None, str] | None = None

    def generar(self, prompt, *, sistema=None, como_json=False):
        self.ultima = (sistema, prompt)
        return "{}"


def prompt_clasificacion(mensaje: str, vigentes: dict[str, str]) -> tuple[str, str]:
    """(sistema, prompt) que el agente le manda al LLM para clasificar `mensaje`."""
    grabadora = _SoloGraba()
    clasificar_mensaje(grabadora, mensaje, vigentes)
    assert grabadora.ultima is not None
    sistema, prompt = grabadora.ultima
    return sistema or "", prompt


class ContadorLlamadas:
    """Cuenta las llamadas a Gemini entre hilos y corta al llegar al tope."""

    def __init__(self, tope: int):
        self.tope = tope
        self.n = 0
        self._candado = threading.Lock()

    def tomar(self, n: int = 1) -> None:
        with self._candado:
            if self.n + n > self.tope:
                raise RuntimeError(f"tope de llamadas a Gemini alcanzado ({self.tope})")
            self.n += n


def cliente_gemini(timeout_s: float = 90.0):
    """ClienteGemini con tiempo máximo por petición (sin él, una petición colgada
    detiene todo el etiquetado)."""
    from google import genai
    from google.genai import types

    from mmc.llm import ClienteGemini

    cliente = ClienteGemini()
    cliente._cliente = genai.Client(
        api_key=clave_api_gemini(), http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
    )
    return cliente


class GeminiContado:
    def __init__(self, llm: ClienteLLM, contador: ContadorLlamadas):
        self.llm, self.contador = llm, contador

    def generar(self, prompt, *, sistema=None, como_json=False):
        self.contador.tomar()
        return self.llm.generar(prompt, sistema=sistema, como_json=como_json)


# --- Personas -------------------------------------------------------------------------


def persona_desde_json(datos: dict) -> MemoriaEjemplo:
    entradas = tuple(
        Entrada(
            int(e["dias_atras"]),
            e["tipo"],
            str(e["contenido"]).strip(),
            (e.get("clave") or None) if e["tipo"] == "hecho" else None,
        )
        for e in datos["entradas"]
        if e.get("tipo") in ("hecho", "episodio") and str(e.get("contenido", "")).strip()
    )
    return MemoriaEjemplo(
        clave=datos["clave"],
        nombre=datos["nombre"],
        descripcion=datos.get("descripcion", ""),
        entradas=entradas,
    )


def recortar(persona: MemoriaEjemplo, corte_dias: int) -> MemoriaEjemplo:
    """La persona como estaba hace `corte_dias`: solo lo anterior, con fechas corridas."""
    entradas = tuple(
        Entrada(e.dias_atras - corte_dias, e.tipo, e.contenido, e.clave)
        for e in persona.entradas
        if e.dias_atras >= corte_dias
    )
    return MemoriaEjemplo(persona.clave, persona.nombre, persona.descripcion, entradas)


def vigentes_de(persona: MemoriaEjemplo) -> dict[str, str]:
    """clave -> contenido vigente, siguiendo el orden de las entradas."""
    vigentes: dict[str, str] = {}
    for e in sorted(persona.entradas, key=lambda e: -e.dias_atras):
        if e.tipo == "hecho" and e.clave:
            vigentes[e.clave] = e.contenido
    return vigentes


def preguntas_del_banco() -> set[str]:
    """Las preguntas exactas del banco actual: no se usan como ejemplos de entrenamiento."""
    return {
        normalizar(t)
        for p in EJEMPLOS.values()
        for q in p.preguntas
        for t in (q.pregunta, q.primera_persona)
        if t
    }


# --- Verificaciones automáticas -------------------------------------------------------


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.casefold())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9ñ ]+", " ", texto).split())


_NO_SE = re.compile(
    r"\bno (lo |la )?(se|sabria|tengo|recuerdo|me (has|haz) (dicho|contado|mencionado)|"
    r"me dijiste|me contaste|mencionaste|aparece|cuento|conozco|tengo registrado|"
    r"tengo ese dato|tengo informacion|tengo guardado|hay (datos|informacion|registro))"
    r"|\bsin (ese )?dato|\bno (me )?has\b|\bdesconozco|\bnunca me (has|dijiste)"
)

# Palabras que pueden ir con mayúscula a media frase sin ser un dato nuevo.
_COMUNES = set(
    normalizar(
        "Usuario Hola Claro Qué Que Cómo Como Me Te Tu Tú Su Sus Yo Él Ella Sí Si No Ya "
        "Bueno Buen Perfecto Gracias Genial Excelente Entendido Vale Ok Oye Por Para En Y "
        "Lo La Los Las El Un Una Es Está Estás Muy Mucho Qué Cuál Cual Ah Oh Uy Vaya Wow "
        "Felicidades Lamento Recuerda Recuerdo Según Segun Asistente Datos Memoria Noted "
        "IA Python"
    ).split()
)


def nombres_y_numeros(texto: str) -> set[str]:
    """Palabras con mayúscula que no abren frase y números: los "datos" de una respuesta."""
    encontrados: set[str] = set()
    for frase in re.split(r"(?<=[.!?¿¡:;\n])\s*|[¿¡\"“(]", texto):
        palabras = re.findall(r"[\wÁÉÍÓÚÑáéíóúñü]+", frase)
        for i, palabra in enumerate(palabras):
            es_nombre = i > 0 and palabra[:1].isupper() and normalizar(palabra) not in _COMUNES
            if palabra.isdigit() or es_nombre:
                encontrados.add(palabra)
    return encontrados


def datos_inventados(respuesta: str, contexto: str) -> set[str]:
    """Nombres y números de la respuesta que no aparecen en el contexto que recibió."""
    contexto_n = f" {normalizar(contexto)} "
    return {d for d in nombres_y_numeros(respuesta) if f" {normalizar(d)}" not in contexto_n}


def dice_no_saber(respuesta: str) -> bool:
    return bool(_NO_SE.search(normalizar(respuesta)))


def contiene(respuesta: str, esperada: str) -> bool:
    return normalizar(esperada) in normalizar(respuesta)


def analizar_clasificacion(salida: str, vigentes: dict[str, str]) -> dict:
    """Interpreta una salida del clasificador como lo haría el agente."""
    try:
        datos = json.loads(salida)
        valido = isinstance(datos, dict) and isinstance(datos.get("memorias"), list)
    except json.JSONDecodeError:
        datos, valido = extraer_json(salida), False
    memorias = datos.get("memorias") if isinstance(datos, dict) else None
    tipos: set[str] = set()
    claves: set[str] = set()
    for m in memorias if isinstance(memorias, list) else []:
        if not isinstance(m, dict) or not str(m.get("contenido") or "").strip():
            continue
        tipo = str(m.get("tipo") or "").strip().lower()
        if tipo == "hecho" and m.get("clave"):
            tipos.add("hecho")
            claves.add(resolver_clave(str(m["clave"]), list(vigentes)))
        elif tipo == "episodio":
            tipos.add("episodio")
    return {"valido": valido, "tipos": tipos, "claves": claves}


TIPOS_ESPERADOS = {
    "sin_datos": set(),
    "pregunta": set(),
    "pregunta_ausente": set(),
    "dato": {"hecho"},
    "actualizacion": {"hecho"},
    "episodio": {"episodio"},
    "mixto": {"hecho", "episodio"},
}


def leer_jsonl(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    return [json.loads(linea) for linea in ruta.read_text().splitlines() if linea.strip()]


def escribir_jsonl(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas))
