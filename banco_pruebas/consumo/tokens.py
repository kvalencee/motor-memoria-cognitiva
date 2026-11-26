"""Tokens de entrada por turno en tres enfoques, con el prompt exacto de cada uno.

- MMC: el prompt que arma `mmc.agente.Agente` (se captura en un LLM falso, así que es
  literalmente lo que recibiría el LLM): datos vigentes + recuerdos + conversación reciente.
  Aparte se cuenta el prompt del clasificador, que MMC manda en cada turno.
- RAG plano: el mismo prompt de `Agente` sin perfil ni recuerdos, con los k fragmentos de
  `RAGVectorial` en su lugar. La conversación reciente y el mensaje salen de la misma función.
- Sin memoria: la misma función con todo el historial en la conversación.

Lo que se mide es el prompt de entrada; la respuesta del LLM es fija (o la da un cliente
LLM que se pase como parámetro)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from banco_pruebas.consumo.conversacion import TurnoGuion, generar_conversacion
from banco_pruebas.personas import EJEMPLOS

MODELO_TOKENIZADOR_DEFECTO = "Qwen/Qwen2.5-1.5B-Instruct"
RESPUESTA_FIJA = "Entendido, lo tengo presente. ¿Quieres que te ayude con algo más de esto?"
K_DEFECTO = 5  # el que usa Agente al recordar (MotorMemoria.recordar_con_traza)

ENFOQUES = ("mmc", "rag", "sin_memoria")

_ENC_DATOS = "Datos vigentes del usuario:\n"
_ENC_RECUERDOS = "\n\nRecuerdos relevantes a este mensaje:\n"
_ENC_CONVERSACION = "Conversación reciente:\n"
_SEP_MENSAJE = "\n\nUsuario: "


class ContadorTokens(Protocol):
    nombre: str

    def contar(self, texto: str) -> int: ...

    def contar_chat(self, sistema: str, usuario: str) -> int:
        """Tokens de la entrada completa: sistema + mensaje con la plantilla de chat."""
        ...


class ContadorQwen:
    """Tokenizador real de Qwen2.5 (el modelo local). `contar_chat` aplica su plantilla de
    chat (<|im_start|>system ... <|im_start|>assistant), que es lo que entra al modelo."""

    def __init__(self, modelo: str = MODELO_TOKENIZADOR_DEFECTO):
        from transformers import AutoTokenizer

        self.nombre = modelo
        self._tok = AutoTokenizer.from_pretrained(modelo)

    def contar(self, texto: str) -> int:
        return len(self._tok(texto, add_special_tokens=False)["input_ids"])

    def contar_chat(self, sistema: str, usuario: str) -> int:
        ids = self._tok.apply_chat_template(
            [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if not isinstance(ids, list):  # transformers 5 devuelve un BatchEncoding
            ids = ids["input_ids"]
        return len(ids)


class ContadorEstimado:
    """La heurística del repo (`mmc.utilidades.estimar_tokens`, ~4 caracteres por token)."""

    nombre = "estimar_tokens"

    def contar(self, texto: str) -> int:
        from mmc.utilidades import estimar_tokens

        return estimar_tokens(texto) if texto else 0

    def contar_chat(self, sistema: str, usuario: str) -> int:
        return self.contar(sistema) + self.contar(usuario)


class LLMCaptura:
    """LLM falso: al clasificador le devuelve las memorias ya etiquetadas del turno y a la
    respuesta, una frase fija (o lo que conteste `respuesta_real`, si se pasa un cliente).
    Guarda los prompts que recibe, que son los que se cuentan."""

    def __init__(self, respuesta: str = RESPUESTA_FIJA, respuesta_real=None):
        self.respuesta = respuesta
        self.respuesta_real = respuesta_real
        self.memorias: list[dict] = []
        self.prompt_respuesta = ""
        self.sistema_respuesta = ""
        self.prompt_clasificacion = ""
        self.sistema_clasificacion = ""

    def generar(self, prompt: str, *, sistema: str | None = None, como_json: bool = False) -> str:
        if como_json:
            self.prompt_clasificacion, self.sistema_clasificacion = prompt, sistema or ""
            return json.dumps({"memorias": self.memorias}, ensure_ascii=False)
        self.prompt_respuesta, self.sistema_respuesta = prompt, sistema or ""
        if self.respuesta_real is not None:
            return self.respuesta_real.generar(prompt, sistema=sistema)
        return self.respuesta


@dataclass
class SeccionesMMC:
    perfil: str
    recuerdos: str
    conversacion: str
    mensaje: str


def separar_prompt_mmc(prompt: str) -> SeccionesMMC | None:
    """Parte el prompt de `Agente._prompt_respuesta` en sus secciones. None si el formato
    cambió (entonces el desglose no se reporta, pero el total sí)."""
    try:
        i_rec = prompt.index(_ENC_RECUERDOS)
        i_conv = prompt.index("\n\n" + _ENC_CONVERSACION, i_rec)
        i_msg = prompt.rindex(_SEP_MENSAJE)
    except ValueError:
        return None
    if not prompt.startswith(_ENC_DATOS) or not i_rec < i_conv < i_msg:
        return None
    return SeccionesMMC(
        perfil=prompt[len(_ENC_DATOS) : i_rec],
        recuerdos=prompt[i_rec + len(_ENC_RECUERDOS) : i_conv],
        conversacion=prompt[i_conv + 2 + len(_ENC_CONVERSACION) : i_msg],
        mensaje=prompt[i_msg + 2 :],
    )


def prompt_sin_perfil(formateador, mensaje: str) -> str:
    """El prompt de `Agente` desde «Conversación reciente:» (sin datos ni recuerdos),
    armado con la función real del agente."""
    base = formateador._prompt_respuesta(mensaje, [], [])
    return base[base.index(_ENC_CONVERSACION) :]


def prompt_rag(formateador, mensaje: str, fragmentos: list[str]) -> str:
    """Lo mismo que recibe MMC, pero con los fragmentos del RAG en vez del perfil y los
    recuerdos (con el mismo encabezado y formato de lista)."""
    bloque = "\n".join(f"- {t}" for t in fragmentos) or "(ninguno)"
    return f"{_ENC_RECUERDOS.strip()}\n{bloque}\n\n{prompt_sin_perfil(formateador, mensaje)}"


@dataclass
class RegistroTurno:
    persona: str
    turno: int
    tipo: str
    enfoque: str
    tokens: int  # entrada completa con el tokenizador elegido (sistema + plantilla + prompt)
    tokens_estimados: int  # lo mismo con estimar_tokens
    sistema: int = 0
    perfil: int = 0
    recuerdos: int = 0
    conversacion: int = 0
    mensaje: int = 0
    otros: int = 0  # encabezados, plantilla de chat y bordes entre secciones
    clasificacion: int = 0  # solo MMC: prompt del clasificador (otra llamada al LLM)
    hechos_perfil: int = 0
    hechos_vigentes: int = 0
    n_recuperados: int = 0
    memoria_guardada: int = 0  # episodios + hechos (MMC) o documentos (RAG)

    def fila(self) -> dict:
        return dict(self.__dict__)


@dataclass
class ResultadoTokens:
    tokenizador: str
    k: int
    turnos: int
    registros: list[RegistroTurno] = field(default_factory=list)


def simular_persona(
    persona: str,
    turnos: int,
    proveedor,
    contador: ContadorTokens,
    *,
    k: int = K_DEFECTO,
    respuesta: str = RESPUESTA_FIJA,
    respuesta_real=None,
    progreso: Callable[[str], None] | None = None,
) -> list[RegistroTurno]:
    """Una conversación de `turnos` mensajes de `persona`, con los tres enfoques en
    paralelo sobre el mismo historial."""
    from baselines.rag_vectorial import RAGVectorial
    from mmc.agente import Agente
    from mmc.motor import MotorMemoria
    from mmc.utilidades import estimar_tokens

    llm = LLMCaptura(respuesta, respuesta_real)
    motor = MotorMemoria(proveedor, ruta_db=":memory:")
    agente = Agente(motor, llm)
    rag = RAGVectorial(proveedor)
    # Formateador del enfoque sin memoria: la misma función con todo el historial.
    completo = Agente(motor, llm, max_turnos_historial=10**9)
    completo.historial = agente.historial  # misma lista: siempre el mismo historial

    registros: list[RegistroTurno] = []
    for guion in generar_conversacion(persona, turnos):
        registros += _medir_turno(
            persona, guion, agente, completo, rag, llm, contador, k, estimar_tokens
        )
        if progreso and guion.numero % 50 == 0:
            progreso(f"  {persona}: turno {guion.numero}/{turnos}")
    return registros


def _medir_turno(persona, guion: TurnoGuion, agente, completo, rag, llm, contador, k, estimar):
    # RAG: indexa lo mismo que recibe MMC (las memorias detectadas) y luego recupera.
    for memoria in guion.memorias:
        rag.indexar_documento(memoria["contenido"])
    fragmentos = rag.recuperar(guion.mensaje, k=k)
    texto_rag = prompt_rag(agente, guion.mensaje, fragmentos)
    texto_sin = prompt_sin_perfil(completo, guion.mensaje)

    llm.memorias = guion.memorias
    turno = agente.conversar(guion.mensaje, ahora=guion.ahora)
    sistema, texto_mmc = llm.sistema_respuesta, llm.prompt_respuesta
    tokens_sistema = contador.contar(sistema)

    def registro(enfoque: str, prompt: str, **extra) -> RegistroTurno:
        return RegistroTurno(
            persona=persona,
            turno=guion.numero,
            tipo=guion.tipo,
            enfoque=enfoque,
            tokens=contador.contar_chat(sistema, prompt),
            tokens_estimados=estimar(sistema) + estimar(prompt),
            sistema=tokens_sistema,
            **extra,
        )

    mmc = registro(
        "mmc",
        texto_mmc,
        clasificacion=contador.contar_chat(llm.sistema_clasificacion, llm.prompt_clasificacion),
        hechos_perfil=len(turno.perfil),
        hechos_vigentes=len(agente.motor.semantica.vigentes()),
        n_recuperados=len(turno.recuerdos),
        memoria_guardada=len(agente.motor.episodica.todos()) + len(agente.motor.semantica.todos()),
    )
    secciones = separar_prompt_mmc(texto_mmc)
    if secciones is not None:
        mmc.perfil = contador.contar(secciones.perfil)
        mmc.recuerdos = contador.contar(secciones.recuerdos)
        mmc.conversacion = contador.contar(secciones.conversacion)
        mmc.mensaje = contador.contar(secciones.mensaje)
    partes = mmc.sistema + mmc.perfil + mmc.recuerdos + mmc.conversacion + mmc.mensaje
    mmc.otros = mmc.tokens - partes

    return [
        mmc,
        registro(
            "rag",
            texto_rag,
            n_recuperados=len(fragmentos),
            memoria_guardada=len(rag._textos),
        ),
        registro("sin_memoria", texto_sin, memoria_guardada=len(agente.historial)),
    ]


def simular_tokens(
    turnos: int,
    proveedor,
    contador: ContadorTokens,
    *,
    personas: list[str] | None = None,
    k: int = K_DEFECTO,
    respuesta: str = RESPUESTA_FIJA,
    respuesta_real=None,
    progreso: Callable[[str], None] | None = None,
) -> ResultadoTokens:
    resultado = ResultadoTokens(tokenizador=contador.nombre, k=k, turnos=turnos)
    for persona in personas or list(EJEMPLOS):
        if progreso:
            progreso(f"Conversación de {turnos} turnos con {persona}...")
        resultado.registros += simular_persona(
            persona,
            turnos,
            proveedor,
            contador,
            k=k,
            respuesta=respuesta,
            respuesta_real=respuesta_real,
            progreso=progreso,
        )
    return resultado


def _resumen_serie(valores: list[int]) -> dict:
    n = len(valores)
    decimo = max(1, n // 10)
    return {
        "promedio": round(sum(valores) / n, 1),
        "maximo": max(valores),
        "total": sum(valores),
        "ultimo": valores[-1],
        "promedio_primer_10pct": round(sum(valores[:decimo]) / decimo, 1),
        "promedio_ultimo_10pct": round(sum(valores[-decimo:]) / decimo, 1),
    }


def resumir_tokens(resultado: ResultadoTokens, longitudes: list[int]) -> dict:
    """Por longitud de conversación (los primeros L turnos de cada persona) y enfoque:
    promedio, máximo y total por persona, y su promedio entre personas. En MMC, también
    el desglose promedio y el prompt del clasificador."""
    personas = sorted({r.persona for r in resultado.registros})
    resumen: dict = {"tokenizador": resultado.tokenizador, "k": resultado.k, "longitudes": {}}
    for largo in longitudes:
        por_enfoque: dict = {}
        for enfoque in ENFOQUES:
            por_persona = {}
            for persona in personas:
                regs = [
                    r
                    for r in resultado.registros
                    if r.persona == persona and r.enfoque == enfoque and r.turno <= largo
                ]
                if len(regs) < largo:
                    continue
                datos = _resumen_serie([r.tokens for r in regs])
                datos["estimado"] = _resumen_serie([r.tokens_estimados for r in regs])
                if enfoque == "mmc":
                    datos["desglose_promedio"] = {
                        parte: round(sum(getattr(r, parte) for r in regs) / largo, 1)
                        for parte in (
                            "sistema",
                            "perfil",
                            "recuerdos",
                            "conversacion",
                            "mensaje",
                            "otros",
                        )
                    }
                    datos["clasificacion"] = _resumen_serie([r.clasificacion for r in regs])
                    datos["con_clasificacion"] = _resumen_serie(
                        [r.tokens + r.clasificacion for r in regs]
                    )
                    datos["hechos_perfil_max"] = max(r.hechos_perfil for r in regs)
                    datos["hechos_vigentes_max"] = max(r.hechos_vigentes for r in regs)
                por_persona[persona] = datos
            if not por_persona:
                continue
            medias = {
                clave: round(sum(d[clave] for d in por_persona.values()) / len(por_persona), 1)
                for clave in ("promedio", "maximo", "total")
            }
            if enfoque == "mmc":
                for clave in ("promedio", "maximo", "total"):
                    medias[f"con_clasificacion_{clave}"] = round(
                        sum(d["con_clasificacion"][clave] for d in por_persona.values())
                        / len(por_persona),
                        1,
                    )
            por_enfoque[enfoque] = {"media_personas": medias, "por_persona": por_persona}
        if por_enfoque:
            resumen["longitudes"][str(largo)] = por_enfoque
    return resumen
