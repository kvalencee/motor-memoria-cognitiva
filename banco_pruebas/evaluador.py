from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from banco_pruebas.generador import Escenario
from banco_pruebas.personas import (
    EJEMPLOS,
    MemoriaEjemplo,
    PreguntaPersona,
    cargar_memoria_ejemplo,
)
from baselines.rag_vectorial import RAGVectorial
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria
from mmc.utilidades import estimar_tokens

FECHA_BASE = datetime(2024, 1, 1)


def _fecha_para_dia(dia: int) -> datetime:
    return FECHA_BASE + timedelta(days=dia)


def _dias_relevantes(escenario: Escenario) -> list[int]:
    dias = {e.dia for e in escenario.eventos} | {p.dia_pregunta for p in escenario.preguntas}
    return sorted(dias)


@dataclass
class ResultadoEvaluacion:
    sistema: str  # "mmc" | "rag_vectorial"
    pregunta: str
    respuesta_esperada: str
    acierto: bool
    tokens_usados: int
    obsoleto: bool = False  # lo recuperado incluye un dato que ya fue superado
    # Qué pregunta del banco es ("persona: pregunta"); sus dos formas comparten este valor.
    id_pregunta: str | None = None


def ejecutar_escenario_mmc(
    motor: MotorMemoria, escenario: Escenario, presupuesto_tokens: int = 500
) -> list[ResultadoEvaluacion]:
    resultados: list[ResultadoEvaluacion] = []

    for dia in _dias_relevantes(escenario):
        for evento in escenario.eventos:
            if evento.dia != dia:
                continue
            motor.escribir(
                evento.texto, tipo=evento.tipo, clave=evento.clave, fecha=_fecha_para_dia(dia)
            )

        for pregunta in escenario.preguntas:
            if pregunta.dia_pregunta != dia:
                continue
            recuerdos = motor.recordar(
                pregunta.pregunta, presupuesto_tokens=presupuesto_tokens, ahora=_fecha_para_dia(dia)
            )
            texto_recuperado = " ".join(r.contenido for r in recuerdos)
            resultados.append(
                ResultadoEvaluacion(
                    sistema="mmc",
                    pregunta=pregunta.pregunta,
                    respuesta_esperada=pregunta.respuesta_esperada,
                    acierto=pregunta.respuesta_esperada.lower() in texto_recuperado.lower(),
                    tokens_usados=sum(estimar_tokens(r.contenido) for r in recuerdos),
                )
            )

    return resultados


def ejecutar_escenario_rag(
    rag: RAGVectorial, escenario: Escenario, presupuesto_tokens: int = 500
) -> list[ResultadoEvaluacion]:
    resultados: list[ResultadoEvaluacion] = []

    for dia in _dias_relevantes(escenario):
        for evento in escenario.eventos:
            if evento.dia == dia:
                rag.indexar_documento(evento.texto)

        for pregunta in escenario.preguntas:
            if pregunta.dia_pregunta != dia:
                continue
            recuperados = rag.recuperar(pregunta.pregunta, presupuesto_tokens=presupuesto_tokens)
            texto_recuperado = " ".join(recuperados)
            resultados.append(
                ResultadoEvaluacion(
                    sistema="rag_vectorial",
                    pregunta=pregunta.pregunta,
                    respuesta_esperada=pregunta.respuesta_esperada,
                    acierto=pregunta.respuesta_esperada.lower() in texto_recuperado.lower(),
                    tokens_usados=sum(estimar_tokens(t) for t in recuperados),
                )
            )

    return resultados


def _formas(persona) -> list[tuple[str, PreguntaPersona]]:
    """Cada pregunta en tercera persona y, si la tiene, también como la haría el usuario."""
    return [
        (texto, pregunta)
        for pregunta in persona.preguntas
        for texto in (pregunta.pregunta, pregunta.primera_persona)
        if texto
    ]


def _resultado_persona(
    sistema: str,
    texto_pregunta: str,
    pregunta: PreguntaPersona,
    recuperados: list[str],
    persona: str | None = None,
) -> ResultadoEvaluacion:
    texto = " ".join(recuperados).lower()
    return ResultadoEvaluacion(
        sistema=sistema,
        pregunta=texto_pregunta,
        respuesta_esperada=pregunta.esperada,
        acierto=pregunta.esperada.lower() in texto,
        tokens_usados=sum(estimar_tokens(t) for t in recuperados),
        obsoleto=pregunta.obsoleta is not None and pregunta.obsoleta.lower() in texto,
        id_pregunta=f"{persona}: {pregunta.pregunta}" if persona else None,
    )


def evaluar_personas_mmc(
    proveedor: ProveedorEmbeddings,
    k: int = 3,
    ahora: datetime | None = None,
    personas: dict[str, MemoriaEjemplo] | None = None,
    **opciones_motor,
) -> list[ResultadoEvaluacion]:
    """Carga cada persona de ejemplo en su propio motor y le hace sus preguntas.
    `personas` elige el banco (por defecto, las personas de `personas.py`)."""
    ahora = ahora or datetime.now()
    resultados: list[ResultadoEvaluacion] = []
    for persona in (EJEMPLOS if personas is None else personas).values():
        motor = MotorMemoria(proveedor, ruta_db=":memory:", **opciones_motor)
        cargar_memoria_ejemplo(motor, persona, ahora=ahora)
        for texto, pregunta in _formas(persona):
            recuerdos = motor.recordar(texto, k=k, ahora=ahora)
            resultados.append(
                _resultado_persona(
                    "mmc", texto, pregunta, [r.contenido for r in recuerdos], persona.clave
                )
            )
    return resultados


def evaluar_personas_rag(
    proveedor: ProveedorEmbeddings,
    k: int = 3,
    personas: dict[str, MemoriaEjemplo] | None = None,
) -> list[ResultadoEvaluacion]:
    """Lo mismo con el RAG plano: indexa todo lo que se dijo, incluidas las versiones
    viejas de cada dato, porque no sabe que fueron reemplazadas."""
    resultados: list[ResultadoEvaluacion] = []
    for persona in (EJEMPLOS if personas is None else personas).values():
        rag = RAGVectorial(proveedor)
        for entrada in persona.entradas:
            rag.indexar_documento(entrada.contenido)
        for texto, pregunta in _formas(persona):
            resultados.append(
                _resultado_persona(
                    "rag_vectorial", texto, pregunta, rag.recuperar(texto, k=k), persona.clave
                )
            )
    return resultados
