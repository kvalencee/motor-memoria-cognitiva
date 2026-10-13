from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from banco_pruebas.generador import Escenario
from baselines.rag_vectorial import RAGVectorial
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
