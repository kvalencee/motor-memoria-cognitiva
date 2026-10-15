from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from mmc.controlador.clasificador import clasificar_mensaje
from mmc.llm import ClienteLLM
from mmc.modelos import Hecho, Recuerdo, ResultadoEscritura, TrazaRecuperacion
from mmc.motor import MotorMemoria

_SISTEMA = """Eres un asistente conversacional con memoria a largo plazo. En cada turno \
recibes los recuerdos relevantes que tienes del usuario. Úsalos con naturalidad cuando \
ayuden a responder; si no sabes algo, dilo en vez de inventarlo. Responde en español, breve."""

MAX_TURNOS_HISTORIAL_DEFECTO = 6


@dataclass
class EventoMemoria:
    """Lo que el agente decidió hacer con una memoria detectada en el mensaje."""

    tipo: str
    contenido: str
    resultado: ResultadoEscritura
    clave: str | None = None
    reemplaza: str | None = None


@dataclass
class Turno:
    respuesta: str
    eventos: list[EventoMemoria] = field(default_factory=list)
    recuerdos: list[Recuerdo] = field(default_factory=list)
    traza: TrazaRecuperacion | None = None


def _formatear_recuerdo(recuerdo: Recuerdo) -> str:
    if isinstance(recuerdo, Hecho):
        return f"- [hecho] {recuerdo.clave}: {recuerdo.contenido}"
    return f"- [episodio, {recuerdo.fecha.date()}] {recuerdo.contenido}"


class Agente:
    """Agente conversacional sobre MotorMemoria: en cada mensaje clasifica qué
    guardar (hechos y episodios), lo escribe, recuerda lo relevante y responde."""

    def __init__(
        self,
        motor: MotorMemoria,
        llm: ClienteLLM,
        max_turnos_historial: int = MAX_TURNOS_HISTORIAL_DEFECTO,
    ):
        self.motor = motor
        self.llm = llm
        self.max_turnos_historial = max_turnos_historial
        self.historial: list[tuple[str, str]] = []

    def conversar(self, mensaje: str, ahora: datetime | None = None) -> Turno:
        ahora = ahora or datetime.now()

        eventos = self._memorizar(mensaje, ahora)
        traza = self.motor.recordar_con_traza(mensaje, ahora=ahora)
        recuerdos = traza.seleccionados
        respuesta = self.llm.generar(self._prompt_respuesta(mensaje, recuerdos), sistema=_SISTEMA)

        self.historial.append((mensaje, respuesta))
        return Turno(respuesta=respuesta, eventos=eventos, recuerdos=recuerdos, traza=traza)

    def _memorizar(self, mensaje: str, ahora: datetime) -> list[EventoMemoria]:
        vigentes = {
            clave: self.motor.semantica.obtener_vigente(clave).contenido
            for clave in self.motor.semantica.claves()
        }
        eventos: list[EventoMemoria] = []
        for memoria in clasificar_mensaje(self.llm, mensaje, vigentes):
            resultado = self.motor.escribir(
                memoria.contenido, tipo=memoria.tipo, clave=memoria.clave, fecha=ahora
            )
            eventos.append(
                EventoMemoria(
                    tipo=memoria.tipo,
                    contenido=memoria.contenido,
                    resultado=resultado,
                    clave=memoria.clave,
                    reemplaza=vigentes.get(memoria.clave) if memoria.clave else None,
                )
            )
            if memoria.clave:
                vigentes[memoria.clave] = memoria.contenido
        return eventos

    def _prompt_respuesta(self, mensaje: str, recuerdos: list[Recuerdo]) -> str:
        memoria = "\n".join(_formatear_recuerdo(r) for r in recuerdos) or "(sin recuerdos)"
        recientes = self.historial[-self.max_turnos_historial :]
        conversacion = (
            "\n".join(f"Usuario: {u}\nAsistente: {a}" for u, a in recientes) or "(inicio)"
        )
        return (
            f"Recuerdos relevantes:\n{memoria}\n\n"
            f"Conversación reciente:\n{conversacion}\n\n"
            f"Usuario: {mensaje}"
        )
