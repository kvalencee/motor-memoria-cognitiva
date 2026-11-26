from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from mmc.controlador.clasificador import clasificar_mensaje
from mmc.llm import ClienteLLM, ErrorLLM
from mmc.modelos import Hecho, Recuerdo, ResultadoEscritura, TrazaRecuperacion
from mmc.motor import MotorMemoria

_SISTEMA = """Eres un asistente conversacional con memoria a largo plazo. En cada turno \
recibes los datos vigentes del usuario y los recuerdos relevantes a su mensaje. Úsalos con \
naturalidad cuando ayuden a responder. Lo que digas del usuario tiene que salir de esos \
datos, de esos recuerdos o de la conversación: no agregues detalles que no estén ahí \
(lugares, nombres, motivos, fechas). Si te falta un dato, dilo. Responde en español, breve."""

MAX_TURNOS_HISTORIAL_DEFECTO = 6
# Los hechos vigentes son pocos y cortos (las personas de ejemplo tienen 14 a 16, ~200
# tokens), así que van siempre: una pregunta que junta varios temas ("¿cómo me llamo y
# dónde vivo?") puede dejar uno de ellos fuera de los k recuerdos más parecidos.
MAX_HECHOS_PERFIL_DEFECTO = 30


@dataclass
class EventoMemoria:
    """Lo que el agente decidió hacer con una memoria detectada en el mensaje."""

    tipo: str
    contenido: str
    resultado: ResultadoEscritura
    clave: str | None = None
    reemplaza: str | None = None


class ErrorTurno(ErrorLLM):
    """El LLM falló después de escribir en memoria. `eventos` dice qué alcanzó a
    guardarse, para que la interfaz pueda mostrarlo aunque no haya respuesta."""

    def __init__(self, causa: ErrorLLM, eventos: list[EventoMemoria]):
        super().__init__(str(causa))
        self.eventos = eventos


@dataclass
class Turno:
    respuesta: str
    eventos: list[EventoMemoria] = field(default_factory=list)
    recuerdos: list[Recuerdo] = field(default_factory=list)
    traza: TrazaRecuperacion | None = None
    perfil: list[Hecho] = field(default_factory=list)  # hechos vigentes que siempre recibe


def _mismo_texto(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def formatear_recuerdo(recuerdo: Recuerdo) -> str:
    """Cómo se le presenta un recuerdo al LLM dentro del contexto."""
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
        max_hechos_perfil: int = MAX_HECHOS_PERFIL_DEFECTO,
    ):
        self.motor = motor
        self.llm = llm
        self.max_turnos_historial = max_turnos_historial
        self.max_hechos_perfil = max_hechos_perfil
        self.historial: list[tuple[str, str]] = []

    def conversar(self, mensaje: str, ahora: datetime | None = None) -> Turno:
        ahora = ahora or datetime.now()

        eventos = self._memorizar(mensaje, ahora)
        traza = self.motor.recordar_con_traza(mensaje, ahora=ahora)
        recuerdos = traza.seleccionados
        perfil = self.perfil()
        try:
            respuesta = self.llm.generar(
                self._prompt_respuesta(mensaje, recuerdos, perfil), sistema=_SISTEMA
            )
        except ErrorLLM as error:
            raise ErrorTurno(error, eventos) from error

        self.historial.append((mensaje, respuesta))
        return Turno(
            respuesta=respuesta, eventos=eventos, recuerdos=recuerdos, traza=traza, perfil=perfil
        )

    def perfil(self) -> list[Hecho]:
        """Los hechos vigentes que van siempre en el contexto; si son más que
        `max_hechos_perfil`, los más recientes. Solo la versión vigente de cada clave."""
        vigentes = self.motor.semantica.vigentes()
        if len(vigentes) <= self.max_hechos_perfil:
            return vigentes
        recientes = sorted(vigentes, key=lambda h: h.fecha, reverse=True)
        return sorted(recientes[: self.max_hechos_perfil], key=lambda h: h.clave)

    def _memorizar(self, mensaje: str, ahora: datetime) -> list[EventoMemoria]:
        vigentes = {h.clave: h for h in self.motor.semantica.vigentes()}
        eventos: list[EventoMemoria] = []
        contenidos = {clave: h.contenido for clave, h in vigentes.items()}
        for memoria in clasificar_mensaje(self.llm, mensaje, contenidos):
            actual = vigentes.get(memoria.clave) if memoria.clave else None
            if actual is not None and _mismo_texto(actual.contenido, memoria.contenido):
                # Repetir un dato no crea otra versión (p. ej. al reintentar un mensaje).
                resultado = ResultadoEscritura(
                    guardado=False, id=actual.id, saliencia=None, motivo="ya estaba en memoria"
                )
            else:
                resultado = self.motor.escribir(
                    memoria.contenido,
                    tipo=memoria.tipo,
                    clave=memoria.clave,
                    fecha=ahora,
                    utilidad=memoria.utilidad,
                )
            eventos.append(
                EventoMemoria(
                    tipo=memoria.tipo,
                    contenido=memoria.contenido,
                    resultado=resultado,
                    clave=memoria.clave,
                    reemplaza=contenidos.get(memoria.clave) if memoria.clave else None,
                )
            )
            if memoria.clave and resultado.guardado:
                contenidos[memoria.clave] = memoria.contenido
                vigentes[memoria.clave] = self.motor.semantica.obtener(resultado.id)
        return eventos

    def _prompt_respuesta(
        self, mensaje: str, recuerdos: list[Recuerdo], perfil: list[Hecho] | None = None
    ) -> str:
        perfil = perfil or []
        en_perfil = {h.id for h in perfil}
        datos = "\n".join(formatear_recuerdo(h) for h in perfil) or "(ninguno)"
        memoria = (
            "\n".join(formatear_recuerdo(r) for r in recuerdos if r.id not in en_perfil)
            or "(ninguno más)"
        )
        recientes = self.historial[-self.max_turnos_historial :]
        conversacion = (
            "\n".join(f"Usuario: {u}\nAsistente: {a}" for u, a in recientes) or "(inicio)"
        )
        return (
            f"Datos vigentes del usuario:\n{datos}\n\n"
            f"Recuerdos relevantes a este mensaje:\n{memoria}\n\n"
            f"Conversación reciente:\n{conversacion}\n\n"
            f"Usuario: {mensaje}"
        )
