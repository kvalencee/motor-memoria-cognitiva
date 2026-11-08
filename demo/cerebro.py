"""Lógica del "cerebro sin LLM": una conversación guiada en la que cada pregunta
ya sabe si su respuesta es un hecho o un episodio, y que guarda el análisis
palabra por palabra de lo último que pasó para que la página lo muestre.

Vive en un módulo aparte (y no en la página) para que los objetos guardados en
la sesión de Streamlit conserven su clase entre recargas."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from banco_pruebas.personas import MemoriaEjemplo, cargar_memoria_ejemplo
from mmc.embeddings import DetalleVector, ProveedorEmbeddings
from mmc.modelos import Hecho, Recuerdo, TrazaEscritura, TrazaRecuperacion
from mmc.motor import MotorMemoria
from mmc.palabras import aporte_a_la_coincidencia, palabras_compartidas, peso_de_palabras
from mmc.utilidades import similitud_coseno


@dataclass(frozen=True)
class Pregunta:
    texto: str
    tipo: str
    clave: str | None = None
    etiqueta: str | None = None

    def contenido(self, respuesta: str) -> str:
        """Lo que se guarda: los hechos llevan la etiqueta para que una respuesta
        corta ("Monterrey") conserve de qué trata."""
        return f"{self.etiqueta}: {respuesta}" if self.tipo == "hecho" else respuesta


PREGUNTAS = [
    Pregunta("¿Cómo te llamas?", "hecho", "nombre_usuario", "Nombre"),
    Pregunta("¿Dónde vives?", "hecho", "ciudad_usuario", "Ciudad donde vive"),
    Pregunta("¿Qué hiciste hoy?", "episodio"),
    Pregunta("¿Qué estudias o a qué te dedicas?", "hecho", "trabajo_usuario", "Ocupación"),
    Pregunta("¿Cuál es tu comida favorita?", "hecho", "comida_favorita", "Comida favorita"),
    Pregunta("¿Qué fue lo mejor de tu semana?", "episodio"),
    Pregunta("¿Tienes mascota? ¿Cómo se llama?", "hecho", "mascota_usuario", "Mascota"),
    Pregunta("¿Con quién platicaste hoy y de qué?", "episodio"),
]

# Respuestas de ejemplo en el orden de PREGUNTAS; None salta la pregunta. Al final se
# vuelve a preguntar dónde vive, para que se vea el versionado de un hecho.
EJEMPLO = [
    "Ana",
    "En la Ciudad de México",
    "Fui al cine con mi hermana a ver una película de terror",
    "Estudio ingeniería en inteligencia artificial en ESCOM",
    "Los tacos al pastor",
    "Pasé mi examen de redes neuronales",
    "Una perrita que se llama Luna",
    "Platiqué con mi hermana sobre la película que vimos",
    None,
    "Ahora vivo en Monterrey",
]

ASISTENTE = "assistant"
USUARIO = "user"


@dataclass
class Relacionado:
    recuerdo: Recuerdo
    similitud: float
    compartidas: set[str]


@dataclass
class AnalisisGuardado:
    pregunta: Pregunta
    traza: TrazaEscritura
    detalle: DetalleVector
    pesos: list[tuple[str, float]]
    relacionados: list[Relacionado] = field(default_factory=list)


@dataclass
class AnalisisBusqueda:
    consulta: str
    traza: TrazaRecuperacion
    detalle: DetalleVector
    pesos: list[tuple[str, float]]
    aportes: list[tuple[str, float]]


class Cerebro:
    """Memoria propia más la conversación guiada que la va llenando."""

    def __init__(self, proveedor: ProveedorEmbeddings):
        self.motor = MotorMemoria(proveedor, ruta_db=":memory:")
        self.indice = 0
        self.mensajes: list[tuple[str, str]] = [(ASISTENTE, PREGUNTAS[0].texto)]
        self.ultimo: AnalisisGuardado | AnalisisBusqueda | None = None

    @property
    def pregunta_actual(self) -> Pregunta:
        return PREGUNTAS[self.indice % len(PREGUNTAS)]

    def saltar(self) -> None:
        self.indice += 1
        self.mensajes.append((ASISTENTE, self.pregunta_actual.texto))

    def repetir_pregunta_pendiente(self) -> None:
        """Vuelve a mostrar la pregunta pendiente si se perdió entre búsquedas."""
        pendiente = (ASISTENTE, self.pregunta_actual.texto)
        if self.mensajes[-1] != pendiente:
            self.mensajes.append(pendiente)

    def cargar_ejemplo(self) -> None:
        for respuesta in EJEMPLO:
            if respuesta is None:
                self.saltar()
            else:
                self.responder(respuesta)

    def consolidar(self) -> None:
        """Resume en hechos los episodios que se repiten (sin LLM) y lo cuenta en el chat."""
        resultados = [r for r in self.motor.consolidar() if r.guardado]
        if not resultados:
            aviso = "No encontré grupos de 3 o más episodios parecidos que resumir."
        else:
            lineas = "\n".join(
                f"- `{r.clave}`: {r.contenido} ({len(r.episodios)} episodios)" for r in resultados
            )
            aviso = (
                "Consolidé los episodios que se repiten en estos hechos (los episodios se "
                f"conservan):\n\n{lineas}"
            )
        self.mensajes.append((ASISTENTE, aviso))

    def precargar(self, ejemplo: MemoriaEjemplo) -> None:
        """Carga una memoria de ejemplo grande de golpe, sin pasar por las preguntas."""
        resumen = cargar_memoria_ejemplo(self.motor, ejemplo)
        self.mensajes.append(
            (
                ASISTENTE,
                (
                    f"Cargué la memoria de {ejemplo.nombre}: {resumen.hechos} hechos "
                    f"({resumen.reemplazos} reemplazan a una versión anterior), "
                    f"{resumen.episodios} episodios y {resumen.descartados} descartados por "
                    "repetidos. Cámbiate a «Preguntar» y pregúntame algo, por ejemplo: "
                    "¿dónde vive?, ¿qué hizo con su familia?, ¿qué deporte hace?"
                ),
            )
        )

    def responder(self, respuesta: str) -> AnalisisGuardado:
        pregunta = self.pregunta_actual
        contenido = pregunta.contenido(respuesta)
        traza = self.motor.escribir_con_traza(contenido, tipo=pregunta.tipo, clave=pregunta.clave)

        self.mensajes.append((USUARIO, respuesta))
        self.mensajes.append((ASISTENTE, _aviso(pregunta, traza)))

        proveedor = self.motor.embeddings
        self.ultimo = AnalisisGuardado(
            pregunta=pregunta,
            traza=traza,
            detalle=proveedor.detallar(
                self.motor.texto_a_vectorizar(contenido, pregunta.tipo, pregunta.clave)
            ),
            pesos=peso_de_palabras(proveedor, contenido),
            relacionados=self._mas_parecidos(traza.embedding, contenido, traza.resultado.id),
        )
        self.saltar()
        return self.ultimo

    def buscar(self, consulta: str, k: int = 3) -> AnalisisBusqueda:
        traza = self.motor.recordar_con_traza(consulta, k=k)
        seleccionados = traza.seleccionados

        self.mensajes.append((USUARIO, consulta))
        if seleccionados:
            lineas = "\n".join(f"- {r.contenido}" for r in seleccionados)
            self.mensajes.append((ASISTENTE, f"Esto es lo que recuerdo:\n\n{lineas}"))
        else:
            self.mensajes.append((ASISTENTE, "Todavía no tengo nada guardado."))

        proveedor = self.motor.embeddings
        self.ultimo = AnalisisBusqueda(
            consulta=consulta,
            traza=traza,
            detalle=proveedor.detallar(consulta, consulta=True),
            pesos=peso_de_palabras(proveedor, consulta, consulta=True),
            aportes=(
                aporte_a_la_coincidencia(proveedor, consulta, seleccionados[0].contenido)
                if seleccionados
                else []
            ),
        )
        return self.ultimo

    def _mas_parecidos(
        self, vector: list[float], texto: str, excluir: str | None, n: int = 3
    ) -> list[Relacionado]:
        objetivo = np.asarray(vector, dtype=np.float32)
        recuerdos: list[Recuerdo] = [
            *self.motor.semantica.vigentes(),
            *self.motor.episodica.todos(),
        ]
        parecidos = [
            Relacionado(
                recuerdo=r,
                similitud=similitud_coseno(objetivo, np.asarray(r.embedding, dtype=np.float32)),
                compartidas=palabras_compartidas(texto, r.contenido),
            )
            for r in recuerdos
            if r.id != excluir and r.embedding is not None
        ]
        return sorted(parecidos, key=lambda p: p.similitud, reverse=True)[:n]


@dataclass
class PuntoDelMapa:
    x: float
    y: float
    texto: str
    tipo: str  # "hecho", "superado", "episodio" o "consulta"
    id: str | None


def mapa_de_significado(
    motor: MotorMemoria, consulta: tuple[str, np.ndarray] | None = None
) -> list[PuntoDelMapa]:
    """Proyecta todos los recuerdos (y la consulta, si hay) de 384 dimensiones a 2
    con PCA: los dos ejes que más varianza conservan. Sirve para ver qué quedó
    cerca de qué; las distancias en 2D son aproximadas."""
    recuerdos: list[tuple[Recuerdo, str]] = [
        *((h, "hecho") for h in motor.semantica.vigentes()),
        *((h, "superado") for h in motor.semantica.superados()),
        *((e, "episodio") for e in motor.episodica.todos()),
    ]
    recuerdos = [(r, t) for r, t in recuerdos if r.embedding is not None]
    vectores = [np.asarray(r.embedding, dtype=np.float32) for r, _ in recuerdos]
    if consulta is not None:
        vectores.append(np.asarray(consulta[1], dtype=np.float32))
    if len(vectores) < 2:
        return []

    matriz = np.vstack(vectores)
    centrada = matriz - matriz.mean(axis=0)
    _, _, componentes = np.linalg.svd(centrada, full_matrices=False)
    plano = centrada @ componentes[:2].T

    puntos = [
        PuntoDelMapa(float(x), float(y), r.contenido, tipo, r.id)
        for (r, tipo), (x, y) in zip(recuerdos, plano)
    ]
    if consulta is not None:
        x, y = plano[-1]
        puntos.append(PuntoDelMapa(float(x), float(y), consulta[0], "consulta", None))
    return puntos


def id_de_nodo(recuerdo: Recuerdo) -> str:
    """El id con que el grafo de memoria nombra a este recuerdo."""
    return f"hecho:{recuerdo.id}" if isinstance(recuerdo, Hecho) else f"episodio:{recuerdo.id}"


def _aviso(pregunta: Pregunta, traza: TrazaEscritura) -> str:
    if not traza.resultado.guardado:
        return "No lo guardé: se parece demasiado a algo que ya me habías contado."
    if pregunta.tipo == "episodio":
        return "Guardado como episodio."
    aviso = f"Guardado como hecho `{pregunta.clave}`."
    if traza.version_anterior:
        aviso += f" Reemplaza a «{traza.version_anterior.contenido}»."
    return aviso
