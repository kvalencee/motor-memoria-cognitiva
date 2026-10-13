from __future__ import annotations

import random
from dataclasses import dataclass, field

ATRIBUTOS = [
    {
        "clave": "ciudad_usuario",
        "plantilla": "El usuario vive en {valor}.",
        "valores": ["CDMX", "Monterrey", "Guadalajara", "Puebla", "Tijuana", "Mérida"],
        "pregunta": "¿En qué ciudad vive el usuario?",
    },
    {
        "clave": "trabajo_usuario",
        "plantilla": "El usuario trabaja como {valor}.",
        "valores": ["ingeniero de software", "diseñador gráfico", "contador", "doctor", "maestro"],
        "pregunta": "¿En qué trabaja el usuario?",
    },
    {
        "clave": "mascota_usuario",
        "plantilla": "El usuario tiene un {valor} de mascota.",
        "valores": ["perro", "gato", "conejo", "hámster", "loro"],
        "pregunta": "¿Qué mascota tiene el usuario?",
    },
    {
        "clave": "color_favorito",
        "plantilla": "El color favorito del usuario es el {valor}.",
        "valores": ["azul", "rojo", "verde", "morado", "negro"],
        "pregunta": "¿Cuál es el color favorito del usuario?",
    },
    {
        "clave": "equipo_favorito",
        "plantilla": "El equipo favorito del usuario es el {valor}.",
        "valores": ["América", "Chivas", "Pumas", "Cruz Azul", "Tigres"],
        "pregunta": "¿Cuál es el equipo favorito del usuario?",
    },
]

RUIDO = [
    "Hoy está nublado.",
    "El usuario comentó que le gustó el almuerzo.",
    "Se habló del clima de esta semana.",
    "El usuario mencionó que vio una película anoche.",
    "Platicaron sobre un partido de fútbol reciente.",
    "El usuario preguntó la hora.",
    "Se mencionó una noticia sin importancia.",
]


@dataclass
class EventoEscenario:
    dia: int
    texto: str
    tipo: str  # "episodio" | "hecho"
    clave: str | None = None


@dataclass
class PreguntaEscenario:
    dia_pregunta: int
    pregunta: str
    clave: str
    respuesta_esperada: str


@dataclass
class Escenario:
    eventos: list[EventoEscenario] = field(default_factory=list)
    preguntas: list[PreguntaEscenario] = field(default_factory=list)


def generar_escenario(
    semilla: int = 42,
    dias: int = 30,
    num_claves: int = 5,
    cambios_por_clave: int = 3,
    eventos_ruido_por_dia: int = 2,
) -> Escenario:
    """Genera un escenario reproducible: hechos que cambian con el tiempo + ruido.

    Toda la aleatoriedad pasa por un random.Random(semilla) propio (nunca el
    módulo random global), así la misma semilla siempre produce el mismo
    escenario, byte a byte.
    """
    rng = random.Random(semilla)
    escenario = Escenario()

    atributos = ATRIBUTOS[:num_claves]

    for atributo in atributos:
        n_cambios = min(cambios_por_clave, len(atributo["valores"]), dias)
        dias_cambio = sorted(rng.sample(range(1, dias + 1), k=n_cambios))
        valores_elegidos = rng.sample(atributo["valores"], k=n_cambios)

        for dia, valor in zip(dias_cambio, valores_elegidos):
            escenario.eventos.append(
                EventoEscenario(
                    dia=dia,
                    texto=atributo["plantilla"].format(valor=valor),
                    tipo="hecho",
                    clave=atributo["clave"],
                )
            )

        for i, (dia_cambio, valor) in enumerate(zip(dias_cambio, valores_elegidos)):
            limite_superior = dias_cambio[i + 1] - 1 if i + 1 < len(dias_cambio) else dias
            if limite_superior < dia_cambio:
                continue
            dia_pregunta = rng.randint(dia_cambio, limite_superior)
            escenario.preguntas.append(
                PreguntaEscenario(
                    dia_pregunta=dia_pregunta,
                    pregunta=atributo["pregunta"],
                    clave=atributo["clave"],
                    respuesta_esperada=valor,
                )
            )

    for dia in range(1, dias + 1):
        for _ in range(eventos_ruido_por_dia):
            texto = rng.choice(RUIDO)
            escenario.eventos.append(EventoEscenario(dia=dia, texto=texto, tipo="episodio"))

    escenario.eventos.sort(key=lambda e: e.dia)
    escenario.preguntas.sort(key=lambda p: p.dia_pregunta)
    return escenario
