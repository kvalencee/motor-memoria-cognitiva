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


# --- Muchos recuerdos variados, para medir disco y tiempo (banco_pruebas/rendimiento.py) ---
# Cada episodio se arma combinando una acción, un lugar, una compañía, un momento y un
# remate: hay millones de combinaciones, así que 50 000 episodios salen sin repetirse.

_ACCIONES = [
    "fue al cine a ver una película de terror",
    "cocinó enchiladas verdes",
    "corrió cinco kilómetros",
    "terminó un reporte del trabajo",
    "llamó por teléfono a su mamá",
    "compró un regalo para su sobrino",
    "leyó un capítulo de una novela policiaca",
    "arregló la cadena de su bicicleta",
    "estudió para el examen de cálculo",
    "fue al dentista por una limpieza",
    "vio un partido de fútbol",
    "practicó guitarra",
    "salió a pasear a su perro",
    "probó un restaurante de comida coreana",
    "fue al súper por despensa",
    "limpió su cuarto",
    "tuvo una junta larga con su equipo",
    "visitó un museo de arte moderno",
    "nadó en la alberca del deportivo",
    "jugó videojuegos",
    "escribió en su diario",
    "presentó un proyecto de la escuela",
    "fue a una fiesta de cumpleaños",
    "tomó un curso en línea de Python",
    "cambió las llantas del coche",
    "plantó unas suculentas",
    "fue al gimnasio a hacer pierna",
    "preparó pan de plátano",
    "pagó la renta del departamento",
    "se cortó el cabello",
    "fue a un concierto de rock",
    "hizo yoga",
    "revisó su presupuesto del mes",
    "tomó un café con un compañero",
    "vio una serie documental",
    "ayudó a su hermano con la mudanza",
    "fue a correr al bosque",
    "armó un rompecabezas",
    "aprendió una receta nueva",
    "hizo una videollamada con sus primos",
]
_LUGARES = [
    "en casa",
    "en la oficina",
    "en el centro",
    "en Coyoacán",
    "en el parque",
    "cerca de la universidad",
    "en la casa de sus papás",
    "en un café de la Roma",
    "en el deportivo",
    "en Polanco",
    "en un centro comercial",
    "en el barrio",
    "en Xochimilco",
    "en la biblioteca",
    "en Monterrey",
    "en Guadalajara",
    "en Puebla",
    "en Querétaro",
    "en la playa",
    "en un pueblo mágico",
    "en el metro",
    "en el coche",
    "en el laboratorio",
    "en la terraza",
    "en un hotel",
]
_COMPANIAS = [
    "solo",
    "con su hermana",
    "con su pareja",
    "con unos amigos de la universidad",
    "con sus compañeros de trabajo",
    "con su mamá",
    "con su papá",
    "con su mejor amigo",
    "con sus primos",
    "con su jefa",
    "con su vecino",
    "con su equipo de fútbol",
    "con una amiga de la prepa",
    "con sus sobrinos",
    "con su abuela",
]
_MOMENTOS = [
    "por la mañana",
    "en la tarde",
    "en la noche",
    "después de comer",
    "antes de desayunar",
    "el fin de semana",
    "en su día libre",
    "a la hora de la comida",
    "de madrugada",
    "al salir del trabajo",
    "entre semana",
    "en vacaciones",
]
_REMATES = [
    ".",
    " y dijo que le gustó mucho.",
    " pero terminó muy cansado.",
    " y quiere repetirlo pronto.",
    " y comentó que fue aburrido.",
    " aunque llovió bastante.",
    " y se le hizo tarde.",
    " y lo disfrutó.",
    " pero se le olvidó tomar fotos.",
    " y gastó más de lo planeado.",
    " y se sintió con mucha energía.",
    " y lo contó con mucho detalle.",
    " pero no le salió como esperaba.",
    " y lo recomendó.",
    " y se rió mucho.",
]

# Hechos con versiones: atributos del usuario y de gente cercana. Cada versión nueva de
# una misma clave reemplaza a la anterior en MMC (en el RAG, solo se agrega).
_ATRIBUTOS_PERSONA = [
    (
        "ciudad",
        "{sujeto} vive en {valor}",
        ["CDMX", "Monterrey", "Guadalajara", "Puebla", "Tijuana", "Mérida", "Querétaro", "León"],
    ),
    (
        "trabajo",
        "{sujeto} trabaja como {valor}",
        [
            "ingeniero de software",
            "diseñador",
            "contador",
            "doctor",
            "maestro",
            "abogado",
            "chef",
            "enfermero",
        ],
    ),
    (
        "mascota",
        "{sujeto} tiene un {valor} de mascota",
        ["perro", "gato", "conejo", "hámster", "loro", "pez"],
    ),
    (
        "deporte",
        "{sujeto} practica {valor}",
        ["natación", "fútbol", "ciclismo", "yoga", "box", "tenis", "atletismo"],
    ),
    (
        "comida_favorita",
        "La comida favorita de {objeto} es {valor}",
        ["el pozole", "los tacos al pastor", "el sushi", "la pizza", "los chilaquiles", "el mole"],
    ),
    (
        "telefono",
        "{sujeto} usa un teléfono {valor}",
        ["Android", "iPhone", "Motorola", "Samsung", "Xiaomi"],
    ),
]
_PERSONAS = [
    ("usuario", "El usuario", "el usuario"),
    ("hermana", "La hermana del usuario", "la hermana del usuario"),
    ("hermano", "El hermano del usuario", "el hermano del usuario"),
    ("mama", "La mamá del usuario", "la mamá del usuario"),
    ("papa", "El papá del usuario", "el papá del usuario"),
    ("pareja", "La pareja del usuario", "la pareja del usuario"),
    ("mejor_amigo", "El mejor amigo del usuario", "el mejor amigo del usuario"),
    ("jefa", "La jefa del usuario", "la jefa del usuario"),
    ("vecino", "El vecino del usuario", "el vecino del usuario"),
    ("prima", "La prima del usuario", "la prima del usuario"),
]


def _nuevo_episodio(rng: random.Random) -> str:
    return (
        f"El usuario {rng.choice(_ACCIONES)} {rng.choice(_LUGARES)} {rng.choice(_COMPANIAS)} "
        f"{rng.choice(_MOMENTOS)}{rng.choice(_REMATES)}"
    )


def generar_recuerdos(
    n: int, semilla: int = 42, dias: int = 180, proporcion_hechos: float = 0.1
) -> list[EventoEscenario]:
    """`n` recuerdos sintéticos repartidos parejo en `dias` días: episodios sin repetir y
    hechos que cambian con el tiempo (cada hecho nuevo de una clave trae un valor distinto
    al vigente). Reproducible: la misma semilla da la misma lista, y los textos de un `n`
    chico son el principio de los de un `n` más grande (los días sí se reparten según `n`)."""
    rng = random.Random(semilla)
    vistos: set[str] = set()
    vigentes: dict[str, str] = {}
    recuerdos: list[EventoEscenario] = []
    for i in range(n):
        dia = 1 + i * dias // n
        if rng.random() < proporcion_hechos:
            atributo, plantilla, valores = rng.choice(_ATRIBUTOS_PERSONA)
            persona, sujeto, objeto = rng.choice(_PERSONAS)
            clave = f"{atributo}_{persona}"
            valor = rng.choice([v for v in valores if v != vigentes.get(clave)])
            vigentes[clave] = valor
            texto = plantilla.format(sujeto=sujeto, objeto=objeto, valor=valor)
            recuerdos.append(EventoEscenario(dia=dia, texto=texto, tipo="hecho", clave=clave))
            continue
        texto = _nuevo_episodio(rng)
        while texto in vistos:
            texto = _nuevo_episodio(rng)
        vistos.add(texto)
        recuerdos.append(EventoEscenario(dia=dia, texto=texto, tipo="episodio"))
    return recuerdos
