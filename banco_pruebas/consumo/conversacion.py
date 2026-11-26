"""Conversaciones largas y reproducibles para medir tokens por turno.

Se parte de una persona de `banco_pruebas.personas` (sus hechos y episodios en orden
cronológico, y sus preguntas) y se intercalan preguntas y plática. Cuando se acaban las
entradas de la persona, se siguen inventando datos nuevos, cambios de datos que ya dio y
episodios a partir de plantillas, para llegar a 500 turnos o más.

Cada turno trae lo que el clasificador "debería" detectar (las memorias ya etiquetadas),
para no necesitar un LLM real: un LLM falso las devuelve tal cual."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from banco_pruebas.generador import ATRIBUTOS, RUIDO
from banco_pruebas.personas import EJEMPLOS, MemoriaEjemplo

INICIO = datetime(2024, 1, 1, 9, 0)
HORAS_ENTRE_TURNOS = 8

# Proporción de cada tipo de turno: contar algo (hecho o episodio), preguntar, platicar.
PROB_CONTAR = 0.5
PROB_PREGUNTAR = 0.3
# Al inventar algo que contar: qué parte son hechos (nuevos o cambios); el resto, episodios.
PROB_HECHO_SINTETICO = 0.3

UTILIDAD_EPISODIO = 0.8
UTILIDAD_RUIDO = 0.1

# Atributos que una persona puede ir contando en una conversación larga, además de los
# suyos. Sirven para que el perfil crezca (y se vea qué pasa al pasar de 30 hechos) y para
# que haya cambios de datos a lo largo de toda la conversación.
ATRIBUTOS_EXTRA: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("libro_favorito", "El libro favorito del usuario es {}", ("Cien años de soledad", "Dune")),
    ("serie_favorita", "La serie favorita del usuario es {}", ("Dark", "The Office", "Succession")),
    ("pelicula_favorita", "La película favorita del usuario es {}", ("Coco", "Amélie", "Alien")),
    ("bebida_favorita", "La bebida favorita del usuario es el {}", ("café de olla", "té verde")),
    ("instrumento_usuario", "El usuario está aprendiendo a tocar {}", ("piano", "bajo", "ukulele")),
    ("idioma_aprendiendo", "El usuario está aprendiendo {}", ("francés", "japonés", "alemán")),
    ("videojuego_favorito", "El videojuego favorito del usuario es {}", ("Zelda", "Hades")),
    ("banda_favorita", "La banda favorita del usuario es {}", ("Café Tacvba", "Radiohead")),
    ("transporte_usuario", "El usuario se mueve en {}", ("metro", "bicicleta", "auto", "camión")),
    ("horario_usuario", "El usuario prefiere trabajar {}", ("de mañana", "de noche")),
    ("sistema_operativo", "El usuario usa {} en su computadora", ("Linux", "macOS", "Windows")),
    ("podcast_favorito", "El podcast favorito del usuario es {}", ("Radio Ambulante", "Lex")),
    ("platillo_cocina", "El platillo que mejor cocina el usuario es {}", ("pozole", "lasaña")),
    ("destino_soñado", "El usuario quiere viajar a {}", ("Japón", "Islandia", "Perú")),
    ("alergia_usuario", "El usuario es alérgico a {}", ("los cacahuates", "el polen")),
    ("red_social", "La red social que más usa el usuario es {}", ("Instagram", "X", "TikTok")),
    ("hermanos_usuario", "El usuario tiene {}", ("un hermano", "dos hermanas", "tres hermanos")),
    ("telefono_usuario", "El celular del usuario es un {}", ("Pixel", "iPhone", "Motorola")),
    ("horas_sueno", "El usuario duerme {} horas por noche", ("seis", "siete", "ocho")),
    ("signo_usuario", "El signo zodiacal del usuario es {}", ("Piscis", "Leo", "Tauro")),
)

_LUGARES = (
    "el parque",
    "el mercado",
    "la biblioteca",
    "un café nuevo",
    "casa de mis papás",
    "el gimnasio",
    "una librería",
    "el centro",
    "un museo",
    "la playa",
    "un restaurante japonés",
    "la oficina",
)
_COMPANIAS = ("un amigo", "mi hermana", "mi pareja", "unos compañeros", "mi mamá", "nadie")
_ACCIONES = (
    "platicamos de mis planes",
    "terminé un pendiente que traía desde hace semanas",
    "me encontré a alguien de la escuela",
    "probé algo que nunca había comido",
    "se me olvidó la cartera",
    "tomé muchas fotos",
    "me llegó una buena noticia del trabajo",
    "hubo un problema con el pago",
    "aprendí algo nuevo",
    "me puse a leer un buen rato",
)
_DIAS = ("Hoy", "Ayer", "Esta mañana", "El fin de semana", "Anoche", "El lunes")

PLATICA = (
    "Hola, ¿cómo estás?",
    "Gracias, eso me sirve.",
    "Jaja, qué bueno.",
    "Oye, ¿me ayudas a ordenar mis ideas?",
    "Ok, sigo con lo mío.",
    "Buenas noches, ya me voy a dormir.",
    "¿Qué opinas?",
    "No sé qué hacer hoy.",
)


@dataclass
class TurnoGuion:
    """Un mensaje del usuario y las memorias que contiene (lo que devolvería el
    clasificador): dicts con tipo, contenido y clave o utilidad."""

    numero: int  # desde 1
    mensaje: str
    ahora: datetime
    tipo: str  # "hecho" | "episodio" | "pregunta" | "platica"
    memorias: list[dict] = field(default_factory=list)


def _mensaje_de_hecho(contenido: str) -> str:
    # Los hechos de las personas están en tercera persona; el mensaje del usuario se arma
    # alrededor del mismo texto. La longitud (lo que importa para contar tokens) es parecida.
    return f"Te cuento algo de mí: {contenido}."


def _hecho(clave: str, contenido: str) -> dict:
    return {"tipo": "hecho", "clave": clave, "contenido": contenido}


def _episodio(contenido: str, utilidad: float = UTILIDAD_EPISODIO) -> dict:
    return {"tipo": "episodio", "contenido": contenido, "utilidad": utilidad}


class _Inventor:
    """Datos, cambios y episodios nuevos cuando ya no quedan entradas de la persona."""

    def __init__(self, rng: random.Random):
        self._rng = rng
        self._atributos = [
            (a["clave"], a["plantilla"].rstrip(".").replace("{valor}", "{}"), tuple(a["valores"]))
            for a in ATRIBUTOS
        ] + list(ATRIBUTOS_EXTRA)
        self._pendientes = list(range(len(self._atributos)))
        self._rng.shuffle(self._pendientes)
        self.contados: list[int] = []
        self._episodios_usados: set[str] = set()

    def hecho(self) -> tuple[str, str, int]:
        """(clave, contenido, índice del atributo): uno nuevo si queda, si no un cambio."""
        if self._pendientes:
            indice = self._pendientes.pop()
            self.contados.append(indice)
        else:
            indice = self._rng.choice(self.contados)
        clave, plantilla, valores = self._atributos[indice]
        return clave, plantilla.format(self._rng.choice(valores)), indice

    def pregunta(self, indice: int) -> str:
        clave = self._atributos[indice][0]
        return f"¿Te acuerdas de mi {clave.removesuffix('_usuario').replace('_', ' ')}?"

    def episodio(self) -> str:
        for _ in range(20):
            texto = (
                f"{self._rng.choice(_DIAS)} fui a {self._rng.choice(_LUGARES)} con "
                f"{self._rng.choice(_COMPANIAS)} y {self._rng.choice(_ACCIONES)}"
            )
            if texto not in self._episodios_usados:
                break
        self._episodios_usados.add(texto)
        return texto


def generar_conversacion(
    persona: MemoriaEjemplo | str, turnos: int, semilla: int = 7
) -> list[TurnoGuion]:
    """Guion de `turnos` mensajes del usuario. Determinista: la misma persona, número de
    turnos y semilla dan siempre lo mismo, y el guion de N turnos es el principio del de
    M > N turnos (así una sola conversación de 500 sirve para medir 50 y 200)."""
    if isinstance(persona, str):
        persona = EJEMPLOS[persona]
    rng = random.Random(f"{persona.clave}-{semilla}")
    entradas = sorted(enumerate(persona.entradas), key=lambda p: (-p[1].dias_atras, p[0]))
    pendientes = [entrada for _, entrada in entradas]
    preguntas = [p.primera_persona or p.pregunta for p in persona.preguntas]
    inventor = _Inventor(rng)

    guion: list[TurnoGuion] = []
    for numero in range(1, turnos + 1):
        ahora = INICIO + timedelta(hours=HORAS_ENTRE_TURNOS * (numero - 1))
        azar = rng.random()
        if azar < PROB_CONTAR:
            if pendientes:
                entrada = pendientes.pop(0)
                if entrada.tipo == "hecho":
                    turno = TurnoGuion(
                        numero,
                        _mensaje_de_hecho(entrada.contenido),
                        ahora,
                        "hecho",
                        [_hecho(entrada.clave, entrada.contenido)],
                    )
                else:
                    turno = TurnoGuion(
                        numero, entrada.contenido, ahora, "episodio", [_episodio(entrada.contenido)]
                    )
            elif rng.random() < PROB_HECHO_SINTETICO:
                clave, contenido, indice = inventor.hecho()
                preguntas.append(inventor.pregunta(indice))
                turno = TurnoGuion(
                    numero, _mensaje_de_hecho(contenido), ahora, "hecho", [_hecho(clave, contenido)]
                )
            else:
                texto = inventor.episodio()
                turno = TurnoGuion(numero, texto, ahora, "episodio", [_episodio(texto)])
        elif azar < PROB_CONTAR + PROB_PREGUNTAR:
            turno = TurnoGuion(numero, rng.choice(preguntas), ahora, "pregunta")
        elif rng.random() < 0.5:
            turno = TurnoGuion(numero, rng.choice(PLATICA), ahora, "platica")
        else:
            # Plática con algo de contenido: el clasificador la marca como poco útil.
            ruido = rng.choice(RUIDO)
            turno = TurnoGuion(
                numero, ruido, ahora, "platica", [_episodio(ruido, utilidad=UTILIDAD_RUIDO)]
            )
        guion.append(turno)
    return guion
