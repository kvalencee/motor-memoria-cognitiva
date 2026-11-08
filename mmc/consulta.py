"""Preparar una pregunta antes de buscar en la memoria.

Los hechos se guardan en tercera persona ("El usuario se llama Ana"), pero quien pregunta
lo hace en primera ("¿cómo me llamo?"). El modelo de embeddings es sensible a la persona
gramatical: "¿cómo me llamo?" se parece más a cualquier episodio escrito en primera
persona ("Terminé de entrenar…") que al hecho que la responde. Por eso, solo para buscar,
la pregunta se pasa a tercera persona y se le quitan los saludos."""

from __future__ import annotations

import re

_SALUDO = re.compile(
    r"^\s*(hola|oye|hey|buenas|buenos d[ií]as|buenas tardes|buenas noches|disculpa|"
    r"una pregunta)\b[\s,.!¡:;-]*",
    re.IGNORECASE,
)

# Primera persona -> tercera, de los verbos más comunes al hablar de uno mismo.
_VERBOS = {
    "soy": "es",
    "estoy": "está",
    "tengo": "tiene",
    "vivo": "vive",
    "trabajo": "trabaja",
    "estudio": "estudia",
    "hago": "hace",
    "voy": "va",
    "vengo": "viene",
    "quiero": "quiere",
    "prefiero": "prefiere",
    "puedo": "puede",
    "debo": "debe",
    "necesito": "necesita",
    "sé": "sabe",
    "conozco": "conoce",
    "salgo": "sale",
    "uso": "usa",
    "tomo": "toma",
    "como": None,  # "como" es casi siempre "cómo" sin acento: no se toca
    "leo": "lee",
    "veo": "ve",
    "juego": "juega",
    "corro": "corre",
    "nado": "nada",
    "manejo": "maneja",
    "toco": "toca",
    "pinto": "pinta",
    "escucho": "escucha",
    "cocino": "cocina",
    "practico": "practica",
    "duermo": "duerme",
    "pienso": "piensa",
    "llamo": "llama",
    "transporto": "transporta",
    "muevo": "mueve",
    "dedico": "dedica",
    "fui": "fue",
    "hice": "hizo",
    "tuve": "tuvo",
    "estuve": "estuvo",
    "dije": "dijo",
    "pude": "pudo",
    "vi": "vio",
    "comí": "comió",
    "viví": "vivió",
    "salí": "salió",
    "conocí": "conoció",
    "compré": "compró",
    "trabajé": "trabajó",
    "estudié": "estudió",
    "terminé": "terminó",
    "empecé": "empezó",
    "llegué": "llegó",
    "gané": "ganó",
}
# Después de estas palabras, "trabajo", "estudio", "uso"… son sustantivos ("mi trabajo").
_DETERMINANTES = {
    "mi",
    "mis",
    "su",
    "sus",
    "tu",
    "tus",
    "el",
    "la",
    "los",
    "las",
    "un",
    "una",
    "del",
    "al",
    "de",
}
_POSESIVOS = {"mi": "su", "mis": "sus", "yo": ""}

_PALABRA = re.compile(r"\w+|\W+", re.UNICODE)


def _conservar_mayuscula(original: str, nueva: str) -> str:
    return nueva[:1].upper() + nueva[1:] if original[:1].isupper() and nueva else nueva


def a_tercera_persona(consulta: str) -> str:
    """ "Hola, ¿cómo me llamo?" -> "¿cómo se llama?"; "¿Dónde vivo?" -> "¿Dónde vive?".

    Cambia los verbos más comunes de primera a tercera persona, "mi"/"mis" por
    "su"/"sus" y "me" por "se" (si va con un verbo propio: "me llamo") o "le" (si va con
    uno ajeno: "me fue", "me gusta"). Lo que no reconoce lo deja igual."""
    texto = _SALUDO.sub("", consulta).strip() or consulta.strip()
    tokens = _PALABRA.findall(texto)
    palabras = [i for i, t in enumerate(tokens) if t[0].isalnum() or t[0] == "_"]
    resultado = list(tokens)
    for n, i in enumerate(palabras):
        palabra = tokens[i].lower()
        anterior = tokens[palabras[n - 1]].lower() if n > 0 else ""
        siguiente = tokens[palabras[n + 1]].lower() if n + 1 < len(palabras) else ""
        if palabra == "me":
            nueva = "se" if _VERBOS.get(siguiente) else "le"
        elif palabra in _POSESIVOS:
            nueva = _POSESIVOS[palabra]
        elif _VERBOS.get(palabra) and anterior not in _DETERMINANTES:
            nueva = _VERBOS[palabra]
        else:
            continue
        resultado[i] = _conservar_mayuscula(tokens[i], nueva)
    return re.sub(r"\s{2,}", " ", "".join(resultado)).strip()
