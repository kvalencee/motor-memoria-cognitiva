"""Catálogo de claves para los hechos más comunes. El versionado solo funciona si un
mismo atributo llega siempre con la misma clave, y un LLM puede nombrarlo distinto cada
vez ("ciudad_usuario", "ciudad_residencia", "ubicacion"…). Aquí se traduce cualquier
sinónimo conocido a una sola clave."""

from __future__ import annotations

import re
import unicodedata

CLAVES_COMUNES: dict[str, tuple[str, ...]] = {
    "nombre_usuario": ("nombre", "nombre_completo", "como_se_llama"),
    "edad_usuario": ("edad", "anos_usuario"),
    "cumpleanos_usuario": ("cumpleanos", "fecha_nacimiento", "fecha_cumpleanos"),
    "ciudad_usuario": (
        "ciudad",
        "ciudad_actual",
        "ciudad_residencia",
        "lugar_residencia",
        "residencia",
        "residencia_usuario",
        "ubicacion",
        "ubicacion_usuario",
        "domicilio",
        "donde_vive",
    ),
    "trabajo_usuario": (
        "trabajo",
        "trabajo_actual",
        "empleo",
        "empleo_usuario",
        "ocupacion",
        "ocupacion_usuario",
        "profesion",
        "profesion_usuario",
        "puesto_usuario",
    ),
    "carrera_usuario": (
        "carrera",
        "estudios",
        "estudios_usuario",
        "escuela_usuario",
        "universidad_usuario",
    ),
    "pareja_usuario": (
        "pareja",
        "novio_usuario",
        "novia_usuario",
        "esposo_usuario",
        "esposa_usuario",
        "relacion_usuario",
        "estado_civil",
    ),
    "hijos_usuario": ("hijos", "hijo_usuario", "hija_usuario"),
    "mascota_usuario": (
        "mascota",
        "mascotas",
        "mascotas_usuario",
        "mascota_nombre",
        "nombre_mascota",
        "perro_usuario",
        "gato_usuario",
    ),
    "comida_favorita": ("comida", "comida_preferida", "platillo_favorito"),
    "musica_favorita": ("musica", "musica_preferida", "genero_musical"),
    "color_favorito": ("color", "color_preferido"),
    "equipo_favorito": ("equipo", "equipo_futbol", "equipo_usuario"),
    "deporte_usuario": ("deporte", "deporte_favorito", "ejercicio_usuario", "actividad_fisica"),
    "pasatiempo_usuario": ("pasatiempo", "pasatiempo_favorito", "hobby", "hobby_usuario"),
    "idioma_usuario": ("idioma", "idiomas", "nivel_ingles"),
    "alergia_usuario": ("alergia", "alergias", "alergias_usuario"),
    "auto_usuario": ("auto", "coche", "carro", "vehiculo", "vehiculo_usuario", "coche_usuario"),
    "transporte_usuario": ("transporte", "medio_transporte"),
    "lenguaje_favorito": ("lenguaje", "lenguaje_usuario", "lenguaje_programacion"),
    "meta_usuario": ("meta", "metas", "objetivo_usuario", "plan_usuario"),
}

_CANONICA = {
    alias: canonica for canonica, alias_ in CLAVES_COMUNES.items() for alias in (canonica, *alias_)
}


def normalizar_clave(clave: str) -> str:
    """snake_case en minúsculas y sin acentos: "Ciudad Residencia" -> "ciudad_residencia"."""
    sin_acentos = unicodedata.normalize("NFKD", clave.casefold())
    sin_acentos = "".join(c for c in sin_acentos if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "_", sin_acentos).strip("_")


def resolver_clave(clave: str, existentes: list[str] | tuple[str, ...] = ()) -> str:
    """La clave con que debe guardarse un hecho.

    Si ya hay en memoria una clave del mismo atributo (aunque sea un sinónimo), se reusa
    esa, para que el dato nuevo reemplace al viejo. Si no, se usa la clave común del
    catálogo, o la propia clave normalizada si el atributo no está en el catálogo."""
    clave = normalizar_clave(clave)
    if clave in existentes:
        return clave
    canonica = _CANONICA.get(clave, clave)
    for existente in existentes:
        if _CANONICA.get(existente, existente) == canonica:
            return existente
    return canonica


def etiqueta_de_clave(clave: str) -> str:
    """El nombre del atributo en palabras: "deporte_usuario" -> "deporte",
    "comida_favorita" -> "comida favorita"."""
    return clave.removesuffix("_usuario").replace("_", " ").strip()
