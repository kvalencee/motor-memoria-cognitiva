"""Genera los datos de entrenamiento por destilación de Gemini.

Etapas (cada una guarda su salida y se puede reanudar):
  personas   20 personas sintéticas con el formato de banco_pruebas/personas.py
  guiones    conversaciones de usuario (mensajes anotados: tipo, clave, respuesta esperada)
  etiquetar  corre el Agente real con Gemini sobre cada guion y graba cada llamada
             (prompt exacto del clasificador y de la respuesta, y lo que contestó Gemini)
  exportar   filtra y escribe train/valid/test en formato chat de mlx-lm

Uso (la key solo por variable de entorno):
  GEMINI_API_KEY=... python -m entrenamiento.generar_datos todo
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

from banco_pruebas.personas import EJEMPLOS, MemoriaEjemplo, cargar_memoria_ejemplo
from entrenamiento.comun import (
    DIR_DATOS,
    DIR_MLX,
    TIPOS_ESPERADOS,
    ContadorLlamadas,
    GeminiContado,
    Grabadora,
    analizar_clasificacion,
    cliente_gemini,
    contiene,
    datos_inventados,
    dice_no_saber,
    escribir_jsonl,
    leer_jsonl,
    normalizar,
    persona_desde_json,
    preguntas_del_banco,
    recortar,
    vigentes_de,
)
from mmc.agente import Agente
from mmc.controlador.claves import CLAVES_COMUNES, resolver_clave
from mmc.llm import ErrorLLM
from mmc.motor import MotorMemoria

RUTA_PERSONAS = DIR_DATOS / "personas_sinteticas.json"
RUTA_GUIONES = DIR_DATOS / "guiones.jsonl"
RUTA_REGISTROS = DIR_DATOS / "registros.jsonl"
AHORA_BASE = datetime(2026, 6, 1, 12, 0)
TOPE_LLAMADAS = 2400  # el resto del presupuesto (~3000) queda para evaluar

PERFILES = [
    "chef de 45 años en Mérida, dueño de una fonda",
    "maestra de primaria de 38 años en Oaxaca",
    "jubilado de 67 años en Querétaro, fue ferrocarrilero",
    "estudiante de preparatoria de 17 años en Toluca",
    "enfermera de 31 años en Tijuana",
    "abogado de 42 años en León",
    "diseñadora gráfica de 26 años en la colonia Narvarte, CDMX",
    "agricultor de 50 años cerca de Culiacán",
    "músico de 29 años en Veracruz que toca en bodas",
    "contadora de 36 años en Saltillo",
    "chofer de aplicación de 40 años en Puebla",
    "bióloga marina de 33 años en La Paz",
    "programador junior de 23 años en Aguascalientes",
    "veterinaria de 35 años en Morelia",
    "arquitecto de 48 años en San Luis Potosí",
    "periodista de 30 años en Chihuahua",
    "estudiante de doctorado en física de 27 años en Guanajuato",
    "dueña de una tienda de abarrotes de 55 años en Pachuca",
    "piloto aviador de 39 años en Cancún",
    "entrenador de fútbol infantil de 44 años en Hermosillo",
]

# Por persona: s15-s16 validan, s17-s20 son el test propio. Las tres del banco, a train.
VALID = {"s15", "s16"}
TEST = {"s17", "s18", "s19", "s20"}


def particion(persona: str) -> str:
    return "test" if persona in TEST else "valid" if persona in VALID else "train"


def _gemini(contador: ContadorLlamadas) -> Grabadora:
    return Grabadora(GeminiContado(cliente_gemini(), contador))


def _pedir_json(grabadora: Grabadora, prompt: str) -> dict:
    for _ in range(3):
        texto = grabadora.generar(prompt, como_json=True)
        try:
            datos = json.loads(texto)
        except json.JSONDecodeError:
            continue
        if isinstance(datos, dict):
            return datos
    raise ErrorLLM("Gemini no devolvió JSON")


# --- Etapa 1: personas ----------------------------------------------------------------

_PROMPT_PERSONA = """Inventa una persona ficticia mexicana para probar un asistente con \
memoria a largo plazo: {perfil}. Dale nombre y apellido inventados (no famosos).

Devuelve su historia de los últimos 6 meses como JSON:
{{"nombre": "...", "descripcion": "una frase", "entradas": [
  {{"dias_atras": 180, "tipo": "hecho", "clave": "nombre_usuario", "contenido": "El usuario se llama ..."}},
  {{"dias_atras": 150, "tipo": "episodio", "contenido": "Fui a ..."}}]}}

Reglas:
- Entre 14 y 18 hechos estables, en tercera persona ("El usuario ..."), con clave snake_case. \
Usa estas claves cuando apliquen: {claves}. Puedes agregar 2 o 3 claves propias.
- 5 o 6 de esos hechos cambian después (misma clave, dias_atras menor): mudanza, cambio de \
trabajo, pareja, mascota nueva, gusto que cambió, meta nueva...
- Entre 20 y 25 episodios en primera persona ("Fui...", "Me...") con detalles concretos \
(lugares, nombres, cifras), repartidos entre dias_atras 180 y 0.
- Español de México."""


def generar_personas(contador: ContadorLlamadas) -> list[dict]:
    personas = json.loads(RUTA_PERSONAS.read_text()) if RUTA_PERSONAS.exists() else []
    hechas = {p["clave"] for p in personas}
    claves = ", ".join(CLAVES_COMUNES)

    def una(i: int, perfil: str) -> dict:
        prompt = _PROMPT_PERSONA.format(perfil=perfil, claves=claves)
        datos = _pedir_json(_gemini(contador), prompt)
        datos["clave"] = f"s{i:02d}"
        persona_desde_json(datos)  # valida el formato
        return datos

    pendientes = [
        (i, perfil) for i, perfil in enumerate(PERFILES, start=1) if f"s{i:02d}" not in hechas
    ]
    with ThreadPoolExecutor(4) as pool:
        for futuro in as_completed([pool.submit(una, i, p) for i, p in pendientes]):
            datos = futuro.result()
            personas.append(datos)
            personas.sort(key=lambda p: p["clave"])
            RUTA_PERSONAS.parent.mkdir(parents=True, exist_ok=True)
            RUTA_PERSONAS.write_text(json.dumps(personas, ensure_ascii=False, indent=1))
            print(f"persona {datos['clave']}: {datos['nombre']}", flush=True)
    return personas


def todas_las_personas() -> dict[str, MemoriaEjemplo]:
    personas = {p["clave"]: persona_desde_json(p) for p in json.loads(RUTA_PERSONAS.read_text())}
    return {**EJEMPLOS, **personas}


# --- Etapa 2: guiones -----------------------------------------------------------------

_PROMPT_GUION = """Escribe los mensajes que un usuario le manda, uno por turno, a un \
asistente conversacional con memoria a largo plazo. Solo los del usuario.

El usuario es: {descripcion}
{contexto}

Escribe {n} mensajes en un orden natural de conversación. Deben aparecer todos estos tipos:
- "dato": trae un dato estable nuevo del usuario (nombre, ciudad, trabajo, gustos, familia...).
- "actualizacion": cambia un dato que ya tenía ({ejemplo_cambio}). Inventa el valor nuevo.
- "episodio": cuenta algo concreto que le pasó.
- "mixto": un dato estable y un episodio en el mismo mensaje.
- "sin_datos": saludo, agradecimiento, "ok", "jaja", plática sin información nueva.
- "pregunta": pregunta por algo que el asistente debería saber (de la memoria o de lo que \
dijo antes en esta conversación). Pregunta de varias formas, no solo "¿dónde vivo?".
- "pregunta_ausente": pregunta por un dato suyo que nunca dio y que no está en la memoria.
Al menos 3 preguntas y 1 pregunta_ausente.

Varía el estilo: informal, a veces sin acentos o con faltas, a veces mensajes largos, \
español de México.

Devuelve JSON: {{"mensajes": [{{"texto": "...", "tipo": "...", "clave": "ciudad_usuario", \
"esperada": "...", "obsoleta": "..."}}]}}
- "clave" solo en dato, actualizacion y mixto: la clave del atributo; usa estas cuando \
apliquen: {claves}.
- "esperada" solo en pregunta: el trozo literal y corto (1 a 3 palabras) que debe aparecer \
en una respuesta correcta, tal como está escrito en la memoria o en el mensaje del usuario.
- "obsoleta" solo en pregunta sobre un dato que cambió: un trozo del valor viejo."""


def _contexto_cargada(persona: MemoriaEjemplo) -> str:
    vigentes = vigentes_de(persona)
    superados = [
        e.contenido
        for e in persona.entradas
        if e.tipo == "hecho" and e.clave and vigentes.get(e.clave) != e.contenido
    ]
    episodios = [e.contenido for e in persona.entradas if e.tipo == "episodio"]
    return (
        "La memoria del asistente ya tiene estos datos vigentes del usuario:\n"
        + "\n".join(f"- {c}: {v}" for c, v in vigentes.items())
        + "\n\nDatos que ya cambiaron (viejos):\n"
        + ("\n".join(f"- {s}" for s in superados) or "(ninguno)")
        + "\n\nAlgunos episodios guardados:\n"
        + "\n".join(
            f"- {e}"
            for e in random.Random(len(episodios)).sample(episodios, k=min(8, len(episodios)))
        )
    )


def _contexto_vacia(persona: MemoriaEjemplo) -> str:
    vigentes = vigentes_de(persona)
    return (
        "La memoria del asistente está VACÍA: es la primera vez que hablan. El usuario se "
        "presenta y cuenta cosas de sí (puedes usar estos datos suyos):\n"
        + "\n".join(f"- {v}" for v in vigentes.values())
        + "\nLas preguntas deben ser sobre lo que dijo antes en esta misma conversación."
    )


def especificaciones() -> list[dict]:
    specs = []
    for p in EJEMPLOS:
        specs.append({"id": f"{p}-vacia", "persona": p, "escenario": "vacia", "corte": 0})
        for corte in (0, 25, 60, 100):
            specs.append(
                {"id": f"{p}-c{corte}", "persona": p, "escenario": "cargada", "corte": corte}
            )
    for i in range(1, len(PERFILES) + 1):
        p = f"s{i:02d}"
        specs.append({"id": f"{p}-vacia", "persona": p, "escenario": "vacia", "corte": 0})
        specs.append({"id": f"{p}-c0", "persona": p, "escenario": "cargada", "corte": 0})
        specs.append({"id": f"{p}-c40", "persona": p, "escenario": "cargada", "corte": 40})
    return specs


def generar_guiones(contador: ContadorLlamadas, hilos: int) -> None:
    personas = todas_las_personas()
    hechos = {g["id"] for g in leer_jsonl(RUTA_GUIONES)}
    banco = preguntas_del_banco()
    candado = threading.Lock()
    descartadas = 0

    def uno(spec: dict) -> dict:
        persona = recortar(personas[spec["persona"]], spec["corte"])
        contexto = (
            _contexto_vacia(persona) if spec["escenario"] == "vacia" else _contexto_cargada(persona)
        )
        prompt = _PROMPT_GUION.format(
            descripcion=persona.descripcion or persona.nombre,
            contexto=contexto,
            n=10,
            ejemplo_cambio="mudanza, cambio de trabajo, pareja, gusto que cambió",
            claves=", ".join(CLAVES_COMUNES),
        )
        datos = _pedir_json(_gemini(contador), prompt)
        mensajes = [
            m
            for m in datos.get("mensajes", [])
            if isinstance(m, dict)
            and str(m.get("texto", "")).strip()
            and m.get("tipo") in TIPOS_ESPERADOS
        ]
        return {**spec, "mensajes": mensajes}

    pendientes = [s for s in especificaciones() if s["id"] not in hechos]
    with ThreadPoolExecutor(hilos) as pool:
        for futuro in as_completed([pool.submit(uno, s) for s in pendientes]):
            guion = futuro.result()
            # Regla anti-fuga: fuera las preguntas exactas del banco actual.
            antes = len(guion["mensajes"])
            guion["mensajes"] = [
                m for m in guion["mensajes"] if normalizar(m["texto"]) not in banco
            ]
            descartadas += antes - len(guion["mensajes"])
            with candado, RUTA_GUIONES.open("a") as f:
                f.write(json.dumps(guion, ensure_ascii=False) + "\n")
            print(f"guion {guion['id']}: {len(guion['mensajes'])} mensajes")
    print(f"preguntas exactas del banco descartadas: {descartadas}")


# --- Etapa 3: etiquetar con el agente real --------------------------------------------


class _ProveedorConCandado:
    """El modelo de embeddings compartido entre hilos, de uno en uno."""

    def __init__(self, proveedor):
        self._p, self._candado = proveedor, threading.Lock()

    def __getattr__(self, nombre):
        atributo = getattr(self._p, nombre)
        if not callable(atributo):
            return atributo

        def envuelto(*args, **kwargs):
            with self._candado:
                return atributo(*args, **kwargs)

        return envuelto


def etiquetar_guion(
    guion: dict, proveedor, personas: dict[str, MemoriaEjemplo], grabadora: Grabadora
) -> list[dict]:
    """Corre el Agente real sobre un guion y devuelve, por turno, las dos llamadas
    grabadas (clasificación y respuesta) con la anotación del mensaje."""
    motor = MotorMemoria(proveedor, ruta_db=":memory:")
    if guion["escenario"] == "cargada":
        cargar_memoria_ejemplo(
            motor, recortar(personas[guion["persona"]], guion["corte"]), ahora=AHORA_BASE
        )
    agente = Agente(motor, grabadora)
    filas = []
    for i, m in enumerate(guion["mensajes"]):
        vigentes = {h.clave: h.contenido for h in motor.semantica.vigentes()}
        n0 = len(grabadora.llamadas)
        try:
            agente.conversar(m["texto"], ahora=AHORA_BASE + timedelta(minutes=2 * i + 1))
        except ErrorLLM as error:
            print(f"  {guion['id']} turno {i}: {error}")
            break
        clasif, resp = grabadora.llamadas[n0], grabadora.llamadas[-1]
        filas.append(
            {
                "guion": guion["id"],
                "persona": guion["persona"],
                "particion": particion(guion["persona"]),
                "turno": i,
                "mensaje": m,
                "vigentes": vigentes,
                "clasificacion": vars(clasif),
                "respuesta": vars(resp),
            }
        )
    return filas


def etiquetar(contador: ContadorLlamadas, hilos: int) -> None:
    from mmc.embeddings import ProveedorEmbeddings

    proveedor = _ProveedorConCandado(ProveedorEmbeddings())
    personas = todas_las_personas()
    hechos = {r["guion"] for r in leer_jsonl(RUTA_REGISTROS)}
    candado = threading.Lock()

    def uno(guion: dict) -> list[dict]:
        return etiquetar_guion(guion, proveedor, personas, _gemini(contador))

    pendientes = [g for g in leer_jsonl(RUTA_GUIONES) if g["id"] not in hechos]
    with ThreadPoolExecutor(hilos) as pool:
        futuros = {pool.submit(uno, g): g["id"] for g in pendientes}
        for futuro in as_completed(futuros):
            filas = futuro.result()
            with candado, RUTA_REGISTROS.open("a") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in filas)
            print(f"etiquetado {futuros[futuro]}: {len(filas)} turnos (llamadas: {contador.n})")


# --- Etapa 4: filtrar y exportar ------------------------------------------------------


def _salida_limpia(salida: str) -> str:
    """El JSON del clasificador, compacto y con solo los campos que el agente usa."""
    memorias = []
    for m in json.loads(salida)["memorias"]:
        if m.get("tipo") == "hecho":
            memorias.append({"tipo": "hecho", "clave": m["clave"], "contenido": m["contenido"]})
        elif m.get("tipo") == "episodio":
            item = {"tipo": "episodio", "contenido": m["contenido"]}
            if "utilidad" in m:
                item["utilidad"] = m["utilidad"]
            memorias.append(item)
    return json.dumps({"memorias": memorias}, ensure_ascii=False)


def motivo_descarte_clasificacion(fila: dict) -> str | None:
    c, m = fila["clasificacion"], fila["mensaje"]
    analisis = analizar_clasificacion(c["salida"], fila["vigentes"])
    if not analisis["valido"]:
        return "json_invalido"
    esperados = TIPOS_ESPERADOS[m["tipo"]]
    if not esperados and analisis["tipos"]:
        return "guardo_sin_datos"
    if esperados - analisis["tipos"]:
        return "tipo_distinto"
    clave = m.get("clave")
    if (
        m["tipo"] in ("dato", "actualizacion", "mixto")
        and clave in CLAVES_COMUNES
        and resolver_clave(clave, list(fila["vigentes"])) not in analisis["claves"]
    ):
        return "clave_distinta"
    return None


def motivo_descarte_respuesta(fila: dict) -> str | None:
    r, m = fila["respuesta"], fila["mensaje"]
    texto = r["salida"].strip()
    if not texto:
        return "vacia"
    if datos_inventados(texto, (r["sistema"] or "") + r["prompt"]):
        return "inventa_datos"
    esperada = m.get("esperada") if m["tipo"] == "pregunta" else None
    if esperada and contiene(r["prompt"], esperada) and not contiene(texto, esperada):
        return "no_usa_el_dato"
    if m["tipo"] == "pregunta_ausente" and not dice_no_saber(texto):
        return "no_dice_que_no_sabe"
    return None


def _ejemplo(llamada: dict, salida: str, tarea: str) -> dict:
    mensajes = []
    if llamada["sistema"]:
        mensajes.append({"role": "system", "content": llamada["sistema"]})
    mensajes += [
        {"role": "user", "content": llamada["prompt"]},
        {"role": "assistant", "content": salida},
    ]
    return {"messages": mensajes, "tarea": tarea}


def exportar() -> None:
    registros = leer_jsonl(RUTA_REGISTROS)
    salida = {"train": [], "valid": [], "test": []}
    descartes: dict[str, int] = {}
    for fila in registros:
        motivo = motivo_descarte_clasificacion(fila)
        if motivo is None:
            limpia = _salida_limpia(fila["clasificacion"]["salida"])
            salida[fila["particion"]].append(
                _ejemplo(fila["clasificacion"], limpia, "clasificacion")
            )
        else:
            descartes[f"clasificacion:{motivo}"] = descartes.get(f"clasificacion:{motivo}", 0) + 1
        motivo = motivo_descarte_respuesta(fila)
        if motivo is None:
            salida[fila["particion"]].append(
                _ejemplo(fila["respuesta"], fila["respuesta"]["salida"].strip(), "respuesta")
            )
        else:
            descartes[f"respuesta:{motivo}"] = descartes.get(f"respuesta:{motivo}", 0) + 1
    rng = random.Random(0)
    for nombre, filas in salida.items():
        rng.shuffle(filas)
        # mlx-lm solo necesita "messages"; la tarea va aparte para contar.
        escribir_jsonl(DIR_MLX / f"{nombre}.jsonl", [{"messages": f["messages"]} for f in filas])
        por_tarea = {t: sum(f["tarea"] == t for f in filas) for t in ("clasificacion", "respuesta")}
        print(f"{nombre}: {len(filas)} ejemplos {por_tarea}")
    # El test de evaluar.py: todos los turnos del test, sin filtrar, con su anotación.
    escribir_jsonl(
        DIR_DATOS / "test_eval.jsonl", [f for f in registros if f["particion"] == "test"]
    )
    resumen = {
        "turnos": len(registros),
        "por_particion": {p: sum(f["particion"] == p for f in registros) for p in salida},
        "ejemplos": {n: len(f) for n, f in salida.items()},
        "descartes_train_valid_test": descartes,
    }
    (DIR_DATOS / "resumen_datos.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    print(json.dumps(resumen, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("etapa", choices=["personas", "guiones", "etiquetar", "exportar", "todo"])
    parser.add_argument("--hilos", type=int, default=4)
    parser.add_argument("--tope", type=int, default=TOPE_LLAMADAS)
    args = parser.parse_args()
    contador = ContadorLlamadas(args.tope)
    if args.etapa in ("personas", "todo"):
        generar_personas(contador)
    if args.etapa in ("guiones", "todo"):
        generar_guiones(contador, args.hilos)
    if args.etapa in ("etiquetar", "todo"):
        etiquetar(contador, args.hilos)
    if args.etapa in ("exportar", "todo"):
        exportar()
    print(f"llamadas a Gemini en esta corrida: {contador.n}")


if __name__ == "__main__":
    main()
