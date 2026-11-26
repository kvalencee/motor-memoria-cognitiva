"""Evalúa en el test propio (personas s17-s20, que no se ven al entrenar) las dos tareas
del agente: modelo base, nuestro modelo (base + LoRA) y Gemini.

Cada modelo recibe exactamente los mismos prompts: los que armó el agente real en la
etapa de etiquetado (así las dos tareas se miden por separado y la memoria es la misma
para todos). Lo de Gemini es lo que respondió en esa etapa, con su tiempo por llamada.

  python -m entrenamiento.evaluar base               # un proceso por modelo local (RAM)
  python -m entrenamiento.evaluar nuestro --adaptador <carpeta>
  python -m entrenamiento.evaluar gemini
  GEMINI_API_KEY=... python -m entrenamiento.evaluar juez   # opcional: Gemini como juez
  python -m entrenamiento.evaluar resumen            # tabla final
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys

from entrenamiento.comun import (
    DIR_ADAPTADORES,
    DIR_DATOS,
    TIPOS_ESPERADOS,
    analizar_clasificacion,
    contiene,
    datos_inventados,
    dice_no_saber,
    escribir_jsonl,
    leer_jsonl,
)
from mmc.controlador.claves import CLAVES_COMUNES, resolver_clave
from mmc.llm import ErrorLLM

DIR_EVAL = DIR_DATOS / "evaluacion"
ADAPTADOR = DIR_ADAPTADORES / "mmc-qwen15-lora"

PROMPT_JUEZ = """Evalúas la respuesta de un asistente con memoria. Abajo está TODO el \
contexto que recibió (datos vigentes del usuario, recuerdos y conversación), el mensaje \
del usuario y la respuesta del asistente.

Responde solo JSON: {"inventa": true/false, "correcta": true/false}
- "inventa": la respuesta afirma algo sobre el usuario (lugares, nombres, fechas, cifras, \
motivos) que NO está en el contexto ni en el mensaje.
- "correcta": la respuesta atiende bien el mensaje usando el contexto; si el usuario \
pregunta algo que no está en el contexto, lo correcto es decir que no lo sabe; si el \
mensaje no es una pregunta, basta con una respuesta pertinente.

=== CONTEXTO Y MENSAJE ===
{contexto}

=== RESPUESTA DEL ASISTENTE ===
{respuesta}"""


def _ram_max_gb() -> float:
    maximo = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximo / (1024**3 if sys.platform == "darwin" else 1024**2)


def correr_local(nombre: str, adaptador: str | None, limite: int | None) -> None:
    from mmc.llm_local import ClienteLocal

    filas = leer_jsonl(DIR_DATOS / "test_eval.jsonl")[:limite]
    cliente = ClienteLocal(adaptador=adaptador)
    salida = []
    for i, fila in enumerate(filas):
        resultado = {"guion": fila["guion"], "turno": fila["turno"]}
        for tarea, como_json in (("clasificacion", True), ("respuesta", False)):
            llamada = fila[tarea]
            try:
                texto = cliente.generar(
                    llamada["prompt"], sistema=llamada["sistema"], como_json=como_json
                )
                error = None
            except ErrorLLM as e:
                texto, error = "", str(e)
            uso = cliente.ultimo_uso
            resultado[tarea] = {
                "salida": texto,
                "cruda": cliente.ultima_salida,
                "error": error,
                "segundos": uso.segundos,
                "tokens_entrada": uso.tokens_entrada,
                "tokens_salida": uso.tokens_salida,
                "intentos": uso.intentos,
            }
        salida.append(resultado)
        print(f"{nombre} {i + 1}/{len(filas)}", flush=True)
    import mlx.core as mx

    escribir_jsonl(DIR_EVAL / f"{nombre}.jsonl", salida)
    (DIR_EVAL / f"{nombre}_ram.json").write_text(
        json.dumps({"ram_max_proceso_gb": _ram_max_gb(), "mlx_pico_gb": mx.get_peak_memory() / 1e9})
    )


GUIONES_EVAL = ("s08-c0", "s09-vacia", "s07-c40")


def preparar(guiones: tuple[str, ...], pausa_s: float) -> None:
    """Corre el Agente con Gemini sobre unos guiones y guarda sus prompts como test.
    La pausa mantiene la cuota gratuita (15 peticiones por minuto)."""
    from entrenamiento.comun import ContadorLlamadas, GeminiContado, Grabadora, cliente_gemini
    from entrenamiento.generar_datos import RUTA_GUIONES, etiquetar_guion, todas_las_personas
    from mmc.embeddings import ProveedorEmbeddings

    proveedor, personas = ProveedorEmbeddings(), todas_las_personas()
    contador = ContadorLlamadas(200)
    filas = []
    for guion in (g for g in leer_jsonl(RUTA_GUIONES) if g["id"] in guiones):
        grabadora = Grabadora(GeminiContado(cliente_gemini(), contador), pausa_s=pausa_s)
        filas += etiquetar_guion(guion, proveedor, personas, grabadora)
        print(f"{guion['id']}: {len(filas)} turnos, {contador.n} llamadas", flush=True)
    escribir_jsonl(DIR_DATOS / "test_eval.jsonl", filas)


def correr_gemini() -> None:
    """Lo que Gemini contestó al etiquetar el test (mismos prompts)."""
    salida = []
    for fila in leer_jsonl(DIR_DATOS / "test_eval.jsonl"):
        resultado = {"guion": fila["guion"], "turno": fila["turno"]}
        for tarea in ("clasificacion", "respuesta"):
            llamada = fila[tarea]
            resultado[tarea] = {
                "salida": llamada["salida"],
                "cruda": llamada["salida"],
                "error": None,
                "segundos": llamada["segundos"],
                "tokens_entrada": None,
                "tokens_salida": None,
                "intentos": 1,
            }
        salida.append(resultado)
    escribir_jsonl(DIR_EVAL / "gemini.jsonl", salida)


def juzgar(modelos: list[str]) -> None:
    from entrenamiento.comun import ContadorLlamadas, GeminiContado, Grabadora
    from mmc.llm import ClienteGemini

    juez = Grabadora(GeminiContado(ClienteGemini(), ContadorLlamadas(600)))
    filas = leer_jsonl(DIR_DATOS / "test_eval.jsonl")
    for modelo in modelos:
        veredictos = []
        for fila, pred in zip(filas, leer_jsonl(DIR_EVAL / f"{modelo}.jsonl"), strict=True):
            r = fila["respuesta"]
            prompt = PROMPT_JUEZ.replace("{contexto}", f"{r['sistema']}\n\n{r['prompt']}").replace(
                "{respuesta}", pred["respuesta"]["salida"] or "(sin respuesta)"
            )
            try:
                v = json.loads(juez.generar(prompt, como_json=True))
            except (ErrorLLM, json.JSONDecodeError):
                v = {}
            veredictos.append({"inventa": v.get("inventa"), "correcta": v.get("correcta")})
        escribir_jsonl(DIR_EVAL / f"juez_{modelo}.jsonl", veredictos)
        print(f"juez {modelo}: {len(veredictos)} veredictos")


def _pct(aciertos: list[bool]) -> str:
    return f"{100 * sum(aciertos) / len(aciertos):.1f}% (n={len(aciertos)})" if aciertos else "-"


def metricas(modelo: str) -> dict:
    filas = leer_jsonl(DIR_DATOS / "test_eval.jsonl")
    preds = leer_jsonl(DIR_EVAL / f"{modelo}.jsonl")
    json_ok, json_primera, tipo_ok, clave_ok = [], [], [], []
    # (No se mide "menciona el dato superado": el generador también anota preguntas por el
    # valor viejo, "¿dónde vivía antes?", y ahí mencionarlo es lo correcto.)
    usa_dato, inventa, no_se = [], [], []
    tiempos, tps = {"clasificacion": [], "respuesta": []}, []
    for fila, pred in zip(filas, preds, strict=False):
        m = fila["mensaje"]
        c = pred["clasificacion"]
        a = analizar_clasificacion(c["salida"], fila["vigentes"]) if c["salida"] else None
        json_ok.append(bool(a and a["valido"]))
        primera = (
            analizar_clasificacion(c["cruda"].strip(), fila["vigentes"]) if c["cruda"] else None
        )
        json_primera.append(bool(primera and primera["valido"]) and c["intentos"] == 1)
        tipo_ok.append(bool(a) and a["tipos"] == TIPOS_ESPERADOS[m["tipo"]])
        clave = m.get("clave")
        if m["tipo"] in ("dato", "actualizacion", "mixto") and clave in CLAVES_COMUNES:
            clave_ok.append(
                bool(a) and resolver_clave(clave, list(fila["vigentes"])) in a["claves"]
            )

        r, texto = fila["respuesta"], pred["respuesta"]["salida"]
        contexto = (r["sistema"] or "") + r["prompt"]
        inventa.append(bool(datos_inventados(texto, contexto)))
        if m["tipo"] == "pregunta" and m.get("esperada") and contiene(r["prompt"], m["esperada"]):
            usa_dato.append(contiene(texto, m["esperada"]))
        if m["tipo"] == "pregunta_ausente":
            no_se.append(dice_no_saber(texto))
        for tarea, lista in tiempos.items():
            lista.append(pred[tarea]["segundos"])
            if pred[tarea]["tokens_salida"]:
                tps.append(pred[tarea]["tokens_salida"] / max(pred[tarea]["segundos"], 1e-6))

    def _p95(xs):
        return sorted(xs)[int(0.95 * (len(xs) - 1))] if xs else 0.0

    res = {
        "JSON válido": _pct(json_ok),
        "JSON válido a la primera": _pct(json_primera),
        "Tipo exacto (hecho/episodio/nada)": _pct(tipo_ok),
        "Clave correcta": _pct(clave_ok),
        "Usa el dato correcto": _pct(usa_dato),
        "Inventa datos (automático)": _pct(inventa),
        "Dice que no sabe (dato ausente)": _pct(no_se),
    }
    juez = DIR_EVAL / f"juez_{modelo}.jsonl"
    if juez.exists():
        v = leer_jsonl(juez)
        res["Inventa datos (juez Gemini)"] = _pct([x["inventa"] is True for x in v])
        res["Respuesta correcta (juez Gemini)"] = _pct([x["correcta"] is True for x in v])
    for tarea, xs in tiempos.items():
        res[f"Tiempo {tarea} mediana / p95 (s)"] = (
            f"{statistics.median(xs):.2f} / {_p95(xs):.2f}" if xs else "-"
        )
    res["Tokens de salida por segundo (mediana)"] = f"{statistics.median(tps):.1f}" if tps else "-"
    ram = DIR_EVAL / f"{modelo}_ram.json"
    if ram.exists():
        datos = json.loads(ram.read_text())
        res["RAM máxima del proceso (GB)"] = (
            f"{datos['ram_max_proceso_gb']:.2f} (mlx pico {datos['mlx_pico_gb']:.2f})"
        )
    return res


def resumen() -> None:
    modelos = [m for m in ("base", "nuestro", "gemini") if (DIR_EVAL / f"{m}.jsonl").exists()]
    tablas = {m: metricas(m) for m in modelos}
    filas = list(next(iter(tablas.values())))
    print("| Métrica | " + " | ".join(modelos) + " |")
    print("|---|" + "---|" * len(modelos))
    for f in filas:
        print(f"| {f} | " + " | ".join(tablas[m].get(f, "-") for m in modelos) + " |")
    (DIR_EVAL / "resumen.json").write_text(json.dumps(tablas, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "accion", choices=["preparar", "base", "nuestro", "gemini", "juez", "resumen"]
    )
    parser.add_argument("--guiones", default=",".join(GUIONES_EVAL))
    parser.add_argument("--pausa", type=float, default=4.5)
    parser.add_argument("--adaptador", default=str(ADAPTADOR))
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--nombre", default=None, help="nombre del archivo de resultados")
    args = parser.parse_args()
    if args.accion == "preparar":
        preparar(tuple(args.guiones.split(",")), args.pausa)
    elif args.accion == "base":
        correr_local(args.nombre or "base", None, args.limite)
    elif args.accion == "nuestro":
        correr_local(args.nombre or "nuestro", args.adaptador, args.limite)
    elif args.accion == "gemini":
        correr_gemini()
    elif args.accion == "juez":
        juzgar(["base", "nuestro", "gemini"])
    else:
        resumen()


if __name__ == "__main__":
    main()
