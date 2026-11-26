"""Validación del banco de personas: MMC contra RAG en el banco original (con el que se
ajustó el motor) y en el banco de validación (personas nuevas, escritas a ciegas), con
intervalos de confianza por bootstrap, McNemar pareada, ablaciones y desglose por tipo de
pregunta. Imprime todo y lo guarda en `resultados/validacion/`.

    python -m banco_pruebas.validacion
    python -m banco_pruebas.validacion --remuestreos 2000 --salida /tmp/val

Ninguna cifra de aquí se usa para ajustar el motor."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from banco_pruebas.estadistica import (
    REMUESTREOS_DEFECTO,
    SEMILLA_DEFECTO,
    bootstrap_diferencia,
    bootstrap_proporcion,
    mcnemar_exacta,
)
from banco_pruebas.evaluador import (
    ResultadoEvaluacion,
    _formas,
    _resultado_persona,
    evaluar_personas_mmc,
    evaluar_personas_rag,
)
from banco_pruebas.metricas import precision, tasa_obsoletos, tokens_promedio
from banco_pruebas.personas import EJEMPLOS, MemoriaEjemplo, cargar_memoria_ejemplo
from banco_pruebas.personas_validacion import EJEMPLOS_VALIDACION
from mmc.consulta import a_tercera_persona
from mmc.motor import MotorMemoria
from mmc.palabras import palabras_compartidas

# Fecha fija: las memorias son relativas ("hace 30 días"), así que solo cambia la hora.
AHORA = datetime(2026, 11, 1, 12, 0)
K = 3
SALIDA_DEFECTO = Path("resultados/validacion")

BANCOS: dict[str, dict[str, MemoriaEjemplo]] = {
    "original": EJEMPLOS,
    "validacion": EJEMPLOS_VALIDACION,
}

# Ablaciones: se apaga una pieza a la vez. Todas usan el mismo código que el banco.
ABLACIONES: list[tuple[str, dict[str, Any]]] = [
    ("MMC completo", {}),
    ("sin versiones (ve los hechos superados)", {"solo_vigentes": False}),
    ("sin frescura (peso_recencia=0)", {"peso_recencia": 0.0}),
    ("sin filtro de saliencia (umbral=0)", {"umbral_saliencia": 0.0}),
    ("sin atributo en el vector del hecho", {"vectorizar_atributo": False}),
    ("sin reescritura a tercera persona", {"reescribir_consulta": False}),
    ("frescura x2 (peso_recencia=0.10)", {"peso_recencia": 0.10}),
    ("vida media 10 días", {"vida_media_dias": 10.0}),
    (
        "solo versiones (todo lo demás apagado)",
        {
            "peso_recencia": 0.0,
            "umbral_saliencia": 0.0,
            "vectorizar_atributo": False,
            "reescribir_consulta": False,
        },
    ),
    (
        "todo apagado (debe igualar al RAG sin reescritura)",
        {
            "peso_recencia": 0.0,
            "umbral_saliencia": 0.0,
            "vectorizar_atributo": False,
            "reescribir_consulta": False,
            "solo_vigentes": False,
        },
    ),
]


class ProveedorConCache:
    """Envuelve un proveedor de embeddings y recuerda cada vector ya calculado: las
    ablaciones vuelven a codificar los mismos textos muchas veces. Mismo texto, mismo
    vector, así que no cambia ningún resultado."""

    def __init__(self, proveedor: Any):
        self._proveedor = proveedor
        self._cache: dict[tuple[bool, str], np.ndarray] = {}
        self.nombre_modelo = getattr(proveedor, "nombre_modelo", None)
        self.calibracion = proveedor.calibracion

    def _uno(self, texto: str, consulta: bool) -> np.ndarray:
        llave = (consulta, texto)
        if llave not in self._cache:
            if consulta:
                self._cache[llave] = self._proveedor.codificar_consulta(texto)
            else:
                self._cache[llave] = self._proveedor.codificar(texto)
        return self._cache[llave]

    def codificar(self, texto: str) -> np.ndarray:
        return self._uno(texto, False)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        return self._uno(texto, True)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        return np.asarray([self._uno(t, consulta) for t in textos], dtype=np.float32)


def _sin_reescritura(consulta: str) -> str:
    return consulta


def evaluar_rag(
    proveedor: Any, personas: dict[str, MemoriaEjemplo], k: int = K, reescribir: bool = True
) -> list[ResultadoEvaluacion]:
    """El RAG del banco tal cual; con `reescribir=False`, sin pasar la pregunta a tercera
    persona (se parcha solo durante la llamada; baselines/ no cambia)."""
    if reescribir:
        return evaluar_personas_rag(proveedor, k=k, personas=personas)
    with mock.patch("baselines.rag_vectorial.a_tercera_persona", _sin_reescritura):
        return evaluar_personas_rag(proveedor, k=k, personas=personas)


def evaluar_mmc(
    proveedor: Any, personas: dict[str, MemoriaEjemplo], k: int = K, **opciones
) -> list[ResultadoEvaluacion]:
    return evaluar_personas_mmc(proveedor, k=k, ahora=AHORA, personas=personas, **opciones)


def resumen(resultados: list[ResultadoEvaluacion]) -> dict[str, float]:
    return {
        "formas": len(resultados),
        "precision": precision(resultados),
        "superados": tasa_obsoletos(resultados),
        "tokens": tokens_promedio(resultados),
    }


def _ids(resultados: list[ResultadoEvaluacion]) -> list[str]:
    return [r.id_pregunta or r.pregunta for r in resultados]


def comparar(
    mmc: list[ResultadoEvaluacion],
    rag: list[ResultadoEvaluacion],
    *,
    remuestreos: int = REMUESTREOS_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, Any]:
    """Precisión y superados con intervalo para cada sistema, la diferencia pareada y
    McNemar. Los dos sistemas deben haber respondido las mismas formas en el mismo orden."""
    if [r.pregunta for r in mmc] != [r.pregunta for r in rag]:
        raise ValueError("MMC y RAG no respondieron las mismas preguntas")
    ids = _ids(mmc)
    opciones = {"remuestreos": remuestreos, "semilla": semilla}
    datos: dict[str, Any] = {"formas": len(mmc), "preguntas": len(set(ids))}
    for nombre, resultados in (("mmc", mmc), ("rag", rag)):
        datos[nombre] = {
            "precision": bootstrap_proporcion([r.acierto for r in resultados], ids, **opciones),
            "superados": bootstrap_proporcion([r.obsoleto for r in resultados], ids, **opciones),
            "tokens": tokens_promedio(resultados),
        }
    aciertos_mmc = [r.acierto for r in mmc]
    aciertos_rag = [r.acierto for r in rag]
    datos["diferencia_precision"] = bootstrap_diferencia(
        aciertos_mmc, aciertos_rag, ids, **opciones
    )
    datos["diferencia_superados"] = bootstrap_diferencia(
        [r.obsoleto for r in mmc], [r.obsoleto for r in rag], ids, **opciones
    )
    datos["mcnemar_precision"] = mcnemar_exacta(aciertos_mmc, aciertos_rag)
    # Para superados, "acierto" es no traer el dato viejo.
    datos["mcnemar_superados"] = mcnemar_exacta(
        [not r.obsoleto for r in mmc], [not r.obsoleto for r in rag]
    )
    return datos


def etiquetas_de_formas(personas: dict[str, MemoriaEjemplo]) -> list[set[str]]:
    """Tipo de cada forma, en el orden en que el evaluador las pregunta. Se calcula solo
    con el texto del banco, sin correr el motor:
    - "cambio": el dato cambió (hay una versión superada que no debe salir).
    - "episodio": la respuesta solo está en episodios, no en ningún hecho.
    - "sin palabras en común": la pregunta (pasada a tercera persona) no comparte ninguna
      palabra con tema con los recuerdos que contienen la respuesta.
    - "directa" o "parafraseada": cuál de las dos formas es."""
    etiquetas: list[set[str]] = []
    for persona in personas.values():
        for texto, pregunta in _formas(persona):
            con_respuesta = [
                e for e in persona.entradas if pregunta.esperada.lower() in e.contenido.lower()
            ]
            tipos = {"directa" if texto == pregunta.pregunta else "parafraseada"}
            if pregunta.obsoleta:
                tipos.add("cambio")
            if con_respuesta and all(e.tipo == "episodio" for e in con_respuesta):
                tipos.add("episodio")
            buscada = a_tercera_persona(texto)
            if not any(palabras_compartidas(buscada, e.contenido) for e in con_respuesta):
                tipos.add("sin palabras en común")
            etiquetas.append(tipos)
    return etiquetas


def desglose(
    resultados: list[ResultadoEvaluacion], etiquetas: list[set[str]]
) -> dict[str, dict[str, float]]:
    """Precisión y superados por tipo de pregunta."""
    tipos = sorted(set().union(*etiquetas)) if etiquetas else []
    salida: dict[str, dict[str, float]] = {}
    for tipo in tipos:
        sub = [r for r, e in zip(resultados, etiquetas) if tipo in e]
        salida[tipo] = {"formas": len(sub), **resumen(sub)}
    return salida


def detalle_mmc(
    proveedor: Any, personas: dict[str, MemoriaEjemplo], k: int = K
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Lo que recuperó MMC en cada forma (para leer los fallos) y los episodios que el
    filtro de saliencia descartó al cargar."""
    filas: list[dict[str, Any]] = []
    descartados: list[dict[str, str]] = []
    for persona in personas.values():
        motor = MotorMemoria(proveedor, ruta_db=":memory:")
        cargar_memoria_ejemplo(motor, persona, ahora=AHORA)
        guardados = {e.contenido for e in motor.episodica.todos()}
        descartados += [
            {"persona": persona.clave, "episodio": e.contenido}
            for e in persona.entradas
            if e.tipo == "episodio" and e.contenido not in guardados
        ]
        for texto, pregunta in _formas(persona):
            recuperados = [r.contenido for r in motor.recordar(texto, k=k, ahora=AHORA)]
            r = _resultado_persona("mmc", texto, pregunta, recuperados, persona.clave)
            filas.append(
                {
                    "persona": persona.clave,
                    "pregunta": texto,
                    "esperada": pregunta.esperada,
                    "obsoleta": pregunta.obsoleta or "",
                    "acierto": r.acierto,
                    "obsoleto": r.obsoleto,
                    "recuperados": recuperados,
                }
            )
    return filas, descartados


def _fmt(x: float) -> str:
    return f"{x:.1%}"


def _dif(intervalo: Any) -> str:
    return f"{intervalo.valor:+.1%} [{intervalo.inferior:+.1%}, {intervalo.superior:+.1%}]"


def _tabla(filas: Sequence[Sequence[str]]) -> str:
    anchos = [max(len(f[i]) for f in filas) for i in range(len(filas[0]))]
    lineas = [" | ".join(c.ljust(a) for c, a in zip(f, anchos)) for f in filas]
    lineas.insert(1, "-+-".join("-" * a for a in anchos))
    return "\n".join(lineas)


def _a_json(valor: Any) -> Any:
    if hasattr(valor, "__dataclass_fields__"):
        return {k: _a_json(getattr(valor, k)) for k in valor.__dataclass_fields__}
    if isinstance(valor, dict):
        return {k: _a_json(v) for k, v in valor.items()}
    if isinstance(valor, list | tuple):
        return [_a_json(v) for v in valor]
    return valor


def ejecutar(
    proveedor: Any,
    *,
    bancos: dict[str, dict[str, MemoriaEjemplo]] | None = None,
    ablaciones: list[tuple[str, dict[str, Any]]] | None = None,
    ks: Sequence[int] = (1, 3, 5),
    remuestreos: int = REMUESTREOS_DEFECTO,
    semilla: int = SEMILLA_DEFECTO,
    salida: Path | None = SALIDA_DEFECTO,
    imprimir: Callable[[str], None] = print,
) -> dict[str, Any]:
    bancos = BANCOS if bancos is None else bancos
    ablaciones = ABLACIONES if ablaciones is None else ablaciones
    proveedor = ProveedorConCache(proveedor)
    informe: dict[str, Any] = {
        "k": K,
        "remuestreos": remuestreos,
        "semilla": semilla,
        "modelo": proveedor.nombre_modelo,
        "bancos": {},
        "ablaciones": [],
        "sensibilidad_k": [],
    }

    imprimir(f"MMC vs RAG, top {K}; IC del 95 % por bootstrap de preguntas ({remuestreos})")
    filas = [
        (
            "Banco",
            "Preguntas/formas",
            "Sistema",
            "Precisión [IC 95 %]",
            "Con dato viejo [IC 95 %]",
            "Tokens",
        )
    ]
    filas_dif = [
        ("Banco", "MMC − RAG precisión", "McNemar (solo MMC/solo RAG, p)", "MMC − RAG viejo")
    ]
    for nombre, personas in bancos.items():
        mmc = evaluar_mmc(proveedor, personas)
        rag = evaluar_rag(proveedor, personas)
        comp = comparar(mmc, rag, remuestreos=remuestreos, semilla=semilla)
        etiquetas = etiquetas_de_formas(personas)
        detalle, descartados = detalle_mmc(proveedor, personas)
        if [f["acierto"] for f in detalle] != [r.acierto for r in mmc]:
            raise RuntimeError("el detalle no coincide con el evaluador del banco")
        informe["bancos"][nombre] = {
            "comparacion": comp,
            "desglose": {"mmc": desglose(mmc, etiquetas), "rag": desglose(rag, etiquetas)},
            "por_persona": {
                p: {
                    "mmc": resumen([r for r in mmc if r.id_pregunta.startswith(p + ":")]),
                    "rag": resumen([r for r in rag if r.id_pregunta.startswith(p + ":")]),
                }
                for p in personas
            },
            "fallos_mmc": [f for f in detalle if not f["acierto"] or f["obsoleto"]],
            "descartados_por_saliencia": descartados,
            "detalle_mmc": detalle,
        }
        for sistema in ("mmc", "rag"):
            filas.append(
                (
                    nombre,
                    f"{comp['preguntas']}/{comp['formas']}",
                    "MMC" if sistema == "mmc" else "RAG",
                    str(comp[sistema]["precision"]),
                    str(comp[sistema]["superados"]),
                    f"{comp[sistema]['tokens']:.1f}",
                )
            )
        mc = comp["mcnemar_precision"]
        filas_dif.append(
            (
                nombre,
                _dif(comp["diferencia_precision"]),
                f"{mc.solo_a}/{mc.solo_b}, p={mc.p:.2g}",
                _dif(comp["diferencia_superados"]),
            )
        )
    imprimir(_tabla(filas))
    imprimir("")
    imprimir(_tabla(filas_dif))

    for nombre in bancos:
        datos = informe["bancos"][nombre]
        imprimir("")
        imprimir(f"Desglose por tipo de pregunta, banco {nombre}")
        filas_t = [("Tipo", "Formas", "MMC precisión", "MMC viejo", "RAG precisión", "RAG viejo")]
        for tipo, m in datos["desglose"]["mmc"].items():
            r = datos["desglose"]["rag"][tipo]
            filas_t.append(
                (
                    tipo,
                    str(m["formas"]),
                    _fmt(m["precision"]),
                    _fmt(m["superados"]),
                    _fmt(r["precision"]),
                    _fmt(r["superados"]),
                )
            )
        imprimir(_tabla(filas_t))
        imprimir(f"Episodios descartados por saliencia: {len(datos['descartados_por_saliencia'])}")
        for d in datos["descartados_por_saliencia"]:
            imprimir(f"  [{d['persona']}] {d['episodio']}")
        imprimir(f"Fallos de MMC (sin respuesta o con dato viejo): {len(datos['fallos_mmc'])}")
        for f in datos["fallos_mmc"]:
            marca = "sin respuesta" if not f["acierto"] else "con dato viejo"
            imprimir(f"  [{f['persona']}] {f['pregunta']} -> {f['esperada']!r} ({marca})")
            for texto in f["recuperados"]:
                imprimir(f"      · {texto}")

    imprimir("")
    imprimir("Ablaciones (una pieza apagada a la vez), top 3")
    cabecera = ["Configuración"]
    for nombre in bancos:
        cabecera += [f"{nombre}: precisión", f"{nombre}: viejo", f"{nombre}: p vs completo"]
    filas_a = [tuple(cabecera)]
    configuraciones: list[tuple[str, Callable[[dict[str, MemoriaEjemplo]], list]]] = [
        (n, lambda p, o=o: evaluar_mmc(proveedor, p, **o)) for n, o in ablaciones
    ]
    configuraciones += [
        ("RAG (referencia)", lambda p: evaluar_rag(proveedor, p)),
        (
            "RAG sin reescritura a tercera persona",
            lambda p: evaluar_rag(proveedor, p, reescribir=False),
        ),
    ]
    base: dict[str, list[ResultadoEvaluacion]] = {}
    for nombre_conf, correr in configuraciones:
        fila = [nombre_conf]
        registro: dict[str, Any] = {"configuracion": nombre_conf}
        for nombre, personas in bancos.items():
            resultados = correr(personas)
            base.setdefault(nombre, resultados)  # la primera configuración: MMC completo
            # McNemar pareada contra MMC completo, en aciertos.
            mc = mcnemar_exacta([r.acierto for r in resultados], [r.acierto for r in base[nombre]])
            res = {**resumen(resultados), "mcnemar_vs_completo": mc}
            registro[nombre] = res
            fila += [
                _fmt(res["precision"]),
                _fmt(res["superados"]),
                f"{mc.solo_a}/{mc.solo_b}, p={mc.p:.2g}",
            ]
        informe["ablaciones"].append(registro)
        filas_a.append(tuple(fila))
    imprimir(_tabla(filas_a))

    imprimir("")
    imprimir("Sensibilidad a k (recuerdos devueltos)")
    filas_k = [("k", *(f"{n}: MMC / RAG" for n in bancos))]
    for k in ks:
        fila = [str(k)]
        registro = {"k": k}
        for nombre, personas in bancos.items():
            m = resumen(evaluar_mmc(proveedor, personas, k=k))
            r = resumen(evaluar_rag(proveedor, personas, k=k))
            registro[nombre] = {"mmc": m, "rag": r}
            fila.append(
                f"{_fmt(m['precision'])} ({_fmt(m['superados'])} viejo) / "
                f"{_fmt(r['precision'])} ({_fmt(r['superados'])} viejo)"
            )
        informe["sensibilidad_k"].append(registro)
        filas_k.append(tuple(fila))
    imprimir(_tabla(filas_k))

    if salida is not None:
        guardar(informe, Path(salida))
        imprimir("")
        imprimir(f"Resultados guardados en {salida}/")
    return informe


def guardar(informe: dict[str, Any], salida: Path) -> None:
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "resumen.json").write_text(
        json.dumps(_a_json(informe), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    bancos = list(informe["bancos"])
    with open(salida / "ablaciones.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["configuracion", *(f"{b}_{m}" for b in bancos for m in ("precision", "superados"))]
        )
        for a in informe["ablaciones"]:
            w.writerow(
                [
                    a["configuracion"],
                    *(f"{a[b][m]:.4f}" for b in bancos for m in ("precision", "superados")),
                ]
            )
    with open(salida / "detalle_mmc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["banco", "persona", "pregunta", "esperada", "acierto", "obsoleto", "recuperados"]
        )
        for b in bancos:
            for d in informe["bancos"][b]["detalle_mmc"]:
                w.writerow(
                    [
                        b,
                        d["persona"],
                        d["pregunta"],
                        d["esperada"],
                        int(d["acierto"]),
                        int(d["obsoleto"]),
                        " || ".join(d["recuperados"]),
                    ]
                )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--remuestreos", type=int, default=REMUESTREOS_DEFECTO)
    parser.add_argument("--semilla", type=int, default=SEMILLA_DEFECTO)
    parser.add_argument("--salida", type=Path, default=SALIDA_DEFECTO)
    args = parser.parse_args(argv)

    from mmc.embeddings import ProveedorEmbeddings

    print("Cargando modelo de embeddings...")
    ejecutar(
        ProveedorEmbeddings(),
        remuestreos=args.remuestreos,
        semilla=args.semilla,
        salida=args.salida,
    )


if __name__ == "__main__":
    main()
