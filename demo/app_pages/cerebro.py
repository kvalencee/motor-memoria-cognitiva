"""Cerebro sin LLM: el sistema hace preguntas, cada respuesta se guarda como
hecho o episodio (lo decide la pregunta, no un modelo), y la página muestra todo
el recorrido: cómo se vectoriza el texto, dónde se acomoda, cómo se guarda y
cómo se recupera."""

from __future__ import annotations

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from banco_pruebas.personas import EJEMPLOS
from demo.cerebro import (
    AnalisisBusqueda,
    AnalisisGuardado,
    Cerebro,
    id_de_nodo,
    mapa_de_significado,
)
from demo.estilo import CAJA_CHAT, COLUMNA_FIJA, encabezado_memoria, encabezado_pagina
from demo.flujo_animado import PasoFlujo, flujo_animado
from demo.grafo import grafo_a_html
from demo.recursos import cargar_proveedor
from mmc.embeddings import DetalleVector
from mmc.modelos import Episodio, Hecho, Recuerdo
from mmc.motor import MotorMemoria
from mmc.palabras import palabras_compartidas
from mmc.visualizacion import construir_grafo_memoria

COLORES_MAPA = {
    "hecho": "#2F5F8A",
    "superado": "#A3ACB5",
    "episodio": "#2E7D6B",
    "consulta": "#E8A33D",
}

# Diagrama de flujo de datos (DFD): la entidad externa en rectángulo, los procesos
# numerados en rectángulos redondeados, los almacenes de datos en cilindros y, en cada
# flecha, el dato que viaja. No hay decisiones: un DFD muestra por dónde pasan los datos.
_NODOS_DFD = [
    'U["Usuario"]:::entidad',
    'P1("1.0 Vectorizar")',
    'P2("2.0 Clasificar según la pregunta")',
    'P3("3.0 Versionar el hecho")',
    'P4("4.0 Filtrar por saliencia")',
    'P5("5.0 Buscar por similitud")',
    'P6("6.0 Olvidar lo que no se usa")',
    'P7("7.0 Consolidar patrones")',
    'D1[("D1 · Hechos")]',
    'D2[("D2 · Episodios")]',
    'D3[("D3 · Frío")]',
]
_FLUJOS_DFD = [
    ("U", "P1", "respuesta o pregunta"),
    ("P1", "P2", "texto + vector de 384"),
    ("P2", "P3", "hecho con su clave"),
    ("D1", "P3", "versión vigente"),
    ("P3", "D1", "versión nueva y la anterior superada"),
    ("P2", "P4", "episodio + vector"),
    ("D2", "P4", "vectores de los episodios"),
    ("P4", "D2", "episodio nuevo"),
    ("P1", "P5", "vector de la pregunta"),
    ("D1", "P5", "hechos vigentes"),
    ("D2", "P5", "episodios"),
    ("P5", "U", "recuerdos más parecidos"),
    ("P5", "D2", "último acceso"),
    ("D2", "P6", "episodios sin uso"),
    ("P6", "D3", "episodios congelados"),
    ("D2", "P7", "episodios que se repiten"),
    ("P7", "D1", "hecho que resume el patrón"),
]
# Índice de cada flecha en el diagrama (Mermaid las numera en el orden en que se definen).
_FLUJO = {(origen, destino): i for i, (origen, destino, _) in enumerate(_FLUJOS_DFD)}

DIAGRAMA = (
    "\n".join(
        [
            "flowchart TB",
            *(f"    {nodo}" for nodo in _NODOS_DFD),
            *(f'    {origen} -->|"{dato}"| {destino}' for origen, destino, dato in _FLUJOS_DFD),
            "    classDef default fill:#FFFDF8,stroke:#D9D2C3,color:#45505C",
            "    classDef entidad fill:#13212E,stroke:#13212E,stroke-width:2px,color:#F6F4EF",
            "    classDef recorrido fill:#E1EAF2,stroke:#2F5F8A,color:#13212E",
            "    classDef actual fill:#E8A33D,stroke:#94540F,color:#13212E,stroke-width:3px",
            "    linkStyle default stroke:#A3ACB5,color:#5D6874",
        ]
    )
    + "\n"
)

LEYENDA_DFD = (
    "Diagrama de flujo de datos. Rectángulo azul marino: entidad externa · rectángulos "
    "redondeados: procesos · cilindros: almacenes de datos · cada flecha dice qué dato viaja."
)

NOMBRES_PASO = {
    "U": "Usuario",
    "P1": "1.0 Vectorizar",
    "P2": "2.0 Clasificar según la pregunta",
    "P3": "3.0 Versionar el hecho",
    "P4": "4.0 Filtrar por saliencia",
    "P5": "5.0 Buscar por similitud",
    "P6": "6.0 Olvidar lo que no se usa",
    "P7": "7.0 Consolidar patrones",
    "D1": "D1 · Hechos",
    "D2": "D2 · Episodios",
    "D3": "D3 · Frío",
}

# Qué hace cada nodo en general: se muestra al hacer clic en uno que no se usó.
DESCRIPCIONES_PASO = {
    "U": "Manda respuestas y preguntas, y recibe los recuerdos encontrados.",
    "P1": "Convierte cualquier texto en un vector de 384 números: piezas, Transformer, promedio y normalización.",
    "P2": "Decide si la respuesta es un hecho o un episodio; aquí lo decide la pregunta, no un modelo.",
    "P3": "Solo con hechos: lee de D1 la versión vigente de la clave y escribe la nueva; la anterior queda superada.",
    "P4": "Solo con episodios: compara contra los episodios de D2 y descarta los que no son novedosos.",
    "P5": "Solo al preguntar: compara el vector de la pregunta contra D1 y D2 y regresa los más parecidos.",
    "P6": "Pasa a D3 los episodios que nadie ha recordado en N días; los prioritarios (alergias, cumpleaños…) nunca. En esta página no se ejecuta.",
    "P7": "Agrupa episodios que tratan de lo mismo (3 o más) y guarda en D1 un hecho que resume el patrón. Se ejecuta con el botón Consolidar.",
    "D1": "Almacén de hechos: una versión vigente por clave; las anteriores quedan superadas.",
    "D2": "Almacén de episodios: lo que pasó, con su fecha y su último acceso.",
    "D3": "Almacén frío: episodios olvidados; se conservan para auditoría, pero ya no se buscan.",
}


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _insignia(texto: str, color: str) -> str:
    return f":{color}-badge[{texto.replace('[', '(').replace(']', ')')}]"


def _momento(momento: datetime | None) -> str:
    return momento.strftime("%Y-%m-%d %H:%M:%S") if momento else "—"


def _recuerdo_por_id(motor: MotorMemoria, id: str | None) -> Recuerdo | None:
    if id is None:
        return None
    return motor.semantica.obtener(id) or motor.episodica.obtener(id)


# ---------------------------------------------------------------- gráficas


def _mapa_de_calor(matriz: np.ndarray, filas: list[str], descripcion: str) -> None:
    n, dimension = matriz.shape
    datos = pd.DataFrame(
        {
            "Fila": np.repeat(filas, dimension),
            "Dimensión": np.tile(np.arange(dimension), n),
            "Valor": matriz.ravel(),
        }
    )
    # Escala al percentil 98 para que unos pocos valores extremos no dejen todo pálido.
    limite = float(np.percentile(np.abs(matriz), 98)) or 1.0
    grafica = (
        alt.Chart(datos)
        .mark_rect()
        .encode(
            x=alt.X("Dimensión:O", axis=None),
            y=alt.Y("Fila:N", sort=filas, title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color(
                "Valor:Q",
                scale=alt.Scale(
                    scheme="redblue", domain=[-limite, limite], reverse=True, clamp=True
                ),
                legend=None,
            ),
            tooltip=["Fila", "Dimensión", alt.Tooltip("Valor:Q", format=".3f")],
        )
        .properties(height=max(26, 24 * n))
    )
    st.altair_chart(grafica, width="stretch", alt=descripcion)


def _mapa_del_espacio(
    motor: MotorMemoria,
    consulta: tuple[str, np.ndarray] | None,
    centro_id: str | None,
    vecinos: set[str],
) -> None:
    puntos = mapa_de_significado(motor, consulta)
    if len(puntos) < 2:
        st.caption("Hacen falta al menos dos recuerdos para dibujar el mapa.")
        return

    filas = [
        {
            "capa": "punto",
            "x": p.x,
            "y": p.y,
            "Recuerdo": p.texto,
            "Etiqueta": p.texto if len(p.texto) <= 26 else p.texto[:25] + "…",
            "Tipo": p.tipo,
            "id": p.id,
            "par": None,
        }
        for p in puntos
    ]
    centro = next(
        (f for f in filas if (f["Tipo"] == "consulta" if consulta else f["id"] == centro_id)),
        None,
    )
    if centro is not None:
        cercanos = [f for f in filas if f["id"] in vecinos]
        for par, vecino in enumerate(cercanos):
            for extremo in (centro, vecino):
                filas.append({"capa": "linea", "x": extremo["x"], "y": extremo["y"], "par": par})

    # Una sola tabla con todas las capas: esta versión de Streamlit no dibuja capas
    # de Altair que vienen de tablas distintas.
    base = alt.Chart(pd.DataFrame(filas)).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None)
    )
    puntos_ = base.transform_filter(alt.datum.capa == "punto")
    escala = alt.Scale(domain=list(COLORES_MAPA), range=list(COLORES_MAPA.values()))
    grafica = (
        base.transform_filter(alt.datum.capa == "linea")
        .mark_line(strokeDash=[4, 3], color="#94540F", opacity=0.8)
        .encode(detail="par:N")
        + puntos_.mark_circle(size=150, opacity=0.95).encode(
            color=alt.Color("Tipo:N", scale=escala, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Tipo:N", "Recuerdo:N"],
        )
        + puntos_.mark_text(align="left", dx=9, fontSize=10, color="#45505C").encode(
            text="Etiqueta:N"
        )
    )
    st.altair_chart(
        grafica.properties(height=340),
        width="stretch",
        alt="Mapa 2D de los recuerdos según su significado",
    )


def _huella(vector: np.ndarray, columnas: int = 32) -> None:
    """El vector final acomodado en una cuadrícula, como una huella del significado."""
    renglones = vector.size // columnas
    cuadricula = vector[: renglones * columnas].reshape(renglones, columnas)
    datos = pd.DataFrame(
        {
            "Renglón": np.repeat(np.arange(renglones), columnas),
            "Columna": np.tile(np.arange(columnas), renglones),
            "Dimensión": np.arange(renglones * columnas),
            "Valor": cuadricula.ravel(),
        }
    )
    limite = float(np.percentile(np.abs(vector), 98)) or 1.0
    grafica = (
        alt.Chart(datos)
        .mark_rect()
        .encode(
            x=alt.X("Columna:O", axis=None),
            y=alt.Y("Renglón:O", axis=None),
            color=alt.Color(
                "Valor:Q",
                scale=alt.Scale(
                    scheme="redblue", domain=[-limite, limite], reverse=True, clamp=True
                ),
                legend=None,
            ),
            tooltip=["Dimensión", alt.Tooltip("Valor:Q", format=".3f")],
        )
        .properties(height=150)
    )
    st.altair_chart(grafica, width="stretch", alt="El vector final de 384 números en cuadrícula")


# ---------------------------------------------------------------- pestañas


def _muestra(valores, n: int = 3) -> str:
    return ", ".join(f"{float(v):+.2f}" for v in valores[:n]) + ", …"


def _paso(nodo: str, flujos: list[tuple[str, str]], titulo: str, texto: str) -> PasoFlujo:
    return PasoFlujo(nodo, tuple(_FLUJO[f] for f in flujos), titulo, texto)


def _pasos_flujo(ultimo: AnalisisGuardado | AnalisisBusqueda, capas: int) -> list[PasoFlujo]:
    """El recorrido de la última operación por el DFD, con los datos reales de cada paso."""
    detalle = ultimo.detalle
    piezas = " · ".join(detalle.piezas[:8]) + (" …" if len(detalle.piezas) > 8 else "")
    vectorizar = _paso(
        "P1",
        [],
        "1.0 Vectorizar: el texto se vuelve un vector de 384 números",
        f"Lo parte en {len(detalle.piezas)} piezas ({piezas}), las pasa por el Transformer de "
        f"{capas} capas, promedia sus vectores y normaliza: [{_muestra(detalle.vector)}]. El "
        "detalle está en la pestaña Vectorización.",
    )

    if isinstance(ultimo, AnalisisBusqueda):
        traza = ultimo.traza
        elegidos = [c for c in traza.candidatos if c.seleccionado]
        superados = traza.hechos_superados_omitidos
        episodios_usados = sum(isinstance(c.recuerdo, Episodio) for c in elegidos)
        encontrados = "; ".join(
            f"«{c.recuerdo.contenido}» ({max(0.0, c.similitud):.2f})" for c in elegidos
        )
        vigentes = _plural(traza.hechos_comparados, "hecho vigente", "hechos vigentes")
        episodios = _plural(traza.episodios_comparados, "episodio", "episodios")
        recuerdos = _plural(len(elegidos), "recuerdo más parecido", "recuerdos más parecidos")
        return [
            _paso(
                "U",
                [("U", "P1")],
                "El usuario pregunta",
                f"«{ultimo.consulta}»"
                + (
                    ". Para buscar se reescribe en tercera persona, como están escritos los "
                    f"hechos: «{traza.consulta_buscada}»"
                    if traza.consulta_buscada and traza.consulta_buscada != ultimo.consulta
                    else ""
                ),
            ),
            vectorizar,
            _paso(
                "P5",
                [("P1", "P5")],
                "5.0 Buscar por similitud: llega el vector de la pregunta",
                "Va a medir el coseno entre este vector y el de cada recuerdo guardado, y a sumarle un bono por frescura: lo reciente y los hechos vigentes pesan un poco más.",
            ),
            _paso(
                "D1",
                [("D1", "P5")],
                f"D1 · Hechos: salen {vigentes}",
                (
                    "Los superados no salen del almacén: "
                    + "; ".join(f"«{h.contenido}»" for h in superados)
                    if superados
                    else "No hay versiones superadas."
                ),
            ),
            _paso(
                "D2",
                [("D2", "P5")],
                f"D2 · Episodios: salen {episodios}",
                "Participan todos los episodios; los del almacén frío, no.",
            ),
            _paso(
                "U",
                [("P5", "U"), ("P5", "D2")],
                f"Regresan los {recuerdos}",
                (encontrados or "La memoria estaba vacía")
                + ". Además, el proceso 5.0 anota en D2 el último acceso de "
                + _plural(episodios_usados, "episodio", "episodios")
                + ": recordar algo lo protege del olvido.",
            ),
        ]

    traza = ultimo.traza
    pregunta = ultimo.pregunta
    clasificar = f"La pregunta «{pregunta.texto}» ya dice qué guarda; aquí no decide ningún modelo."
    inicio = [
        _paso(
            "U",
            [("U", "P1")],
            "El usuario responde",
            f"«{traza.contenido}», a la pregunta «{pregunta.texto}»",
        ),
        vectorizar,
    ]
    if traza.tipo == "hecho":
        anterior = traza.version_anterior
        return [
            *inicio,
            _paso(
                "P2",
                [("P1", "P2")],
                f"2.0 Clasificar: es un hecho con clave {traza.clave}",
                clasificar,
            ),
            _paso(
                "P3",
                [("P2", "P3"), ("D1", "P3")],
                "3.0 Versionar: lee de D1 la versión vigente",
                (
                    f"La vigente de {traza.clave} era «{anterior.contenido}»: la nueva la reemplaza."
                    if anterior
                    else f"No había nada con la clave {traza.clave}: esta es la versión 1."
                ),
            ),
            _paso(
                "D1",
                [("P3", "D1")],
                f"D1 · Hechos: se escribe la versión {traza.numero_version}",
                f"«{traza.contenido}» queda vigente"
                + (
                    f"; «{anterior.contenido}» queda superada, con fecha de fin, sin borrarse."
                    if anterior
                    else "."
                ),
            ),
        ]

    novedad = max(0.0, float(traza.novedad or 0.0))
    guardado = traza.resultado.guardado
    if traza.comparaciones:
        cercano, parecido = traza.comparaciones[0]
        parecido = max(0.0, float(parecido))
        lectura = (
            f"Lee los vectores de {_plural(len(traza.comparaciones), 'episodio', 'episodios')} "
            f"de D2; el más parecido es «{cercano.contenido}» ({parecido:.2f}). "
            f"Novedad = 1 − {parecido:.2f}."
        )
    else:
        lectura = "D2 está vacío: es el primer episodio, novedad máxima."
    pasos = [
        *inicio,
        _paso("P2", [("P1", "P2")], "2.0 Clasificar: es un episodio", clasificar),
        _paso(
            "P4",
            [("P2", "P4"), ("D2", "P4")],
            f"4.0 Filtrar por saliencia: novedad {novedad:.2f} contra umbral {traza.umbral:.2f}",
            lectura
            + (" Pasa el filtro." if guardado else " No pasa: se descarta y no llega a D2."),
        ),
    ]
    if guardado:
        pasos.append(
            _paso(
                "D2",
                [("P4", "D2")],
                "D2 · Episodios: se escribe el episodio",
                "Con su fecha, su vector y su último acceso.",
            )
        )
    return pasos


def _pestana_flujo(ultimo: AnalisisGuardado | AnalisisBusqueda, operacion: int, capas: int) -> None:
    flujo_animado(
        definicion=DIAGRAMA,
        pasos=_pasos_flujo(ultimo, capas),
        nombres=NOMBRES_PASO,
        descripciones=DESCRIPCIONES_PASO,
        operacion=operacion,
        key="flujo_animado",
    )
    st.caption(
        f"{LEYENDA_DFD} En ámbar, el paso actual y los datos que se mueven en él; en azul, "
        "lo ya recorrido."
    )
    if isinstance(ultimo, AnalisisGuardado):
        _flujo_guardado(ultimo)
    else:
        _flujo_busqueda(ultimo)


def _flujo_guardado(analisis: AnalisisGuardado) -> None:
    traza = analisis.traza
    if traza.tipo == "hecho":
        with st.expander(
            f"Se acomodó como hecho `{traza.clave}`, versión {traza.numero_version}",
            icon=":material/key:",
            type="step",
        ):
            st.markdown(f"{_insignia('Vigente', 'blue')} {traza.contenido}")
            if traza.version_anterior:
                st.markdown(f"{_insignia('Superado', 'gray')} {traza.version_anterior.contenido}")
                st.caption("La versión anterior no se borra: queda guardada como superada.")
            else:
                st.caption("La pregunta decide la clave; era la primera vez que se respondía.")
    else:
        novedad = max(0.0, float(traza.novedad or 0.0))
        cercano = traza.comparaciones[0] if traza.comparaciones else None
        guardado = traza.resultado.guardado
        with st.expander(
            f"{'Se guardó' if guardado else 'Se descartó'} como episodio: novedad {novedad:.2f}",
            icon=":material/event:" if guardado else ":material/block:",
            type="step",
        ):
            if cercano:
                parecido = max(0.0, float(cercano[1]))
                st.latex(rf"\text{{novedad}} = 1 - {parecido:.2f} = {novedad:.2f}")
                st.caption(f"Episodio más parecido: «{cercano[0].contenido}»")
            else:
                st.caption("Era el primer episodio: novedad máxima.")
            st.caption(f"Debe superar el umbral de {traza.umbral:.2f} para guardarse.")

    with st.expander(
        "Con qué recuerdos quedó cerca", icon=":material/hub:", type="step", expanded=True
    ):
        if not analisis.relacionados:
            st.caption("Es el primer recuerdo: todavía no hay con qué compararlo.")
        for rel in analisis.relacionados:
            st.markdown(f"**{max(0.0, rel.similitud):.2f}** · {rel.recuerdo.contenido}")


def _flujo_busqueda(analisis: AnalisisBusqueda) -> None:
    traza = analisis.traza
    superados = traza.hechos_superados_omitidos
    with st.expander(
        f"Comparó contra {_plural(traza.hechos_comparados, 'hecho vigente', 'hechos vigentes')} "
        f"y {_plural(traza.episodios_comparados, 'episodio', 'episodios')}; "
        f"excluyó {_plural(len(superados), 'superado', 'superados')}",
        icon=":material/filter_alt:",
        type="step",
    ):
        for hecho in superados:
            st.markdown(f"{_insignia('Superado', 'gray')} {hecho.contenido}")
        st.caption("Los hechos superados nunca compiten: solo cuenta la versión vigente.")

    with st.expander(
        f"Se quedó con los {_plural(len(traza.seleccionados), 'más parecido', 'más parecidos')}",
        icon=":material/sort:",
        type="step",
        expanded=True,
    ):
        if traza.candidatos:
            st.dataframe(
                [
                    {
                        "Usado": c.seleccionado,
                        "Similitud": max(0.0, float(c.similitud)),
                        "Puntaje": c.puntaje,
                        "Recuerdo": c.recuerdo.contenido,
                    }
                    for c in traza.candidatos
                ],
                hide_index=True,
                alt="Recuerdos candidatos con su similitud y su puntaje",
                column_config={
                    "Usado": st.column_config.CheckboxColumn(width="small"),
                    "Similitud": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="%.2f", width="small"
                    ),
                    "Puntaje": st.column_config.NumberColumn(
                        format="%.3f",
                        width="small",
                        help="Similitud + bono por frescura; los candidatos se ordenan por este valor.",
                    ),
                    "Recuerdo": st.column_config.TextColumn(width="large"),
                },
            )
        else:
            st.caption("La memoria está vacía.")


def _explicar_piezas(piezas: list[str]) -> str:
    """Cómo leer las piezas, según el tipo de tokenizador del modelo."""
    if any(p.startswith("▁") for p in piezas):
        texto = (
            "Las piezas que empiezan con ▁ inician una palabra; las demás continúan la anterior. "
            "<s> y </s> marcan inicio y fin."
        )
    else:
        texto = "Las piezas que empiezan con ## continúan la anterior; [CLS] y [SEP] marcan inicio y fin."
    if any("query" in p or "passage" in p for p in piezas[:4]):
        texto += (
            " Al inicio va «query:» si es una pregunta o «passage:» si es un recuerdo: el modelo "
            "se entrenó así para emparejar preguntas con los textos que las responden."
        )
    return texto


def _pestana_vectorizacion(
    cerebro: Cerebro, ultimo: AnalisisGuardado | AnalisisBusqueda, proveedor
) -> None:
    detalle: DetalleVector = ultimo.detalle
    que = "tu pregunta" if isinstance(ultimo, AnalisisBusqueda) else "tu respuesta"

    with st.expander(
        f"1. Partió {que} en {_plural(len(detalle.piezas), 'pieza', 'piezas')}",
        icon=":material/content_cut:",
        type="step",
        expanded=True,
    ):
        st.markdown(
            " ".join(_insignia(f"{p} · {i}", "gray") for p, i in zip(detalle.piezas, detalle.ids))
        )
        st.caption(
            f"Cada pieza es una entrada de un vocabulario de {proveedor.tamano_vocabulario:,} y el "
            f"número es su ID. {_explicar_piezas(detalle.piezas)}"
        )

    with st.expander(
        f"2. Cada pieza pasó por el Transformer ({proveedor.capas} capas) y salió como "
        f"{detalle.por_pieza.shape[1]} números",
        icon=":material/neurology:",
        type="step",
        expanded=True,
    ):
        _mapa_de_calor(
            detalle.por_pieza,
            [f"{i:02d} {p}" for i, p in enumerate(detalle.piezas)],
            "Mapa de calor de los 384 números de cada pieza",
        )
        st.caption(
            "Cada renglón es una pieza; cada columna, una de las 384 dimensiones (rojo positivo, "
            "azul negativo). El Transformer mezcla cada pieza con las demás, así que el vector de "
            "«cine» ya depende de toda la frase."
        )

    with st.expander(
        "3. Promedió las piezas y normalizó el resultado",
        icon=":material/functions:",
        type="step",
        expanded=True,
    ):
        st.latex(
            r"\vec{v} = \frac{\tfrac{1}{n}\sum_{i=1}^{n} \vec{p}_i}"
            r"{\left\lVert \tfrac{1}{n}\sum_{i=1}^{n} \vec{p}_i \right\rVert}"
        )
        _huella(detalle.vector)
        st.caption(
            "Arriba, los 384 números del vector final en una cuadrícula de 12 × 32. "
            f"El promedio de las {len(detalle.piezas)} piezas mide {detalle.norma_promedio:.2f}; "
            "al dividirlo entre esa longitud queda un vector de longitud 1. Así todos los textos "
            "se comparan solo por dirección (significado), no por cuántas palabras tienen."
        )

    es_busqueda = isinstance(ultimo, AnalisisBusqueda)
    with st.expander(
        (
            "4. Ese vector es el que se compara contra la memoria"
            if es_busqueda
            else "4. Ese vector es lo que se guarda"
        ),
        icon=":material/search:" if es_busqueda else ":material/save:",
        type="step",
    ):
        muestra = ", ".join(f"{x:+.3f}" for x in detalle.vector[:6])
        st.code(f"[{muestra}, … ]  # {detalle.vector.size} números", language=None)
        if es_busqueda:
            st.caption("La pregunta no se guarda: su vector solo sirve para buscar.")
        else:
            st.caption(
                f"Se guarda en SQLite junto al texto, como {detalle.vector.size} números float32: "
                f"{detalle.vector.size * 4:,} bytes por recuerdo."
            )

    if isinstance(ultimo, AnalisisBusqueda):
        consulta = (ultimo.consulta, detalle.vector)
        centro_id = None
        vecinos = {r.id for r in ultimo.traza.seleccionados}
    else:
        consulta = None
        centro_id = ultimo.traza.resultado.id
        vecinos = {r.recuerdo.id for r in ultimo.relacionados}
    with st.expander(
        "5. Dónde cae en el espacio de significado",
        icon=":material/scatter_plot:",
        type="step",
        expanded=True,
    ):
        _mapa_del_espacio(cerebro.motor, consulta, centro_id, vecinos)
        st.caption(
            "Los 384 números de cada recuerdo, reducidos a 2 con PCA (los dos ejes donde más "
            "varían). Las líneas van a los recuerdos más parecidos. Es una aproximación: dos "
            "puntos cercanos aquí pueden no serlo tanto en las 384 dimensiones."
        )

    if isinstance(ultimo, AnalisisBusqueda) and ultimo.traza.seleccionados:
        mejor = ultimo.traza.seleccionados[0]
        a = detalle.vector
        b = np.asarray(mejor.embedding, dtype=np.float32)
        productos = a * b
        # Para el ejemplo se muestran las dimensiones que más aportan a la suma.
        principales = np.argsort(-np.abs(productos))[:2]
        terminos = " + ".join(
            rf"\underbrace{{({a[i]:+.2f})({b[i]:+.2f})}}_{{i={i}}}" for i in principales
        )
        with st.expander(
            f"6. El parecido es el coseno entre vectores: {float(productos.sum()):.2f}",
            icon=":material/straighten:",
            type="step",
            expanded=True,
        ):
            st.latex(
                r"\cos\theta = \frac{\vec{a}\cdot\vec{b}}{\lVert\vec{a}\rVert\,\lVert\vec{b}\rVert}"
                rf" = \sum_{{i=1}}^{{{a.size}}} a_i b_i = {terminos} + \dots"
                rf" = {float(productos.sum()):.2f}"
            )
            st.caption(
                f"Contra «{mejor.contenido}». Como los dos vectores miden 1, el coseno es solo "
                "multiplicar dimensión por dimensión y sumar las 384 multiplicaciones (arriba, las "
                "dos que más aportan): 1 es el mismo significado, 0 nada que ver."
            )


def _pestana_palabras(ultimo: AnalisisGuardado | AnalisisBusqueda) -> None:
    que = "tu pregunta" if isinstance(ultimo, AnalisisBusqueda) else "tu respuesta"
    with st.expander(
        f"Qué palabras pesan más en el significado de {que}",
        icon=":material/format_size:",
        type="step",
        expanded=True,
    ):
        frase = []
        for palabra, peso in ultimo.pesos:
            color = "orange" if peso >= 0.66 else "blue" if peso >= 0.33 else "gray"
            frase.append(_insignia(palabra, color))
        st.markdown(" ".join(frase))
        st.caption(
            "Naranja: pesa mucho · azul: pesa algo · gris: casi no cambia nada. Se mide quitando "
            "cada palabra y viendo cuánto se mueve el vector del texto."
        )

    if isinstance(ultimo, AnalisisGuardado):
        with st.expander(
            "Palabras que comparte con los recuerdos cercanos",
            icon=":material/join_inner:",
            type="step",
            expanded=True,
        ):
            for rel in ultimo.relacionados:
                comparte = " ".join(_insignia(p, "violet") for p in sorted(rel.compartidas))
                st.markdown(f"{rel.recuerdo.contenido}")
                st.caption(f"Comparten: {comparte}" if comparte else "No comparten palabras")
            st.caption(
                "La cercanía la da el vector, no las palabras iguales: dos textos pueden "
                "parecerse sin compartir ninguna palabra, o compartirlas y no parecerse."
            )
        return

    seleccionados = ultimo.traza.seleccionados
    if ultimo.aportes and seleccionados:
        with st.expander(
            "Qué palabras hicieron la conexión",
            icon=":material/link:",
            type="step",
            expanded=True,
        ):
            mejor = seleccionados[0].contenido
            comparte = palabras_compartidas(ultimo.consulta, mejor)
            st.caption(
                f"Con el recuerdo más parecido: «{mejor}»"
                + (f" · comparten: {', '.join(sorted(comparte))}" if comparte else "")
            )
            st.bar_chart(
                {
                    "Palabra": [p for p, _ in ultimo.aportes],
                    "Aporte": [a for _, a in ultimo.aportes],
                },
                x="Palabra",
                y="Aporte",
                x_label="",
                y_label="",
                horizontal=True,
                sort=False,
                height=max(140, 42 * len(ultimo.aportes)),
                alt="Cuánto acercó cada palabra de la pregunta al recuerdo encontrado",
            )
            st.caption(
                "Hacia la derecha: sin esa palabra la pregunta se parecería menos al recuerdo "
                "(ayudó). Hacia la izquierda: estorbó."
            )


def _pestana_almacenamiento(cerebro: Cerebro, ultimo: AnalisisGuardado | AnalisisBusqueda) -> None:
    motor = cerebro.motor
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Hechos vigentes", len(motor.semantica.vigentes()), border=True)
    col2.metric("Superados", len(motor.semantica.superados()), border=True)
    col3.metric("Episodios", len(motor.episodica.todos()), border=True)
    col4.metric("Frío", len(motor.frio.listar()), border=True)

    if isinstance(ultimo, AnalisisBusqueda):
        recuerdo = ultimo.traza.seleccionados[0] if ultimo.traza.seleccionados else None
        titulo = "El recuerdo más parecido, tal como está guardado"
    else:
        recuerdo = _recuerdo_por_id(motor, ultimo.traza.resultado.id)
        titulo = "Lo que se acaba de guardar, tal como quedó en la base"

    if recuerdo is not None:
        st.markdown(f"**{titulo}**")
        tabla = "hechos" if isinstance(recuerdo, Hecho) else "episodios"
        vector = recuerdo.embedding or []
        campos = {"tabla": tabla, "id": recuerdo.id}
        if isinstance(recuerdo, Hecho):
            campos |= {
                "clave": recuerdo.clave,
                "vigente": str(recuerdo.vigente),
                "valido_desde": _momento(recuerdo.valido_desde),
                "valido_hasta": _momento(recuerdo.valido_hasta),
            }
        campos |= {"contenido": recuerdo.contenido, "fecha": _momento(recuerdo.fecha)}
        if isinstance(recuerdo, Episodio):
            campos |= {
                "ultimo_acceso": _momento(recuerdo.ultimo_acceso),
                "veces_accedido": str(recuerdo.veces_accedido),
            }
        campos["embedding"] = (
            f"BLOB de {len(vector) * 4:,} bytes = {len(vector)} float32: "
            + ", ".join(f"{x:+.3f}" for x in vector[:3])
            + ", …"
        )
        st.dataframe(
            [{"Columna": k, "Valor": v} for k, v in campos.items()],
            hide_index=True,
            alt="Fila del recuerdo en la base de datos",
            column_config={"Columna": st.column_config.TextColumn(width="small")},
        )

    with st.expander("Cómo están definidas las tablas", icon=":material/table:"):
        st.code("\n\n".join(motor.esquema()), language="sql")


# ---------------------------------------------------------------- página


def _cargar_ejemplo() -> None:
    """Empieza de cero con el ejemplo elegido y cierra el menú de ejemplos."""
    opcion = st.session_state.cerebro_ejemplo  # la elegida al momento del clic
    st.session_state.cerebro = nuevo = Cerebro(cargar_proveedor())
    if opcion == "corto":
        nuevo.cargar_ejemplo()
    else:
        nuevo.precargar(EJEMPLOS[opcion])
    st.session_state.cerebro_menu_ejemplo = False


if "cerebro" not in st.session_state:
    st.session_state.cerebro = Cerebro(cargar_proveedor())
cerebro: Cerebro = st.session_state.cerebro

with encabezado_pagina("Cerebro sin LLM", ":material/psychology:"):
    with st.popover(
        "Cargar ejemplo",
        icon=":material/playlist_add:",
        key="cerebro_menu_ejemplo",
        on_change="rerun",
    ):
        st.radio(
            "Ejemplo",
            ["corto", *EJEMPLOS],
            format_func=lambda c: (
                "Respuestas cortas a las preguntas" if c == "corto" else EJEMPLOS[c].nombre
            ),
            captions=[
                "Contesta las 8 preguntas, una vez cada una.",
                *(f"{len(m.entradas)} memorias · {m.descripcion}" for m in EJEMPLOS.values()),
            ],
            key="cerebro_ejemplo",
            label_visibility="collapsed",
        )
        st.button(
            "Cargar",
            type="primary",
            help="Empieza de cero con este ejemplo.",
            on_click=_cargar_ejemplo,
        )
    if st.button(
        "Consolidar",
        icon=":material/merge:",
        help="Resume en hechos los episodios que se repiten (3 o más parecidos).",
    ):
        cerebro.consolidar()
    if st.button(
        "Reiniciar", icon=":material/restart_alt:", help="Borra la memoria y empieza de cero."
    ):
        del st.session_state.cerebro
        st.rerun()

st.caption(
    "Responde las preguntas para ir formando la memoria; luego pregúntale algo. A la derecha se "
    "ve todo el recorrido: cómo se vectoriza el texto, dónde se acomoda, cómo queda guardado y "
    "cómo se encuentra. Aquí no interviene ningún modelo de lenguaje: cada pregunta ya sabe si "
    "guarda un hecho o un episodio."
)

col_chat, col_cerebro = st.columns([5, 7], gap="large")

with col_chat, st.container(key=COLUMNA_FIJA):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Conversación", icon=":material/forum:", width="content")
        st.space("stretch")
        modo = st.segmented_control(
            "Modo",
            ["Responder", "Preguntar"],
            default="Responder",
            key="cerebro_modo",
            label_visibility="collapsed",
        )

    caja = st.container(height=480, border=True, key=CAJA_CHAT)
    if modo == "Preguntar":
        entrada = st.chat_input("Pregúntale algo, por ejemplo: ¿dónde vivo?", key="cerebro_buscar")
        if entrada:
            cerebro.buscar(entrada)
    else:
        cerebro.repetir_pregunta_pendiente()
        entrada = st.chat_input("Tu respuesta", key="cerebro_responder")
        if entrada:
            cerebro.responder(entrada)
        if st.button("Saltar pregunta", icon=":material/skip_next:", type="tertiary"):
            cerebro.saltar()

    with caja:
        for rol, texto in cerebro.mensajes:
            avatar = ":material/person:" if rol == "user" else ":material/psychology:"
            st.chat_message(rol, avatar=avatar).markdown(texto)

with col_cerebro:
    ultimo = cerebro.ultimo
    # El grafo va fijo junto al chat: se ve desde que carga y enciende lo que se escribe
    # (borde blanco) o se consulta (borde ámbar) en cada mensaje.
    encabezado_memoria(cerebro.motor)
    nuevos: frozenset[str] = frozenset()
    consultados: frozenset[str] = frozenset()
    if isinstance(ultimo, AnalisisGuardado) and ultimo.traza.resultado.guardado:
        nuevos = frozenset({f"{ultimo.traza.tipo}:{ultimo.traza.resultado.id}"})
    if isinstance(ultimo, AnalisisBusqueda):
        consultados = frozenset(id_de_nodo(r) for r in ultimo.traza.seleccionados)
    grafo = construir_grafo_memoria(cerebro.motor)
    if grafo.number_of_nodes() == 0:
        st.caption(
            "La memoria está vacía. Responde la primera pregunta o usa «Cargar ejemplo»: aquí "
            "aparece cada recuerdo y se encienden los que se escriben o se consultan."
        )
    else:
        st.iframe(
            grafo_a_html(grafo, resaltados=nuevos, alto_px=420, consultados=consultados),
            height=432,
            alt="Grafo de la memoria; se encienden los recuerdos escritos o consultados",
        )

    if ultimo is None:
        st.subheader("Cómo fluyen los datos", icon=":material/account_tree:")
        st.mermaid_chart(DIAGRAMA, alt="Diagrama de flujo de datos del motor de memoria")
        st.caption(LEYENDA_DFD)
    else:
        pestanas = st.tabs(
            [
                ":material/account_tree: Flujo de datos",
                ":material/data_array: Vectorización",
                ":material/format_size: Palabras",
                ":material/database: Almacenamiento",
            ]
        )
        with pestanas[1]:
            _pestana_vectorizacion(cerebro, ultimo, cerebro.motor.embeddings)
        with pestanas[2]:
            _pestana_palabras(ultimo)
        with pestanas[3]:
            _pestana_almacenamiento(cerebro, ultimo)
        with pestanas[0]:
            _pestana_flujo(
                ultimo, operacion=len(cerebro.mensajes), capas=cerebro.motor.embeddings.capas
            )
