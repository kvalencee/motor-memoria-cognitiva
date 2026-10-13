from __future__ import annotations

import tempfile

import networkx as nx
from pyvis.network import Network

_COLOR_POR_TIPO = {
    "entidad": "#f59e0b",
    "hecho": "#60a5fa",
    "episodio": "#34d399",
}
_COLOR_HECHO_SUPERADO = "#4b5563"


def _color_nodo(datos: dict) -> str:
    if datos.get("tipo") == "hecho" and not datos.get("vigente", True):
        return _COLOR_HECHO_SUPERADO
    return _COLOR_POR_TIPO.get(datos.get("tipo"), "#9ca3af")


def grafo_a_html(grafo: nx.DiGraph) -> str:
    """Renderiza el grafo de memoria como HTML interactivo (pyvis), para
    incrustarlo en la demo de Streamlit."""
    red = Network(
        height="600px",
        width="100%",
        directed=True,
        bgcolor="#0e1117",
        font_color="white",
        cdn_resources="in_line",
    )

    for nodo, datos in grafo.nodes(data=True):
        etiqueta = str(datos.get("etiqueta", nodo))
        red.add_node(
            nodo,
            label=etiqueta if len(etiqueta) <= 40 else etiqueta[:37] + "...",
            title=etiqueta,
            color=_color_nodo(datos),
        )

    for origen, destino, datos in grafo.edges(data=True):
        red.add_edge(origen, destino, title=datos.get("relacion", ""))

    red.toggle_physics(True)

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as archivo_temporal:
        red.save_graph(archivo_temporal.name)
        return open(archivo_temporal.name, encoding="utf-8").read()
