from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import networkx as nx
import pyvis

_FONDO = "#13212E"  # azul marino, como los paneles oscuros de la presentación
_COLOR_POR_TIPO = {
    "nucleo": "#F6F4EF",
    "entidad": "#E9DFC9",
    "hecho": "#5B8DB8",
    "episodio": "#8CC0B3",
}
_COLOR_HECHO_SUPERADO = "#4A5D70"
_COLOR_ARISTA = "rgba(201, 212, 222, 0.26)"
_COLOR_ARISTA_NUCLEO = "rgba(201, 212, 222, 0.10)"
_COLOR_NUEVO = "#ffffff"
_COLOR_CONSULTADO = "#E8A33D"
_TAMANO_POR_TIPO = {"nucleo": 20, "entidad": 13, "hecho": 9, "episodio": 9}
_NODO_NUCLEO = "nucleo:memoria"
_MAX_ETIQUETA = 24
_MARCADOR = re.compile(r"__[A-Z_]+__")

_LEYENDA = [
    ("Entidad", _COLOR_POR_TIPO["entidad"]),
    ("Hecho vigente", _COLOR_POR_TIPO["hecho"]),
    ("Hecho superado", _COLOR_HECHO_SUPERADO),
    ("Episodio", _COLOR_POR_TIPO["episodio"]),
]

_PLANTILLA = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500&display=swap">
<style>
  html, body { margin: 0; background: transparent; }
  #marco {
    position: relative; height: __ALTO__px; border-radius: 14px; overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #1C2F40 0%, __FONDO__ 70%);
    border: 1px solid #13212E;
    font-family: "IBM Plex Sans", -apple-system, "Segoe UI", sans-serif;
  }
  #grafo { position: absolute; top: 40px; right: 0; bottom: 0; left: 0; }
  #leyenda {
    position: absolute; left: 10px; top: 10px; display: flex; flex-wrap: wrap; gap: 6px 12px;
    max-width: calc(100% - 20px); padding: 6px 10px; border-radius: 8px;
    background: rgba(19, 33, 46, 0.85); border: 1px solid rgba(201, 212, 222, 0.14);
    font-size: 11px; color: #C9D4DE; pointer-events: none; z-index: 2;
  }
  #leyenda i {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px;
  }
  div.vis-tooltip {
    position: absolute; max-width: 260px; padding: 7px 10px; border-radius: 8px;
    background: rgba(19, 33, 46, 0.96); border: 1px solid rgba(201, 212, 222, 0.25);
    color: #F6F4EF; font-size: 12px; line-height: 1.35; white-space: normal;
    pointer-events: none; z-index: 5;
  }
</style>
</head>
<body>
<div id="marco"><div id="grafo"></div><div id="leyenda">__LEYENDA__</div></div>
<script>__VIS_JS__</script>
<script>
  const NODOS = __NODOS__;
  const ARISTAS = __ARISTAS__;
  const RESALTADOS = __RESALTADOS__;
  const ATENUADO = 0.12;

  const nodos = new vis.DataSet(NODOS);
  const aristas = new vis.DataSet(ARISTAS);
  const red = new vis.Network(document.getElementById("grafo"), { nodes: nodos, edges: aristas }, {
    layout: { randomSeed: 7 },
    nodes: {
      shape: "dot",
      borderWidth: 0,
      font: { color: "#C9D4DE", size: 12, face: "IBM Plex Sans, -apple-system, sans-serif",
              strokeWidth: 4, strokeColor: "__FONDO__", vadjust: 2 },
    },
    edges: {
      width: 1, selectionWidth: 0, hoverWidth: 0,
      smooth: { type: "continuous", roundness: 0.35 },
    },
    interaction: { hover: true, tooltipDelay: 120, dragNodes: true, zoomSpeed: 0.6 },
    physics: {
      solver: "forceAtlas2Based",
      forceAtlas2Based: { gravitationalConstant: -48, centralGravity: 0.012, springLength: 100,
                          springConstant: 0.08, damping: 0.62, avoidOverlap: 0.5 },
      stabilization: { iterations: 260, fit: true },
      minVelocity: 0.4,
    },
  });

  // Al pasar el cursor por un nodo se atenúa todo menos él y sus vecinos.
  function enfocar(id) {
    const vecinos = new Set(red.getConnectedNodes(id).concat([id]));
    const conectadas = new Set(red.getConnectedEdges(id));
    nodos.update(NODOS.map((n) => ({ id: n.id, opacity: vecinos.has(n.id) ? 1 : ATENUADO })));
    aristas.update(ARISTAS.map((a) => ({
      id: a.id,
      color: { color: conectadas.has(a.id) ? "rgba(246, 244, 239, 0.75)" : "rgba(201, 212, 222, 0.05)" },
    })));
  }
  function restaurar() {
    nodos.update(NODOS.map((n) => ({ id: n.id, opacity: 1 })));
    aristas.update(ARISTAS.map((a) => ({ id: a.id, color: a.color })));
  }
  red.on("hoverNode", (evento) => enfocar(evento.node));
  red.on("blurNode", restaurar);

  // Los nodos recién escritos emiten un pulso durante unos segundos.
  const DURACION_PULSO_MS = 6000;
  const inicio = performance.now();
  red.on("afterDrawing", (ctx) => {
    const transcurrido = performance.now() - inicio;
    if (!RESALTADOS.length || transcurrido > DURACION_PULSO_MS) return;
    const fase = (transcurrido % 1500) / 1500;
    const posiciones = red.getPositions(RESALTADOS);
    for (const id of RESALTADOS) {
      const p = posiciones[id];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 12 + fase * 26, 0, 2 * Math.PI);
      ctx.strokeStyle = "rgba(255, 255, 255, " + (0.75 * (1 - fase)) + ")";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  });
  (function animar() {
    if (RESALTADOS.length && performance.now() - inicio <= DURACION_PULSO_MS + 100) {
      red.redraw();
      requestAnimationFrame(animar);
    }
  })();
</script>
</body>
</html>
"""


@cache
def _vis_js() -> str:
    """vis-network viene incluido en pyvis; se usa la versión más nueva que traiga."""
    disponibles = sorted(
        (Path(pyvis.__file__).parent / "lib").glob("vis-*/vis-network.min.js"),
        key=lambda ruta: tuple(int(n) for n in re.findall(r"\d+", ruta.parent.name)),
    )
    if not disponibles:
        raise RuntimeError("pyvis no trae vis-network; revisa la versión instalada de pyvis")
    return disponibles[-1].read_text(encoding="utf-8")


def _json_para_script(valor: object) -> str:
    return json.dumps(valor, ensure_ascii=False).replace("</", "<\\/")


def _color_nodo(datos: dict) -> str:
    if datos.get("tipo") == "hecho" and not datos.get("vigente", True):
        return _COLOR_HECHO_SUPERADO
    return _COLOR_POR_TIPO.get(datos.get("tipo"), "#93A3B3")


def _nodo_vis(nodo: str, datos: dict, grado: int, borde: str | None) -> dict:
    """`borde` marca el nodo (recién escrito o consultado) con ese color; None lo deja liso."""
    etiqueta = str(datos.get("etiqueta", nodo))
    color = _color_nodo(datos)
    return {
        "id": nodo,
        "label": (
            etiqueta if len(etiqueta) <= _MAX_ETIQUETA else etiqueta[: _MAX_ETIQUETA - 1] + "…"
        ),
        "title": etiqueta,
        "size": _TAMANO_POR_TIPO.get(datos.get("tipo"), 9) + min(grado, 8),
        "color": {
            "background": color,
            "border": borde or color,
            "highlight": {"background": color, "border": "#ffffff"},
            "hover": {"background": color, "border": "#ffffff"},
        },
        "borderWidth": 3 if borde else 0,
        "shadow": {
            "enabled": True,
            "color": borde or color,
            "size": 26 if borde else 14,
            "x": 0,
            "y": 0,
        },
    }


def _arista_vis(indice: int, origen: str, destino: str, relacion: str) -> dict:
    arista = {
        "id": f"a{indice}",
        "from": origen,
        "to": destino,
        "title": relacion,
        "color": {"color": _COLOR_ARISTA_NUCLEO if relacion == "memoria" else _COLOR_ARISTA},
    }
    if relacion == "superado_por":
        arista["dashes"] = [4, 5]
    if relacion != "memoria":
        arista["arrows"] = {"to": {"enabled": True, "scaleFactor": 0.4}}
    return arista


def _con_nucleo(grafo: nx.DiGraph) -> nx.DiGraph:
    """Devuelve una copia con un nodo central "Memoria" unido a entidades y
    episodios, para que el dibujo sea una sola constelación y no islas sueltas."""
    vista = grafo.copy()
    if vista.number_of_nodes() == 0:
        return vista
    vista.add_node(_NODO_NUCLEO, tipo="nucleo", etiqueta="Memoria")
    for nodo, datos in grafo.nodes(data=True):
        if datos.get("tipo") in ("entidad", "episodio"):
            vista.add_edge(_NODO_NUCLEO, nodo, relacion="memoria")
    return vista


def grafo_a_html(
    grafo: nx.DiGraph,
    resaltados: frozenset[str] = frozenset(),
    alto_px: int = 600,
    consultados: frozenset[str] = frozenset(),
) -> str:
    """Renderiza el grafo de memoria como HTML interactivo (vis-network) con
    estética de grafo de conocimiento: nodos como puntos con brillo, enlaces
    finos y foco en los vecinos al pasar el cursor. Los nodos en `resaltados`
    llevan borde blanco y emiten un pulso, para señalar lo recién escrito; los
    de `consultados` llevan borde ámbar, para señalar lo que se buscó para
    responder."""
    vista = _con_nucleo(grafo)
    nodos = [
        _nodo_vis(
            nodo,
            datos,
            vista.degree(nodo),
            (
                _COLOR_NUEVO
                if nodo in resaltados
                else _COLOR_CONSULTADO if nodo in consultados else None
            ),
        )
        for nodo, datos in vista.nodes(data=True)
    ]
    aristas = [
        _arista_vis(i, origen, destino, datos.get("relacion", ""))
        for i, (origen, destino, datos) in enumerate(vista.edges(data=True))
    ]
    leyenda = "".join(
        f'<span><i style="background:{color}"></i>{nombre}</span>' for nombre, color in _LEYENDA
    )
    if consultados & set(vista):
        leyenda += (
            f'<span><i style="border:2px solid {_COLOR_CONSULTADO};width:5px;height:5px">'
            "</i>Consultado</span>"
        )

    reemplazos = {
        "__ALTO__": str(alto_px),
        "__FONDO__": _FONDO,
        "__LEYENDA__": leyenda,
        "__VIS_JS__": _vis_js(),
        "__NODOS__": _json_para_script(nodos),
        "__ARISTAS__": _json_para_script(aristas),
        "__RESALTADOS__": _json_para_script(sorted(n for n in resaltados if n in vista)),
    }
    # Una sola pasada: el contenido ya insertado (texto de las memorias) no se vuelve a
    # escanear, así que una memoria que contenga "__ARISTAS__" no rompe la plantilla.
    return _MARCADOR.sub(lambda m: reemplazos.get(m.group(0), m.group(0)), _PLANTILLA)
