from __future__ import annotations

import networkx as nx

from mmc.motor import MotorMemoria


def construir_grafo_memoria(motor: MotorMemoria) -> nx.DiGraph:
    """Arma una vista de grafo de la memoria actual: cada entidad semántica
    (clave) con su historial de versiones, y los episodios encadenados en el
    tiempo. Es una visualización ligera para que se vea la estructura de la
    memoria en la demo; no es todavía la recuperación por grafo real de
    Fase 2+ (mmc/recuperacion/expansion_grafo.py)."""
    grafo = nx.DiGraph()

    for clave in motor.semantica.claves():
        nodo_entidad = f"entidad:{clave}"
        grafo.add_node(nodo_entidad, tipo="entidad", etiqueta=clave)

        anterior = None
        for hecho in motor.semantica.historial(clave):
            nodo_hecho = f"hecho:{hecho.id}"
            grafo.add_node(
                nodo_hecho,
                tipo="hecho",
                etiqueta=hecho.contenido,
                vigente=hecho.vigente,
            )
            grafo.add_edge(nodo_entidad, nodo_hecho, relacion="version")
            if anterior is not None:
                grafo.add_edge(anterior, nodo_hecho, relacion="superado_por")
            anterior = nodo_hecho

    anterior_episodio = None
    for episodio in sorted(motor.episodica.todos(), key=lambda e: e.fecha):
        nodo_episodio = f"episodio:{episodio.id}"
        grafo.add_node(nodo_episodio, tipo="episodio", etiqueta=episodio.contenido)
        if anterior_episodio is not None:
            grafo.add_edge(anterior_episodio, nodo_episodio, relacion="siguiente")
        anterior_episodio = nodo_episodio

    return grafo
