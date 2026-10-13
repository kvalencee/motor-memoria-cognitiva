import networkx as nx

from demo.grafo import grafo_a_html


def test_grafo_a_html_incluye_las_etiquetas_de_los_nodos():
    grafo = nx.DiGraph()
    grafo.add_node("entidad:ciudad_usuario", tipo="entidad", etiqueta="ciudad_usuario")
    grafo.add_node("hecho:1", tipo="hecho", etiqueta="vive en Monterrey", vigente=True)
    grafo.add_edge("entidad:ciudad_usuario", "hecho:1", relacion="version")

    html = grafo_a_html(grafo)

    assert "ciudad_usuario" in html
    assert "vive en Monterrey" in html


def test_grafo_a_html_grafo_vacio_no_falla():
    assert "<html" in grafo_a_html(nx.DiGraph()).lower()
