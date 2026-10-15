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


def test_grafo_a_html_resalta_los_nodos_indicados():
    grafo = nx.DiGraph()
    grafo.add_node("hecho:1", tipo="hecho", etiqueta="vive en Monterrey", vigente=True)

    assert 'const RESALTADOS = ["hecho:1"]' in grafo_a_html(
        grafo, resaltados=frozenset({"hecho:1"})
    )
    assert "const RESALTADOS = []" in grafo_a_html(grafo)


def test_grafo_a_html_une_entidades_y_episodios_a_un_nucleo():
    grafo = nx.DiGraph()
    grafo.add_node("entidad:ciudad_usuario", tipo="entidad", etiqueta="ciudad_usuario")
    grafo.add_node("episodio:1", tipo="episodio", etiqueta="fue al cine")

    html = grafo_a_html(grafo)

    assert html.count('"title": "memoria"') == 2
    assert grafo.number_of_nodes() == 2


def test_grafo_a_html_no_deja_cerrar_el_script_desde_una_etiqueta():
    grafo = nx.DiGraph()
    grafo.add_node("episodio:1", tipo="episodio", etiqueta="</script><b>hola")

    assert "</script><b>hola" not in grafo_a_html(grafo)


def test_grafo_a_html_marca_los_consultados_y_agrega_su_leyenda():
    grafo = nx.DiGraph()
    grafo.add_node("hecho:1", tipo="hecho", etiqueta="vive en Monterrey", vigente=True)

    assert "Consultado" in grafo_a_html(grafo, consultados=frozenset({"hecho:1"}))
    assert "Consultado" not in grafo_a_html(grafo)


def test_una_memoria_con_texto_de_marcador_no_corrompe_la_plantilla():
    grafo = nx.DiGraph()
    grafo.add_node("hecho:1", tipo="hecho", etiqueta="dice __ARISTAS__ y __ALTO__", vigente=True)

    html = grafo_a_html(grafo)

    assert "dice __ARISTAS__ y __ALTO__" in html
    assert "const ARISTAS = [" in html
