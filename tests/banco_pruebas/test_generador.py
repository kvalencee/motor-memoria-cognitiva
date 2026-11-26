from banco_pruebas.generador import generar_escenario


def test_misma_semilla_produce_mismo_escenario():
    a = generar_escenario(semilla=7, dias=20)
    b = generar_escenario(semilla=7, dias=20)

    assert a.eventos == b.eventos
    assert a.preguntas == b.preguntas


def test_semillas_distintas_producen_escenarios_distintos():
    a = generar_escenario(semilla=1, dias=20)
    b = generar_escenario(semilla=2, dias=20)

    assert a.eventos != b.eventos


def test_eventos_dentro_del_rango_de_dias():
    escenario = generar_escenario(semilla=1, dias=15, num_claves=3, cambios_por_clave=2)
    assert all(1 <= e.dia <= 15 for e in escenario.eventos)
    assert all(1 <= p.dia_pregunta <= 15 for p in escenario.preguntas)


def test_preguntas_tienen_respuesta_esperada_no_vacia():
    escenario = generar_escenario(semilla=3, dias=30, num_claves=2, cambios_por_clave=2)
    assert len(escenario.preguntas) > 0
    assert all(p.respuesta_esperada for p in escenario.preguntas)


def test_eventos_incluyen_hechos_y_ruido():
    escenario = generar_escenario(semilla=5, dias=10, num_claves=2, eventos_ruido_por_dia=1)
    tipos = {e.tipo for e in escenario.eventos}
    assert tipos == {"hecho", "episodio"}


def test_generar_recuerdos_es_reproducible_y_sin_episodios_repetidos():
    from banco_pruebas.generador import generar_recuerdos

    a = generar_recuerdos(2000, semilla=3)
    b = generar_recuerdos(2000, semilla=3)
    episodios = [r.texto for r in a if r.tipo == "episodio"]

    assert a == b
    assert len(episodios) == len(set(episodios))
    assert {r.tipo for r in a} == {"hecho", "episodio"}
    assert all(r.clave for r in a if r.tipo == "hecho")


def test_generar_recuerdos_chico_es_prefijo_del_grande():
    from banco_pruebas.generador import generar_recuerdos

    chico = [r.texto for r in generar_recuerdos(100)]
    grande = [r.texto for r in generar_recuerdos(1000)]

    assert grande[:100] == chico


def test_generar_recuerdos_hechos_cambian_de_valor():
    from banco_pruebas.generador import generar_recuerdos

    ultimo: dict[str, str] = {}
    for r in generar_recuerdos(3000):
        if r.tipo == "hecho":
            assert ultimo.get(r.clave) != r.texto
            ultimo[r.clave] = r.texto
