from demo.cerebro import EJEMPLO, PREGUNTAS, AnalisisBusqueda, Cerebro, mapa_de_significado


def test_empieza_con_la_primera_pregunta(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)

    assert cerebro.mensajes == [("assistant", PREGUNTAS[0].texto)]


def test_responder_un_hecho_lo_guarda_con_la_clave_de_la_pregunta(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)

    analisis = cerebro.responder("Ana")

    hecho = cerebro.motor.semantica.obtener_vigente("nombre_usuario")
    assert hecho.contenido == "Nombre: Ana"
    assert analisis.detalle.piezas == ["nombre:", "ana"]
    assert [p for p, _ in analisis.pesos] == ["Nombre", "Ana"]
    assert cerebro.mensajes[-1] == ("assistant", PREGUNTAS[1].texto)


def test_responder_un_episodio_guarda_la_respuesta_tal_cual(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)
    cerebro.saltar()
    cerebro.saltar()

    cerebro.responder("Fui al cine con mi hermana")

    assert [e.contenido for e in cerebro.motor.episodica.todos()] == ["Fui al cine con mi hermana"]


def test_el_ejemplo_versiona_la_ciudad(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)

    cerebro.cargar_ejemplo()

    versiones = cerebro.motor.semantica.historial("ciudad_usuario")
    assert [h.contenido for h in versiones] == [
        "Ciudad donde vive: En la Ciudad de México",
        "Ciudad donde vive: Ahora vivo en Monterrey",
    ]
    assert cerebro.indice == len(EJEMPLO)
    assert "Reemplaza a" in cerebro.mensajes[-2][1]


def test_buscar_responde_con_lo_recordado_y_explica_las_palabras(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)
    cerebro.cargar_ejemplo()

    analisis = cerebro.buscar("ciudad donde vive")

    assert isinstance(analisis, AnalisisBusqueda)
    assert analisis.traza.seleccionados
    assert cerebro.mensajes[-1][1].startswith("Esto es lo que recuerdo:")
    assert [p for p, _ in analisis.aportes] == ["ciudad", "donde", "vive"]


def test_volver_a_responder_repite_la_pregunta_pendiente(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)
    cerebro.buscar("hola")

    cerebro.repetir_pregunta_pendiente()
    cerebro.repetir_pregunta_pendiente()

    assert cerebro.mensajes[-1] == ("assistant", PREGUNTAS[0].texto)
    assert cerebro.mensajes.count(("assistant", PREGUNTAS[0].texto)) == 2


def test_el_mapa_tiene_un_punto_por_recuerdo_y_otro_para_la_consulta(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)
    cerebro.cargar_ejemplo()
    analisis = cerebro.buscar("ciudad donde vive")

    puntos = mapa_de_significado(cerebro.motor, ("ciudad donde vive", analisis.detalle.vector))

    tipos = [p.tipo for p in puntos]
    assert tipos.count("consulta") == 1
    assert tipos.count("superado") == 1
    assert len(puntos) == (
        len(cerebro.motor.semantica.vigentes())
        + len(cerebro.motor.semantica.superados())
        + len(cerebro.motor.episodica.todos())
        + 1
    )


def test_el_mapa_vacio_no_falla(proveedor_fake):
    assert mapa_de_significado(Cerebro(proveedor_fake).motor) == []


def test_consolidar_cuenta_en_el_chat_lo_que_resumio(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)
    cerebro.motor.umbral_consolidacion = 0.6
    cerebro.motor.umbral_saliencia = 0.0  # los embeddings de prueba ven estos como repetidos
    for texto in [
        "corrí diez kilómetros en el parque",
        "corrí doce kilómetros en el parque",
        "corrí quince kilómetros en el parque",
    ]:
        cerebro.motor.escribir(texto)

    cerebro.consolidar()

    assert cerebro.mensajes[-1][1].startswith("Consolidé")
    assert any(c.startswith("patron_") for c in cerebro.motor.semantica.claves())


def test_consolidar_sin_patrones_lo_dice(proveedor_fake):
    cerebro = Cerebro(proveedor_fake)

    cerebro.consolidar()

    assert cerebro.mensajes[-1][1].startswith("No encontré")
