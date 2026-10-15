from datetime import datetime

from mmc.motor import MotorMemoria


def _motor(proveedor_fake, **kwargs):
    return MotorMemoria(proveedor_fake, ruta_db=":memory:", **kwargs)


def test_escribir_episodio_nuevo_se_guarda(proveedor_fake):
    motor = _motor(proveedor_fake)

    resultado = motor.escribir("el usuario se mudó a Monterrey", fecha=datetime(2024, 1, 20))

    assert resultado.guardado is True
    assert motor.episodica.obtener(resultado.id) is not None


def test_escribir_episodio_casi_identico_se_rechaza_por_saliencia(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("el usuario se mudó a Monterrey", fecha=datetime(2024, 1, 20))

    resultado = motor.escribir("el usuario se mudó a Monterrey", fecha=datetime(2024, 1, 21))

    assert resultado.guardado is False
    assert resultado.motivo == "saliencia por debajo del umbral"


def test_escribir_hecho_no_pasa_por_filtro_de_saliencia(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    resultado = motor.escribir(
        "vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 4)
    )

    assert resultado.guardado is True


def test_escribir_hecho_marca_version_anterior_como_superada(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    motor.escribir(
        "vive en Monterrey", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 20)
    )

    vigente = motor.semantica.obtener_vigente("ciudad_usuario")
    assert vigente.contenido == "vive en Monterrey"
    assert len(motor.semantica.historial("ciudad_usuario")) == 2


def test_recordar_devuelve_el_hecho_vigente(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    motor.escribir(
        "vive en Monterrey", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 20)
    )

    recuerdos = motor.recordar("en qué ciudad vive el usuario")

    contenidos = [r.contenido for r in recuerdos]
    assert "vive en Monterrey" in contenidos
    assert "vive en CDMX" not in contenidos


def test_recordar_respeta_presupuesto_de_tokens(proveedor_fake):
    motor = _motor(proveedor_fake, umbral_saliencia=0.0)
    textos = [
        "el gato duerme en el sillón",
        "llovió toda la tarde en la ciudad",
        "compró pan y leche en la tienda",
        "terminó de leer un libro nuevo",
        "salió a correr muy temprano hoy",
    ]
    for i, texto in enumerate(textos):
        motor.escribir(texto, fecha=datetime(2024, 1, i + 1))

    recuerdos = motor.recordar("evento", k=5, presupuesto_tokens=10)

    from mmc.utilidades import estimar_tokens

    assert sum(estimar_tokens(r.contenido) for r in recuerdos) <= 10
    assert len(recuerdos) < 5


def test_olvidar_mueve_episodios_viejos_a_frio(proveedor_fake):
    motor = _motor(proveedor_fake, dias_sin_uso=14)
    motor.escribir("evento viejo sin uso", fecha=datetime(2024, 1, 1))

    movidos = motor.olvidar(ahora=datetime(2024, 2, 1))

    assert movidos == 1
    assert motor.episodica.todos() == []
    assert len(motor.frio.listar(tabla_origen="episodica")) == 1


def test_verificar_encuentra_episodio(proveedor_fake):
    motor = _motor(proveedor_fake)
    resultado = motor.escribir("evento episódico", fecha=datetime(2024, 1, 1))

    info = motor.verificar(resultado.id)

    assert info["almacen"] == "episodica"


def test_verificar_encuentra_episodio_en_frio_despues_de_olvidar(proveedor_fake):
    motor = _motor(proveedor_fake, dias_sin_uso=14)
    resultado = motor.escribir("evento que se va a olvidar", fecha=datetime(2024, 1, 1))
    motor.olvidar(ahora=datetime(2024, 2, 1))

    info = motor.verificar(resultado.id)

    assert info["almacen"] == "frio"


def test_verificar_id_inexistente_devuelve_none(proveedor_fake):
    motor = _motor(proveedor_fake)
    assert motor.verificar("no-existe") is None


def test_consolidar_no_falla_y_no_hace_nada(proveedor_fake):
    motor = _motor(proveedor_fake)
    assert motor.consolidar() is None


def test_vaciar_borra_los_tres_almacenes(proveedor_fake):
    motor = _motor(proveedor_fake, dias_sin_uso=14)
    motor.escribir("evento viejo sin uso", fecha=datetime(2024, 1, 1))
    motor.olvidar(ahora=datetime(2024, 2, 1))
    motor.escribir("evento reciente", fecha=datetime(2024, 2, 1))
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 2, 1))

    motor.vaciar()

    assert motor.episodica.todos() == []
    assert motor.semantica.claves() == []
    assert motor.frio.listar() == []


def test_la_memoria_persiste_al_reabrir_el_archivo(proveedor_fake, tmp_path):
    ruta = str(tmp_path / "mmc.db")
    motor = MotorMemoria(proveedor_fake, ruta_db=ruta)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    motor.escribir("fue al cine", fecha=datetime(2024, 1, 4))

    reabierto = MotorMemoria(proveedor_fake, ruta_db=ruta)

    assert reabierto.semantica.obtener_vigente("ciudad_usuario").contenido == "vive en CDMX"
    assert [e.contenido for e in reabierto.episodica.todos()] == ["fue al cine"]


def test_recordar_con_traza_explica_que_comparo_y_por_que_eligio(proveedor_fake):
    motor = _motor(proveedor_fake, umbral_saliencia=0.0)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3))
    motor.escribir(
        "vive en Monterrey", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 20)
    )
    for i, texto in enumerate(["fue al cine", "salió a correr", "leyó un libro"]):
        motor.escribir(texto, fecha=datetime(2024, 1, i + 1))

    traza = motor.recordar_con_traza("en qué ciudad vive", k=2)

    assert traza.episodios_comparados == 3
    assert traza.hechos_comparados == 1
    assert [h.contenido for h in traza.hechos_superados_omitidos] == ["vive en CDMX"]
    assert len(traza.seleccionados) == 2
    assert [c.similitud for c in traza.candidatos] == sorted(
        (c.similitud for c in traza.candidatos), reverse=True
    )
    descartados = [c for c in traza.candidatos if not c.seleccionado]
    assert descartados and all(c.motivo == "fuera de los k más similares" for c in descartados)
    assert [r.id for r in traza.seleccionados] == [
        r.id for r in motor.recordar("en qué ciudad vive", k=2)
    ]
