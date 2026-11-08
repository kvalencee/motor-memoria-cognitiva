from mmc.controlador.saliencia import calcular_novedad, calcular_prioridad, calcular_saliencia


def test_novedad_maxima_sin_memoria_previa(proveedor_fake):
    nuevo = proveedor_fake.codificar("algo nuevo")
    assert calcular_novedad(nuevo, []) == 1.0


def test_novedad_baja_para_contenido_casi_identico(proveedor_fake):
    existente = proveedor_fake.codificar("el usuario vive en monterrey")
    nuevo = proveedor_fake.codificar("el usuario vive en monterrey")
    assert calcular_novedad(nuevo, [existente]) < 0.05


def test_sin_clasificador_la_utilidad_queda_sin_estimar(proveedor_fake):
    resultado = calcular_saliencia(proveedor_fake.codificar("fui al cine"), [], texto="fui al cine")

    assert resultado.utilidad is None
    assert resultado.prioridad == 0.0
    assert resultado.total == resultado.novedad


def test_la_utilidad_del_clasificador_suma_al_total(proveedor_fake):
    resultado = calcular_saliencia(proveedor_fake.codificar("x"), [], utilidad=0.4)

    assert resultado.total == resultado.novedad + 0.4


def test_prioridad_por_marcadores_sin_importar_acentos_ni_mayusculas():
    assert calcular_prioridad("Soy ALÉRGICA a la penicilina") == 1.0
    assert calcular_prioridad("No olvides que el lunes es mi cumpleaños") == 1.0
    assert calcular_prioridad("Fui al cine con mi hermana") == 0.0
