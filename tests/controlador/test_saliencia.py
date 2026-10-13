from mmc.controlador.saliencia import calcular_novedad, calcular_saliencia


def test_novedad_maxima_sin_memoria_previa(proveedor_fake):
    nuevo = proveedor_fake.codificar("algo nuevo")
    assert calcular_novedad(nuevo, []) == 1.0


def test_novedad_baja_para_contenido_casi_identico(proveedor_fake):
    existente = proveedor_fake.codificar("el usuario vive en monterrey")
    nuevo = proveedor_fake.codificar("el usuario vive en monterrey")
    assert calcular_novedad(nuevo, [existente]) < 0.05


def test_calcular_saliencia_usa_solo_novedad_en_fase_1(proveedor_fake):
    nuevo = proveedor_fake.codificar("contenido nuevo")
    resultado = calcular_saliencia(nuevo, [])
    assert resultado.utilidad == 0.0
    assert resultado.prioridad == 0.0
    assert resultado.total == resultado.novedad
