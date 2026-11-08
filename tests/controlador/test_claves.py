from mmc.controlador.claves import etiqueta_de_clave, normalizar_clave, resolver_clave


def test_normaliza_a_snake_case_sin_acentos():
    assert normalizar_clave("  Ciudad de Residencia ") == "ciudad_de_residencia"
    assert normalizar_clave("Profesión") == "profesion"


def test_un_sinonimo_se_traduce_a_la_clave_comun():
    assert resolver_clave("ciudad_residencia") == "ciudad_usuario"
    assert resolver_clave("Ocupación") == "trabajo_usuario"


def test_si_la_memoria_ya_usa_un_sinonimo_se_reusa_ese():
    assert resolver_clave("ciudad_usuario", ["ubicacion"]) == "ubicacion"


def test_una_clave_existente_se_respeta_aunque_no_este_en_el_catalogo():
    assert resolver_clave("nombre_del_gato_favorito", ["nombre_del_gato_favorito"]) == (
        "nombre_del_gato_favorito"
    )


def test_una_clave_desconocida_se_queda_normalizada():
    assert resolver_clave("Instrumento Favorito") == "instrumento_favorito"


def test_etiqueta_de_clave_en_palabras():
    assert etiqueta_de_clave("deporte_usuario") == "deporte"
    assert etiqueta_de_clave("comida_favorita") == "comida favorita"
