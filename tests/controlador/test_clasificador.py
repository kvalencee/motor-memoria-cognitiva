from mmc.controlador.clasificador import clasificar_mensaje


class LLMFijo:
    def __init__(self, respuesta: str):
        self.respuesta = respuesta
        self.prompts: list[str] = []

    def generar(self, prompt, *, sistema=None, como_json=False):
        self.prompts.append(prompt)
        return self.respuesta


def test_clasificar_separa_hechos_y_episodios():
    llm = LLMFijo(
        '{"memorias": ['
        '{"tipo": "hecho", "clave": "ciudad_usuario", "contenido": "El usuario vive en Monterrey"},'
        '{"tipo": "episodio", "contenido": "El usuario fue al cine ayer"}]}'
    )

    memorias = clasificar_mensaje(llm, "vivo en Monterrey y ayer fui al cine")

    assert [(m.tipo, m.clave) for m in memorias] == [
        ("hecho", "ciudad_usuario"),
        ("episodio", None),
    ]


def test_clasificar_normaliza_la_clave():
    llm = LLMFijo(
        '{"memorias": [{"tipo": "hecho", "clave": " Ciudad Usuario ", "contenido": "x"}]}'
    )

    assert clasificar_mensaje(llm, "x")[0].clave == "ciudad_usuario"


def test_clasificar_descarta_hecho_sin_clave_y_tipos_desconocidos():
    llm = LLMFijo(
        '{"memorias": [{"tipo": "hecho", "contenido": "sin clave"},'
        '{"tipo": "procedimiento", "contenido": "otro"}]}'
    )

    assert clasificar_mensaje(llm, "x") == []


def test_clasificar_tolera_json_envuelto_en_texto():
    llm = LLMFijo('```json\n{"memorias": [{"tipo": "episodio", "contenido": "algo pasó"}]}\n```')

    assert len(clasificar_mensaje(llm, "x")) == 1


def test_clasificar_respuesta_mal_formada_no_guarda_nada():
    assert clasificar_mensaje(LLMFijo("no es json"), "x") == []
    assert clasificar_mensaje(LLMFijo('{"memorias": "nada"}'), "x") == []


def test_clasificar_le_pasa_al_llm_los_hechos_vigentes():
    llm = LLMFijo('{"memorias": []}')

    clasificar_mensaje(llm, "me mudé", {"ciudad_usuario": "El usuario vive en CDMX"})

    assert "ciudad_usuario: El usuario vive en CDMX" in llm.prompts[0]


def test_clasificar_acepta_el_tipo_en_mayusculas():
    llm = LLMFijo(
        '{"memorias": [{"tipo": "Hecho", "clave": "c", "contenido": "x"},'
        '{"tipo": " EPISODIO ", "contenido": "y"}]}'
    )

    assert [m.tipo for m in clasificar_mensaje(llm, "x")] == ["hecho", "episodio"]


def test_el_sinonimo_que_invente_el_llm_cae_en_la_clave_existente():
    llm = LLMFijo(
        '{"memorias": [{"tipo": "hecho", "clave": "lugar_residencia", "contenido": "x"}]}'
    )

    memorias = clasificar_mensaje(llm, "me mudé", {"ciudad_usuario": "Vive en CDMX"})

    assert memorias[0].clave == "ciudad_usuario"


def test_el_catalogo_de_claves_va_en_las_instrucciones_del_llm():
    from mmc.controlador.clasificador import _SISTEMA

    assert "ciudad_usuario" in _SISTEMA and "trabajo_usuario" in _SISTEMA


def test_la_utilidad_de_un_episodio_se_lee_y_se_acota():
    llm = LLMFijo(
        '{"memorias": [{"tipo": "episodio", "contenido": "a", "utilidad": 0.2},'
        '{"tipo": "episodio", "contenido": "b", "utilidad": 7},'
        '{"tipo": "episodio", "contenido": "c", "utilidad": "mucha"}]}'
    )

    assert [m.utilidad for m in clasificar_mensaje(llm, "x")] == [0.2, 1.0, None]
