"""Recorre las páginas de la demo sin navegador. Usan el modelo de embeddings real."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "demo" / "app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("MMC_DB", str(tmp_path / "mmc.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "falsa")
    monkeypatch.setenv("MMC_DEMO_PASO_S", "0")
    return AppTest.from_file(str(APP), default_timeout=300).run()


def _sin_errores(app: AppTest) -> None:
    assert [e.value for e in app.exception] == []


@pytest.mark.slow
def test_la_pagina_del_chat_carga(app):
    _sin_errores(app)


@pytest.mark.slow
def test_la_pagina_del_cerebro_recorre_guardar_ejemplo_y_preguntar(app):
    app.switch_page("app_pages/cerebro.py").run()
    _sin_errores(app)

    app.chat_input(key="cerebro_responder").set_value("Kevin").run()
    _sin_errores(app)
    app.chat_input(key="cerebro_responder").set_value("En Puebla").run()
    app.chat_input(key="cerebro_responder").set_value("Fui al cine con mi hermana").run()
    _sin_errores(app)

    app.radio(key="cerebro_ejemplo").set_value("corto")
    next(b for b in app.button if b.label == "Cargar").click().run()
    _sin_errores(app)

    app.segmented_control(key="cerebro_modo").set_value("Preguntar").run()
    app.chat_input(key="cerebro_buscar").set_value("¿Dónde vivo?").run()
    _sin_errores(app)
    assert any("Monterrey" in m.markdown[0].value for m in app.chat_message)
    assert any(x.label.startswith("6. El parecido es el coseno") for x in app.expander)
    # Los controles del flujo viven en el navegador (componente); aquí solo se comprueba
    # que la pestaña se arma sin errores.
    assert any("En ámbar, el paso actual" in c.value for c in app.caption)

    app.segmented_control(key="cerebro_modo").set_value("Responder").run()
    _sin_errores(app)


@pytest.mark.slow
def test_la_pagina_del_cerebro_precarga_una_memoria_grande(app):
    app.switch_page("app_pages/cerebro.py").run()
    app.radio(key="cerebro_ejemplo").set_value("lucia")
    next(b for b in app.button if b.label == "Cargar").click().run()
    _sin_errores(app)
    assert any("Cargué la memoria de Lucía" in m.markdown[0].value for m in app.chat_message)

    app.segmented_control(key="cerebro_modo").set_value("Preguntar").run()
    app.chat_input(key="cerebro_buscar").set_value("¿Cómo se llaman sus gatos?").run()
    _sin_errores(app)
    assert any("Wasabi" in m.markdown[0].value for m in app.chat_message)


@pytest.mark.slow
def test_el_chat_reemplaza_su_memoria_con_un_ejemplo(app):
    app.selectbox(key="chat_ejemplo").set_value("carlos")
    next(b for b in app.button if b.label == "Reemplazar mi memoria").click().run()
    _sin_errores(app)
    insignias = [m.value for m in app.markdown]
    # claves distintas de Carlos y sus episodios
    assert any("14 hechos" in v for v in insignias)
    assert any("44 episodios" in v for v in insignias)


@pytest.mark.slow
def test_consolidar_desde_las_dos_paginas(app):
    app.selectbox(key="chat_ejemplo").set_value("carlos")
    next(b for b in app.button if b.label == "Reemplazar mi memoria").click().run()
    next(b for b in app.button if b.label == "Consolidar ahora").click().run()
    _sin_errores(app)
    assert any("Nuevo hecho" in m.value for m in app.markdown)

    app.switch_page("app_pages/cerebro.py").run()
    app.radio(key="cerebro_ejemplo").set_value("carlos")
    next(b for b in app.button if b.label == "Cargar").click().run()
    next(b for b in app.button if b.label == "Consolidar").click().run()
    _sin_errores(app)
    assert any("Consolidé" in m.markdown[0].value for m in app.chat_message)


def _modelo_local_en_cache() -> bool:
    from huggingface_hub import try_to_load_from_cache

    from mmc.llm_local import MODELO_LOCAL_DEFECTO, mlx_disponible

    return mlx_disponible() and isinstance(
        try_to_load_from_cache(MODELO_LOCAL_DEFECTO, "config.json"), str
    )


@pytest.mark.slow
@pytest.mark.skipif(not _modelo_local_en_cache(), reason="requiere mlx-lm y el modelo local")
def test_el_chat_conversa_con_el_modelo_local(app):
    app.segmented_control(key="chat_modelo").set_value("Modelo local").run()
    app.chat_input[0].set_value("Hola, me llamo Kevin y vivo en Puebla").run()
    _sin_errores(app)
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert any("Modelo local" in e.label for e in app.expander)
