import json

import numpy as np

from banco_pruebas import validacion
from banco_pruebas.ejecutar_comparacion import BANCOS
from banco_pruebas.evaluador import evaluar_personas_mmc, evaluar_personas_rag
from banco_pruebas.personas import EJEMPLOS
from banco_pruebas.personas_validacion import EJEMPLOS_VALIDACION


def test_ejecutar_comparacion_ofrece_los_dos_bancos_y_el_original_por_defecto():
    assert BANCOS == {"original": EJEMPLOS, "validacion": EJEMPLOS_VALIDACION}


def test_el_evaluador_corre_el_banco_que_se_le_pida(proveedor_fake):
    banco = {"iker": EJEMPLOS_VALIDACION["iker"]}

    mmc = evaluar_personas_mmc(proveedor_fake, personas=banco)
    rag = evaluar_personas_rag(proveedor_fake, personas=banco)

    formas = 2 * len(banco["iker"].preguntas)
    assert len(mmc) == len(rag) == formas
    assert all(r.id_pregunta.startswith("iker: ") for r in mmc + rag)


def test_el_cache_de_embeddings_da_los_mismos_vectores(proveedor_fake):
    con_cache = validacion.ProveedorConCache(proveedor_fake)

    assert np.allclose(con_cache.codificar("hola mundo"), proveedor_fake.codificar("hola mundo"))
    assert np.allclose(con_cache.codificar_consulta("hola"), proveedor_fake.codificar("hola"))
    assert con_cache.codificar_lote(["a b", "c"]).shape == (2, proveedor_fake.dimension)


def test_etiquetas_de_formas_marca_cambios_y_formas(proveedor_fake):
    banco = {"iker": EJEMPLOS_VALIDACION["iker"]}

    etiquetas = validacion.etiquetas_de_formas(banco)

    assert len(etiquetas) == 2 * len(banco["iker"].preguntas)
    assert "cambio" in etiquetas[0] and "directa" in etiquetas[0]
    assert "parafraseada" in etiquetas[1]


def test_validacion_completa_con_embeddings_falsos(proveedor_fake, tmp_path):
    bancos = {"a": {"ana": EJEMPLOS["ana"]}, "b": {"iker": EJEMPLOS_VALIDACION["iker"]}}

    informe = validacion.ejecutar(
        proveedor_fake,
        bancos=bancos,
        ks=(3,),
        remuestreos=100,
        salida=tmp_path,
        imprimir=lambda _texto: None,
    )

    assert set(informe["bancos"]) == {"a", "b"}
    for archivo in ("resumen.json", "ablaciones.csv", "detalle_mmc.csv"):
        assert (tmp_path / archivo).exists()
    json.loads((tmp_path / "resumen.json").read_text(encoding="utf-8"))
    # Con todo apagado, MMC es un RAG plano sin reescritura: deben dar lo mismo.
    filas = {a["configuracion"]: a for a in informe["ablaciones"]}
    todo_apagado = filas["todo apagado (debe igualar al RAG sin reescritura)"]
    rag_sin = filas["RAG sin reescritura a tercera persona"]
    for banco in bancos:
        assert todo_apagado[banco]["precision"] == rag_sin[banco]["precision"]
        assert todo_apagado[banco]["superados"] == rag_sin[banco]["superados"]
