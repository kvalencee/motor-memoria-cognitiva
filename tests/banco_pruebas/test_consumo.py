import json

import pytest

from banco_pruebas.consumo import ram, salida
from banco_pruebas.consumo.__main__ import main
from banco_pruebas.consumo.conversacion import generar_conversacion
from banco_pruebas.consumo.falsos import ContadorPalabras, ProveedorFalso
from banco_pruebas.consumo.tokens import (
    ContadorEstimado,
    LLMCaptura,
    prompt_rag,
    resumir_tokens,
    separar_prompt_mmc,
    simular_tokens,
)
from mmc.agente import Agente
from mmc.motor import MotorMemoria


def test_conversacion_es_determinista_y_prefijo_de_una_mas_larga():
    corta = generar_conversacion("ana", 40)
    larga = generar_conversacion("ana", 120)

    assert [t.mensaje for t in corta] == [t.mensaje for t in larga[:40]]
    assert [t.mensaje for t in generar_conversacion("ana", 40)] == [t.mensaje for t in corta]
    assert {t.tipo for t in larga} >= {"hecho", "episodio", "pregunta", "platica"}


def test_conversacion_larga_sigue_con_datos_inventados_y_cambios():
    guion = generar_conversacion("carlos", 500)
    claves = [m["clave"] for t in guion for m in t.memorias if m["tipo"] == "hecho"]

    assert len(guion) == 500
    assert len(set(claves)) > 30  # el perfil pasa del tope de 30 hechos
    assert len(claves) > len(set(claves))  # hay datos que cambian


def test_el_prompt_de_mmc_se_separa_en_sus_secciones(proveedor_fake):
    llm = LLMCaptura()
    agente = Agente(MotorMemoria(proveedor_fake, ruta_db=":memory:"), llm)
    llm.memorias = [{"tipo": "hecho", "clave": "ciudad_usuario", "contenido": "Vive en Puebla"}]
    agente.conversar("vivo en Puebla")
    agente.conversar("¿dónde vivo?")

    secciones = separar_prompt_mmc(llm.prompt_respuesta)

    assert "Vive en Puebla" in secciones.perfil
    assert "Usuario: vivo en Puebla" in secciones.conversacion
    assert secciones.mensaje == "Usuario: ¿dónde vivo?"


def test_prompt_rag_reusa_conversacion_y_mensaje_del_agente(proveedor_fake):
    agente = Agente(MotorMemoria(proveedor_fake, ruta_db=":memory:"), LLMCaptura())
    agente.historial.append(("hola", "qué tal"))

    texto = prompt_rag(agente, "¿dónde vivo?", ["El usuario vive en Puebla"])

    assert texto.startswith("Recuerdos relevantes a este mensaje:\n- El usuario vive en Puebla")
    assert texto.endswith("Usuario: hola\nAsistente: qué tal\n\nUsuario: ¿dónde vivo?")
    assert "Datos vigentes" not in texto


def test_simulacion_mmc_acotada_y_sin_memoria_crece():
    resultado = simular_tokens(80, ProveedorFalso(dim=32), ContadorPalabras(), personas=["ana"])
    por = {e: [r for r in resultado.registros if r.enfoque == e] for e in ("mmc", "sin_memoria")}

    assert len(resultado.registros) == 3 * 80
    sin = [r.tokens for r in por["sin_memoria"]]
    assert sin == sorted(sin) and sin[-1] > 5 * sin[0]
    assert max(r.conversacion for r in por["mmc"]) < 400  # solo los últimos 6 turnos
    assert all(r.hechos_perfil <= 30 for r in por["mmc"])
    ultimo = por["mmc"][-1]
    assert ultimo.tokens == (
        ultimo.sistema
        + ultimo.perfil
        + ultimo.recuerdos
        + ultimo.conversacion
        + ultimo.mensaje
        + ultimo.otros
    )


def test_resumen_por_longitud_y_tablas():
    resultado = simular_tokens(30, ProveedorFalso(dim=32), ContadorEstimado(), personas=["lucia"])
    resumen = resumir_tokens(resultado, [10, 30])

    mmc_30 = resumen["longitudes"]["30"]["mmc"]["media_personas"]
    assert mmc_30["total"] >= resumen["longitudes"]["10"]["mmc"]["media_personas"]["total"]
    assert mmc_30["con_clasificacion_total"] > mmc_30["total"]
    assert "Sin memoria" in salida.tabla_tokens(resumen)
    assert "lucia" in salida.tabla_desglose(resumen)


def test_medir_configuracion_en_el_mismo_proceso():
    for sistema in ("rag", "mmc_memoria"):
        fila = ram.derivar(
            ram.medir_configuracion(sistema, 600, embeddings="falso", consultas=2, trazar=True)
        )
        assert fila["n"] == 600
        # SQLite reserva en C (tracemalloc no lo ve); al buscar, MMC sí crea objetos de Python.
        clave = "py_carga_mb" if sistema == "rag" else "py_pico_busqueda_mb"
        assert fila[clave] > 0
        assert fila["vectores_crudos_mb"] == pytest.approx(600 * 384 * 4 / 2**20, abs=0.1)


def test_lotes_de_archivo_lee_lo_mismo_que_se_guardo(tmp_path):
    import numpy as np

    vectores = np.concatenate(list(ram.lotes_sinteticos(25, lote=10)))
    ruta = tmp_path / "v.npy"
    np.save(ruta, vectores)

    leidos = np.concatenate(list(ram.lotes_de_archivo(ruta, 25, lote=7)))

    assert np.array_equal(leidos, vectores)
    assert np.allclose(np.linalg.norm(vectores, axis=1), 1.0)


def test_script_rapido_escribe_resultados(tmp_path, capsys):
    main(
        [
            "--tokens",
            "--turnos",
            "5",
            "12",
            "--tokenizador",
            "estimado",
            "--embeddings",
            "falso",
            "--salida",
            str(tmp_path),
        ]
    )

    resumen = json.loads((tmp_path / "tokens_resumen.json").read_text(encoding="utf-8"))
    assert set(resumen["longitudes"]) == {"5", "12"}
    assert (tmp_path / "tokens_por_turno.csv").exists()
    assert "MMC + clasificador" in capsys.readouterr().out

    main(["--graficas", "--salida", str(tmp_path)])  # sin matplotlib, solo avisa
    capsys.readouterr()


def test_ram_en_subproceso_con_embeddings_falsos(tmp_path):
    filas = ram.medir_ram(
        (30,),
        sistemas=("rag",),
        embeddings="falso",
        consultas=1,
        trazar=False,
        progreso=lambda _: None,
    )
    salida.guardar_ram(filas, {}, tmp_path)

    assert [f["sistema"] for f in filas] == ["modelo", "rag"]
    assert filas[1]["datos_mb"] is not None
    assert (tmp_path / "ram.csv").exists()


def test_huella_macos_sube_al_reservar_memoria():
    import sys

    import numpy as np

    if sys.platform != "darwin":
        assert ram.huella_macos() is None
        return
    antes = ram.huella_macos()[0]
    bloque = np.ones(20_000_000)  # 160 MB
    despues = ram.huella_macos()[0]
    del bloque

    assert despues - antes > 100 * 2**20
