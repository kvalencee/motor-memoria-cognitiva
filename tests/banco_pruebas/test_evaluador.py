from banco_pruebas.evaluador import ejecutar_escenario_mmc, ejecutar_escenario_rag
from banco_pruebas.generador import Escenario, EventoEscenario, PreguntaEscenario
from baselines.rag_vectorial import RAGVectorial
from mmc.motor import MotorMemoria


def _escenario_simple():
    return Escenario(
        eventos=[
            EventoEscenario(
                dia=3, texto="El usuario vive en CDMX.", tipo="hecho", clave="ciudad_usuario"
            ),
            EventoEscenario(
                dia=20, texto="El usuario vive en Monterrey.", tipo="hecho", clave="ciudad_usuario"
            ),
        ],
        preguntas=[
            PreguntaEscenario(
                dia_pregunta=10,
                pregunta="¿En qué ciudad vive el usuario?",
                clave="ciudad_usuario",
                respuesta_esperada="CDMX",
            ),
            PreguntaEscenario(
                dia_pregunta=25,
                pregunta="¿En qué ciudad vive el usuario?",
                clave="ciudad_usuario",
                respuesta_esperada="Monterrey",
            ),
        ],
    )


def test_ejecutar_escenario_mmc_devuelve_un_resultado_por_pregunta(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")
    resultados = ejecutar_escenario_mmc(motor, _escenario_simple())

    assert len(resultados) == 2
    assert all(r.sistema == "mmc" for r in resultados)


def test_ejecutar_escenario_mmc_respeta_versionado(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:")
    resultados = ejecutar_escenario_mmc(motor, _escenario_simple())

    por_dia = {10: resultados[0], 25: resultados[1]}
    assert por_dia[10].acierto is True
    assert por_dia[25].acierto is True


def test_ejecutar_escenario_rag_devuelve_un_resultado_por_pregunta(proveedor_fake):
    rag = RAGVectorial(proveedor_fake)
    resultados = ejecutar_escenario_rag(rag, _escenario_simple())

    assert len(resultados) == 2
    assert all(r.sistema == "rag_vectorial" for r in resultados)
