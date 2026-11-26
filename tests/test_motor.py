from datetime import datetime

import numpy as np
import pytest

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


def test_consolidar_sin_episodios_parecidos_no_hace_nada(proveedor_fake):
    motor = _motor(proveedor_fake, umbral_saliencia=0.0)
    motor.escribir("fui al cine", fecha=datetime(2024, 1, 1))

    assert motor.consolidar(ahora=datetime(2024, 2, 1)) == []
    assert motor.semantica.claves() == []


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


def test_escribir_con_traza_de_episodio_muestra_comparaciones_y_novedad(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("el gato duerme en el sillón", fecha=datetime(2024, 1, 1))
    motor.escribir("llovió toda la tarde", fecha=datetime(2024, 1, 2))

    traza = motor.escribir_con_traza("el gato duerme en el sillón", fecha=datetime(2024, 1, 3))

    assert traza.resultado.guardado is False
    mas_parecido, _ = traza.comparaciones[0]
    assert mas_parecido.contenido == "el gato duerme en el sillón"
    similitudes = [s for _, s in traza.comparaciones]
    assert similitudes == sorted(similitudes, reverse=True)
    assert traza.resultado.saliencia == pytest.approx(1 - similitudes[0], abs=1e-6)
    assert traza.umbral == motor.umbral_saliencia
    assert len(traza.embedding) == proveedor_fake.dimension


def test_escribir_con_traza_de_hecho_reporta_la_version_reemplazada(proveedor_fake):
    motor = _motor(proveedor_fake)
    primera = motor.escribir_con_traza(
        "vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 3)
    )
    segunda = motor.escribir_con_traza(
        "vive en Monterrey", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 20)
    )

    assert primera.version_anterior is None
    assert primera.numero_version == 1
    assert segunda.version_anterior.contenido == "vive en CDMX"
    assert segunda.numero_version == 2


def test_esquema_devuelve_las_tablas_de_la_memoria(proveedor_fake):
    esquema = " ".join(_motor(proveedor_fake).esquema())

    for tabla in ("episodios", "hechos", "frio"):
        assert f"CREATE TABLE {tabla}" in esquema


def test_un_episodio_poco_util_segun_el_clasificador_no_se_guarda(proveedor_fake):
    motor = _motor(proveedor_fake)

    resultado = motor.escribir("hoy está nublado", fecha=datetime(2024, 1, 1), utilidad=0.1)

    assert resultado.guardado is False
    assert resultado.motivo == "poco útil según el clasificador"


def test_lo_prioritario_se_guarda_aunque_parezca_poco_util(proveedor_fake):
    motor = _motor(proveedor_fake)

    resultado = motor.escribir(
        "me dio una reacción alérgica", fecha=datetime(2024, 1, 1), utilidad=0.1
    )

    assert resultado.guardado is True
    assert resultado.motivo == "prioritario"


def test_un_repetido_se_descarta_aunque_sea_prioritario(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("no olvides mi cumpleaños", fecha=datetime(2024, 1, 1))

    resultado = motor.escribir("no olvides mi cumpleaños", fecha=datetime(2024, 1, 2))

    assert resultado.guardado is False


def test_lo_prioritario_no_se_olvida(proveedor_fake):
    motor = _motor(proveedor_fake, dias_sin_uso=14)
    motor.escribir("fui a una fiesta aburrida", fecha=datetime(2024, 1, 1))
    motor.escribir("me diagnosticaron alergia a la penicilina", fecha=datetime(2024, 1, 2))

    motor.olvidar(ahora=datetime(2024, 3, 1))

    assert [e.contenido for e in motor.episodica.todos()] == [
        "me diagnosticaron alergia a la penicilina"
    ]


def test_a_igual_parecido_gana_el_recuerdo_mas_reciente(proveedor_fake):
    motor = _motor(proveedor_fake, umbral_saliencia=0.0, peso_recencia=0.5)
    motor.escribir("fui a nadar al club", fecha=datetime(2024, 1, 1))
    motor.escribir("fui a nadar al club deportivo", fecha=datetime(2024, 6, 1))

    traza = motor.recordar_con_traza("nadar", k=1, ahora=datetime(2024, 6, 2))

    assert traza.seleccionados[0].contenido == "fui a nadar al club deportivo"
    assert traza.candidatos[0].puntaje > traza.candidatos[0].similitud


def _motor_con_carreras(proveedor_fake):
    motor = _motor(proveedor_fake, umbral_saliencia=0.0)
    for dia, texto in enumerate(
        [
            "corrí diez kilómetros en el parque",
            "corrí doce kilómetros en el parque",
            "corrí quince kilómetros en el parque",
            "comí pozole con mi abuela",
        ],
        start=1,
    ):
        motor.escribir(texto, fecha=datetime(2024, 1, dia))
    return motor


def test_consolidar_resume_en_un_hecho_los_episodios_que_se_repiten(proveedor_fake):
    motor = _motor_con_carreras(proveedor_fake)

    resultados = motor.consolidar(ahora=datetime(2024, 2, 1), umbral=0.6)

    assert len(resultados) == 1
    resultado = resultados[0]
    assert len(resultado.episodios) == 3 and resultado.guardado and not resultado.con_llm
    assert resultado.clave.startswith("patron_")
    assert motor.semantica.obtener_vigente(resultado.clave).fuente == "consolidacion"
    assert len(motor.episodica.todos()) == 4  # los episodios se conservan


def test_consolidar_dos_veces_no_duplica_el_hecho(proveedor_fake):
    motor = _motor_con_carreras(proveedor_fake)
    motor.consolidar(ahora=datetime(2024, 2, 1), umbral=0.6)

    resultados = motor.consolidar(ahora=datetime(2024, 2, 2), umbral=0.6)

    assert resultados[0].guardado is False
    assert len(motor.semantica.historial(resultados[0].clave)) == 1


def test_consolidar_con_llm_usa_su_resumen_y_la_clave_del_catalogo(proveedor_fake):
    class LLMResumen:
        def generar(self, prompt, *, sistema=None, como_json=False):
            return '{"clave": "deporte", "contenido": "El usuario corre con frecuencia"}'

    motor = _motor_con_carreras(proveedor_fake)

    resultado = motor.consolidar(llm=LLMResumen(), ahora=datetime(2024, 2, 1), umbral=0.6)[0]

    assert resultado.con_llm
    assert resultado.clave == "deporte_usuario"
    assert motor.semantica.obtener_vigente("deporte_usuario").contenido == (
        "El usuario corre con frecuencia"
    )


class _ProveedorConNombre:
    """Envuelve los embeddings de prueba con un nombre de modelo y un desplazamiento,
    para simular que cambió el modelo."""

    def __init__(self, base, nombre, desplazamiento=0.0):
        self._base, self.nombre_modelo, self._d = base, nombre, desplazamiento
        self.calibracion = base.calibracion

    def codificar(self, texto):
        return self._base.codificar(texto) + self._d

    def codificar_consulta(self, texto):
        return self.codificar(texto)

    def codificar_lote(self, textos, *, consulta=False):
        return self._base.codificar_lote(textos) + self._d


def test_al_cambiar_de_modelo_se_recalculan_los_vectores_guardados(proveedor_fake, tmp_path):
    ruta = str(tmp_path / "mmc.db")
    viejo = _ProveedorConNombre(proveedor_fake, "modelo-viejo", desplazamiento=5.0)
    motor = MotorMemoria(viejo, ruta_db=ruta)
    motor.escribir("fui al cine con mi hermana", fecha=datetime(2024, 1, 1))
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 2))

    nuevo = _ProveedorConNombre(proveedor_fake, "modelo-nuevo")
    reabierto = MotorMemoria(nuevo, ruta_db=ruta)

    episodio = reabierto.episodica.todos()[0]
    hecho = reabierto.semantica.obtener_vigente("ciudad_usuario")
    assert np.allclose(episodio.embedding, nuevo.codificar(episodio.contenido), atol=1e-5)
    assert np.allclose(hecho.embedding, nuevo.codificar(f"ciudad: {hecho.contenido}"), atol=1e-5)


def test_con_el_mismo_modelo_no_se_recalcula_nada(proveedor_fake, tmp_path):
    ruta = str(tmp_path / "mmc.db")
    proveedor = _ProveedorConNombre(proveedor_fake, "modelo")
    MotorMemoria(proveedor, ruta_db=ruta).escribir("fui al cine", fecha=datetime(2024, 1, 1))

    llamadas = []
    proveedor.codificar_lote = lambda textos, **_: llamadas.append(textos)
    MotorMemoria(proveedor, ruta_db=ruta)

    assert llamadas == []


def test_recordar_busca_con_la_pregunta_en_tercera_persona(proveedor_fake):
    motor = _motor(proveedor_fake)
    motor.escribir("se llama Ana", tipo="hecho", clave="nombre_usuario", fecha=datetime(2024, 1, 1))

    traza = motor.recordar_con_traza("Hola, ¿cómo me llamo?")

    assert traza.consulta == "Hola, ¿cómo me llamo?"
    assert traza.consulta_buscada == "¿cómo se llama?"


def test_un_hecho_se_vectoriza_con_el_nombre_de_su_atributo(proveedor_fake):
    motor = _motor(proveedor_fake)

    motor.escribir("empezó a nadar", tipo="hecho", clave="deporte_usuario")

    hecho = motor.semantica.obtener_vigente("deporte_usuario")
    assert MotorMemoria.texto_a_vectorizar(hecho.contenido, "hecho", hecho.clave) == (
        "deporte: empezó a nadar"
    )
    assert np.allclose(hecho.embedding, proveedor_fake.codificar("deporte: empezó a nadar"))


def test_si_el_hecho_ya_empieza_con_su_atributo_no_se_repite():
    assert MotorMemoria.texto_a_vectorizar(
        "Ciudad donde vive: Monterrey", "hecho", "ciudad_usuario"
    ) == ("Ciudad donde vive: Monterrey")


def test_las_opciones_de_ablacion_vienen_encendidas(proveedor_fake):
    motor = _motor(proveedor_fake)

    assert motor.reescribir_consulta and motor.vectorizar_atributo and motor.solo_vigentes


def test_sin_reescribir_consulta_se_busca_la_pregunta_tal_cual(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:", reescribir_consulta=False)

    traza = motor.recordar_con_traza("Hola, ¿cómo me llamo?")

    assert traza.consulta_buscada == "Hola, ¿cómo me llamo?"


def test_sin_vectorizar_atributo_el_hecho_se_vectoriza_solo_con_su_texto(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:", vectorizar_atributo=False)

    motor.escribir("empezó a nadar", tipo="hecho", clave="deporte_usuario")

    hecho = motor.semantica.obtener_vigente("deporte_usuario")
    assert np.allclose(hecho.embedding, proveedor_fake.codificar("empezó a nadar"))


def test_sin_solo_vigentes_la_busqueda_ve_las_versiones_superadas(proveedor_fake):
    motor = MotorMemoria(proveedor_fake, ruta_db=":memory:", solo_vigentes=False)
    motor.escribir("vive en CDMX", tipo="hecho", clave="ciudad_usuario", fecha=datetime(2024, 1, 1))
    motor.escribir("vive en Monterrey", tipo="hecho", clave="ciudad_usuario")

    recuerdos = motor.recordar("vive en", k=5)

    assert {r.contenido for r in recuerdos} == {"vive en CDMX", "vive en Monterrey"}
