from __future__ import annotations

from datetime import date, datetime

import streamlit as st
import streamlit.components.v1 as components

from banco_pruebas.evaluador import ejecutar_escenario_mmc, ejecutar_escenario_rag
from banco_pruebas.generador import generar_escenario
from banco_pruebas.metricas import precision, tabla_comparativa, tokens_promedio
from baselines.rag_vectorial import RAGVectorial
from demo.grafo import grafo_a_html
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria
from mmc.visualizacion import construir_grafo_memoria

st.set_page_config(page_title="MMC — Motor de Memoria Cognitiva", layout="wide")


@st.cache_resource
def cargar_proveedor() -> ProveedorEmbeddings:
    return ProveedorEmbeddings()


@st.cache_resource
def crear_motor() -> MotorMemoria:
    return MotorMemoria(cargar_proveedor(), ruta_db=":memory:")


@st.cache_resource
def crear_rag() -> RAGVectorial:
    return RAGVectorial(cargar_proveedor())


motor = crear_motor()

st.title("MMC — Motor de Memoria Cognitiva")
st.caption(
    "Fase 0 + Fase 1: memoria episódica, semántica versionada, saliencia simple y olvido simple — sin LLM todavía."
)

tab_memoria, tab_grafo, tab_comparacion = st.tabs(
    ["Memoria en vivo", "Grafo de memoria", "MMC vs RAG"]
)

with tab_memoria:
    col_escribir, col_recordar = st.columns(2)

    with col_escribir:
        st.subheader("Escribir")
        tipo = st.selectbox("Tipo", ["episodio", "hecho"], key="tipo_escribir")
        with st.form("form_escribir"):
            contenido = st.text_input("Contenido", placeholder="El usuario se mudó a Monterrey")
            clave = (
                st.text_input("Clave (solo si tipo = hecho)", placeholder="ciudad_usuario")
                if tipo == "hecho"
                else None
            )
            fecha_evento = st.date_input("Fecha", value=date.today())
            fuente = st.text_input("Fuente", value="usuario")
            enviado = st.form_submit_button("Escribir en la memoria")

        if enviado and contenido:
            resultado = motor.escribir(
                contenido,
                tipo=tipo,
                clave=clave or None,
                fecha=datetime.combine(fecha_evento, datetime.min.time()),
                fuente=fuente,
            )
            if resultado.guardado:
                st.success(f"Guardado ({resultado.motivo}). id={resultado.id}")
            else:
                st.warning(f"No guardado: {resultado.motivo} (saliencia={resultado.saliencia:.2f})")

        st.divider()
        st.subheader("Olvidar")
        dias_umbral = st.number_input(
            "Días sin uso para mover a frío", min_value=1, value=motor.dias_sin_uso
        )
        if st.button("Correr olvido ahora"):
            movidos = motor.olvidar(dias_umbral=int(dias_umbral))
            st.info(f"{movidos} episodio(s) movidos a almacén frío.")

    with col_recordar:
        st.subheader("Recordar")
        with st.form("form_recordar"):
            consulta = st.text_input("Pregunta", placeholder="¿En qué ciudad vive el usuario?")
            k = st.slider("k (máximo de recuerdos)", 1, 10, 5)
            presupuesto = st.number_input(
                "Presupuesto de tokens (0 = sin límite)", min_value=0, value=0
            )
            buscar = st.form_submit_button("Recordar")

        if buscar and consulta:
            recuerdos = motor.recordar(consulta, k=k, presupuesto_tokens=presupuesto or None)
            if not recuerdos:
                st.write("Sin recuerdos relevantes.")
            for r in recuerdos:
                almacen = "semántica" if hasattr(r, "clave") else "episódica"
                st.write(
                    f"**[{almacen}]** {r.contenido}  \n_fuente: {r.fuente} · fecha: {r.fecha.date()}_"
                )

        st.divider()
        st.subheader("Verificar")
        id_verificar = st.text_input("id del recuerdo")
        if st.button("Verificar procedencia") and id_verificar:
            info = motor.verificar(id_verificar)
            st.json(info if info is not None else {"error": "id no encontrado"})

    st.divider()
    st.subheader("Estado de los almacenes")
    col_ep, col_sem, col_frio = st.columns(3)

    with col_ep:
        st.markdown("**Episódica**")
        for e in motor.episodica.todos():
            st.write(f"- {e.contenido} _(accedido {e.veces_accedido}x)_")

    with col_sem:
        st.markdown("**Semántica (vigentes)**")
        for clave in motor.semantica.claves():
            vigente = motor.semantica.obtener_vigente(clave)
            n_versiones = len(motor.semantica.historial(clave))
            st.write(f"- **{clave}** = {vigente.contenido} _({n_versiones} versión(es))_")

    with col_frio:
        st.markdown("**Frío**")
        for registro in motor.frio.listar():
            st.write(f"- {registro['contenido']} _(motivo: {registro['motivo']})_")

with tab_grafo:
    st.subheader("Grafo de memoria")
    st.caption(
        "Vista ligera de cómo se relacionan las entidades (con su historial de versiones) "
        "y los episodios en el tiempo. Es solo una visualización — todavía no es la "
        "recuperación por grafo real de Fase 2+."
    )

    grafo = construir_grafo_memoria(motor)
    if grafo.number_of_nodes() == 0:
        st.info("Todavía no hay memoria guardada. Ve a 'Memoria en vivo' y escribe algo primero.")
    else:
        components.html(grafo_a_html(grafo), height=620, scrolling=True)
        st.caption("🟠 Entidad (clave) · 🔵 Hecho vigente · ⚫ Hecho superado · 🟢 Episodio")

with tab_comparacion:
    st.subheader("Comparación MMC vs RAG vectorial")
    st.caption(
        "Genera un escenario simulado de 30 días con hechos que cambian y mide exactitud + tokens."
    )

    if st.button("Correr comparación"):
        with st.spinner("Generando escenario y evaluando ambos sistemas..."):
            escenario = generar_escenario()
            motor_comparacion = MotorMemoria(cargar_proveedor(), ruta_db=":memory:")
            rag_comparacion = RAGVectorial(cargar_proveedor())

            resultados_mmc = ejecutar_escenario_mmc(motor_comparacion, escenario)
            resultados_rag = ejecutar_escenario_rag(rag_comparacion, escenario)

        col1, col2 = st.columns(2)
        col1.metric("Exactitud MMC", f"{precision(resultados_mmc):.1%}")
        col1.metric("Tokens promedio MMC", f"{tokens_promedio(resultados_mmc):.1f}")
        col2.metric("Exactitud RAG", f"{precision(resultados_rag):.1%}")
        col2.metric("Tokens promedio RAG", f"{tokens_promedio(resultados_rag):.1f}")

        st.code(tabla_comparativa(resultados_mmc, resultados_rag))
