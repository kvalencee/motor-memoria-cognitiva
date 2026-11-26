from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import streamlit as st

from banco_pruebas.evaluador import ejecutar_escenario_mmc, ejecutar_escenario_rag
from banco_pruebas.generador import generar_escenario
from banco_pruebas.metricas import precision, tabla_comparativa, tokens_promedio
from banco_pruebas.personas import EJEMPLOS, cargar_memoria_ejemplo
from baselines.rag_vectorial import RAGVectorial
from demo.estilo import CAJA_CHAT, COLUMNA_FIJA, encabezado_memoria, encabezado_pagina
from demo.grafo import grafo_a_html
from demo.recursos import RUTA_DB, cargar_proveedor, crear_motor
from mmc.agente import Agente, ErrorTurno, EventoMemoria, Turno
from mmc.llm import ClienteGemini, ErrorLLM, clave_api_gemini
from mmc.llm_local import adaptador_disponible, mlx_disponible
from mmc.modelos import Hecho, Recuerdo
from mmc.motor import MotorMemoria
from mmc.visualizacion import construir_grafo_memoria

motor = crear_motor()
chat = st.session_state.setdefault(
    "chat", {"mensajes": [], "ultimo_turno": None, "agente": None, "api_key": None}
)

GEMINI, LOCAL = "Gemini", "Modelo local"
# El modelo local solo se ofrece si mlx-lm está instalado (Mac con Apple Silicon). Usa el
# adaptador LoRA si ya se entrenó; si no, el modelo base.
HAY_MODELO_LOCAL = mlx_disponible()


@st.cache_resource
def cargar_cliente_local():
    from mmc.llm_local import ADAPTADOR_DEFECTO, ClienteLocal

    return ClienteLocal(adaptador=ADAPTADOR_DEFECTO if adaptador_disponible() else None)


def _modelo_elegido() -> str:
    return st.session_state.get("chat_modelo") or GEMINI


def _describir_evento(evento: EventoMemoria) -> None:
    if evento.tipo == "hecho" and not evento.resultado.guardado:
        st.markdown(f":gray-badge[Sin cambios] `{evento.clave}` {evento.contenido}")
        st.caption("Ya estaba en memoria; no se creó otra versión.")
    elif evento.tipo == "hecho":
        actualizado = evento.reemplaza and evento.reemplaza != evento.contenido
        etiqueta = ":orange-badge[Hecho actualizado]" if actualizado else ":blue-badge[Hecho]"
        st.markdown(f"{etiqueta} `{evento.clave}` {evento.contenido}")
        if actualizado:
            st.caption(f"Antes: {evento.reemplaza}")
    elif evento.resultado.guardado:
        st.markdown(f":green-badge[Episodio] {evento.contenido}")
        st.caption(f"Saliencia {evento.resultado.saliencia:.2f}")
    else:
        st.markdown(f":gray-badge[Descartado] {evento.contenido}")
        st.caption(f"{evento.resultado.motivo} ({evento.resultado.saliencia:.2f})")


def _id_nodo(recuerdo: Recuerdo) -> str:
    return f"hecho:{recuerdo.id}" if isinstance(recuerdo, Hecho) else f"episodio:{recuerdo.id}"


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _mostrar_proceso(turno: Turno) -> None:
    """Línea de tiempo de lo que hizo el agente con el último mensaje: qué
    guardó, contra qué buscó, qué descartó y qué le pasó a Gemini. Si Gemini
    falló antes de responder, solo hay traza de lo que se guardó."""
    traza = turno.traza
    guardados = sum(e.resultado.guardado for e in turno.eventos)

    with st.expander(
        f"Clasificó el mensaje: {_plural(guardados, 'memoria nueva', 'memorias nuevas')}",
        icon=":material/label:",
        type="step",
    ):
        if not turno.eventos:
            st.caption("No encontró nada que valiera la pena guardar.")
        for evento in turno.eventos:
            _describir_evento(evento)

    if traza is None:
        return

    with st.expander(
        f"Comparó con {_plural(traza.episodios_comparados, 'episodio', 'episodios')} y "
        f"{_plural(traza.hechos_comparados, 'hecho vigente', 'hechos vigentes')}",
        icon=":material/compare_arrows:",
        type="step",
    ):
        st.caption(
            "Convirtió tu mensaje en un vector y midió su similitud con cada memoria guardada."
        )

    superados = traza.hechos_superados_omitidos
    with st.expander(
        f"Ignoró {_plural(len(superados), 'hecho superado', 'hechos superados')}",
        icon=":material/history:",
        type="step",
    ):
        if superados:
            st.caption("Ya existe una versión más nueva de estos datos:")
            for hecho in superados:
                st.markdown(f":gray-badge[Superado] `{hecho.clave}` {hecho.contenido}")
        else:
            st.caption("No había versiones viejas que descartar.")

    with st.expander(
        f"Agregó {_plural(len(turno.perfil), 'dato vigente', 'datos vigentes')} del usuario",
        icon=":material/badge:",
        type="step",
    ):
        st.caption(
            "Van siempre, sin importar la pregunta, para que no se pierda ninguno cuando "
            "preguntas por varias cosas a la vez. Solo la versión vigente de cada dato."
        )
        for hecho in turno.perfil:
            st.markdown(f"`{hecho.clave}` {hecho.contenido}")

    seleccionados = traza.seleccionados
    with st.expander(
        f"Le pasó {_plural(len(seleccionados), 'recuerdo', 'recuerdos')} a {_modelo_elegido()} "
        f"(~{traza.tokens_usados} tokens)",
        icon=":material/send:",
        type="step",
        expanded=True,
    ):
        if traza.candidatos:
            st.dataframe(
                [
                    {
                        "Usado": c.seleccionado,
                        "Tipo": "Hecho" if isinstance(c.recuerdo, Hecho) else "Episodio",
                        "Similitud": max(0.0, float(c.similitud)),
                        "Puntaje": c.puntaje,
                        "Memoria": c.recuerdo.contenido,
                    }
                    for c in traza.candidatos
                ],
                hide_index=True,
                width="stretch",
                alt="Candidatos de la búsqueda en memoria, con su similitud",
                column_config={
                    "Usado": st.column_config.CheckboxColumn(width="small"),
                    "Tipo": st.column_config.TextColumn(width="small"),
                    "Similitud": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="%.2f", width="small"
                    ),
                    "Puntaje": st.column_config.NumberColumn(
                        format="%.3f",
                        width="small",
                        help="Similitud + bono por frescura; los candidatos se ordenan por este valor.",
                    ),
                    "Memoria": st.column_config.TextColumn(width="large"),
                },
            )
        else:
            st.caption("La memoria estaba vacía: respondió sin contexto.")
        st.caption(
            f"Es el contexto que recibió {_modelo_elegido()}; qué parte usó para redactar la "
            "respuesta "
            "lo decide el modelo."
        )


def _reemplazar_memoria(con_ejemplo: bool) -> None:
    """Vacía la memoria (y la carga con el ejemplo elegido, si se pide) y cierra los menús."""
    ejemplo = st.session_state.chat_ejemplo if con_ejemplo else None  # el elegido al dar clic
    motor.vaciar()
    if ejemplo is not None:
        cargar_memoria_ejemplo(motor, EJEMPLOS[ejemplo])
    chat.update(mensajes=[], ultimo_turno=None, agente=None)
    st.session_state.chat_menu_borrar = False
    st.session_state.chat_menu_ejemplo = False


api_key = clave_api_gemini()

with encabezado_pagina("Motor de memoria cognitiva", ":material/hub:"):
    with st.popover(
        "Cargar memoria de ejemplo",
        icon=":material/playlist_add:",
        key="chat_menu_ejemplo",
        on_change="rerun",
    ):
        ejemplo = st.selectbox(
            "Persona", list(EJEMPLOS), format_func=lambda c: EJEMPLOS[c].nombre, key="chat_ejemplo"
        )
        st.caption(f"{len(EJEMPLOS[ejemplo].entradas)} memorias · {EJEMPLOS[ejemplo].descripcion}")
        st.write("Reemplaza toda tu memoria actual por la de esta persona. No se puede deshacer.")
        st.button(
            "Reemplazar mi memoria",
            type="primary",
            on_click=_reemplazar_memoria,
            args=(True,),
        )
    with st.popover(
        "Borrar memoria",
        icon=":material/delete:",
        key="chat_menu_borrar",
        on_change="rerun",
    ):
        st.write("Se borran todos los hechos, episodios y el almacén frío. No se puede deshacer.")
        st.button("Sí, borrar todo", type="primary", on_click=_reemplazar_memoria, args=(False,))

st.caption(
    "Un agente que decide qué recordar mientras conversa: hechos versionados, episodios "
    "con saliencia y olvido a almacén frío. "
    f"La memoria se guarda en `{Path(RUTA_DB).name}`.",
    help=RUTA_DB,
)

tab_chat, tab_memoria, tab_grafo, tab_comparacion = st.tabs(
    [
        ":material/forum: Chat con memoria",
        ":material/edit_note: Memoria en vivo",
        ":material/hub: Grafo de memoria",
        ":material/compare_arrows: MMC vs RAG",
    ]
)

with tab_chat:
    col_chat, col_memoria = st.columns([5, 7], gap="large")

    with col_chat, st.container(key=COLUMNA_FIJA):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Conversación", icon=":material/forum:", width="content")
            if HAY_MODELO_LOCAL:
                st.segmented_control(
                    "Modelo",
                    [GEMINI, LOCAL],
                    default=GEMINI,
                    key="chat_modelo",
                    label_visibility="collapsed",
                    help="Modelo local: Qwen2.5-1.5B-Instruct (4 bits) con mlx-lm, en esta "
                    "Mac, sin API key. La primera respuesta tarda mientras carga el modelo.",
                )
        usa_local = _modelo_elegido() == LOCAL
        if not api_key and not usa_local:
            api_key = st.text_input(
                "API key de Gemini",
                type="password",
                help="O define GEMINI_API_KEY antes de arrancar.",
            )
        caja_chat = st.container(height=520, border=True, key=CAJA_CHAT)
        entrada = st.chat_input("Cuéntale algo al agente", disabled=not (api_key or usa_local))

    nombre_modelo = _modelo_elegido()
    if entrada:
        if usa_local:
            llm = cargar_cliente_local()
        elif chat["agente"] is None or chat["api_key"] != api_key or chat.get("local"):
            # La key o el modelo cambió: nuevo cliente, misma conversación.
            llm = ClienteGemini(api_key=api_key)
        else:
            llm = chat["agente"].llm
        if chat["agente"] is None:
            chat["agente"] = Agente(motor, llm)
        chat["agente"].llm = llm
        chat["api_key"], chat["local"] = api_key, usa_local
        try:
            with caja_chat, st.spinner("Pensando..."):
                turno = chat["agente"].conversar(entrada)
        except ErrorTurno as error:
            with caja_chat:
                st.error(f"{nombre_modelo} no pudo responder: {error}", icon=":material/error:")
                if any(e.resultado.guardado for e in error.eventos):
                    st.caption(
                        "Lo que dijiste sí quedó guardado (lo ves en el panel de memoria). "
                        "Si reenvías el mensaje no se duplica."
                    )
            chat["ultimo_turno"] = Turno(respuesta="", eventos=error.eventos)
        except ErrorLLM as error:
            with caja_chat:
                st.error(
                    f"No se pudo consultar a {nombre_modelo}: {error}", icon=":material/error:"
                )
        else:
            chat["mensajes"] += [("user", entrada), ("assistant", turno.respuesta)]
            chat["ultimo_turno"] = turno

    with caja_chat:
        if not chat["mensajes"]:
            st.caption(
                "Cuéntale quién eres, dónde vives o qué hiciste hoy, y luego pregúntale."
                if api_key or usa_local
                else "Escribe tu API key de Gemini arriba para empezar."
            )
        for rol, texto in chat["mensajes"]:
            avatar = ":material/person:" if rol == "user" else ":material/smart_toy:"
            st.chat_message(rol, avatar=avatar).markdown(texto)

    with col_memoria:
        encabezado_memoria(motor)
        ultimo_turno = chat["ultimo_turno"]
        eventos = ultimo_turno.eventos if ultimo_turno else []

        grafo_chat = construir_grafo_memoria(motor)
        if grafo_chat.number_of_nodes() == 0:
            st.caption(
                "La memoria está vacía. Conforme platiques, aquí aparecen hechos y episodios."
            )
        else:
            nuevos = frozenset(
                f"{e.tipo}:{e.resultado.id}" for e in eventos if e.resultado.guardado
            )
            consultados = frozenset(
                _id_nodo(r) for r in (ultimo_turno.recuerdos if ultimo_turno else [])
            )
            st.iframe(
                grafo_a_html(grafo_chat, resaltados=nuevos, alto_px=440, consultados=consultados),
                height=452,
                alt="Grafo de la memoria del agente",
            )
            st.caption(
                "Anillo blanco: recién escrito. Borde ámbar: consultado para responder. "
                "Pasa el cursor sobre un nodo para ver sus vecinos."
            )

        if ultimo_turno:
            st.subheader("Cómo llegó a la respuesta", icon=":material/route:")
            _mostrar_proceso(ultimo_turno)

with tab_memoria:
    col_escribir, col_recordar = st.columns(2, gap="large")

    with col_escribir:
        st.subheader("Escribir", icon=":material/edit:")
        tipo = st.segmented_control(
            "Tipo", ["episodio", "hecho"], default="episodio", key="tipo_escribir"
        )
        with st.form("form_escribir"):
            contenido = st.text_input("Contenido", placeholder="El usuario se mudó a Monterrey")
            clave = (
                st.text_input("Clave", placeholder="ciudad_usuario") if tipo == "hecho" else None
            )
            fecha_evento = st.date_input("Fecha", value=date.today())
            fuente = st.text_input("Fuente", value="usuario")
            enviado = st.form_submit_button("Escribir en la memoria", icon=":material/save:")

        if enviado and contenido:
            resultado = motor.escribir(
                contenido,
                tipo=tipo or "episodio",
                clave=clave or None,
                fecha=datetime.combine(fecha_evento, datetime.min.time()),
                fuente=fuente,
            )
            if resultado.guardado:
                st.success(f"Guardado: {resultado.motivo}.", icon=":material/check_circle:")
            else:
                st.warning(
                    f"No guardado: {resultado.motivo} (saliencia {resultado.saliencia:.2f}).",
                    icon=":material/block:",
                )

        st.subheader("Olvidar", icon=":material/ac_unit:")
        dias_umbral = st.number_input(
            "Días sin uso para mover a frío", min_value=1, value=motor.dias_sin_uso
        )
        if st.button("Correr olvido ahora", icon=":material/play_arrow:"):
            movidos = motor.olvidar(dias_umbral=int(dias_umbral))
            st.toast(f"{_plural(movidos, 'episodio movido', 'episodios movidos')} a almacén frío.")
        st.caption(
            "Los episodios prioritarios (alergias, cumpleaños, «no olvides»…) no se olvidan."
        )

    with col_recordar:
        st.subheader("Recordar", icon=":material/search:")
        with st.form("form_recordar"):
            consulta = st.text_input("Pregunta", placeholder="¿En qué ciudad vive el usuario?")
            k = st.slider("Máximo de recuerdos (k)", 1, 10, 5)
            presupuesto = st.number_input(
                "Presupuesto de tokens (0 = sin límite)", min_value=0, value=0
            )
            buscar = st.form_submit_button("Recordar", icon=":material/search:")

        if buscar and consulta:
            recuerdos = motor.recordar(consulta, k=k, presupuesto_tokens=presupuesto or None)
            if not recuerdos:
                st.caption("Sin recuerdos relevantes.")
            for r in recuerdos:
                insignia = (
                    ":blue-badge[Hecho]" if isinstance(r, Hecho) else ":green-badge[Episodio]"
                )
                st.markdown(f"{insignia} {r.contenido}")
                st.caption(f"Fuente: {r.fuente} · {r.fecha.date()} · id `{r.id}`")

        st.subheader("Verificar", icon=":material/verified:")
        id_verificar = st.text_input("id del recuerdo")
        if st.button("Verificar procedencia", icon=":material/fact_check:") and id_verificar:
            info = motor.verificar(id_verificar)
            st.json(info if info is not None else {"error": "id no encontrado"})

        st.subheader("Consolidar", icon=":material/merge:")
        st.caption(
            "Agrupa episodios que tratan de lo mismo (3 o más) y guarda un hecho que resume el "
            "patrón. Con API key, Gemini redacta el hecho. Los episodios se conservan."
        )
        if st.button("Consolidar ahora", icon=":material/play_arrow:"):
            llm = ClienteGemini(api_key=api_key) if api_key else None
            with st.spinner("Buscando patrones..."):
                try:
                    resultados = motor.consolidar(llm=llm)
                except ErrorLLM as error:
                    st.error(f"No se pudo consultar a Gemini: {error}", icon=":material/error:")
                    resultados = []
            if not resultados:
                st.caption("No hay grupos de 3 o más episodios parecidos.")
            for r in resultados:
                etiqueta = ":blue-badge[Nuevo hecho]" if r.guardado else ":gray-badge[Ya estaba]"
                st.markdown(f"{etiqueta} `{r.clave}` {r.contenido}")
                st.caption(f"De {_plural(len(r.episodios), 'episodio', 'episodios')}")

    st.subheader("Estado de los almacenes", icon=":material/inventory_2:")
    col_ep, col_sem, col_frio = st.columns(3)

    with col_ep, st.container(border=True, height=420):
        st.markdown("**Episódica**")
        for e in motor.episodica.todos():
            st.markdown(f"{e.contenido}")
            st.caption(f"Accedido {e.veces_accedido} veces")

    with col_sem, st.container(border=True, height=420):
        st.markdown("**Semántica (vigentes)**")
        for clave in motor.semantica.claves():
            vigente = motor.semantica.obtener_vigente(clave)
            n_versiones = len(motor.semantica.historial(clave))
            st.markdown(f"`{clave}` {vigente.contenido}")
            st.caption(_plural(n_versiones, "versión", "versiones"))

    with col_frio, st.container(border=True, height=420):
        st.markdown("**Frío**")
        for registro in motor.frio.listar():
            st.markdown(registro["contenido"])
            st.caption(f"Motivo: {registro['motivo']}")

with tab_grafo:
    st.subheader("Grafo de memoria", icon=":material/hub:")
    st.caption(
        "Cómo se relacionan las entidades, con su historial de versiones, y los episodios "
        "en el tiempo. Es una visualización; todavía no es la recuperación por grafo de "
        "fases posteriores."
    )

    grafo = construir_grafo_memoria(motor)
    if grafo.number_of_nodes() == 0:
        st.caption("Todavía no hay memoria guardada. Platica con el agente o escribe algo primero.")
    else:
        st.iframe(grafo_a_html(grafo), height=612, alt="Grafo completo de la memoria")

with tab_comparacion:
    st.subheader("MMC frente a RAG vectorial", icon=":material/compare_arrows:")
    st.caption(
        "Genera un escenario simulado de 30 días con hechos que cambian y mide exactitud y tokens."
    )

    if st.button("Correr comparación", icon=":material/play_arrow:"):
        with st.spinner("Generando escenario y evaluando ambos sistemas..."):
            escenario = generar_escenario()
            motor_comparacion = MotorMemoria(cargar_proveedor(), ruta_db=":memory:")
            rag_comparacion = RAGVectorial(cargar_proveedor())

            resultados_mmc = ejecutar_escenario_mmc(motor_comparacion, escenario)
            resultados_rag = ejecutar_escenario_rag(rag_comparacion, escenario)

        col1, col2 = st.columns(2)
        col1.metric("Exactitud MMC", f"{precision(resultados_mmc):.1%}", border=True)
        col1.metric("Tokens promedio MMC", f"{tokens_promedio(resultados_mmc):.1f}", border=True)
        col2.metric("Exactitud RAG", f"{precision(resultados_rag):.1%}", border=True)
        col2.metric("Tokens promedio RAG", f"{tokens_promedio(resultados_rag):.1f}", border=True)

        st.code(tabla_comparativa(resultados_mmc, resultados_rag))
