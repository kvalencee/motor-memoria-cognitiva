"""Ajustes de espacio y desplazamiento que el tema de Streamlit no cubre.

Los colores y las fuentes viven en `.streamlit/config.toml`; aquí solo va lo que no
se puede configurar ahí:
- menos aire arriba de la página (Streamlit deja 8rem bajo la barra de navegación);
- la columna del chat queda fija al desplazarse, para no perder la conversación
  mientras se recorre el panel de la derecha (en pantallas angostas se apila normal);
- la caja de mensajes toma el alto de la pantalla en vez de un alto fijo."""

from __future__ import annotations

import streamlit as st

from mmc.motor import MotorMemoria

COLUMNA_FIJA = "columna_fija"
CAJA_CHAT = "caja_chat"

_CSS = f"""
<style>
[data-testid="stMainBlockContainer"] {{
  padding-top: 4.75rem;
  padding-bottom: 3rem;
}}
@media (min-width: 640px) {{
  [data-testid="stColumn"]:has(.st-key-{COLUMNA_FIJA}) {{
    position: sticky;
    top: 4.5rem;
    align-self: flex-start;
  }}
  .st-key-{CAJA_CHAT} {{
    height: clamp(300px, calc(100vh - 21rem), 680px) !important;
  }}
}}
</style>
"""


def aplicar_estilo() -> None:
    st.html(_CSS)


def encabezado_memoria(motor: MotorMemoria) -> None:
    """Título del panel de memoria con cuántos recuerdos hay en cada almacén."""
    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
        st.subheader("Memoria", icon=":material/hub:", width="content")
        st.space("stretch")
        with st.container(horizontal=True, width="content", gap="xsmall"):
            st.badge(f"{len(motor.semantica.claves())} hechos", icon=":material/key:", color="blue")
            st.badge(
                f"{len(motor.episodica.todos())} episodios", icon=":material/event:", color="green"
            )
            st.badge(f"{len(motor.frio.listar())} en frío", icon=":material/ac_unit:", color="gray")


def encabezado_pagina(titulo: str, icono: str):
    """Fila del título de la página; devuelve el contenedor de sus acciones (a la derecha).
    En pantallas angostas las acciones bajan juntas debajo del título."""
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.title(titulo, icon=icono, width="content")
        st.space("stretch")
        return st.container(horizontal=True, width="content", gap="small")
