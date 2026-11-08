"""Recursos compartidos por las páginas de la demo (modelo de embeddings y motores)."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from baselines.rag_vectorial import RAGVectorial
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria

RUTA_DB = os.environ.get("MMC_DB") or str(Path(__file__).resolve().parent.parent / "mmc.db")


@st.cache_resource
def cargar_proveedor() -> ProveedorEmbeddings:
    return ProveedorEmbeddings()


@st.cache_resource
def crear_motor() -> MotorMemoria:
    return MotorMemoria(cargar_proveedor(), ruta_db=RUTA_DB)


@st.cache_resource
def crear_rag() -> RAGVectorial:
    return RAGVectorial(cargar_proveedor())
