"""Componente del diagrama de flujo de datos animado: lo recorre paso a paso en el
navegador, iluminando el proceso o almacén de cada paso y los flujos de datos que
usa, y deja hacer clic en cualquier cuadro para ver qué pasó ahí.

Es un componente de Streamlit (v2) porque `st.mermaid_chart` dibuja el diagrama
como imagen y no avisa de los clics. El diagrama se dibuja con Mermaid cargado
desde un CDN; sin internet queda una lista de pasos clicable."""

from __future__ import annotations

import os
from dataclasses import dataclass

import streamlit as st

VELOCIDADES = {"Lenta": 2.0, "Normal": 1.2, "Rápida": 0.6}


@dataclass(frozen=True)
class PasoFlujo:
    """Un paso del recorrido: el nodo que se ilumina, los flujos (índices de las
    flechas en el diagrama) por los que viajan datos en ese paso y su explicación."""

    nodo: str
    flujos: tuple[int, ...]
    titulo: str
    texto: str


_HTML = """
<div class="flujo">
  <div class="controles">
    <div class="grupo">
      <button type="button" data-accion="anterior">Anterior</button>
      <button type="button" data-accion="reproducir" class="principal">Pausar</button>
      <button type="button" data-accion="siguiente">Siguiente</button>
    </div>
    <div class="grupo velocidades">
      <button type="button" data-velocidad="Lenta">Lenta</button>
      <button type="button" data-velocidad="Normal">Normal</button>
      <button type="button" data-velocidad="Rápida">Rápida</button>
    </div>
  </div>
  <div class="progreso">
    <span class="progreso-texto"></span>
    <div class="progreso-fondo"><div class="progreso-barra"></div></div>
  </div>
  <div class="explicacion">
    <div class="titulo"></div>
    <div class="texto"></div>
    <div class="nota"></div>
  </div>
  <div class="ayuda">Haz clic en cualquier cuadro del diagrama para ver qué hizo en ese paso.</div>
  <div class="diagrama"></div>
  <div class="sin-diagrama" hidden>
    <div class="aviso">No se pudo cargar el diagrama (¿sin internet?). Elige un paso:</div>
    <div class="lista"></div>
  </div>
</div>
"""

_CSS = """
.flujo {
  font-family: var(--st-font, sans-serif);
  color: var(--st-text-color, #13212E);
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}
.controles { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem; }
.grupo { display: flex; gap: 0.4rem; }
button {
  font: inherit;
  font-size: 0.9rem;
  color: inherit;
  background: var(--st-secondary-background-color, #ECE7DC);
  border: 1px solid var(--st-border-color, #D9D2C3);
  border-radius: var(--st-button-radius, 0.5rem);
  padding: 0.35rem 0.9rem;
  cursor: pointer;
}
button:hover:not(:disabled) { border-color: var(--st-primary-color, #94540F); }
button:disabled { opacity: 0.4; cursor: default; }
button.principal { background: var(--st-primary-color, #94540F); color: #FFFDF8; border-color: transparent; }
button.activo { border-color: var(--st-primary-color, #94540F); color: var(--st-primary-color, #94540F); }
.progreso { display: flex; flex-direction: column; gap: 0.3rem; font-size: 0.85rem; }
.progreso-fondo { height: 6px; border-radius: 3px; background: var(--st-border-color, #D9D2C3); }
.progreso-barra {
  height: 100%;
  border-radius: 3px;
  background: var(--st-primary-color, #94540F);
  transition: width 0.3s ease;
}
.explicacion {
  background: #FFFDF8;
  border: 1px solid var(--st-border-color, #D9D2C3);
  border-radius: var(--st-base-radius, 0.6rem);
  padding: 0.8rem 1rem;
}
.titulo { font-weight: 600; margin-bottom: 0.35rem; }
.texto, .nota, .ayuda, .aviso { font-size: 0.88rem; color: var(--st-gray-text-color, #5D6874); }
.nota:empty { display: none; }
.nota { margin-top: 0.5rem; color: var(--st-orange-text-color, #94540F); }
.diagrama { display: flex; justify-content: center; }
.diagrama svg { max-width: 100%; height: auto; }
.diagrama g.node { cursor: pointer; }
.lista { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.5rem; }
"""

_JS = """
const MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs"

// Estado de cada flujo (por clave), para que una recarga de la página de Streamlit
// no reinicie la animación de la misma operación.
const estados = new Map()
let mermaidCargado = null
let dibujos = 0

function cargarMermaid() {
  if (!mermaidCargado) {
    mermaidCargado = import(MERMAID).then((modulo) => {
      const mermaid = modulo.default
      mermaid.initialize({
        startOnLoad: false,
        theme: "base",
        securityLevel: "strict",
        themeVariables: {
          fontFamily: "IBM Plex Sans, -apple-system, sans-serif",
          background: "transparent",
          primaryColor: "#FFFDF8",
          primaryBorderColor: "#D9D2C3",
          primaryTextColor: "#13212E",
          lineColor: "#A3ACB5",
          edgeLabelBackground: "#F6F4EF",
        },
      })
      return mermaid
    })
  }
  return mermaidCargado
}

function definicionEnPaso(base, pasos, paso) {
  const lineas = [base.trimEnd()]
  const actual = pasos[paso]
  const unicos = (lista) => [...new Set(lista)]
  const nodos = unicos(pasos.slice(0, paso).map((p) => p.nodo)).filter((n) => n !== actual.nodo)
  const flujos = unicos(pasos.slice(0, paso).flatMap((p) => p.flujos)).filter(
    (f) => !actual.flujos.includes(f),
  )
  if (nodos.length) lineas.push(`    class ${nodos.join(",")} recorrido`)
  lineas.push(`    class ${actual.nodo} actual`)
  if (flujos.length) {
    lineas.push(`    linkStyle ${flujos.join(",")} stroke:#2F5F8A,stroke-width:2px,color:#2F5F8A`)
  }
  if (actual.flujos.length) {
    lineas.push(`    linkStyle ${actual.flujos.join(",")} stroke:#E8A33D,stroke-width:4px,color:#94540F`)
  }
  return lineas.join("\\n") + "\\n"
}

export default function (component) {
  const { data, parentElement } = component
  const raiz = parentElement.querySelector(".flujo")
  if (!raiz || !data) return
  const $ = (selector) => raiz.querySelector(selector)
  const { pasos } = data
  const camino = pasos.map((p) => p.nodo)
  const ultimo = camino.length - 1

  let estado = estados.get(data.clave)
  if (!estado || estado.operacion !== data.operacion) {
    if (estado) clearTimeout(estado.temporizador)
    estado = {
      operacion: data.operacion,
      paso: 0,
      reproduciendo: true,
      velocidad: estado ? estado.velocidad : "Normal",
      temporizador: null,
      dibujo: 0,
    }
    estados.set(data.clave, estado)
  }

  const segundos = () => data.segundos ?? data.velocidades[estado.velocidad]

  async function dibujarDiagrama() {
    const turno = ++estado.dibujo
    try {
      const mermaid = await cargarMermaid()
      const { svg } = await mermaid.render(
        `mmc-flujo-${++dibujos}`,
        definicionEnPaso(data.definicion, pasos, estado.paso),
      )
      if (turno !== estado.dibujo) return // ya se pidió un dibujo más nuevo
      const contenedor = $(".diagrama")
      contenedor.innerHTML = svg
      contenedor.querySelectorAll("g.node").forEach((nodo) => {
        const nombre = (nodo.id.match(/flowchart-([A-Za-z0-9]+)-\\d+/) || [])[1]
        if (nombre) nodo.addEventListener("click", () => elegir(nombre))
      })
      $(".sin-diagrama").hidden = true
    } catch (error) {
      $(".sin-diagrama").hidden = false
    }
  }

  function pintar() {
    const paso = pasos[estado.paso]
    $(".progreso-barra").style.width = `${((estado.paso + 1) / camino.length) * 100}%`
    $(".progreso-texto").textContent = `Paso ${estado.paso + 1} de ${camino.length}`
    $(".titulo").textContent = paso.titulo
    $(".texto").textContent = paso.texto
    $(".nota").textContent = ""
    $("[data-accion=anterior]").disabled = estado.paso === 0
    $("[data-accion=siguiente]").disabled = estado.paso === ultimo
    $("[data-accion=reproducir]").textContent = estado.reproduciendo ? "Pausar" : "Reproducir"
    raiz.querySelectorAll("[data-velocidad]").forEach((boton) => {
      boton.classList.toggle("activo", boton.dataset.velocidad === estado.velocidad)
      boton.disabled = data.segundos != null
    })
    raiz.querySelectorAll(".lista button").forEach((boton, i) => {
      boton.classList.toggle("activo", i === estado.paso)
    })
    dibujarDiagrama()
  }

  function programar() {
    clearTimeout(estado.temporizador)
    if (!estado.reproduciendo) return
    if (estado.paso >= ultimo) {
      estado.reproduciendo = false
      pintar()
      return
    }
    estado.temporizador = setTimeout(() => {
      if (!raiz.isConnected) return
      estado.paso += 1
      if (estado.paso >= ultimo) estado.reproduciendo = false
      pintar()
      programar()
    }, segundos() * 1000)
  }

  function ir(paso) {
    clearTimeout(estado.temporizador)
    estado.paso = Math.max(0, Math.min(paso, ultimo))
    estado.reproduciendo = false
    pintar()
  }

  function elegir(nombre) {
    const indice = camino.indexOf(nombre)
    if (indice >= 0) {
      ir(indice)
      return
    }
    ir(estado.paso)
    $(".nota").textContent =
      `«${data.nombres[nombre] ?? nombre}» no se usó en esta operación. ${data.descripciones[nombre] ?? ""}`
  }

  $("[data-accion=anterior]").onclick = () => ir(estado.paso - 1)
  $("[data-accion=siguiente]").onclick = () => ir(estado.paso + 1)
  $("[data-accion=reproducir]").onclick = () => {
    if (estado.reproduciendo) {
      ir(estado.paso)
      return
    }
    if (estado.paso === ultimo) estado.paso = 0
    estado.reproduciendo = true
    pintar()
    programar()
  }
  raiz.querySelectorAll("[data-velocidad]").forEach((boton) => {
    boton.onclick = () => {
      estado.velocidad = boton.dataset.velocidad
      pintar()
      programar()
    }
  })

  const lista = $(".lista")
  lista.innerHTML = ""
  camino.forEach((nombre, i) => {
    const boton = document.createElement("button")
    boton.type = "button"
    boton.textContent = `${i + 1} · ${data.nombres[nombre] ?? nombre}`
    boton.onclick = () => ir(i)
    lista.appendChild(boton)
  })

  pintar()
  programar()
}
"""


def flujo_animado(
    *,
    definicion: str,
    pasos: list[PasoFlujo],
    nombres: dict[str, str],
    descripciones: dict[str, str],
    operacion: int,
    key: str,
) -> None:
    """Muestra el diagrama recorriendo `pasos` uno por uno.

    `nombres` y `descripciones` cubren todos los nodos del diagrama, para explicar los
    que no se usaron en esta operación cuando se les hace clic. Una `operacion`
    distinta reinicia la animación desde el primer paso."""
    segundos = os.environ.get("MMC_DEMO_PASO_S")  # fija los segundos por paso (0 en pruebas)
    # Se registra en cada uso: Streamlit guarda los componentes por ejecución de la app, y
    # registrarlo solo al importar el módulo falla cuando la app se vuelve a arrancar en el
    # mismo proceso (pasa en las pruebas). El contenido es siempre el mismo.
    componente = st.components.v2.component("mmc_flujo_animado", html=_HTML, css=_CSS, js=_JS)
    componente(
        key=key,
        data={
            "clave": key,
            "definicion": definicion,
            "pasos": [
                {"nodo": p.nodo, "flujos": list(p.flujos), "titulo": p.titulo, "texto": p.texto}
                for p in pasos
            ],
            "nombres": nombres,
            "descripciones": descripciones,
            "operacion": operacion,
            "velocidades": VELOCIDADES,
            "segundos": float(segundos) if segundos is not None else None,
        },
    )
