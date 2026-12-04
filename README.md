# MMC — Motor de Memoria Cognitiva

Una biblioteca de Python que le da a un agente de IA una memoria parecida a la humana, en vez del RAG plano que usan casi todos los agentes hoy. El agente decide qué guardar, qué olvidar, cuándo consolidar y qué dato está vigente cuando hay contradicciones.

Proyecto de Temas Selectos de IA · ESCOM IPN.

Reporte del semestre: [reporte/reporte.pdf](reporte/reporte.pdf) (fuente LaTeX en `reporte/reporte.tex`).

## Estado del proyecto

**Fase 0 (Arranque) + Fase 1 (MVP sin LLM), completas. Fase 2 en curso:** agente conversacional (Gemini) con clasificador de hechos y episodios, saliencia completa (novedad + utilidad + prioridad) y consolidación básica. Faltan el tool calling de las 5 herramientas y la resolución de contradicciones por NLI. Ver `docs/decisiones.md`.

Lo que ya funciona:
- Memoria episódica (SQLite + embeddings multilingües `multilingual-e5-small`, búsqueda por similitud con bono por frescura; la pregunta se busca en tercera persona, como están escritos los hechos).
- Memoria semántica como diccionario `clave -> valor` con versiones (lo viejo se marca superado, nunca se borra).
- Saliencia completa: novedad (evita repetidos), utilidad (la estima el clasificador LLM) y prioridad (alergias, cumpleaños, «no olvides»…).
- Olvido: episodios sin uso en N días se mueven a almacén frío (auditable, fuera de búsqueda); los prioritarios no se olvidan.
- Consolidación: episodios que se repiten se resumen en un hecho.
- Catálogo de claves comunes, para que el mismo atributo siempre se versione con la misma clave.
- Baseline de RAG vectorial con el mismo modelo de embeddings, para comparación justa.
- Banco de pruebas: un escenario sintético de 30 días y tres personas con 6 meses de memoria y 30 preguntas de respuesta conocida, que miden aciertos y si se cuela un dato ya superado.
- Agente conversacional: clasifica cada mensaje en hechos y episodios, los escribe y responde usando lo que recuerda.
- Demo en Streamlit con dos páginas: el chat con Gemini (memoria en vivo junto al grafo) y el "cerebro sin LLM", donde el sistema hace preguntas, guarda las respuestas y muestra todo el recorrido: el flujo con el camino seguido, cómo se vectoriza el texto (piezas, Transformer, promedio, vector final, mapa del espacio, coseno), el peso de cada palabra y cómo queda guardado en SQLite.

## Instalación

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Estructura del repo

```
mmc/
  modelos.py          # Recuerdo, Episodio, Hecho, ResultadoEscritura
  embeddings.py        # ProveedorEmbeddings (sentence-transformers) y el detalle de cada paso
  utilidades.py         # similitud_coseno, estimar_tokens
  palabras.py           # piezas, peso y aporte de cada palabra (explicación, no decisión)
  motor.py              # MotorMemoria: escribir/recordar/olvidar/verificar/consolidar
  llm.py                # ClienteLLM (contrato) y ClienteGemini
  llm_local.py          # ClienteLocal: Qwen2.5-1.5B con mlx-lm (extra [local]); ver docs/avance/modelo_propio.md
  agente.py             # Agente: clasifica, escribe, recuerda y responde
  almacenes/             # episodica.py, semantica.py, frio.py
  controlador/            # saliencia.py (solo novedad por ahora), clasificador.py
  olvido/                  # retencion.py
baselines/
  rag_vectorial.py          # baseline de comparación
banco_pruebas/
  generador.py                # escenario de 30 días, semilla fija
  evaluador.py                  # corre MMC y RAG sobre el escenario
  metricas.py                    # precisión, tokens promedio, tabla comparativa
  ejecutar_comparacion.py         # entry point: imprime la tabla MMC vs RAG
  personas.py                     # tres personas con ~6 meses de memoria y preguntas de respuesta conocida
demo/
  app.py                           # entrada de la demo en Streamlit (navegación)
  app_pages/chat.py                # chat con Gemini, grafo y traza de recuperación
  app_pages/cerebro.py             # cerebro sin LLM: preguntas guiadas y las palabras por dentro
  cerebro.py                       # lógica de la conversación guiada (preguntas, análisis)
  recursos.py                      # modelo de embeddings y motor compartidos
tests/
docs/
  decisiones.md                      # decisiones técnicas por fase
```

Carpetas que todavía no existen (`consolidacion/`, `contradicciones/`, `recuperacion/`, `almacenes/procedimental.py`) se crean cuando empiece la fase que las necesita, para no tener código sin usar en el repo.

## Uso rápido

```python
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria

motor = MotorMemoria(ProveedorEmbeddings())

motor.escribir("El usuario vive en Monterrey.", tipo="hecho", clave="ciudad_usuario")
recuerdos = motor.recordar("¿En qué ciudad vive el usuario?")
motor.olvidar()                 # mueve a frío lo que no se ha usado en N días
motor.verificar(recuerdos[0].id)  # origen, fecha, versión
```

## Pruebas

```bash
pytest                 # suite rápida, con embeddings falsos deterministas
pytest -m slow          # incluye el modelo real de sentence-transformers
```

## Correr la comparación MMC vs RAG

```bash
python -m banco_pruebas.ejecutar_comparacion
```

Para medir con personas que no se usaron para ajustar el motor (banco de validación, escrito a ciegas) y ver intervalos de confianza y ablaciones:

```bash
python -m banco_pruebas.ejecutar_comparacion --banco validacion
python -m banco_pruebas.validacion        # guarda resultados/validacion/; ver docs/avance/validacion.md
```

## Medir tokens y RAM

```bash
python -m banco_pruebas.consumo            # tokens por turno (50/200/500) y RAM (100 a 50 000 recuerdos)
python -m banco_pruebas.consumo --rapido   # versión corta, para probar
```

Compara MMC, RAG plano y sin memoria. Resultados en `resultados/tokens_ram/`; método y cifras en `docs/avance/tokens_ram.md`.

## Correr la demo

```bash
export GEMINI_API_KEY="tu-api-key"   # se saca gratis en https://aistudio.google.com/apikey
streamlit run demo/app.py
```

La página "Chat con un agente" usa Gemini y necesita la API key (también se puede pegar en la página). La página "Cerebro sin LLM" no usa ningún LLM y funciona sin ella.

La memoria de la demo se guarda en `mmc.db` (en la raíz del repo, ignorado por git), así que sobrevive entre sesiones. Para usar otro archivo: `export MMC_DB=/ruta/otra.db`. Para empezar de cero, usa "Borrar memoria", arriba a la derecha del chat.

Para probar con una memoria grande hay tres personas de ejemplo (Ana, Carlos y Lucía, de 58 a 75 memorias cada una, con hechos que cambian y episodios de seis meses). Se cargan desde "Cargar ejemplo" en "Cerebro sin LLM", o desde "Cargar memoria de ejemplo", arriba a la derecha del chat (reemplaza la memoria actual).

En "Cerebro sin LLM", el grafo de la memoria está siempre a un lado del chat, y el diagrama de flujo de datos se recorre paso a paso y cada cuadro se puede clicar para ver qué hizo en ese paso. La velocidad se elige en la página, o se fija con `export MMC_DEMO_PASO_S=3` (segundos por paso). El diagrama usa Mermaid desde un CDN; sin internet aparece una lista de pasos en su lugar.

## Convenciones

- Ramas: `tipo/descripcion-corta` (`feat/`, `fix/`, `docs/`, `test/`, `refactor/`).
- Formato: `ruff check .` y `black --check .` antes de cada PR.
- PRs con al menos un revisor.
- La documentación (`docs/decisiones.md`) se actualiza mientras se construye, no al final.

## Roadmap

- **Fase 2** — clasificador con LLM (hecho), saliencia completa (hecho), tool calling de las 5 herramientas.
- **Fase 3** — consolidación nocturna (versión básica hecha: patrones de episodios a hechos), destilación de procedimientos, olvido con curva de retención.
- **Fase 4** — contradicciones con NLI, experimento completo con ablaciones.
- **Fase 5** — informe experimental, documentación final, demo pulida.

## Licencia

[MIT](LICENSE). Proyecto de Saul Escamilla Lazcano, Kevin Valencia Hernández y Javier Vargas Medina.
