# MMC — Motor de Memoria Cognitiva

Una biblioteca de Python que le da a un agente de IA una memoria parecida a la humana, en vez del RAG plano que usan casi todos los agentes hoy. El agente decide qué guardar, qué olvidar, cuándo consolidar y qué dato está vigente cuando hay contradicciones.

Proyecto de Temas Selectos de IA · ESCOM IPN.

## Estado del proyecto

**Fase 0 (Arranque) + Fase 1 (MVP sin LLM), completas. Fase 2 en curso:** ya hay un agente conversacional (Gemini) con clasificador de tipo hecho/episodio. Faltan la saliencia completa (novedad + utilidad + prioridad), el tool calling de las 5 herramientas y la resolución de contradicciones por NLI. Ver `docs/decisiones.md`.

Lo que ya funciona:
- Memoria episódica (SQLite + embeddings, búsqueda por similitud).
- Memoria semántica como diccionario `clave -> valor` con versiones (lo viejo se marca superado, nunca se borra).
- Saliencia simple: solo novedad, con umbral.
- Olvido simple: episodios sin uso en N días se mueven a almacén frío (auditable, fuera de búsqueda).
- Baseline de RAG vectorial con el mismo modelo de embeddings, para comparación justa.
- Generador de escenarios de 30 días con hechos que cambian y preguntas de respuesta conocida.
- Agente conversacional: clasifica cada mensaje en hechos y episodios, los escribe y responde usando lo que recuerda.
- Demo en Streamlit para ver la memoria funcionando en vivo, con chat y grafo lado a lado.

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
  embeddings.py        # ProveedorEmbeddings (sentence-transformers)
  utilidades.py         # similitud_coseno, estimar_tokens
  motor.py              # MotorMemoria: escribir/recordar/olvidar/verificar/consolidar
  llm.py                # ClienteLLM (contrato) y ClienteGemini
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
demo/
  app.py                           # demo en Streamlit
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

## Correr la demo

```bash
export GEMINI_API_KEY="tu-api-key"   # se saca gratis en https://aistudio.google.com/apikey
streamlit run demo/app.py
```

La pestaña "Chat con memoria" necesita la API key (también se puede pegar en la barra lateral). Las demás pestañas funcionan sin ella.

La memoria de la demo se guarda en `mmc.db` (en la raíz del repo, ignorado por git), así que sobrevive entre sesiones. Para usar otro archivo: `export MMC_DB=/ruta/otra.db`. Para empezar de cero, usa "Borrar memoria" en la barra lateral.

## Convenciones

- Ramas: `tipo/descripcion-corta` (`feat/`, `fix/`, `docs/`, `test/`, `refactor/`).
- Formato: `ruff check .` y `black --check .` antes de cada PR.
- PRs con al menos un revisor.
- La documentación (`docs/decisiones.md`) se actualiza mientras se construye, no al final.

## Roadmap

- **Fase 2** — clasificador con LLM (hecho), saliencia completa, tool calling de las 5 herramientas.
- **Fase 3** — consolidación nocturna, destilación de procedimientos, olvido con curva de retención.
- **Fase 4** — contradicciones con NLI, experimento completo con ablaciones.
- **Fase 5** — informe experimental, documentación final, demo pulida.
