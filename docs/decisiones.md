# Decisiones técnicas — Fase 0

| Decisión | Elección | Por qué |
|---|---|---|
| Lenguaje | Python 3.11 | Más estable que 3.13/3.14 para el stack de `sentence-transformers`/`torch`. |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Corre local, sin costo, suficiente para español/inglés mezclado en el MVP. |
| LLM del controlador | Ninguno todavía | La Fase 1 es "MVP sin LLM"; el clasificador y la saliencia completa llegan en Fase 2. `MotorMemoria` ya acepta un parámetro `llm` para no romper la firma después. |
| Almacenamiento | SQLite (una tabla por almacén, conexión compartida) | Sin servidor, fácil de auditar, suficiente para escenarios de 30-90 días. |
| Baseline RAG | Cosine top-k por fuerza bruta, mismo modelo de embeddings que MMC | Comparación justa: la diferencia debe venir de la arquitectura de memoria, no del motor de búsqueda vectorial. FAISS/Chroma se puede añadir después si el corpus crece. |
| Demo | Streamlit | Única pieza de UI pedida para este MVP: visual, corre con un comando, sin backend aparte. |

# Decisiones técnicas — Fase 2 (en curso)

| Decisión | Elección | Por qué |
|---|---|---|
| Proveedor de LLM | Gemini (`google-genai`), modelo `gemini-flash-lite-latest` | Tiene capa gratuita y es rápido para chat. El modelo se cambia con `GEMINI_MODEL`; el resto del código solo conoce el contrato `ClienteLLM` (`mmc/llm.py`), así que cambiar de proveedor es escribir otro cliente. |
| Cómo decide el agente qué guardar | Un clasificador (`mmc/controlador/clasificador.py`) que devuelve JSON con hechos y episodios, en vez de tool calling | Una sola llamada por mensaje, salida fácil de validar y de probar con un LLM falso. El tool calling de las 5 herramientas sigue pendiente. |
| Reintentos ante errores de Gemini | 429, 500 y 503 hasta 3 veces con espera creciente; un 429 de cuota diaria (espera sugerida > 10 s) falla de inmediato; un 403 se reintenta una sola vez | Los 5xx y el límite por minuto son transitorios. El 403 suele ser permanente, pero con keys recién creadas apareció de forma intermitente, así que se le da un reintento corto. |
| Fallo de Gemini a mitad de turno | La memoria detectada se guarda aunque la respuesta falle; el error (`ErrorTurno`) dice qué se guardó y la demo lo muestra. Repetir un hecho idéntico no crea otra versión | Lo que el usuario dijo sigue siendo cierto aunque el modelo no haya contestado, y así reenviar el mensaje no duplica nada. |
| Versionado de hechos en el chat | Al clasificador se le pasan los hechos vigentes para que reutilice la clave | Sin eso inventa una clave nueva por mensaje y nunca se marca nada como superado. |
| Persistencia en la demo | Archivo SQLite `mmc.db` en la raíz del repo (ruta configurable con `MMC_DB`) | La memoria sobrevive entre sesiones, que es lo que la demo quiere mostrar. `*.db` está en `.gitignore`. El historial del chat no se guarda, solo las memorias. |
| Visualización del grafo | HTML propio sobre vis-network (la librería que trae pyvis), en vez de la plantilla de pyvis | Permite el estilo de grafo de conocimiento: foco en vecinos al pasar el cursor y pulso en lo recién escrito. |
| API key | Variable de entorno `GEMINI_API_KEY` (o campo en la barra lateral de la demo) | No se guarda en el repo. |

Este documento se actualiza en cada fase con las decisiones nuevas (proveedor de LLM, modelo NLI, etc.).
