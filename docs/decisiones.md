# Decisiones técnicas — Fase 0

| Decisión | Elección | Por qué |
|---|---|---|
| Lenguaje | Python 3.11 | Más estable que 3.13/3.14 para el stack de `sentence-transformers`/`torch`. |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Corre local, sin costo, suficiente para español/inglés mezclado en el MVP. |
| LLM del controlador | Ninguno todavía | La Fase 1 es "MVP sin LLM"; el clasificador y la saliencia completa llegan en Fase 2. `MotorMemoria` ya acepta un parámetro `llm` para no romper la firma después. |
| Almacenamiento | SQLite (una tabla por almacén, conexión compartida) | Sin servidor, fácil de auditar, suficiente para escenarios de 30-90 días. |
| Baseline RAG | Cosine top-k por fuerza bruta, mismo modelo de embeddings que MMC | Comparación justa: la diferencia debe venir de la arquitectura de memoria, no del motor de búsqueda vectorial. FAISS/Chroma se puede añadir después si el corpus crece. |
| Demo | Streamlit | Única pieza de UI pedida para este MVP: visual, corre con un comando, sin backend aparte. |

Este documento se actualiza en cada fase con las decisiones nuevas (proveedor de LLM, modelo NLI, etc.).
