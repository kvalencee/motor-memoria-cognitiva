# MMC: Motor de Memoria Cognitiva (Cognitive Memory Engine)

A Python library that gives an AI agent a human-inspired memory instead of the plain RAG most agents use. The engine decides what to store, what to forget, when to consolidate and which version of a fact is still current.

Built by a team of three students at ESCOM-IPN (Mexico) for the course *Temas Selectos de Inteligencia Artificial*.

> **Language note:** the engine, the demo and the benchmarks work in **Spanish**. Code identifiers, comments and the detailed documents under `docs/` are also in Spanish. This README is the English entry point.

## Why

Plain RAG stores every text as a vector and returns the most similar ones. If a user said in March that they lived in Mexico City and in June that they moved to Monterrey, both texts match "where do I live?", and RAG cannot tell which one is current.

MMC keeps a version history for each fact and only searches the current version.

## Features

- **Semantic memory (facts):** `key -> value` with versions. Old values are marked as superseded, never deleted.
- **Episodic memory (events):** dated events, searched by similarity with a small recency bonus.
- **Salience filter:** novelty (skips duplicates), usefulness (estimated by the LLM classifier) and priority (allergies, birthdays, "don't forget"...).
- **Forgetting:** episodes unused for N days move to a cold store that is auditable but excluded from search. Priority memories are never forgotten.
- **Consolidation:** episodes that keep repeating are summarized into a fact.
- **Verification:** every memory can be traced to its source, date and version.
- **Shared key catalog:** the same attribute is always versioned under the same key.
- **LLM-agnostic:** any client with a `generar` (generate) method works. Gemini and a local model (Qwen 2.5 1.5B via MLX, Apple Silicon) are included.
- **Streamlit demo** and a **benchmark suite** against a plain RAG baseline.

## How it works

```
write:   message -> classifier (fact / episode / nothing) -> salience filter -> SQLite
recall:  question -> embedding -> cosine similarity + recency, current facts only -> top k
upkeep:  forgetting (episodes -> cold store)  ·  consolidation (repeated episodes -> fact)
```

Embeddings come from `intfloat/multilingual-e5-small` (384 dimensions). Storage is a single SQLite file.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/kvalencee/motor-memoria-cognitiva.git
cd motor-memoria-cognitiva
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras: `.[local]` (local model, Apple Silicon only) and `.[graficas]` (benchmark charts).

## Quick start

```python
from mmc.embeddings import ProveedorEmbeddings
from mmc.motor import MotorMemoria

motor = MotorMemoria(ProveedorEmbeddings())

# Store a fact ("The user lives in Monterrey.")
motor.escribir("El usuario vive en Monterrey.", tipo="hecho", clave="ciudad_usuario")

# Recall ("Which city does the user live in?")
recuerdos = motor.recordar("¿En qué ciudad vive el usuario?")

motor.olvidar()                   # move long-unused episodes to the cold store
motor.verificar(recuerdos[0].id)  # source, date, version
```

With an LLM, the agent classifies each message, stores what matters and answers from memory:

```python
from mmc.agente import Agente
from mmc.llm import ClienteGemini  # reads GEMINI_API_KEY

agente = Agente(motor, ClienteGemini())
agente.conversar("Me mudé a Guadalajara")  # "I moved to Guadalajara"
```

### API glossary

| Name | Meaning |
|---|---|
| `MotorMemoria` | memory engine |
| `escribir` / `recordar` | write / recall |
| `olvidar` / `consolidar` / `verificar` | forget / consolidate / verify |
| `Agente.conversar` | agent: chat turn |
| `ClienteLLM.generar` | LLM client contract: generate |
| `hecho` / `episodio` / `clave` | fact / episode / key |

## Demo

```bash
export GEMINI_API_KEY="your-api-key"   # free key: https://aistudio.google.com/apikey
streamlit run demo/app.py
```

- **Chat con un agente** (chat with an agent): uses Gemini, or the local model if `mlx-lm` is installed. Shows the memory graph and how each answer was reached.
- **Cerebro sin LLM** (brain without an LLM): guided questions build the memory with no language model. Shows the data flow diagram, the vectorization step by step and what is stored in SQLite.

Three example users with about six months of memories can be loaded from either page.

| Environment variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key (can also be pasted into the page) |
| `GEMINI_MODEL` | override the Gemini model |
| `MMC_DB` | database file for the demo (default `mmc.db`, ignored by git) |
| `MMC_EMBEDDINGS` | override the embedding model |
| `MMC_DEMO_PASO_S` | seconds per step in the flow diagram animation |

## Results

MMC against a plain RAG baseline using the same embedding model and the same memories. A hit means the answer is among the top 3 retrieved memories.

| Benchmark | System | Hits | Answers with outdated data |
|---|---|---|---|
| Development set (62 question variants, used for tuning) | MMC | 100% | 0% |
| | Plain RAG | 80.6% | 48.4% |
| **Held-out set (94 variants, written blind)** | MMC | **81.9%** | **0%** |
| | Plain RAG | 76.6% | 34.0% |

**How to read this:**

- The 100% on the development set is inflated by tuning on it. Use the held-out numbers.
- On the held-out set the difference in hits is **not significant** (McNemar p = 0.33). The difference in outdated data **is** (p < 0.001), and ablations attribute it to fact versioning.
- On questions answered only by episodes, plain RAG beats MMC (80% vs. 55%).

### Cost at 50,000 memories (MacBook Air M4)

| | MMC | Plain RAG (SQLite) |
|---|---|---|
| Search, median (excluding embedding) | 18.7 ms | 137.2 ms |
| Write an episode, median | 1.1 ms | 0.4 ms |
| Disk | 103.8 MB | 100.3 MB |
| RAM while searching, above the embedding model | 185–297 MB | 9–73 MB |

MMC searches faster because it keeps the vectors in an in-memory matrix, at the cost of more RAM.

### Tokens sent to the LLM per turn, 500-turn conversation

| MMC (answer + classification) | Plain RAG | No memory (full history) |
|---|---|---|
| 1,846 | 485 | 10,422 |

### Local model (untrained base model, 30 test messages)

| | Qwen 2.5 1.5B (local) | Gemini |
|---|---|---|
| Correctly classifies fact / episode / nothing | 13.3% | 80.0% |
| Answers with the correct data | 75.0% | 87.5% |
| Median time per answer | 1.56 s | 2.51 s |

## Limitations

- In both benchmarks, fact keys were written by hand. End-to-end performance with keys assigned by an LLM has not been measured.
- Sample sizes are small (confidence intervals of about ±9 points).
- Costs were measured on a single machine with synthetic data.
- The LoRA fine-tuning pipeline for the local model is written but has not been run.
- Query rewriting and salience rules are specific to Spanish.

## Tests and benchmarks

```bash
pytest                       # test suite
pytest -m slow               # includes the real embedding model

python -m banco_pruebas.ejecutar_comparacion                     # development set
python -m banco_pruebas.ejecutar_comparacion --banco validacion  # held-out set
python -m banco_pruebas.validacion        # confidence intervals, McNemar, ablations
python -m banco_pruebas.rendimiento       # disk and latency (several minutes)
python -m banco_pruebas.consumo           # tokens per turn and RAM
python -m banco_pruebas.consumo --rapido  # short version
```

## Repository layout

```
mmc/                  library: engine, agent, LLM clients, embeddings
  almacenes/            episodic, semantic and cold stores, vector index
  controlador/          message classifier, key catalog, salience
  olvido/               forgetting
  consolidacion/        repeated episodes -> facts
baselines/            plain RAG baseline
banco_pruebas/        benchmarks (quality, validation, performance, tokens, RAM)
demo/                 Streamlit app
entrenamiento/        data generation, LoRA training and evaluation for the local model
datos_entrenamiento/  generated data and evaluation cases
resultados/           benchmark outputs
tests/
docs/                 technical decisions (decisiones.md) and measurement reports (avance/)
reporte/              semester report, PDF and LaTeX source (Spanish)
```

## Roadmap

- Send the LLM only the facts relevant to each message, to cut token usage.
- Improve recall of past episodes.
- Fine-tune the local model with LoRA for classification.
- Evaluate end to end with classifier-assigned keys, on a new blind set.
- Add tool calling, contradiction detection with NLI, and English documentation.

## Contributing

- Branches: `type/short-description` (`feat/`, `fix/`, `docs/`, `test/`, `refactor/`).
- Run `ruff check .`, `black --check .` and `pytest` before opening a pull request.

## License

[MIT](LICENSE). By Saul Escamilla Lazcano, Kevin Valencia Hernández and Javier Vargas Medina.
