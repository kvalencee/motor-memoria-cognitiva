# Tokens y RAM: MMC vs RAG plano vs sin memoria

Medición preliminar (25 de noviembre de 2026). Script: `python -m banco_pruebas.consumo`
(`banco_pruebas/consumo/`). Resultados crudos en `resultados/tokens_ram/`.

## 1. Tokens de entrada por turno

### Método

- **Conversaciones.** `banco_pruebas/consumo/conversacion.py` arma, para cada persona (Ana,
  Carlos, Lucía), una conversación reproducible: sus hechos y episodios en orden
  cronológico, intercalados con preguntas (las del banco, en primera persona) y plática.
  Por turno: 50% cuenta algo, 30% pregunta, 20% plática (la mitad con contenido poco útil,
  p. ej. "Hoy está nublado"). Cuando se acaban las entradas de la persona (~turno 140) se
  inventan datos nuevos (25 atributos extra), cambios de datos ya dados y episodios de
  plantilla. Es determinista y la conversación de 50 turnos es el principio de la de 500,
  así que se simulan 500 turnos y se reportan los primeros 50, 200 y 500.
- **Sin LLM real.** Un LLM falso (`LLMCaptura`) le devuelve al clasificador las memorias ya
  etiquetadas del turno y contesta con una frase fija de 17 tokens. Lo que se mide es el
  prompt de entrada, no la respuesta.
- **MMC**: el prompt se **captura** dentro del LLM falso al llamar `Agente.conversar`, así
  que es exactamente lo que recibe el LLM (sistema + datos vigentes + recuerdos + últimos 6
  turnos + mensaje). Se cuenta aparte el prompt del **clasificador**, que el agente manda en
  la misma vuelta (otra llamada al LLM).
- **RAG plano**: mismo sistema, misma conversación reciente y mismo mensaje (salen de
  `Agente._prompt_respuesta` llamada sin perfil ni recuerdos), con los k fragmentos de
  `RAGVectorial.recuperar` en lugar del perfil y los recuerdos. Indexa las mismas memorias que
  recibe MMC (lo que detectó el clasificador), como en el banco de personas.
- **Sin memoria**: mismo sistema y todo el historial (`_prompt_respuesta` con historial
  ilimitado).
- **k = 5** para los dos sistemas, sin presupuesto de tokens: es lo que usa `Agente` al
  recordar (el banco de personas usa k = 3; se cambia con `--k`).
- **Conteo**: tokenizador real de `Qwen/Qwen2.5-1.5B-Instruct` con su plantilla de chat
  (`<|im_start|>system ... <|im_start|>assistant`), y también `mmc.utilidades.estimar_tokens`.
- Embeddings reales (`multilingual-e5-small`), para que los recuerdos elegidos sean los de
  verdad.

### Resultados (Qwen2.5, media de las tres personas)

| Turnos | Enfoque | Promedio/turno | Máximo | Total conversación |
|---|---|---|---|---|
| 50 | MMC (respuesta) | 600 | 829 | 30 004 |
| 50 | MMC + clasificador | 1 177 | 1 489 | 58 862 |
| 50 | RAG plano | 446 | 504 | 22 299 |
| 50 | Sin memoria | 1 134 | 2 103 | 56 714 |
| 200 | MMC (respuesta) | 787 | 1 101 | 157 483 |
| 200 | MMC + clasificador | 1 480 | 1 925 | 296 058 |
| 200 | RAG plano | 475 | 562 | 94 934 |
| 200 | Sin memoria | 4 159 | 8 247 | 831 823 |
| 500 | MMC (respuesta) | 972 | 1 272 | 486 067 |
| 500 | MMC + clasificador | 1 846 | 2 298 | 922 824 |
| 500 | RAG plano | 485 | 565 | 242 527 |
| 500 | Sin memoria | 10 422 | 20 861 | 5 210 931 |

Desglose promedio del prompt de MMC (tokens por turno, media de las personas):

| Turnos | Sistema | Perfil (datos vigentes) | Recuerdos | Conversación (6 turnos) | Mensaje | Encabezados y plantilla | Hechos en el perfil (máx.) | Clasificador |
|---|---|---|---|---|---|---|---|---|
| 50 | 112 | 177 | 38 | 223 | 15 | 35 | 12–14 | 577 |
| 200 | 112 | 314 | 70 | 240 | 15 | 36 | 22–23 | 693 |
| 500 | 112 | 486 | 75 | 247 | 16 | 36 | 30 (tope) | 874 |

`estimar_tokens` (4 caracteres por token) da entre 84% y 86% de lo que cuenta Qwen en los
tres enfoques: subestima ~15% el español con este tokenizador, pero de forma pareja, así que
no cambia las comparaciones.

### Lectura honesta

- **Sin memoria crece lineal** (≈ 42 tokens por turno: mensaje + respuesta). Supera a MMC
  desde el turno 10–12 y a MMC + clasificador desde el 28–30. En 500 turnos manda 10.7 veces
  más tokens que MMC (5.2 M contra 0.49 M) y su último turno ya pasa los 20 000 tokens.
- **MMC está acotado, pero no es plano.** Sube de ~280 tokens al principio a ~1 100 al final
  de 500 turnos. Casi todo el crecimiento es el **perfil**: los hechos vigentes van siempre y
  crecen con cada dato nuevo hasta el tope de 30 (~600 tokens con 30 hechos). Con el tope, el
  techo del prompt de respuesta es ≈ 112 + 600 + 5 recuerdos + 6 turnos ≈ 1 300 tokens, sin
  importar el largo de la conversación. El tope solo se alcanzó cerca del turno 500.
- **MMC gasta más que el RAG plano en cada turno**: 1.3× a los 50 turnos y 2× a los 500, por
  el perfil. El RAG solo manda los 5 fragmentos y queda casi plano (~450–490). Esto es el
  precio de "los datos vigentes siempre van" (decisión del agente, ver docs/decisiones.md);
  a cambio el RAG manda datos superados (48.4% en el banco).
- **El clasificador casi duplica el costo de MMC** y **no tiene tope**: su prompt incluye
  todos los hechos vigentes (llegó a 32–38 en 500 turnos, hasta 1 083 tokens), no solo 30. El
  RAG y el enfoque sin memoria no hacen esta segunda llamada. Contando las dos llamadas, MMC
  gasta 3.8× lo del RAG por turno, aunque sigue gastando 5.6× menos que sin memoria en 500
  turnos. Si el perfil siguiera creciendo, este prompt crecería sin límite: es el primer
  lugar donde conviene poner un tope o mandar solo las claves.
- La memoria guardada también difiere: al turno 500 MMC tiene ~155 recuerdos (la saliencia
  descarta episodios casi repetidos y la plática poco útil) y el RAG ~300 documentos.

## 2. RAM

### Método

- **Un proceso nuevo por medición** (`subprocess`, `python -m banco_pruebas.consumo.ram
  --trabajador ...`): solo modelo; y RAG, MMC con SQLite en memoria (`:memory:`) y MMC con
  SQLite en archivo, para N = 100, 1 000, 10 000 y 50 000. Cada configuración se corre dos
  veces: una para RSS/huella y otra con `tracemalloc` (que infla la RSS y alenta).
- **Puntos dentro del proceso**: inicio (Python + numpy) → importes (mmc, torch) → modelo e5
  cargado → datos cargados → 10 búsquedas (k = 5) → en MMC, una escritura real con
  `MotorMemoria.escribir`.
  - (a) **modelo** = huella con el modelo − huella al inicio. Igual para los dos sistemas.
  - (b) **datos** = huella con los datos − huella con el modelo; y **pico al buscar** =
    huella máxima tras las búsquedas − huella con el modelo.
  - (c) **LLM local**: hueco listo (`--llm paquete.modulo:fabrica`, una función sin
    argumentos que devuelve un `ClienteLLM`; también `fabrica_llm=` en Python). Mide la huella
    con el LLM cargado y tras un `generar`. No se corrió: falta el modelo del otro agente.
- **Métrica principal: huella física de macOS** (`proc_pid_rusage`, `ri_phys_footprint`, lo
  que muestra el Monitor de Actividad), porque cuenta lo comprimido y lo mandado a swap. En la
  primera corrida usé solo RSS (psutil) y, con la Mac a 6 GB de swap, el mismo "solo modelo"
  dio de 630 a 1 070 MB según el proceso y hubo incrementos negativos: la RSS no sirve con la
  memoria bajo presión. La huella dio 1 752–1 784 MB en los 13 procesos. Se guardan también
  RSS, `ru_maxrss`, tracemalloc (solo Python/numpy; no ve lo que SQLite reserva en C) y el
  tamaño de la base (`page_count × page_size`).
- **Mismos datos para los dos**: los mismos N textos (episodios de las personas y de
  plantilla, ~60 caracteres) y los mismos vectores, en el mismo orden. 2% son hechos
  repartidos en 40 claves (el resto de sus versiones queda superado).
- **Vectores sintéticos** (normal al azar, 384 dims, float32, normalizados, semilla fija): la
  RAM depende de cuántos vectores hay y de su tamaño, no de sus valores, y codificar 50 000
  textos con e5 en una Mac ocupada tomaba demasiado. Con `--vectores reales` se codifican una
  vez y se cachean en `resultados/tokens_ram/cache/` (ignorada por git); se leen por lotes sin
  memmap para no sumar páginas mapeadas a la RSS. Las consultas sí se codifican con e5.
- **Carga directa en los almacenes** de MMC (`episodica.agregar`, `semantica.escribir`), no con
  `escribir`: este compara cada episodio contra todos los anteriores (cargar 50 000 sería
  O(N²)) y la saliencia descartaría parte de los datos, y entonces los sistemas no tendrían lo
  mismo. El costo de `escribir` se mide aparte con una escritura al final. En la base en
  archivo se pone `PRAGMA synchronous = OFF` solo para acelerar la carga.
- El RAG se mide como está (`RAGVectorial(proveedor)`, listas en RAM). El script detecta si
  `RAGVectorial` acepta `ruta_db` (el modo SQLite que agrega otro agente) y entonces mide
  también `rag_sqlite`; en esta rama todavía no existe.

### Resultados preliminares (huella física, MB; embeddings e5 reales, vectores sintéticos)

(a) Modelo de embeddings e5 + torch: **≈ 1 760 MB** de huella (≈ 1 070 MB de RSS), igual para
los dos sistemas. Es, con mucho, lo más grande hasta 50 000 recuerdos.

| N | Sistema | (b) Datos cargados | Pico al buscar (sobre el modelo) | Python al buscar (tracemalloc) | Base SQLite | Búsqueda (ms/consulta) | `escribir` (ms) |
|---|---|---|---|---|---|---|---|
| 100 | RAG | 0.0 | 1.2 | 0.2 | — | 13 | — |
| 100 | MMC memoria | 0.1 | 1.9 | 1.7 | 0.2 | 13 | 23 |
| 100 | MMC archivo | ~0 | 1.7 | 1.7 | 0.2 (disco) | 22 | 22 |
| 1 000 | RAG | 0.1 | 2.4 | 1.7 | — | 14 | — |
| 1 000 | MMC memoria | 3.1 | 14 | 14 | 2.1 | 34 | 37 |
| 1 000 | MMC archivo | 3.8 | 12 | 14 | 2.1 (disco) | 34 | 31 |
| 10 000 | RAG | 14 | 15 | 17 | — | 27 | — |
| 10 000 | MMC memoria | 30 | 181 | 141 | 20 | 266 | 181 |
| 10 000 | MMC archivo | ~0 | 150 | 141 | 20 (disco) | 278 | 189 |
| 50 000 | RAG | 79 | 80 | 85 | — | 95 | — |
| 50 000 | MMC memoria | 139 | 997 | 706 | 102 | 1 475 | 1 017 |
| 50 000 | MMC archivo | ~0 (−33, ruido) | 858 | 706 | 102 (disco) | 1 449 | 994 |

Referencia: los vectores crudos de 50 000 recuerdos son 73 MB (50 000 × 384 × 4 bytes).

### Lectura honesta

- **En reposo, MMC no gasta más que el RAG.** Con la base en archivo (como la demo, `mmc.db`)
  los datos casi no ocupan RAM: viven en disco (102 MB con 50 000). Con `:memory:` la base
  entera está en RAM (102 MB de páginas, 139 MB de huella), algo más que las listas de numpy
  del RAG (79 MB). Hasta 10 000 recuerdos todo esto es chico al lado del modelo (1.7 GB).
- **Al buscar, MMC sí pierde, y mucho.** `recordar` llama a `episodica.todos()`, que lee todos
  los episodios y convierte cada vector en una lista de 384 floats de Python (~32 bytes por
  número contra 4 en numpy); además lo hace dos veces por búsqueda (para buscar y para contar
  los episodios comparados) y compara uno por uno en Python. Con 50 000 recuerdos el pico es
  ~0.9–1 GB sobre el modelo (706 MB solo de objetos de Python) y cada búsqueda tarda ~1.5 s,
  contra 80 MB y 95 ms del RAG. `escribir` tiene el mismo patrón (compara contra todos los
  episodios para la saliencia): ~1 s y el mismo pico. Crece lineal con N.
- No es un límite de la arquitectura sino de la implementación actual: guardar los vectores
  en una matriz de numpy (o leer los BLOB directo a numpy sin `.tolist()`) bajaría el pico a
  lo del RAG. No lo cambié porque la tarea era medir, no tocar `mmc/`.
- Para el tamaño de las personas (60–75 recuerdos) o de una conversación de 500 turnos (~155)
  la diferencia no se nota: todo cabe en pocos MB.

## 3. Qué es justo y qué no

- Justo: mismo modelo de embeddings, mismos textos y vectores, mismo k, mismo sistema y misma
  conversación reciente en los prompts; el prompt de MMC es el que arma el agente real (no una
  copia); cada medición de RAM en su propio proceso.
- No del todo:
  - El RAG plano no tiene clasificador; en un sistema real alguien decide qué indexar. Aquí
    indexa lo que detectó el clasificador de MMC, que lo favorece un poco (menos ruido).
  - La respuesta del LLM es fija y corta (17 tokens). Con respuestas reales (~50–150 tokens)
    la conversación reciente de MMC y del RAG crecería unas 3–6 veces en esa sección, y el
    enfoque sin memoria crecería mucho más rápido.
  - Los mensajes que cuentan un hecho están en tercera persona ("Te cuento algo de mí: El
    usuario..."); la longitud es parecida a la de un mensaje real.
  - Los datos inventados después del turno ~140 hacen que el perfil crezca más de lo que quizá
    crecería con una persona real; es a propósito, para ver el tope de 30.

## 4. Limitaciones

- **Preliminar.** Medido el 25–26 de noviembre de 2026 con otros tres agentes usando la Mac
  (uno entrenando con MLX; 16 GB de RAM y ~6 GB de swap ocupados). Los tokens no dependen de
  eso; la RAM sí puede variar unos MB (la huella fue estable: ±16 MB en el modelo entre
  procesos, así que diferencias de datos por debajo de ~20 MB son ruido; de ahí el −33).
- Solo macOS: la huella física usa `libproc`. En Linux quedan RSS, `ru_maxrss` y tracemalloc.
- Vectores sintéticos para la RAM (ver arriba); la calidad de búsqueda no se mide aquí.
- La RAM del LLM local (c) no se midió todavía.
- No se midió el modo SQLite del RAG (no existe en esta rama).

## Cómo repetir la medición final (con la Mac sola)

```bash
cd <repo>
python -m banco_pruebas.consumo --tokens                     # 3 personas x 500 turnos (~40 min con la Mac ocupada)
python -m banco_pruebas.consumo --ram                        # N = 100, 1 000, 10 000, 50 000
python -m banco_pruebas.consumo --ram --vectores reales      # con vectores e5 reales (se cachean)
python -m banco_pruebas.consumo --ram --tamanos 1000 --llm paquete.modulo:fabrica  # + (c) LLM local
python -m banco_pruebas.consumo --rapido                     # prueba corta
python -m banco_pruebas.consumo --graficas                   # redibuja las PNG (requiere matplotlib)
```

Con la Mac sola, cerrar antes los demás procesos pesados (entrenamiento, navegador). Las
gráficas necesitan `pip install -e ".[graficas]"` (matplotlib); sin él quedan los CSV y JSON.

Archivos: `tokens_por_turno.csv` (cada turno, enfoque y persona, con desglose),
`tokens_resumen.json`, `ram.csv`, `ram.json`, `tokens_por_turno.png`, `ram_vs_n.png`.

## Después de optimizar la búsqueda

Medido con la Mac sola, después de juntar la búsqueda con matriz de numpy y el almacén frío en binario (`python -m banco_pruebas.consumo --ram`). Huella pico al buscar, sobre el modelo de embeddings (1.7 GB, igual en los dos), N = 50 000:

| Sistema | Antes | Después |
|---|---:|---:|
| MMC, SQLite en memoria | 997 MB | 297 MB |
| MMC, SQLite en archivo | 858 MB | 185 MB |
| RAG en RAM | 80 MB | 73 MB |
| RAG en SQLite | — | 9 MB |

La búsqueda en este script pasa de ~1.5 s a 26–36 ms. MMC sigue usando más RAM que el RAG: la primera búsqueda arma la matriz de vectores (unos 77 MB con 50 000) y lee los datos de cada recuerdo (pico de Python 171 MB). Lo que se ve de RSS sigue siendo ruidoso (deltas negativos por memoria que macOS devuelve o comprime); la huella física es la métrica confiable.
