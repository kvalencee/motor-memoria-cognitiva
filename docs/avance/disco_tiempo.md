# Espacio en disco y tiempo: MMC contra RAG plano

Script: `banco_pruebas/rendimiento.py`. Resultados resumidos: `resultados/disco_tiempo/resumen.json` y `resumen.csv` (los tiempos crudos, la caché de vectores y las bases quedan fuera de git).

## Medición final (para el coordinador, con la Mac sola)

```bash
cd /Users/kvalencee/Proyectos/tesia-wt/disco-tiempo   # o la raíz del repo, ya con esta rama
python -m banco_pruebas.rendimiento
```

Mide N = 100, 1 000, 10 000 y 50 000 con 12 consultas, 5 vueltas, 2 de calentamiento y 12 escrituras por N. La primera vez calcula los vectores de 45 430 textos distintos con e5-small y los guarda en `resultados/disco_tiempo/cache/` (unos minutos); las siguientes los lee de ahí. Otros N: `--n 100 1000`. Prueba de humo sin modelo: `--rapido`. Ayuda: `--help`.

## Método

**Datos.** `generar_recuerdos` (en `banco_pruebas/generador.py`) arma recuerdos combinando acción, lugar, compañía, momento y remate (millones de combinaciones, sin episodios repetidos) y mete un 10 % de hechos sobre 60 claves (atributos del usuario y de gente cercana) que cambian de valor con el tiempo. Se reparten en 180 días. Con la misma semilla, los textos de un N chico son el principio de los de uno grande, así que cada N contiene al anterior.

**Mismos textos y vectores.** Los vectores se calculan una sola vez, en lote, con el modelo real, y se guardan en un `.npz`. Durante la medición los dos sistemas reciben un `ProveedorPrecalculado` que solo busca el vector en un diccionario (falla si alguien pide un texto no preparado). A los hechos, MMC normalmente les antepone su atributo antes de vectorizarlos ("ciudad: ..."); aquí ese texto apunta al mismo vector que el contenido, para que ambos guarden vectores idénticos. Eso no cambia ni el tamaño ni el tiempo; sí cambiaría la calidad de recuperación, que aquí no se mide.

**Embedding aparte.** Como los dos usan el mismo modelo, el tiempo del modelo se mide por separado (por texto, uno a la vez, como lo llaman los dos sistemas) y se reporta en su propia fila. Los tiempos de búsqueda y escritura son solo del sistema: el costo de buscar en el diccionario es de nanosegundos.

**Sistemas.**
- `mmc`: `MotorMemoria` sobre un archivo SQLite.
- `rag_sqlite`: `RAGVectorial(proveedor, ruta_db=...)`, nuevo modo persistente: tabla `documentos(id INTEGER PRIMARY KEY, texto, embedding BLOB)` con el vector en float32, igual que MMC, commit por documento y lectura de la base en cada búsqueda, igual que MMC.
- `rag_ram`: el RAG de siempre, en listas en RAM (el que usa el banco).

Ninguno usa índice vectorial: los tres comparan la consulta con todos los vectores, con la misma función `similitud_coseno`.

**Carga.** Los N recuerdos se cargan directo en los almacenes de MMC (episódico y semántico), sin el filtro de saliencia. Así los dos sistemas guardan exactamente N recuerdos; además, con el filtro, armar 50 000 tomaría horas, porque cada escritura se compara con todos los episodios. Los hechos sí pasan por el versionado normal (la versión vieja queda superada).

**Disco.** Después de cargar se hace `commit` y `VACUUM` en las dos bases y se mide el tamaño del archivo (también se guarda el tamaño antes de `VACUUM` y lo que ocupa cada tabla e índice, con `dbstat`). Ambas usan la configuración por defecto de SQLite (páginas de 4 KB, journal en modo DELETE, sin WAL). Bytes por recuerdo = archivo / N.

**Búsqueda.** 12 preguntas (en tercera y primera persona), `recordar` con k = 5 contra `recuperar` con k = 5. Primero 2 de calentamiento; luego 5 vueltas por las 12 preguntas, alternando los sistemas en cada pregunta y rotando el orden en cada vuelta, para que el ruido de la máquina les toque igual. Se reporta mediana y p95 de las 60 llamadas. Aparte (sin cronometrar) se mide la memoria pico de Python en una búsqueda, con `tracemalloc`.

**Escritura.** Con N ya guardados, se escribe un recuerdo nuevo (no cargado) y se mide: `MotorMemoria.escribir` de un episodio (aquí sí con su filtro de saliencia, que lo compara con todos los episodios), de un hecho (con versionado), e `indexar_documento` del RAG con el mismo texto del episodio. 2 de calentamiento y 12 medidas.

**Olvido.** Al final se corre `olvidar()` (episodios sin uso en 14 días pasan al almacén frío, que está en la misma base), se hace `VACUUM` y se vuelve a medir el disco y la búsqueda de MMC (`mmc_tras_olvido`).

**Escalamiento.** Para cada serie se ajusta la pendiente de log(mediana) contra log(N): 1 es lineal, 0 es constante.

## Qué es justo y qué no

Justo:
- Mismos textos, mismos vectores, misma dimensión, mismo formato en disco (float32 en BLOB), misma función de similitud, misma búsqueda exhaustiva, misma configuración de SQLite, mismo commit por escritura.
- El modelo de embeddings, idéntico para los dos, se separa.
- Mismo N en los dos (por eso la carga salta la saliencia).

No del todo justo (hay que decirlo al presentar):
- MMC guarda más por recuerdo porque guarda más: id UUID en texto, fechas, fuente, confianza, accesos, versión y vigencia de hechos, e índices. Eso es el costo de sus funciones, no un defecto de medición.
- En uso real, MMC guardaría menos de N: su filtro de saliencia descarta repetidos (en las escrituras medidas se guardó solo una parte; ver `mmc_episodios_nuevos_guardados`). La comparación por recuerdo no lo premia.
- `recordar` hace más trabajo que `recuperar`: busca en dos almacenes, calcula frescura, arma la traza, cuenta los episodios y lee los hechos superados, y marca como usados los episodios que devuelve (un `UPDATE` con `commit`). Es lo que hace MMC hoy, así que se mide tal cual.
- `rag_sqlite` lee la base en cada búsqueda para parecerse a MMC; un RAG real tendría los vectores en una matriz en RAM (`rag_ram` se acerca a eso, aunque sigue usando un ciclo de Python en lugar de una multiplicación de matrices).
- Ninguno usa índice vectorial (FAISS, sqlite-vec...). Con uno, los dos serían mucho más rápidos en N grandes.

## Resultados preliminares

**PRELIMINARES**: medidos con otros 3 agentes usando la misma Mac (uno entrenando un modelo). Los tamaños en disco no dependen de la carga de la máquina; los tiempos sí, y deben repetirse con el comando de arriba.

Corrida del 25 de noviembre de 2026 (Mac con Apple Silicon, Python 3.11, SQLite 3.53.4); vectores e5-small calculados en esa corrida.

**Disco** (después de `VACUUM`; KB = 1 024 bytes)

| N | MMC | B/recuerdo | RAG (SQLite) | B/recuerdo | MMC/RAG | MMC tras olvido | de eso, frío |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 248 KB | 2 540 | 208 KB | 2 130 | 1.19 | 776 KB | 624 KB |
| 1 000 | 2.1 MB | 2 163 | 2.0 MB | 2 056 | 1.05 | 7.4 MB | 7.0 MB |
| 10 000 | 20.3 MB | 2 129 | 19.6 MB | 2 053 | 1.04 | 74 MB | 70 MB |
| 50 000 | 101 MB | 2 126 | 98 MB | 2 053 | 1.04 | 369 MB | 350 MB |

El vector solo ocupa 1 536 bytes (384 × 4) y el texto unos 106; lo demás son páginas de SQLite y, en MMC, metadatos e índices (~70 bytes más por recuerdo que el RAG). Con todo caliente, MMC ocupa solo 4 % más.

**Búsqueda**, sin el modelo (ms, mediana / p95, 60 llamadas)

| N | MMC | MMC tras olvido | RAG SQLite | RAG RAM |
|---:|---:|---:|---:|---:|
| 100 | 4.1 / 14.7 | 2.4 / 4.5 | 0.32 / 1.6 | 0.18 / 0.72 |
| 1 000 | 29.6 / 42.8 | 5.1 / 8.4 | 3.5 / 8.0 | 1.6 / 2.2 |
| 10 000 | 280 / 511 | 33.5 / 38.7 | 29.8 / 37.1 | 16.0 / 18.2 |
| 50 000 | 1 453 / 1 615 | 180 / 275 | 144 / 158 | 79 / 86 |

Memoria pico de Python en una búsqueda con N = 50 000: MMC 731 MB, RAG SQLite 14 MB, RAG RAM 5 MB.

**Escritura de un recuerdo más**, sin el modelo (ms, mediana / p95, 12 escrituras)

| N | MMC episodio | MMC hecho | RAG SQLite | RAG RAM |
|---:|---:|---:|---:|---:|
| 100 | 5.3 / 19.9 | 3.0 / 14.7 | 1.2 / 12.0 | 0.003 |
| 1 000 | 21.8 / 24.4 | 0.82 / 1.2 | 0.37 / 0.71 | 0.001 |
| 10 000 | 171 / 270 | 1.1 / 1.5 | 0.33 / 0.49 | 0.001 |
| 50 000 | 961 / 1 029 | 2.6 / 3.9 | 0.33 / 0.44 | 0.001 |

**Modelo de embeddings** (igual para los dos): 14.1 ms por texto (p95 24.1) al guardar y 14.5 ms (p95 22.1) por consulta, uno a la vez; 3.0 ms por texto en lotes de 512.

**Escalamiento** (pendiente log-log): búsqueda MMC 0.94, RAG SQLite 0.98, RAG RAM 0.99 (lineales, como se espera sin índice); MMC tras olvido 0.70; escritura de episodio en MMC 0.84 (casi lineal); escritura de hecho en MMC y en el RAG, ~0 (constante).

**Lectura.**
- *Disco:* con la memoria caliente, MMC y el RAG cuestan casi lo mismo por recuerdo. Pero al olvidar, la base de MMC crece 3.6 veces: el almacén frío guarda cada registro completo como JSON en `datos_json`, incluido el vector como lista de números en texto (~9 KB por recuerdo congelado contra 1.5 KB en BLOB), y repite el contenido. El olvido saca recuerdos de la búsqueda, pero hoy no ahorra disco: lo multiplica.
- *Búsqueda:* el modelo (~14 ms) domina solo hasta unos 1 000 recuerdos. Desde ahí pesa la búsqueda propia de MMC: ~10 veces la del RAG en SQLite con el mismo N, y ~100 veces el embedding con N = 50 000. La causa está en la implementación, no en la idea: `buscar_por_similitud` convierte cada BLOB a lista de Python (`tolist()`) y de vuelta a arreglo, `recordar_con_traza` vuelve a leer todos los episodios solo para contarlos (`len(self.episodica.todos())`) y lee todos los hechos superados en cada búsqueda. Eso explica también los 731 MB de memoria pico.
- *Olvido:* reduce el conjunto activo (con N = 50 000 quedan ~4 500 episodios activos y 60 hechos vigentes) y deja la búsqueda de MMC en el orden del RAG.
- *Escritura:* escribir un episodio en MMC crece con N porque el filtro de saliencia lo compara con todos los episodios (otra vez pasando por listas): casi 1 s con 50 000. Un hecho cuesta casi lo mismo con cualquier N (usa el índice por clave). El RAG solo inserta.
- *Saliencia:* de las 12 escrituras de episodios medidas, MMC guardó 10 con N = 100, 6 con N = 1 000 y ninguna con 10 000 o 50 000: con recuerdos de plantilla, todo lo nuevo se parece a algo ya guardado. Con texto real rechazaría menos.
- *Carga:* cargar 50 000 recuerdos tomó 41 s en MMC y 25 s en el RAG SQLite (commit por recuerdo en los dos).
- Los p95 de N = 100 son altos por picos de la máquina ocupada.

Mejoras posibles en MMC (no hechas aquí, para no cambiar su comportamiento): leer los vectores con `np.frombuffer` sin pasar a listas y calcular todas las similitudes con una multiplicación de matrices; contar con `SELECT COUNT(*)`; leer los superados solo si se pide la traza; guardar en frío el vector como BLOB (o no guardarlo, porque se puede recalcular).

## Limitaciones

- Tiempos contaminados por la carga de la Mac (ver arriba). p95 con 60 muestras (búsqueda) o 12 (escritura) es aproximado.
- Recuerdos sintéticos de plantilla: más parecidos entre sí que una conversación real, lo que hace que el filtro de saliencia de MMC rechace más de lo normal en las escrituras medidas.
- Una sola corrida por N; no hay intervalos de confianza entre corridas.
- La memoria pico se mide solo para objetos de Python (`tracemalloc`), no el RSS del proceso.
- No se mide la consolidación ni la calidad de recuperación (eso lo hace `ejecutar_comparacion`).

## Cambios al código

- `baselines/rag_vectorial.py`: parámetro opcional `ruta_db`; sin él, todo funciona igual que antes (en RAM). Se agregaron `__len__` y `cerrar()`.
- `banco_pruebas/generador.py`: `generar_recuerdos(n, semilla, dias, proporcion_hechos)`; `generar_escenario` no cambió.
- `banco_pruebas/rendimiento.py`: el script. En `mmc/` no se cambió nada; el script usa la conexión interna `motor._con` solo para `VACUUM` y `dbstat`.

## Optimización de la búsqueda

Se aplicaron las mejoras de arriba al camino de búsqueda y al filtro de novedad, sin tocar el puntaje (similitud, frescura, versiones) ni qué se guarda. Medido otra vez con `python -m banco_pruebas.rendimiento` (mismos vectores en caché, misma configuración), sin el modelo:

| N | Búsqueda MMC antes (ms, mediana / p95) | Después | Escritura de episodio antes (ms, mediana / p95) | Después |
|---:|---:|---:|---:|---:|
| 1 000 | 20.7 / 22.4 | 0.91 / 3.6 | 13.4 / 14.5 | 0.19 / 0.37 |
| 10 000 | 228 / 305 | 3.8 / 5.0 | 158 / 228 | 0.19 / 0.22 |
| 50 000 | 1 406 / 1 480 | 18.3 / 19.4 | 884 / 925 | 1.05 / 1.10 |

Con N = 50 000 la búsqueda de MMC baja 77 veces y queda por debajo del RAG en SQLite (136 ms) y del RAG en RAM (75 ms), que siguen con su ciclo de Python. MMC tras olvido: 169 → 16 ms. Memoria pico de Python en una búsqueda (`tracemalloc`) con N = 50 000: 731 MB → 6 MB.

**RAM** (`python -m banco_pruebas.consumo --ram --tamanos 1000 10000 50000`, vectores sintéticos; detalle en `resultados/tokens_ram/ram.csv`), N = 50 000:

| | Antes | Después |
|---|---:|---:|
| Huella pico al buscar, sobre el modelo (memoria / archivo) | 997 / 858 MB | 304 / 215 MB |
| Python al buscar (`tracemalloc`) | 706 MB | 171 MB |
| Búsqueda en ese script (ms/consulta) | 1 475 | 26 |

Lo que queda del pico es armar la caché en la primera búsqueda (los BLOB leídos más la matriz, ~77 MB cada uno); las búsquedas siguientes casi no piden memoria. El RAG en RAM se mantiene en ~80 MB. Las medidas de RSS de ese script son ruidosas (otro proceso corría a la vez).

**Qué cambió.**
- `mmc/almacenes/vectores.py` (nuevo): `IndiceVectores`, una caché por almacén con la matriz float32 (N × 384) armada directo de los BLOB con `np.frombuffer`, las normas, los ids y el orden de la tabla. La similitud de todos sale de un producto matriz-vector; el top-k se toma con `np.partition` y solo se ordenan los que llegan al corte.
- Coherencia: el almacén actualiza la caché al agregar (episodio o hecho), al marcar un hecho como superado y al borrar (así se entera de lo que pasa al almacén frío, que se borra de su tabla con `eliminar`); `actualizar_embedding` (incluido el recálculo de vectores por cambio de modelo) y `vaciar` la invalidan y se rearma en la siguiente búsqueda. Si la tabla cambió por otro lado (otra conexión, vía `PRAGMA data_version`, o filas agregadas o borradas sin pasar por el almacén, vía `COUNT(*)`), también se rearma.
- Resultados idénticos: la matriz solo preselecciona. Los candidatos que quedan a menos de 1e-4 del corte se recalculan uno por uno con `similitud_coseno`, así que ids, orden, empates y puntajes son bit a bit los de antes (esto importa: con umbral de novedad 0, un redondeo de 1e-7 en un texto repetido cambiaba qué se guardaba). Solo se leen de la base los k recuerdos elegidos.
- `recordar_con_traza`: cuenta episodios y hechos vigentes con `SELECT COUNT(*)` y lee los superados sin su vector.
- Filtro de novedad: `escribir` usa la similitud máxima de la matriz; solo `escribir_con_traza` arma la lista completa de comparaciones (la usa la demo).
- Costo: la caché ocupa en RAM lo que los vectores (~77 MB con 50 000), igual que un RAG en memoria.
- Equivalencia comprobada: `ejecutar_comparacion` da exactamente lo mismo en el banco de personas (MMC 100 % / RAG 80.6 %, 0 % / 48.4 % con dato viejo, 36.6 / 38.8 tokens) y en el de validación (81.9 % / 76.6 %, 0 % / 34.0 %); `tests/almacenes/test_vectores.py` compara contra la implementación de antes con vectores repetidos, múltiplos, ceros, sin vector, fechas empatadas, borrados y recálculos. El disco y los episodios guardados en `rendimiento` no cambiaron.
