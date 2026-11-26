# Decisiones técnicas — Fase 0

| Decisión | Elección | Por qué |
|---|---|---|
| Lenguaje | Python 3.11 | Más estable que 3.13/3.14 para el stack de `sentence-transformers`/`torch`. |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Corre local, sin costo, suficiente para español/inglés mezclado en el MVP. Reemplazado en la Fase 2 por `multilingual-e5-small` (ver abajo). |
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
| Página "Cerebro sin LLM" | Conversación guiada: cada pregunta trae su tipo y su clave ("¿Dónde vives?" → hecho `ciudad_usuario`; "¿Qué hiciste hoy?" → episodio). Memoria propia en RAM por sesión | Sin LLM alguien tiene que decidir hecho o episodio; que lo decida la pregunta es determinista y deja ver el versionado al responder dos veces lo mismo. Los hechos se guardan con la etiqueta de la pregunta ("Ciudad donde vive: Monterrey") para que una respuesta corta conserve su tema. |
| Cómo se muestra la vectorización | Se reproduce el camino real del modelo: piezas e IDs del tokenizador, el vector de cada pieza a la salida del Transformer, su promedio y la normalización (`ProveedorEmbeddings.detallar`); hay una prueba que comprueba que da el mismo vector que se guarda. El mapa del espacio usa PCA a 2 dimensiones | Que lo que se le enseña al profe sea exactamente lo que hace el motor, no una ilustración. PCA es determinista y suficiente para ver vecindad; se aclara en la página que las distancias en 2D son aproximadas. |
| Diagrama de flujo de datos (DFD) en vez de diagrama de flujo | Entidad externa (Usuario), procesos 1.0–6.0, almacenes D1 Hechos, D2 Episodios y D3 Frío, y cada flecha rotulada con el dato que viaja | El motor se entiende mejor por los datos que mueve y dónde los guarda que por sus decisiones. En la animación, cada paso enciende un proceso o almacén y los flujos de datos que usa. |
| Grafo siempre visible en "Cerebro sin LLM" | Fijo junto al chat desde que carga la página, fuera de las pestañas | Así se ve en el momento qué recuerdos se escriben (borde blanco) o se consultan (borde ámbar) en cada mensaje. |
| Diagrama animado y clicable | Componente de Streamlit v2 (`demo/flujo_animado.py`) que dibuja el diagrama con Mermaid (desde CDN, versión fija) y lo recorre en el navegador; cada cuadro se puede clicar | `st.mermaid_chart` es solo una imagen: no avisa de clics. Animar en el navegador evita que Python espere entre pasos. Sin internet, el componente muestra una lista de pasos clicable en lugar del diagrama. |
| Explicación palabra por palabra | Piezas del tokenizador, peso de cada palabra y aporte a la coincidencia, calculados quitando una palabra a la vez y midiendo cuánto cambia el vector (`mmc/palabras.py`) | Es una explicación de lo que hace el modelo de embeddings, no una regla del motor: el motor sigue decidiendo solo por similitud de vectores. Deja a la vista que el modelo (entrenado en inglés) parte las palabras en español en pedazos. |
| API key | Variable de entorno `GEMINI_API_KEY` (o campo en la barra lateral de la demo) | No se guarda en el repo. |

# Decisiones técnicas — mejoras de recuperación, saliencia y consolidación

Medidas con el banco de personas: tres memorias de 6 meses (58 a 75 recuerdos cada una) y 31 preguntas de respuesta conocida, cada una hecha de dos formas: en tercera persona ("¿dónde vive?") y como la haría el propio usuario ("¿dónde vivo?"), 62 en total. 18 tienen además un dato viejo que no debería aparecer (`banco_pruebas/personas.py`). Se cuenta un acierto si la respuesta está entre los 3 recuerdos devueltos.

| Configuración | MMC: aciertos | MMC: con dato viejo | RAG: aciertos | RAG: con dato viejo |
|---|---|---|---|---|
| Antes (`all-MiniLM-L6-v2`), solo tercera persona | 53.3% | 0% | 53.3% | 26.7% |
| Modelo `multilingual-e5-small`, solo tercera persona | 86.7% | 0% | — | — |
| + frescura, solo tercera persona | 93.3% | 0% | 80.0% | 50.0% |
| + frescura, ambas formas de preguntar | 88.7% | 0% | — | — |
| + pregunta pasada a tercera persona | 93.5% | 0% | 80.6% | 48.4% |
| + hechos vectorizados con su atributo (lo que quedó) | **100%** | **0%** | 80.6% | **48.4%** |

El escenario sintético de 30 días da 100% a los dos sistemas con cualquier modelo: no distingue entre ellos, por eso se agregó el banco de personas. Las preguntas en primera persona se agregaron después de ver que «Hola como me llamo» no encontraba el nombre: la primera versión del banco solo preguntaba en tercera persona y no lo detectaba.

| Decisión | Elección | Por qué |
|---|---|---|
| Modelo de embeddings | `intfloat/multilingual-e5-small` (384 dimensiones, 12 capas), con prefijo `query:` para preguntas y `passage:` para recuerdos | Es multilingüe y está entrenado para emparejar preguntas con los textos que las responden; MiniLM es solo inglés y compara frases parecidas entre sí. Subió los aciertos de 53% a 87%. Se puede volver al anterior con `MMC_EMBEDDINGS=all-MiniLM-L6-v2`. |
| Umbrales calibrados por modelo | `Calibracion` en `mmc/embeddings.py`: novedad mínima 0.045 y agrupación 0.91 para e5 (0.15 y 0.8 para MiniLM) | Cada modelo reparte sus similitudes en un rango distinto: con e5 casi todo se parece al menos 0.7. Con e5, las paráfrasis dan una novedad de 0.031 a 0.043 y dos episodios distintos, 0.048 o más; el umbral de MiniLM (0.15) habría descartado 42 de 44 episodios. |
| Frescura al ordenar | Puntaje = similitud + 0.05 × 0.5^(días/30) para episodios; los hechos vigentes cuentan como de hoy | Un episodio viejo podía colar información superada (el torneo de voleibol cuando la persona ya nada). Subió los aciertos de 87% a 93%; con pesos entre 0.03 y 0.05 y vidas medias de 15 a 60 días el resultado casi no cambia, así que no es un ajuste frágil. |
| Sin umbral de "no hay nada" | La búsqueda siempre devuelve los k más parecidos | Con e5, el parecido de la respuesta correcta (desde 0.79) y el de preguntas sin relación (hasta 0.86) se enciman; ni un umbral absoluto ni uno relativo los separan sin perder respuestas buenas. Además, se decidió no mostrar "no sé". |
| La pregunta se busca en tercera persona | `mmc/consulta.py` quita saludos y pasa los verbos más comunes, «me» y «mi» a tercera persona («Hola como me llamo» → «como se llama»), solo para buscar; también en el RAG, para que la comparación sea justa | Los hechos están en tercera persona y los episodios suelen estar en primera; el modelo es sensible a la persona gramatical, y una pregunta en primera persona se parecía más a cualquier episodio («Terminé de entrenar…») que al hecho que la responde. |
| Los hechos se vectorizan con su atributo | Se vectoriza «deporte: El usuario empezó a nadar…» (el nombre sale de la clave); el texto guardado no cambia | «¿Qué deporte hace?» no encontraba un hecho que no dice «deporte». La clave es información que el motor ya tenía y no usaba al buscar. El RAG plano no tiene claves, así que esta ventaja es de la arquitectura. |
| Vectores recalculados al cambiar el modelo o la forma de vectorizar | La base guarda en la tabla `meta` el modelo y la versión de vectorización; si no coinciden al abrirla, recalcula los vectores de episodios y hechos | Vectores de dos modelos distintos (aunque midan lo mismo, 384) no se pueden comparar, y el error no se ve: solo da resultados sin sentido. |
| Saliencia completa | Novedad (motor, por vectores) evita repetidos; utilidad (0 a 1, la estima el clasificador LLM) descarta lo poco útil; prioridad (marcadores: alergia, cumpleaños, «no olvides»…) guarda lo importante aunque parezca poco útil | Sin un LLM no hay forma confiable de juzgar utilidad (contar palabras descartaría «fui al cine ayer»), así que solo se usa cuando el clasificador la da. Lo prioritario tampoco se olvida. |
| Claves consistentes | Catálogo de claves comunes con sus sinónimos (`mmc/controlador/claves.py`); el clasificador lo recibe en sus instrucciones y cualquier sinónimo se traduce antes de guardar | El versionado solo funciona si el mismo atributo llega con la misma clave. Si la memoria ya usa un sinónimo, se respeta esa clave para que el dato nuevo reemplace al viejo. |
| Consolidación | Grupos de 3 o más episodios que se parecen todos entre sí (≥ 0.91 con e5) se resumen en un hecho; con LLM lo redacta él, sin LLM se describe el patrón con su episodio más representativo. Los episodios se conservan | Exigir parecido con todos los miembros (y no con el promedio) evita grupos que se estiran hasta juntar cosas sin relación. Se conservan los episodios porque congelarlos perdía detalles que sí se preguntan («¿cómo le fue en el maratón?» → «3 horas 48»). |

# Decisiones técnicas — contexto del agente y diseño de la demo

| Decisión | Elección | Por qué |
|---|---|---|
| Datos vigentes siempre en el contexto | Además de los k recuerdos más parecidos, el agente le pasa al LLM los hechos vigentes del usuario (hasta 30; si hay más, los más recientes). Nunca las versiones superadas | Con una pregunta que junta dos temas («Hola, ¿cómo me llamo y dónde vivo?») la ciudad quedaba en el lugar 7 de la búsqueda y el LLM contestaba que no sabía dónde vive. Las personas de ejemplo tienen 14 a 16 hechos vigentes (~200 tokens), así que incluirlos cuesta poco. Solo afecta al agente: `recordar` y el banco de pruebas no cambian. |
| El LLM no completa con detalles propios | Las instrucciones de respuesta le piden que lo que diga del usuario salga de los datos, los recuerdos o la conversación, y que diga cuando le falta algo | En pruebas con Gemini inventaba detalles («tu nuevo trabajo en el laboratorio de visión») a partir de recuerdos cercanos. |
| Diseño de la demo | Misma paleta y tipografía que la presentación (crema, azul marino, ámbar; Space Grotesk, IBM Plex Sans, JetBrains Mono) en `demo/.streamlit/config.toml`; el chat queda fijo al desplazarse y su caja toma el alto de la pantalla (`demo/estilo.py`) | Al recorrer el panel de la derecha (diagrama, proceso) se perdía de vista la conversación. El tema de Streamlit no cubre espacios ni posición fija, por eso esas reglas van en un CSS mínimo y aislado. |

# Decisiones técnicas — medición objetiva contra RAG y modelo local

Detalle de método y cifras en `docs/avance/` (`validacion.md`, `disco_tiempo.md`, `tokens_ram.md`, `modelo_propio.md`).

| Decisión | Elección | Por qué |
|---|---|---|
| Banco de validación a ciegas | `banco_pruebas/personas_validacion.py`: 4 personas nuevas y 47 preguntas de dos formas, escritas antes de correr el motor; no se usa para ajustar ni para entrenar | El motor se ajustó con el banco original (de 53% a 100%). Con el banco nuevo MMC acierta 81.9% contra 76.6% del RAG (diferencia no significativa, McNemar p = 0.33); los datos superados siguen en 0% contra 34% (p < 0.001). El 100% del banco original se reporta como resultado de ajuste, no de validación. |
| Ablaciones con opciones encendidas por defecto | `reescribir_consulta`, `vectorizar_atributo` y `solo_vigentes` en `MotorMemoria`; el comportamiento por defecto no cambia | Para medir cuánto aporta cada pieza. Lo que se generaliza es el versionado; la frescura, la reescritura y el atributo en el vector subieron el banco original pero no el nuevo. No se aplicaron cambios al motor a partir del banco nuevo, para no invalidarlo. |
| RAG con SQLite opcional | `RAGVectorial(proveedor, ruta_db=...)` guarda el vector como BLOB float32, igual que MMC; sin `ruta_db` sigue en RAM | Sin persistencia no se puede comparar espacio en disco. En disco quedan iguales (~2.1 KB contra 2.05 KB por recuerdo). |
| Tiempos sin el modelo de embeddings | `banco_pruebas/rendimiento.py` usa los mismos textos y vectores en los dos sistemas y mide aparte el modelo (~8 ms por texto) | El modelo es el mismo para los dos; sumarlo esconde la diferencia del almacén. La primera medición mostró la búsqueda de MMC ~10 veces más lenta que el RAG (1.4 s contra 0.14 s con 50 000) porque convertía cada vector a lista de Python y releía los episodios. |
| Búsqueda con matriz en memoria | `mmc/almacenes/vectores.py`: cada almacén guarda una matriz float32 de sus vectores, armada de los BLOB y actualizada en cada escritura; los empates cercanos se recalculan como antes para que el resultado sea idéntico | Con 50 000 recuerdos, buscar pasa de 1.4 s a 18 ms (el RAG en SQLite tarda 137 ms) y guardar un episodio de 884 ms a 1 ms. Cuesta en RAM lo mismo que los vectores (~77 MB). Los dos bancos dan exactamente lo mismo. |
| Almacén frío en binario | El vector congelado va en una columna BLOB y `datos_json` solo lleva los campos propios; las bases viejas se migran al abrirlas (`meta.esquema_frio = 2`) | Guardar el vector como texto hacía que olvidar multiplicara el disco por 3.6 (104 MB → 378 MB con 50 000); ahora queda en 103 MB. |
| Tokens con el prompt exacto | `banco_pruebas/consumo` captura el prompt real del `Agente` y cuenta con el tokenizador de Qwen 2.5 | Con 500 turnos: sin memoria 10 422 tokens por turno, MMC 972 (con tope ~1 300 por el perfil de 30 hechos), RAG 485. La llamada de clasificación de MMC no tiene tope y suma ~870 más. |
| Modelo local sin entrenar | `ClienteLocal` (`mmc/llm_local.py`, extra `local`) con Qwen 2.5 1.5B en 4 bits vía MLX; en la demo se elige Gemini o modelo local | El profesor pidió no depender de Gemini. El motor no cambia, solo el cliente. Sin entrenar clasifica mal (13% contra 80% de Gemini) aunque responde razonable; el entrenamiento con LoRA quedó preparado en `entrenamiento/` pero no se corrió por tiempo. |

Este documento se actualiza en cada fase con las decisiones nuevas (proveedor de LLM, modelo NLI, etc.).
