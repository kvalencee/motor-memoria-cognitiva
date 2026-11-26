# Modelo local: Qwen2.5-1.5B con mlx-lm

## Qué hay

- `mmc/llm_local.py`: `ClienteLocal`, que cumple el mismo contrato que `ClienteGemini`
  (`generar(prompt, *, sistema=None, como_json=False) -> str`). Usa mlx-lm en Apple Silicon
  con la plantilla de chat del modelo, decodificación greedy (temperatura 0) y un adaptador
  LoRA opcional. Con `como_json` devuelve JSON válido: extrae el objeto, quita comas
  colgando y cierra llaves; si no sale, hace un segundo intento con la llave ya abierta, y
  si tampoco, lanza `ErrorLLM`. `ultimo_uso` trae los tokens de entrada y salida, el tiempo,
  los intentos y la memoria pico de la última llamada. mlx se importa hasta la primera
  llamada, así que la biblioteca y las pruebas funcionan sin mlx instalado.
- Instalación: `pip install -e ".[local]"` (extra nuevo con `mlx-lm`).
- Demo: en el chat aparece un selector **Gemini / Modelo local** si mlx-lm está instalado.
  El modelo local no pide API key. Si no hay mlx, la página queda igual que antes.
- Prueba de punta a punta: `python -m entrenamiento.prueba_agente_local`.

## Modelo

`mlx-community/Qwen2.5-1.5B-Instruct-4bit`: es abierto, multilingüe, tiene plantilla de chat
y en 4 bits ocupa unos 1.5 GB. Cabe en la MacBook Air M4 de 16 GB junto con lo demás
(embeddings, Streamlit y otros procesos del equipo). Se usa **sin entrenar**: el ajuste con
LoRA quedó como siguiente paso (ver abajo).

## Prueba de punta a punta (modelo base)

`Agente(motor, ClienteLocal())` funciona: clasifica, escribe en memoria, versiona y responde.
La calidad del modelo base es baja:

| Usuario | Qué guardó el modelo base | Respuesta |
|---|---|---|
| Me llamo Ana Torres y estudio IA en ESCOM | `nombre_usuario` "Ana Torres"; la carrera, con la clave `trabajo_usuario` | saludo correcto |
| Vivo en la CDMX, en Coyoacán | `ciudad_usuario` y además un episodio con el mismo texto | repite el dato en primera persona, como si fuera suyo |
| Ya me mudé a Monterrey | nueva versión de `ciudad_usuario` y un episodio inventado ("Monterrey es una ciudad grande y cosmopolita") | no confirma la mudanza |
| ¿Dónde vivo? | guarda la pregunta como episodio y una versión nueva, "Vivo en Monterrey, Nuevo León" (inventa "Nuevo León") | **"vivo en la Ciudad de México, en Coyoacán"**: incorrecto; copia la conversación en lugar de los datos vigentes |

El motor hizo su parte: al final `ciudad_usuario` vigente dice Monterrey, con 3 versiones.
El error está en el modelo, que no sigue las reglas del prompt (no escribe en tercera
persona, guarda preguntas y prefiere la conversación sobre los datos vigentes).

## Evaluación: modelo base local frente a Gemini

**Casos.** Son 30 turnos de 3 conversaciones de personas sintéticas (`s07-c40`, `s08-c0`,
`s09-vacia`) que no salen de `banco_pruebas/personas.py`, así que no se cruzan con el banco
nuevo del agente 3. Gemini generó cada mensaje con una anotación: tipo (dato,
actualización, episodio, mixto, sin datos, pregunta, pregunta sin dato), clave esperada y
respuesta esperada. Después se corrió el `Agente` real con Gemini y se grabaron los prompts
exactos de cada turno (clasificador y respuesta). Los dos modelos reciben esos mismos
prompts, con la misma memoria. Las columnas de Gemini son lo que Gemini respondió en esa
corrida.

**Métricas** (automáticas, sin juez LLM):
- Tipo exacto: el conjunto de tipos guardados es el esperado (nada en saludos y preguntas;
  hecho en un dato; episodio en un episodio; ambos en un mixto).
- Clave correcta: en datos con clave del catálogo, el hecho sale con esa clave (después de
  `resolver_clave`).
- Usa el dato correcto: en preguntas cuya respuesta sí está en el contexto, la respuesta la
  contiene.
- Inventa datos: la respuesta trae nombres propios o números que no están en el contexto. Es
  una heurística con falsos positivos: los dos casos de Gemini son "MIDI" y "quedó al 100".
  Los del base sí son invenciones ("Narvarte Población", "Ciudad de México").
- Dice que no sabe: en preguntas por un dato que nunca se dio.

| Métrica | Modelo base local | Gemini (flash-lite) |
|---|---|---|
| JSON válido | 100% (30/30) | 100% (30/30) |
| JSON válido a la primera | 100% | 100% |
| Tipo exacto (hecho / episodio / nada) | **13.3%** (4/30) | 80.0% (24/30) |
| Clave correcta | 50.0% (6/12) | 66.7% (8/12) |
| Usa el dato correcto | 75.0% (6/8) | 87.5% (7/8) |
| Inventa datos (heurística) | 6.7% (2/30) | 6.7% (2/30, falsos positivos) |
| Dice que no sabe cuando falta el dato | 33.3% (1/3) | 100% (3/3) |
| Tiempo por llamada, clasificación (mediana / p95) | 1.69 s / 2.02 s | 2.64 s / 6.51 s |
| Tiempo por llamada, respuesta (mediana / p95) | 1.56 s / 1.86 s | 2.51 s / 4.27 s |
| Tokens de salida por segundo (mediana, incluye leer el prompt) | 44.9 | n/d |
| RAM máxima del proceso | 1.48 GB (pico de mlx 1.67 GB) | n/d (remoto) |

**Los tiempos son preliminares.** La Mac estaba compartida con otros tres agentes, y los de
Gemini incluyen la red y las esperas de la cuota gratuita (15 peticiones por minuto). Las
muestras son chicas (n=8 y n=3 en las métricas de respuesta), así que sirven para ver la
dirección, no para dar cifras finas.

**Lectura.** El modelo base siempre devuelve JSON con la forma pedida, pero casi nunca acierta
qué guardar: guarda saludos y preguntas como episodios y duplica datos como hecho y como
episodio. Eso llenaría la memoria de basura. En respuestas, inventa detalles y rara vez dice
que no sabe. Es más rápido que Gemini y cabe holgado en RAM. La brecha está justo en lo que
el ajuste con LoRA debería corregir.

## Siguiente paso (no ejecutado): ajuste con LoRA por destilación

El código está listo y probado hasta la generación de guiones. No se entrenó por tiempo
(presentación de hoy).

1. **Datos** (`entrenamiento/generar_datos.py`): 20 personas sintéticas (ya generadas, en
   `datos_entrenamiento/personas_sinteticas.json`), guiones de 10 mensajes por persona y por
   escenario (42 de 75 ya generados, en `datos_entrenamiento/guiones.jsonl`), etiquetado
   corriendo el `Agente` real con Gemini (los prompts se capturan del código del agente, no se
   copian), filtros (JSON inválido, tipo o clave que no coinciden con la anotación,
   respuestas que inventan nombres o números, que no usan el dato o que no dicen "no sé") y
   exportación a JSONL de chat de mlx-lm. La partición es por persona: s15-s16 para validar,
   s17-s20 para el test. Anti-fuga: se descartan las preguntas exactas de `PreguntaPersona`
   antes de guardar cada guion.
2. **Entrenamiento** (`entrenamiento/entrenar.sh` + `entrenamiento/lora.yaml`): QLoRA sobre el
   modelo de 4 bits, 16 capas, rango 16, lr 1e-4, lote 2 × 4 de acumulación, 600
   iteraciones, `mask_prompt` y `grad_checkpoint`. El adaptador se guarda fuera del repo, en
   `~/Proyectos/tesia-modelos/adaptadores/mmc-qwen15-lora/`, que es donde lo busca
   `ClienteLocal` (y la demo).
3. **Evaluación** (`entrenamiento/evaluar.py`): mismo set, ahora con base, LoRA y Gemini.

Comandos (la key va solo como variable de entorno):

```bash
# datos (aprox. 1 500 llamadas a Gemini; con la cuota gratuita de 15/min tarda horas)
GEMINI_API_KEY=... python -m entrenamiento.generar_datos guiones --hilos 2
GEMINI_API_KEY=... python -m entrenamiento.generar_datos etiquetar --hilos 2
python -m entrenamiento.generar_datos exportar
# entrenamiento
bash entrenamiento/entrenar.sh
# evaluación
GEMINI_API_KEY=... python -m entrenamiento.evaluar preparar   # graba el test con Gemini
python -m entrenamiento.evaluar base
python -m entrenamiento.evaluar nuestro
python -m entrenamiento.evaluar gemini
python -m entrenamiento.evaluar resumen
```

Para reproducir la tabla de arriba con los datos del repo, sin llamar a Gemini:
`MMC_DIR_DATOS=datos_entrenamiento python -m entrenamiento.evaluar base` y luego
`... evaluar resumen`.

## Limitaciones

- La referencia de "tipo" y "clave" es la anotación que hizo Gemini al generar el mensaje,
  no una etiqueta humana. Gemini se evalúa contra ella con la misma vara.
- 30 casos son pocos, y la heurística de invención no sustituye a un juez. Hay un juez con
  Gemini listo (`evaluar juez`, prompt en `PROMPT_JUEZ`), pero no se corrió para no gastar
  cuota.
- La cuota gratuita de Gemini (15 peticiones por minuto) es el cuello de botella para generar
  datos de entrenamiento.
- mlx solo corre en Apple Silicon. En otras máquinas la demo ofrece solo Gemini.
