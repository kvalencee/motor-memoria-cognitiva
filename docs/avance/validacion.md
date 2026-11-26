# Validación del 100 %: ¿cuánto es real?

El banco de personas (`banco_pruebas/personas.py`) da a MMC 100 % de aciertos contra 80.6 % del RAG, y 0 % contra 48.4 % de respuestas con un dato ya superado. El motor se ajustó midiendo con ese mismo banco (empezó en 53 %), así que el 100 % puede estar inflado. Para medirlo se hizo lo siguiente:

1. Se auditó el motor, buscando reglas hechas a la medida del banco.
2. Se escribió un banco nuevo, a ciegas: `banco_pruebas/personas_validacion.py`, con 4 personas, 238 recuerdos y 47 preguntas, cada una de dos formas (94 en total). Se guardó en un commit propio (`a412ccd`) antes de correr el motor sobre él. Después de correrlo no se cambió nada, ni en el banco ni en el motor.
3. Se calcularon intervalos de confianza y una prueba pareada.
4. Se corrieron ablaciones en los dos bancos.

Todo se reproduce con:

```bash
python -m banco_pruebas.validacion                       # imprime todo y guarda resultados/validacion/
python -m banco_pruebas.ejecutar_comparacion --banco validacion
```

Detalles del método:

- Se cuenta un acierto si la respuesta esperada está entre los 3 recuerdos devueltos (k = 3), como en el banco original.
- Los intervalos son del 95 %, con bootstrap percentil de 10 000 remuestreos (semilla 20261125). Se remuestrean preguntas completas: si una pregunta sale en la remuestra, entran sus dos formas.
- La prueba pareada es McNemar exacta, sobre las mismas formas.

## 1. Auditoría de fuga

| Dónde | Qué es | Juicio |
|---|---|---|
| `banco_pruebas/personas.py:52` (`_h`) y `:472` (`cargar_memoria_ejemplo`) | Los hechos del banco llegan con una clave puesta a mano por quien escribió las preguntas, y `cargar_memoria_ejemplo` los escribe directo como hechos. No pasan por el clasificador LLM. | **Es la ventaja más grande y no se ve.** El banco mide la recuperación con clasificación perfecta: claves siempre consistentes, ningún hecho confundido con un episodio y viceversa. El versionado, que explica casi toda la diferencia en datos superados, se apoya en esas claves de oráculo. En el uso real, las claves las pone Gemini. |
| `banco_pruebas/personas.py:234,248` y otras | Claves como `cafe_usuario`, `semestre_usuario`, `materia_dificil`, `hermana_usuario`. | Están hechas a la medida del banco. `texto_a_vectorizar` antepone el nombre de la clave al hecho (`mmc/motor.py:363`), y casi siempre ese nombre es la palabra de la pregunta («semestre», «deporte», «lenguaje», «transporte», «pareja»). Ese ajuste subió el banco de 93.5 % a 100 %. En el banco nuevo, las claves se eligieron como lo haría el clasificador, y apagar el atributo no cambia nada de forma medible (ver §3). |
| `mmc/consulta.py:20-79` (`_VERBOS`) | Una lista de ~65 verbos que se pasan de primera a tercera persona. | La regla es general y legítima. La cobertura, en cambio, está ajustada al banco: las 31 preguntas en primera persona del original se reescriben todas bien, y cada verbo que usan está en la lista, incluidos `transporto` (`:55`), `muevo` (`:56`) y `pinto` (`:48`), que son raros fuera del banco («¿Cómo me transporto?», «¿Con qué técnica pinto?»). En el banco nuevo, 8 de 47 formas no cambian («ando», «jalo», «comparto», «reparto», «saqué»…). |
| `mmc/consulta.py:118-119` («me» → «se»/«le») y `:95` («yo» → «») | El reemplazo de «me» depende de que el verbo siguiente esté en la lista. | Funciona con los verbos de la lista y falla con los demás. Con verbos reflexivos que no están, produce frases agramaticales: «¿En qué **le entretengo**…?», «¿Qué hueso **le rompí**…?», «¿Cómo **le lastimé**…?», «¿Qué cosas ya no **le como**?». Borrar «yo» deja «¿Qué pasó entre Fernanda y ?». El banco original no tiene ninguno de estos casos. |
| `mmc/consulta.py:13` (`_SALUDO`) y `:40` (`"como": None`) | Quita saludos y nunca toca «como». | Es general, pero nació de una pregunta concreta del banco («Hola como me llamo»). No hace daño. |
| `mmc/motor.py:42-43` (peso 0.05, vida media 30 días) y `:310` (los hechos vigentes cuentan como de hoy) | Bono por frescura. | Se ajustó con el banco: según `docs/decisiones.md`, subió de 87 % a 93 % por una o dos preguntas (el voleibol). Como un hecho vigente siempre recibe el bono completo y un episodio de hace 3 meses casi nada, los hechos desplazan a los episodios viejos. En el banco nuevo, la frescura es lo que más resta (ver §3). |
| `mmc/embeddings.py:24-30` (novedad mínima 0.045, agrupación 0.91) | Umbrales calibrados con las paráfrasis del banco. | Están medidos con ese banco. En el banco nuevo descartó bien 4 paráfrasis o repeticiones, y por error 1 episodio distinto («Empecé a grabar un video de audición para Berklee», que se confundió con «Vi un video de estudiantes de Berklee…»). No afectó ninguna pregunta: apagar el filtro da exactamente lo mismo en los dos bancos. |
| `mmc/controlador/claves.py:11` (`CLAVES_COMUNES`) y `mmc/controlador/saliencia.py:16` (`MARCADORES_PRIORIDAD`) | Sinónimos de claves y palabras de prioridad. | Son genéricos y no intervienen en el banco: este no usa el clasificador, ni utilidad, ni olvido. |
| `banco_pruebas/evaluador.py:125-127` | Se acierta si un fragmento de la respuesta aparece en el texto recuperado, y hay dato viejo si aparece el fragmento del dato viejo. | El criterio es razonable, pero los fragmentos se eligieron a mano y son estrechos («favorito del usuario es Python», «voleibol los sábados»), de modo que solo los encuentra el hecho viejo. También hay respuestas que no son la respuesta («¿Cuántos hijos tiene?» → «Valentina»). En el banco nuevo se siguió la misma convención. |
| `mmc/motor.py:242` (reserva de 4k candidatos) | | Es general. |

En resumen: no hay trampa en el sentido de que el motor tenga escritas las respuestas. Sí hay tres cosas ajustadas al banco:

- la cobertura de la reescritura de consultas,
- las claves del banco, que coinciden con las palabras de las preguntas y además son de oráculo,
- el bono por frescura.

## 2. Resultados: banco original contra banco nuevo

| Banco | Preguntas / formas | Sistema | Precisión [IC 95 %] | Con dato viejo [IC 95 %] | Tokens |
|---|---|---|---|---|---|
| original | 31 / 62 | MMC | **100.0 %** [100.0, 100.0] | **0.0 %** [0.0, 0.0] | 36.6 |
| original | 31 / 62 | RAG | 80.6 % [64.5, 93.5] | 48.4 % [32.3, 64.5] | 38.8 |
| validación | 47 / 94 | MMC | **81.9 %** [72.3, 90.4] | **0.0 %** [0.0, 0.0] | 41.7 |
| validación | 47 / 94 | RAG | 76.6 % [66.0, 86.2] | 34.0 % [21.3, 46.8] | 40.9 |

| Banco | MMC − RAG, precisión | McNemar, precisión (solo MMC / solo RAG) | MMC − RAG, dato viejo | McNemar, dato viejo |
|---|---|---|---|---|
| original | +19.4 % [+6.5, +35.5] | 12 / 0, p = 0.0005 | −48.4 % [−64.5, −32.3] | 30 / 0, p = 2e-9 |
| validación | +5.3 % [−4.3, +14.9] | 11 / 6, p = 0.33 | −34.0 % [−46.8, −21.3] | 32 / 0, p = 5e-10 |

Por tipo de pregunta en el banco nuevo (los tipos se calculan solo con el texto del banco, en `etiquetas_de_formas`):

| Tipo | Formas | MMC | RAG |
|---|---|---|---|
| dato que cambió | 54 | 87.0 % (0 % viejo) | 66.7 % (59.3 % viejo) |
| directa | 47 | 85.1 % | 78.7 % |
| parafraseada | 47 | 78.7 % | 74.5 % |
| sin palabras en común con la respuesta | 56 | 73.2 % | 62.5 % |
| respuesta solo en episodios | 20 | **55.0 %** | **80.0 %** |

Por persona en el banco nuevo, MMC contra RAG:

- Mariela: 79 % / 79 %
- Tomás: 71 % / 58 %
- Beatriz: 88 % / 92 %
- Iker: 91 % / 77 %

Sensibilidad a k en el banco nuevo, MMC contra RAG:

- k = 1: 60.6 % / 48.9 %
- k = 3: 81.9 % / 76.6 %
- k = 5: 88.3 % / 84.0 %

En el original, con k = 5: 100 % / 83.9 %.

Los 17 fallos de MMC en el banco nuevo, con lo que recuperó en cada uno, están en la salida del script y en `resultados/validacion/detalle_mmc.csv`. Hay dos patrones:

- **Preguntas sobre episodios viejos.** «¿Qué se lastimó entrenando?», «¿A qué ciudad fue de paseo?», «¿Por qué terminó con su novia?». Los 3 lugares los ocupan hechos vigentes del mismo tema, que tienen frescura completa.
- **Vocabulario distinto del guardado, aun en preguntas sobre hechos.** «¿De qué vive actualmente?» no encuentra el food truck, «¿Cómo llega a la escuela?» no encuentra el Nissan y «¿Qué instrumento estudia?» trae «estudia violín» y «estudia francés».

## 3. Ablaciones (k = 3)

Cada fila apaga una pieza. La p es de McNemar contra MMC completo, en aciertos (formas que gana la configuración / formas que gana el completo).

| Configuración | Original: precisión | Original: viejo | p | Validación: precisión | Validación: viejo | p |
|---|---|---|---|---|---|---|
| MMC completo | 100.0 % | 0.0 % | — | 81.9 % | 0.0 % | — |
| sin versiones (ve hechos superados) | 96.8 % | **54.8 %** | 0/2, 0.5 | 77.7 % | **42.6 %** | 0/4, 0.12 |
| sin frescura | 93.5 % | 0.0 % | 0/4, 0.12 | **86.2 %** | 0.0 % | 6/2, 0.29 |
| sin filtro de saliencia | 100.0 % | 0.0 % | 1 | 81.9 % | 0.0 % | 1 |
| sin atributo en el vector del hecho | 93.5 % | 0.0 % | 0/4, 0.12 | 80.9 % | 0.0 % | 3/4, 1 |
| sin reescritura a tercera persona | 98.4 % | 0.0 % | 0/1, 1 | 83.0 % | 0.0 % | 1/0, 1 |
| frescura ×2 (0.10) | 95.2 % | 0.0 % | 0/3, 0.25 | 70.2 % | 0.0 % | 0/11, **0.001** |
| vida media de 10 días | 96.8 % | 0.0 % | 0/2, 0.5 | 74.5 % | 0.0 % | 0/7, **0.016** |
| solo versiones (todo lo demás apagado) | 82.3 % | 0.0 % | 0/11, 0.001 | 74.5 % | 0.0 % | 6/13, 0.17 |
| todo apagado | 75.8 % | 43.5 % | 0/15, 6e-5 | 71.3 % | 30.9 % | 6/16, 0.05 |
| RAG (referencia) | 80.6 % | 48.4 % | | 76.6 % | 34.0 % | |
| RAG sin reescritura | 75.8 % | 43.5 % | | 71.3 % | 30.9 % | |

«Todo apagado» da exactamente lo mismo que el RAG sin reescritura. Eso sirve de control: confirma que las opciones apagan lo que dicen y que el resto del motor no le da ventaja oculta. Hay una prueba que lo revisa.

Lo que se lee de las ablaciones:

- **Versiones.** Es la pieza que se sostiene en los dos bancos: sin ella, el dato viejo sube de 0 % a 43-55 %. En precisión aporta poco (3 a 4 puntos), porque el RAG casi siempre trae el dato nuevo junto con el viejo.
- **Frescura.** En el original suma 6.5 puntos, y en el banco nuevo resta 4.3 (no es significativo). En las preguntas sobre episodios del banco nuevo, sin frescura MMC llega a 80 %, contra 55 % con ella. Con más peso o con vida media más corta, el banco nuevo cae de forma significativa, mientras que el original apenas se mueve. La «robustez» que registra `docs/decisiones.md` (pesos entre 0.03 y 0.05) se midió solo con el banco con que se ajustó.
- **Atributo en el vector y reescritura de la consulta.** Cada uno sumó en el original los últimos puntos hasta el 100 %. En el banco nuevo, ninguno aporta nada medible: −1 punto y +1 punto, con p = 1.
- **Filtro de saliencia.** No influye en ninguna pregunta de los dos bancos.

## 4. Conclusión

El 100 % está inflado. Con datos nuevos, MMC baja a 81.9 % [72, 90]. La ventaja en aciertos sobre el RAG se reduce de +19 puntos a +5 [−4, +15], y deja de ser significativa (McNemar p = 0.33). La parte real y robusta es el versionado: MMC no trae datos superados (0 % contra 34 %, p < 1e-9). Aun esa ventaja depende de claves consistentes, que en el banco pone una persona y en uso real pone el clasificador.

Varias piezas que llevaron el banco original de 93 % a 100 % no se generalizan: la frescura, el atributo en el vector y la reescritura. La frescura incluso perjudica las preguntas sobre episodios.

Límites de esta validación:

- **El autor del banco nuevo conocía el motor.** Leí el código antes de escribirlo e intenté compensarlo con preguntas difíciles (vocabulario distinto, episodios viejos). Eso puede sesgar el banco en cualquier dirección.
- **Las muestras son chicas.** Los intervalos de ±9 puntos son la medida honesta de lo que se puede afirmar.
- **El banco nuevo también usa claves de oráculo.** Por eso no mide errores del clasificador.

## 5. Propuestas (no aplicadas)

1. **Que la frescura no favorezca a los hechos por defecto.** Hoy un hecho vigente siempre recibe el bono completo. Se podría aplicar la frescura solo entre episodios, o solo como desempate, o darle a cada hecho la frescura de su fecha. El versionado ya se encarga de que no salgan hechos viejos.
2. **Buscar con las dos formas de la pregunta** (la original y la reescrita) y quedarse con la similitud mayor de cada recuerdo. Así no hace falta que la lista de verbos esté completa, y los episodios en primera persona dejan de salir castigados. Si se mantiene la reescritura: dejar «me» como «se» ante cualquier verbo terminado en «-o» o en pretérito de primera persona, y no borrar «yo».
3. **Repartir los k lugares entre almacenes** (por ejemplo, reservar al menos uno para el mejor episodio), para que los hechos del mismo tema no tapen siempre los episodios.
4. **Medir de punta a punta**, con las claves que asigna el clasificador y no las del banco. Es la única forma de saber cuánto del 0 % de datos viejos sobrevive en uso real.
5. **Mantener `personas_validacion.py` fuera de cualquier ajuste.** Si se vuelve a ajustar el motor, hacerlo con el banco original y escribir un tercer banco para validar.
