# Almacén frío con el vector en BLOB

En `disco_tiempo.md` se midió que olvidar multiplicaba el disco de MMC por 3.6: el almacén frío guardaba cada recuerdo congelado como JSON, con el vector de 384 números escrito como texto y el contenido repetido. Este cambio arregla cómo se guarda; qué se olvida y cuándo no cambia.

## Qué cambió

Solo `mmc/almacenes/frio.py` (y sus pruebas). `motor.py` no se tocó.

- La tabla `frio` tiene una columna nueva, `embedding BLOB`, con el vector en float32 (`np.asarray(v, dtype=np.float32).tobytes()`), el mismo formato que episodios y hechos.
- `datos_json` ya no lleva el vector ni los campos que ya tienen columna (`id`, `contenido`, `fecha`, `fuente`, `confianza`). Solo guarda lo propio de cada tipo: `ultimo_acceso` y `veces_accedido` en un episodio; `clave`, `vigente`, `superado_por` y las fechas de validez en un hecho.
- Quitar lo repetido importa por cómo SQLite llena las páginas de 4 KB: con solo el vector en BLOB, la fila medía unos 2.1 KB y cabía una por página (~4.1 KB por recuerdo). Sin lo repetido mide ~1.8 KB y caben dos.
- La API no cambia. `obtener()` y `listar()` devuelven el mismo diccionario de siempre; `datos` se arma con las columnas, el JSON y el BLOB, y queda con los mismos campos y en el mismo orden que `asdict(registro)`, con el vector como lista de floats. `verificar(id)`, la vista del almacén frío en la demo y el conteo de "en frío" no se tocaron.

## Migración

El formato se registra en la tabla `meta`, la misma que ya guarda `modelo_embeddings`, con la clave `esquema_frio` (versión actual: 2). Al abrir una base, `AlmacenFrio`:

1. Si `meta` ya dice `esquema_frio >= 2`, no hace nada (una consulta, ~0.1 ms).
2. Si no, agrega la columna `embedding` cuando falta, pasa a BLOB el vector de cada fila que todavía lo trae en el JSON, deja en el JSON solo los campos propios y escribe `esquema_frio = 2`. Todo va en una transacción: si algo falla, la base queda como estaba. Correrla dos veces no cambia nada.

La lectura también acepta una fila vieja sin migrar (vector en el JSON y columna en null), por si una base llega a mezclar los dos formatos.

La migración no hace `VACUUM`: el archivo no se encoge hasta que se corra uno, pero las páginas que quedan libres se reusan. Con una base vieja de 50 000 recuerdos (40 487 congelados) la migración tardó 4.1 s; después de un `VACUUM`, la base mide lo mismo que una creada con el código nuevo (105.2 MB).

Pruebas nuevas en `tests/almacenes/test_frio.py`: congelar y leer da el mismo contenido y el mismo vector (con tolerancia de float32), tanto para un episodio como para un hecho; el vector va en el BLOB y no en el JSON; una base creada con el esquema viejo se abre con el código nuevo y se lee igual (campos, orden y vector), queda marcada en `meta` y reabrirla no cambia nada; una fila vieja sin migrar también se lee; y el motor abre una base vieja y `verificar` encuentra lo congelado. `tests/banco_pruebas/test_rendimiento.py` ahora lee el vector frío del BLOB.

## Disco tras olvidar

Mismo procedimiento que `banco_pruebas.rendimiento` (los mismos recuerdos, `olvidar()` con 14 días sin uso y `VACUUM`), con embeddings falsos de 384 dimensiones: el tamaño de un vector en BLOB no depende del modelo, y en texto cambia muy poco. El "antes" se sacó de la misma base, reescribiendo la tabla `frio` con el formato viejo (el JSON completo con el vector como lista) y corriendo otro `VACUUM`. Así lo único que cambia es el formato. MB = 10⁶ bytes.

| N | Congelados | MMC sin olvidar | Tras olvidar, antes | Tras olvidar, ahora | Frío antes | Frío ahora | Bytes por congelado, antes → ahora |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | 811 | – | 7.8 MB | 2.2 MB | 7.4 MB | 1.7 MB | 9 106 → 2 106 |
| 10 000 | 8 149 | – | 78.1 MB | 21.1 MB | 74.1 MB | 17.1 MB | 9 093 → 2 099 |
| 50 000 | 40 487 | 106.3 MB | 388.5 MB | 105.2 MB | 368.2 MB | 84.9 MB | 9 095 → 2 098 |

"Frío" incluye la tabla y su índice de `id`. "MMC sin olvidar" solo se guardó en la corrida de 50 000; para los otros N está en `disco_tiempo.md`. El "antes" coincide con lo que mide `disco_tiempo.md` (allá en KB/MB de 1 024 bytes: 7.0 MB y 70 MB de frío para 1 000 y 10 000).

Con 50 000 recuerdos, olvidar ya no multiplica la base por 3.6: ahora mide un poco menos que antes de olvidar (105.2 MB contra 106.3 MB). Un recuerdo congelado ocupa ~2.1 KB, casi lo mismo que uno activo (~2.1 KB en `disco_tiempo.md`), y 4.3 veces menos que antes. Lo que queda es el vector (1 536 bytes), el contenido (~110) y el espacio libre de las páginas.

## Comprobaciones

- `python -m banco_pruebas.ejecutar_comparacion`: personas MMC 100% / RAG 80.6% de aciertos, 0% / 48.4% de respuestas con datos viejos. `--banco validacion`: MMC 81.9% / RAG 76.6%, 0% / 34.0%. Son los mismos números de antes.
- `python -m pytest` (227, seis nuevas), `python -m pytest -m slow` (10), `ruff check .` y `black --check .` en verde.
