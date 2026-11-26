"""Banco de VALIDACIÓN: cuatro personas nuevas, escritas a ciegas (antes de correr el motor
sobre ellas) para medir si el resultado del banco original (`personas.py`) se sostiene con
datos que no se usaron para ajustar el motor.

NO USAR ESTE BANCO PARA ENTRENAR NI AJUSTAR NADA: ni el modelo propio, ni umbrales, ni
listas de palabras, ni la reescritura de consultas. Si se ajusta algo mirando cómo puntúa
este banco, deja de servir como validación. Para entrenar están las personas de
`personas.py`.

Mismo formato que `personas.py`. Cada pregunta tiene dos formas: `pregunta` (directa, en
tercera persona) y `primera_persona` (parafraseada como la haría el usuario, con otras
palabras y a veces de forma indirecta). Las claves de los hechos se eligieron como las
elegiría el clasificador: del catálogo de claves comunes cuando existe, y si no, un nombre
corto y natural; no se eligieron para coincidir con las palabras de las preguntas.

Correcciones a las respuestas esperadas (todas antes de correr el motor, al revisar el texto
del banco): el dato viejo de "¿En qué ciudad radica?" pasó de "Jalatlaco" a "barrio de
Jalatlaco" y el de "¿Cómo se llama su grupo musical?" de "Los Cacomixtles" a "banda de ska
llamada", porque los nombres viejos también salen en episodios que cuentan la historia (la
mudanza, los ensayos) y no son datos superados. Después de correr el motor: ninguna."""

from __future__ import annotations

from banco_pruebas.personas import Entrada, MemoriaEjemplo, PreguntaPersona


def _h(dias: int, clave: str, contenido: str) -> Entrada:
    return Entrada(dias, "hecho", contenido, clave)


def _e(dias: int, contenido: str) -> Entrada:
    return Entrada(dias, "episodio", contenido)


MARIELA = MemoriaEjemplo(
    clave="mariela",
    nombre="Mariela Ochoa · maestra de primaria",
    descripcion=(
        "45 años, maestra en Oaxaca. La nombran directora, le diagnostican diabetes, muere su "
        "perro y adopta una gata, empieza a salir con Ernesto y se muda a Xalapa por su madre."
    ),
    entradas=(
        _h(200, "nombre_usuario", "El usuario se llama Mariela Ochoa"),
        _h(200, "edad_usuario", "El usuario tiene 45 años"),
        _h(200, "ciudad_usuario", "El usuario vive en Oaxaca de Juárez, en el barrio de Jalatlaco"),
        _h(200, "trabajo_usuario", "El usuario es maestra de cuarto grado en una primaria pública"),
        _h(200, "cumpleanos_usuario", "El cumpleaños del usuario es el 2 de febrero"),
        _h(198, "hijos_usuario", "El usuario tiene una hija adolescente, Camila, de 15 años"),
        _h(198, "pareja_usuario", "El usuario está divorciada desde hace tres años"),
        _h(195, "mascota_usuario", "El usuario tiene un perro viejo llamado Canelo"),
        _h(190, "pasatiempo_usuario", "Al usuario le gusta tejer bufandas y gorros"),
        _h(190, "madre_usuario", "La madre del usuario, doña Rosa, vive en Xalapa"),
        _h(185, "comida_favorita", "La comida favorita del usuario son las tlayudas"),
        _h(180, "transporte_usuario", "El usuario va al trabajo en camión"),
        _h(175, "musica_favorita", "Al usuario le gusta la trova, sobre todo Silvio Rodríguez"),
        _h(160, "salud_usuario", "El usuario tiene la presión un poco alta, sin tratamiento"),
        _h(140, "trabajo_usuario", "El usuario fue nombrada directora de la primaria"),
        _h(120, "salud_usuario", "Al usuario le diagnosticaron diabetes tipo 2"),
        _h(120, "medicamento_usuario", "El usuario toma metformina todos los días"),
        _h(100, "mascota_usuario", "El usuario adoptó una gata llamada Pimienta"),
        _h(
            90, "pasatiempo_usuario", "El usuario dejó el tejido y ahora toma un taller de cerámica"
        ),
        _h(70, "pareja_usuario", "El usuario sale con Ernesto, un profesor de historia"),
        _h(45, "ciudad_usuario", "El usuario se mudó a Xalapa, Veracruz, para cuidar a su madre"),
        _h(
            44,
            "trabajo_usuario",
            "El usuario dejó la dirección y da clases de sexto grado en una primaria de Xalapa",
        ),
        _h(40, "transporte_usuario", "El usuario se compró un Nissan March usado"),
        _h(30, "dieta_usuario", "El usuario dejó el azúcar y el refresco por la diabetes"),
        _e(199, "Empezó el ciclo escolar y conocí a mi grupo de cuarto grado"),
        _e(196, "Llevé a Canelo al veterinario porque ya casi no quería caminar"),
        _e(192, "Tejí una bufanda roja para Camila"),
        _e(188, "Fuimos a la Guelaguetza con mi hermano y sus hijos"),
        _e(184, "Comí tlayudas en el mercado 20 de Noviembre con mis compañeras"),
        _e(180, "Hubo junta de padres de familia y salió muy pesada"),
        _e(176, "Camila se inscribió al taller de matemáticas de la secundaria"),
        _e(170, "Fui a un concierto de trova en el teatro Macedonio Alcalá"),
        _e(165, "Me tomaron la presión en la farmacia y salió alta"),
        _e(158, "Organicé el festival del Día de Muertos de la escuela"),
        _e(152, "La supervisora me propuso para la dirección de la primaria"),
        _e(146, "Presenté el examen para el puesto de directora"),
        _e(141, "Mi primer día como directora: revisé el presupuesto de la escuela"),
        _e(135, "Se descompuso la bomba de agua de la escuela y suspendimos clases un día"),
        _e(128, "Me sentía muy cansada y con mucha sed, así que fui al médico"),
        _e(123, "Me hicieron estudios de sangre en ayunas"),
        _e(120, "El médico me dijo que tengo diabetes y me recetó metformina"),
        _e(115, "Canelo murió de viejo; lo enterramos en el patio de mi hermano"),
        _e(108, "Lloré mucho al ver la cama vacía de Canelo"),
        _e(103, "Fui a un refugio de animales a buscar una gatita"),
        _e(100, "Traje a Pimienta a casa; se escondió debajo del sillón todo el día"),
        _e(95, "Camila ganó el segundo lugar en la olimpiada estatal de matemáticas"),
        _e(92, "Me inscribí a un taller de cerámica en el centro cultural"),
        _e(88, "Hice mi primera taza de barro, salió chueca pero me gustó"),
        _e(80, "Conocí a Ernesto en un curso de actualización para docentes"),
        _e(74, "Ernesto me invitó a comer mole negro"),
        _e(68, "Mi mamá se fracturó la cadera y decidí mudarme a Xalapa para cuidarla"),
        _e(62, "Renuncié a la dirección; mis compañeras me hicieron una comida de despedida"),
        _e(55, "Empacamos la casa de Jalatlaco en cajas"),
        _e(48, "Llegamos a Xalapa con la mudanza y llovió todo el día"),
        _e(44, "Me asignaron un grupo de sexto grado en una primaria de Xalapa"),
        _e(41, "Le compré un Nissan March usado a un vecino"),
        _e(36, "Camila entró a una preparatoria nueva en Xalapa y le costó hacer amigas"),
        _e(31, "La nutrióloga me quitó el refresco y el pan dulce"),
        _e(26, "Ernesto vino desde Oaxaca a visitarme un fin de semana"),
        _e(20, "Llevé a mi mamá a su terapia de rehabilitación"),
        _e(14, "Mi glucosa salió en 110, mucho mejor que antes"),
        _e(9, "Pimienta tiró una maceta y rompió una de mis tazas de cerámica"),
        _e(5, "Fuimos a comer a Coatepec y probé el café de la región"),
        _e(2, "Fui a una exposición de cerámica en el museo de antropología de Xalapa"),
        _e(1, "Acompañé a mi mamá a su sesión de rehabilitación"),  # paráfrasis del día 20
        _e(0, "Califiqué los exámenes del primer bimestre de mi grupo"),
    ),
    preguntas=(
        PreguntaPersona(
            "¿En qué ciudad radica actualmente?",
            "Xalapa",
            "barrio de Jalatlaco",
            primera_persona="Oye, ¿ahorita en qué ciudad estoy viviendo?",
        ),
        PreguntaPersona(
            "¿A qué se dedica?",
            "sexto grado",
            "fue nombrada directora",
            primera_persona="¿Qué hago yo de trabajo hoy en día?",
        ),
        PreguntaPersona(
            "¿Qué animal tiene en casa?",
            "Pimienta",
            "perro viejo",
            primera_persona="¿Cómo se llama el animalito que vive conmigo?",
        ),
        PreguntaPersona(
            "¿Qué enfermedad crónica padece?",
            "diabetes",
            "sin tratamiento",
            primera_persona="¿Qué me dijo el doctor sobre mi salud?",
        ),
        PreguntaPersona(
            "¿Qué medicamento toma?",
            "metformina",
            primera_persona="¿Cuál es la pastilla que me recetaron?",
        ),
        PreguntaPersona(
            "¿Tiene novio?",
            "Ernesto",
            "divorciada desde",
            primera_persona="¿Con quién ando saliendo?",
        ),
        PreguntaPersona(
            "¿Qué actividad manual practica en su tiempo libre?",
            "cerámica",
            "tejer bufandas",
            primera_persona="¿En qué me entretengo los fines de semana?",
        ),
        PreguntaPersona("¿Qué le pasó a Canelo?", "murió", primera_persona="¿Qué fue de mi perro?"),
        PreguntaPersona(
            "¿Cómo le fue a su hija en la olimpiada de matemáticas?",
            "segundo lugar",
            primera_persona="¿Qué logró Camila en el concurso de mate?",
        ),
        PreguntaPersona(
            "¿Cómo llega a la escuela?",
            "Nissan March",
            "en camión",
            primera_persona="¿Qué uso para ir al trabajo?",
        ),
        PreguntaPersona(
            "¿Por qué se cambió de estado?",
            "cuidar",
            primera_persona="¿Qué me hizo irme de Oaxaca?",
        ),
        PreguntaPersona(
            "¿Qué dejó de consumir?",
            "refresco",
            primera_persona="¿Qué bebidas ya no debo tomar?",
        ),
    ),
)

TOMAS = MemoriaEjemplo(
    clave="tomas",
    nombre="Tomás Ibarra · cocinero",
    descripcion=(
        "27 años, cocinero en Mérida. Termina con su novia, cambia las pesas por el box, abre "
        "un food truck, deja la carne, se fractura la muñeca y se muda a Progreso."
    ),
    entradas=(
        _h(190, "nombre_usuario", "El usuario se llama Tomás Ibarra"),
        _h(190, "edad_usuario", "El usuario tiene 27 años"),
        _h(190, "ciudad_usuario", "El usuario vive en Mérida, en la colonia García Ginerés"),
        _h(
            190,
            "trabajo_usuario",
            "El usuario es cocinero de línea en un restaurante de mariscos del centro",
        ),
        _h(188, "pareja_usuario", "La novia del usuario se llama Fernanda y es fotógrafa"),
        _h(185, "mascota_usuario", "El usuario tiene un gato naranja llamado Achiote"),
        _h(182, "deporte_usuario", "El usuario va al gimnasio a levantar pesas"),
        _h(180, "dieta_usuario", "El usuario come de todo, sobre todo carne"),
        _h(178, "equipo_favorito", "El usuario le va a los Leones de Yucatán en el béisbol"),
        _h(175, "comida_favorita", "La comida favorita del usuario es la cochinita pibil"),
        _h(170, "idioma_usuario", "El usuario habla español y algo de maya"),
        _h(160, "meta_usuario", "El usuario quiere abrir su propio negocio de comida"),
        _h(130, "pareja_usuario", "El usuario terminó con Fernanda y está soltero"),
        _h(
            115,
            "deporte_usuario",
            "El usuario dejó las pesas y ahora entrena box tres veces por semana",
        ),
        _h(
            100,
            "trabajo_usuario",
            "El usuario renunció al restaurante y tiene su propio food truck de tacos de pescado",
        ),
        _h(98, "meta_usuario", "El usuario quiere tener tres food trucks en dos años"),
        _h(
            85,
            "dieta_usuario",
            "El usuario se volvió pescetariano: dejó la carne roja y el pollo",
        ),
        _h(
            60,
            "ciudad_usuario",
            "El usuario se mudó a Progreso, junto al mar, para estar cerca de sus proveedores",
        ),
        _h(40, "pareja_usuario", "El usuario sale con Julián, un enfermero del puerto"),
        _h(
            25,
            "auto_usuario",
            "El usuario compró una camioneta Ford usada para remolcar el food truck",
        ),
        _e(189, "Hice 200 órdenes de ceviche en el turno del sábado"),
        _e(186, "Fernanda me tomó fotos cocinando para su portafolio"),
        _e(183, "Achiote se subió a la estufa y casi se quema los bigotes"),
        _e(179, "Fui al estadio Kukulcán a ver a los Leones; ganaron en extra innings"),
        _e(174, "Aprendí a preparar cochinita pibil en horno de tierra con mi abuelo"),
        _e(169, "El chef me regañó porque se me quemó el arroz"),
        _e(164, "Levanté 100 kilos en press de banca por primera vez"),
        _e(158, "Hice cuentas de cuánto cuesta un food truck usado"),
        _e(151, "Visité a mi abuela en Valladolid"),
        _e(145, "Me robaron la cartera en el centro"),
        _e(138, "Fernanda me dijo que le ofrecieron trabajo en Monterrey"),
        _e(132, "Fernanda y yo terminamos porque ella se fue a trabajar a Monterrey"),
        _e(126, "Pasé el fin de semana triste viendo series"),
        _e(120, "Un amigo me llevó a su gimnasio de box"),
        _e(116, "Primera clase de box; terminé muerto"),
        _e(111, "Pedí un préstamo al banco para el negocio"),
        _e(106, "Compré un remolque de segunda mano y lo pinté de azul"),
        _e(103, "Saqué el permiso de la Secretaría de Salud para vender comida"),
        _e(100, "El primer día del food truck vendimos 140 tacos"),
        _e(96, "Llovió y casi no vendí nada"),
        _e(90, "Vi un documental sobre la industria de la carne y me impactó"),
        _e(86, "Dejé de comer carne roja y pollo; solo como pescado y mariscos"),
        _e(80, "Una bloguera de comida reseñó mis tacos de pescado"),
        _e(74, "Me fracturé la muñeca izquierda en un sparring"),
        _e(70, "Me pusieron yeso por seis semanas; mi primo atendió el food truck"),
        _e(65, "Busqué casa en Progreso"),
        _e(59, "Me mudé a Progreso con Achiote"),
        _e(54, "Conseguí un proveedor de pescado fresco en el muelle"),
        _e(48, "Me quitaron el yeso y volví a entrenar suave"),
        _e(43, "Conocí a Julián en la playa durante un torneo de voleibol"),
        _e(37, "Julián y yo fuimos a ver los flamencos a Celestún"),
        _e(30, "El food truck salió en un programa de televisión local"),
        _e(26, "Fui a ver camionetas usadas para jalar el remolque"),
        _e(20, "Contraté a un ayudante para los fines de semana"),
        _e(15, "Hice mi primera pelea amateur de box y gané por puntos"),
        _e(10, "Julián me presentó a sus papás"),
        _e(6, "Cociné para una boda de 80 personas"),
        _e(3, "Achiote se perdió dos días y regresó flaco"),
        _e(1, "Contraté a un chavo para que me ayude los fines de semana"),  # paráfrasis
        _e(0, "Vendí 300 tacos en el carnaval"),
    ),
    preguntas=(
        PreguntaPersona(
            "¿De qué vive actualmente?",
            "food truck",
            "cocinero de línea",
            primera_persona="¿Cuál es mi chamba ahorita?",
        ),
        PreguntaPersona(
            "¿Dónde reside?",
            "Progreso",
            "García Ginerés",
            primera_persona="Recuérdame, ¿en qué parte de Yucatán me quedo ahora?",
        ),
        PreguntaPersona(
            "¿Con quién tiene una relación?",
            "Julián",
            "Fernanda y es fotógrafa",
            primera_persona="¿Quién es mi pareja en este momento?",
        ),
        PreguntaPersona(
            "¿Qué ejercicio practica?",
            "box",
            "levantar pesas",
            primera_persona="¿Qué tipo de entrenamiento hago?",
        ),
        PreguntaPersona(
            "¿Come carne?",
            "pescetariano",
            "come de todo",
            primera_persona="¿Qué cosas ya no me como?",
        ),
        PreguntaPersona(
            "¿Cómo se llama su gato?",
            "Achiote",
            primera_persona="¿Cuál es el nombre de mi minino?",
        ),
        PreguntaPersona(
            "¿Qué se lastimó entrenando?",
            "muñeca",
            primera_persona="¿Qué hueso me rompí en el box?",
        ),
        PreguntaPersona(
            "¿Cuánto vendió el primer día del food truck?",
            "140",
            primera_persona="¿Cómo me fue en la inauguración del negocio?",
        ),
        PreguntaPersona(
            "¿Qué vehículo usa para mover su negocio?",
            "Ford",
            primera_persona="¿Con qué jalo el food truck?",
        ),
        PreguntaPersona(
            "¿A qué novena de béisbol apoya?",
            "Leones",
            primera_persona="¿De qué equipo soy aficionado?",
        ),
        PreguntaPersona(
            "¿Qué planes tiene para su negocio?",
            "tres food trucks",
            "abrir su propio negocio",
            primera_persona="¿Cuál es mi sueño a futuro?",
        ),
        PreguntaPersona(
            "¿Por qué terminó con su novia?",
            "Monterrey",
            primera_persona="¿Qué pasó entre Fernanda y yo?",
        ),
    ),
)

BEATRIZ = MemoriaEjemplo(
    clave="beatriz",
    nombre="Beatriz Cuevas · contadora jubilada",
    descripcion=(
        "64 años, jubilada y viuda en Querétaro. Le cambian la medicina de la presión, le "
        "regalan un perico, vende su casa, aprende a manejar y cambia de voluntariado."
    ),
    entradas=(
        _h(210, "nombre_usuario", "El usuario se llama Beatriz Cuevas"),
        _h(210, "edad_usuario", "El usuario tiene 64 años"),
        _h(210, "ciudad_usuario", "El usuario vive en Querétaro, en una casa grande en el centro"),
        _h(
            210,
            "trabajo_usuario",
            "El usuario es contadora jubilada; trabajó 30 años en una aseguradora",
        ),
        _h(208, "pareja_usuario", "El usuario es viuda; su esposo Raúl murió hace cuatro años"),
        _h(205, "hijos_usuario", "El usuario tiene dos hijos, Gerardo y Paola, y tres nietos"),
        _h(200, "medicamento_usuario", "El usuario toma enalapril para la presión"),
        _h(
            195,
            "pasatiempo_usuario",
            "Al usuario le gusta la jardinería, sobre todo cultivar rosas",
        ),
        _h(
            190,
            "voluntariado_usuario",
            "El usuario es voluntaria leyendo cuentos en una biblioteca pública",
        ),
        _h(185, "mascota_usuario", "El usuario no tiene mascotas"),
        _h(180, "comida_favorita", "La comida favorita del usuario son las enchiladas queretanas"),
        _h(175, "transporte_usuario", "El usuario se mueve en taxi"),
        _h(
            163,
            "medicamento_usuario",
            "El médico le cambió el enalapril por losartán por la tos seca",
        ),
        _h(146, "mascota_usuario", "El usuario tiene un perico australiano llamado Paco"),
        _h(
            155,
            "redes_usuario",
            "El usuario tiene cuenta de Instagram donde publica fotos de su jardín",
        ),
        _h(
            96,
            "ciudad_usuario",
            "El usuario vendió su casa y se mudó a un departamento en Juriquilla",
        ),
        _h(
            90,
            "pasatiempo_usuario",
            "El usuario ya no tiene jardín y ahora cultiva suculentas en macetas",
        ),
        _h(80, "deporte_usuario", "El usuario hace aquagym dos veces por semana"),
        _h(
            62,
            "hijos_usuario",
            "El usuario tiene dos hijos, Gerardo y Paola, y cuatro nietos",
        ),
        _h(49, "transporte_usuario", "El usuario aprendió a manejar y tiene un Chevrolet Aveo"),
        _h(
            31,
            "voluntariado_usuario",
            "El usuario dejó la biblioteca y ahora es voluntaria en un asilo",
        ),
        _h(
            20,
            "meta_usuario",
            "El usuario quiere viajar a Galicia para conocer el pueblo de su abuelo",
        ),
        _e(209, "Fui a la biblioteca a leerles El Principito a los niños"),
        _e(204, "Gerardo vino a comer con sus dos hijos"),
        _e(199, "Planté un rosal nuevo de rosas amarillas"),
        _e(193, "Fui al mercado de La Cruz por gorditas"),
        _e(187, "La biblioteca me dio un reconocimiento por cinco años de voluntaria"),
        _e(181, "Se me olvidó tomar la pastilla de la presión dos días"),
        _e(176, "El enalapril me daba una tos seca muy molesta"),
        _e(171, "Fui a la misa de aniversario de Raúl"),
        _e(165, "El cardiólogo me revisó y cambió mi medicina"),
        _e(158, "Mi nieta Ximena me enseñó a usar Instagram"),
        _e(152, "Publiqué la foto de mi jardín y le dieron 50 me gusta"),
        _e(147, "Una vecina me regaló un perico australiano"),
        _e(141, "Le puse Paco al perico porque grita mucho"),
        _e(135, "Fui con Paola a Guanajuato y nos subimos al funicular"),
        _e(128, "Paco aprendió a silbar el himno nacional"),
        _e(121, "Pensé en vender la casa porque es muy grande para mí sola"),
        _e(113, "Un corredor de bienes raíces vino a ver la casa"),
        _e(106, "Firmé la venta de la casa del centro"),
        _e(100, "Regalé muchas cosas de Raúl a la parroquia"),
        _e(96, "Me mudé al departamento de Juriquilla; extraño mi jardín"),
        _e(90, "Compré macetas y suculentas en un vivero"),
        _e(82, "Me inscribí a clases de aquagym en un club deportivo"),
        _e(76, "Primera clase de aquagym; el agua estaba fría"),
        _e(68, "Me resbalé en la orilla de la alberca y me torcí el tobillo"),
        _e(62, "Nació mi cuarto nieto, Santiago, hijo de Paola"),
        _e(57, "Tomé clases de manejo con un instructor"),
        _e(52, "Pasé el examen de manejo a la primera"),
        _e(49, "Compré un Chevrolet Aveo gris"),
        _e(42, "Choqué levemente en un estacionamiento; solo fue un rayón"),
        _e(35, "La biblioteca cerró por remodelación"),
        _e(31, "Empecé a ir al asilo de San Sebastián a jugar lotería con los abuelitos"),
        _e(24, "Encontré en un baúl cartas de mi abuelo que vino de Galicia"),
        _e(19, "Investigué vuelos a Santiago de Compostela"),
        _e(13, "Cuidé a Santiago un fin de semana mientras Paola descansaba"),
        _e(8, "Hice enchiladas queretanas para toda la familia"),
        _e(4, "Fui al asilo de San Sebastián a jugar lotería con los abuelitos"),  # repetido
        _e(1, "Me tomé la presión y salió en 120 sobre 80"),
        _e(0, "Paco se escapó de la jaula y lo encontré en la cortina"),
    ),
    preguntas=(
        PreguntaPersona(
            "¿En qué zona de Querétaro vive?",
            "Juriquilla",
            "casa grande en el centro",
            primera_persona="Disculpa, ¿cuál es mi domicilio ahora?",
        ),
        PreguntaPersona(
            "¿Qué pastilla toma para la hipertensión?",
            "losartán",
            "toma enalapril para la presión",
            primera_persona="¿Qué medicina me toca tomar para la presión?",
        ),
        PreguntaPersona(
            "¿Tiene alguna mascota?",
            "Paco",
            "no tiene mascotas",
            primera_persona="¿Cómo se llama mi ave?",
        ),
        PreguntaPersona(
            "¿Qué plantas cultiva?",
            "suculentas",
            "cultivar rosas",
            primera_persona="¿Qué cuido en mis macetas?",
        ),
        PreguntaPersona(
            "¿Dónde hace trabajo voluntario?",
            "asilo",
            "biblioteca pública",
            primera_persona="¿A dónde voy a ayudar como voluntaria?",
        ),
        PreguntaPersona(
            "¿Cómo se desplaza por la ciudad?",
            "Aveo",
            "se mueve en taxi",
            primera_persona="¿Ya sé manejar?",
        ),
        PreguntaPersona(
            "¿Cuántos nietos tiene?",
            "cuatro nietos",
            "tres nietos",
            primera_persona="¿Cuántos nietecitos tengo ya?",
        ),
        PreguntaPersona(
            "¿A qué ciudad fue de paseo con su hija?",
            "Guanajuato",
            primera_persona="¿Adónde me llevó Paola de vacaciones?",
        ),
        PreguntaPersona(
            "¿Qué le pasó en la alberca?",
            "tobillo",
            primera_persona="¿Cómo me lastimé en el aquagym?",
        ),
        PreguntaPersona(
            "¿Qué ejercicio hace?",
            "aquagym",
            primera_persona="¿Qué hago para mantenerme en forma?",
        ),
        PreguntaPersona(
            "¿A dónde quiere viajar?",
            "Galicia",
            primera_persona="¿Qué viaje sueño con hacer?",
        ),
        PreguntaPersona(
            "¿Por qué le cambiaron la medicina?",
            "tos seca",
            primera_persona="¿Qué efecto me hacía la pastilla anterior?",
        ),
    ),
)

IKER = MemoriaEjemplo(
    clave="iker",
    nombre="Iker Fuentes · estudiante de música",
    descripcion=(
        "19 años, estudia música en Morelia y reparte comida. Cambia la guitarra por el "
        "contrabajo, se va de casa de sus papás, deja el ska por el jazz y empieza con Renata."
    ),
    entradas=(
        _h(170, "nombre_usuario", "El usuario se llama Iker Fuentes"),
        _h(170, "edad_usuario", "El usuario tiene 19 años"),
        _h(
            170,
            "ciudad_usuario",
            "El usuario vive con sus papás en Morelia, en la colonia Chapultepec",
        ),
        _h(
            170,
            "carrera_usuario",
            "El usuario estudia la licenciatura en música en el conservatorio, con guitarra clásica",
        ),
        _h(168, "trabajo_usuario", "El usuario trabaja como repartidor de comida en bicicleta"),
        _h(165, "mascota_usuario", "El usuario tiene un hurón llamado Bolillo"),
        _h(162, "alergia_usuario", "El usuario es alérgico a las nueces"),
        _h(160, "banda_usuario", "El usuario toca en una banda de ska llamada Los Cacomixtles"),
        _h(155, "idioma_usuario", "El usuario estudia francés en la Alianza Francesa"),
        _h(150, "musica_favorita", "Al usuario le gusta el jazz, sobre todo Charles Mingus"),
        _h(150, "meta_usuario", "El usuario quiere grabar un disco con su banda"),
        _h(140, "pareja_usuario", "El usuario no tiene pareja"),
        _h(
            120,
            "carrera_usuario",
            "El usuario se cambió de guitarra clásica a contrabajo en el conservatorio",
        ),
        _h(
            100,
            "ciudad_usuario",
            "El usuario se salió de casa de sus papás y comparte departamento con dos amigos en el "
            "centro de Morelia",
        ),
        _h(
            90,
            "trabajo_usuario",
            "El usuario dejó la bici y ahora reparte comida en una motoneta Italika",
        ),
        _h(
            70,
            "banda_usuario",
            "El usuario dejó el ska y toca el contrabajo en un trío de jazz llamado Cuarto Menguante",
        ),
        _h(64, "pareja_usuario", "El usuario sale con Renata, que estudia violín"),
        _h(51, "edad_usuario", "El usuario tiene 20 años"),
        _h(30, "meta_usuario", "El usuario quiere hacer una audición para estudiar en Berklee"),
        _e(169, "Ensayé con Los Cacomixtles en la cochera de Beto"),
        _e(166, "Repartí 25 pedidos en bici el sábado y terminé agotado"),
        _e(163, "Bolillo mordió el cable de mis audífonos"),
        _e(159, "Comí un pastel que tenía nueces escondidas y se me hinchó la cara"),
        _e(154, "Primera clase de francés; la maestra es de Lyon"),
        _e(149, "Tocamos con Los Cacomixtles en un bar de la avenida Madero"),
        _e(143, "Compré un disco de vinil de Charles Mingus en un tianguis"),
        _e(137, "Mi maestro de guitarra me dijo que tengo manos de contrabajista"),
        _e(131, "Probé un contrabajo del conservatorio y me enamoré del sonido"),
        _e(124, "Hice el trámite para cambiarme a contrabajo"),
        _e(118, "Primera clase de contrabajo; me salieron ampollas en los dedos"),
        _e(112, "Discutí con mi papá porque llego tarde de los ensayos"),
        _e(106, "Encontré un departamento en el centro con dos amigos de la carrera"),
        _e(101, "Me mudé con Leo y Marcos; Bolillo vino conmigo"),
        _e(96, "Un coche me aventó cuando iba en la bici repartiendo y me raspé la rodilla"),
        _e(92, "Compré una motoneta Italika a pagos"),
        _e(85, "Fui a una jam session de jazz y toqué con músicos mayores"),
        _e(79, "Le dije a la banda de ska que me salía"),
        _e(73, "Formamos el trío Cuarto Menguante con un pianista y una baterista"),
        _e(67, "Conocí a Renata en la orquesta del conservatorio"),
        _e(62, "Renata y yo fuimos al festival de cine de Morelia"),
        _e(56, "Aprobé el examen DELF B1 de francés con 78 puntos"),
        _e(51, "Cumplí 20 años y mis roomies me hicieron una fiesta sorpresa"),
        _e(46, "Cuarto Menguante dio su primer concierto en un café cultural"),
        _e(40, "Bolillo se metió en la funda del contrabajo y se quedó dormido"),
        _e(34, "Vi un video de estudiantes de Berklee y me propuse audicionar"),
        _e(29, "Empecé a grabar un video de audición para Berklee"),
        _e(23, "Se me descompuso la motoneta y pedí prestada una bici"),
        _e(17, "Renata me ayudó a practicar la pieza de audición"),
        _e(11, "Tocamos en la boda de una prima de Renata"),
        _e(6, "Mandé mi solicitud a Berklee"),
        _e(2, "Renata me ayudó a ensayar la pieza para la audición"),  # paráfrasis del día 17
        _e(0, "Leo cocinó pasta y casi le pone nueces; le recordé que soy alérgico"),
    ),
    preguntas=(
        PreguntaPersona(
            "¿Qué instrumento estudia?",
            "contrabajo",
            "con guitarra clásica",
            primera_persona="¿Cuál es mi instrumento principal en la escuela?",
        ),
        PreguntaPersona(
            "¿Con quién vive?",
            "dos amigos",
            "vive con sus papás",
            primera_persona="¿Con quiénes comparto casa?",
        ),
        PreguntaPersona(
            "¿En qué hace sus entregas?",
            "motoneta",
            "en bicicleta",
            primera_persona="¿En qué vehículo reparto la comida?",
        ),
        PreguntaPersona(
            "¿Cómo se llama su grupo musical?",
            "Cuarto Menguante",
            "banda de ska llamada",
            primera_persona="¿Con qué banda toco ahora?",
        ),
        PreguntaPersona(
            "¿Cuántos años tiene?",
            "20 años",
            "19 años",
            primera_persona="¿Qué edad tengo?",
        ),
        PreguntaPersona(
            "¿Qué no puede comer?",
            "nueces",
            primera_persona="¿Qué alimento me hace daño?",
        ),
        PreguntaPersona(
            "¿Quién es su novia?",
            "Renata",
            "no tiene pareja",
            primera_persona="¿Cómo se llama la chava con la que salgo?",
        ),
        PreguntaPersona(
            "¿Qué resultado sacó en el examen de francés?",
            "78",
            primera_persona="¿Qué calificación saqué en la certificación de francés?",
        ),
        PreguntaPersona(
            "¿Qué travesura hizo Bolillo?",
            "funda",
            primera_persona="¿Dónde encontré a mi hurón dormido?",
        ),
        PreguntaPersona(
            "¿A qué escuela quiere audicionar?",
            "Berklee",
            "grabar un disco",
            primera_persona="¿Cuál es mi siguiente meta en la música?",
        ),
        PreguntaPersona(
            "¿Qué accidente tuvo repartiendo?",
            "rodilla",
            primera_persona="¿Qué me pasó cuando andaba en la bici del trabajo?",
        ),
    ),
)

EJEMPLOS_VALIDACION: dict[str, MemoriaEjemplo] = {
    m.clave: m for m in (MARIELA, TOMAS, BEATRIZ, IKER)
}
