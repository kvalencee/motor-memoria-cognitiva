"""Memorias de ejemplo grandes, para la demo y para el banco de pruebas: tres
personas con unos seis meses de historia cada una y preguntas de respuesta conocida. Hay hechos que cambian con el tiempo (para ver el
versionado), episodios con fecha (para ver la recuperación y el olvido) y algún
episodio casi repetido (para ver el filtro de saliencia).

Las fechas son relativas al momento de cargar: "hace 30 días", no una fecha fija."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from mmc.motor import MotorMemoria


@dataclass(frozen=True)
class Entrada:
    dias_atras: int
    tipo: str
    contenido: str
    clave: str | None = None


@dataclass(frozen=True)
class PreguntaPersona:
    """Una pregunta con su respuesta conocida. `obsoleta` es un trozo del dato viejo
    (ya superado) que no debería aparecer en lo recuperado."""

    pregunta: str
    esperada: str
    obsoleta: str | None = None
    primera_persona: str | None = None  # la misma pregunta como la haría el propio usuario


@dataclass(frozen=True)
class MemoriaEjemplo:
    clave: str
    nombre: str
    descripcion: str
    entradas: tuple[Entrada, ...]
    preguntas: tuple[PreguntaPersona, ...] = ()


@dataclass
class ResumenCarga:
    hechos: int = 0
    reemplazos: int = 0
    episodios: int = 0
    descartados: int = 0


def _h(dias: int, clave: str, contenido: str) -> Entrada:
    return Entrada(dias, "hecho", contenido, clave)


def _e(dias: int, contenido: str) -> Entrada:
    return Entrada(dias, "episodio", contenido)


ANA = MemoriaEjemplo(
    clave="ana",
    nombre="Ana Torres · estudiante de IA",
    descripcion=(
        "21 años, estudia Ingeniería en IA en ESCOM. Deja la cafetería por un laboratorio de "
        "visión por computadora y se muda de la CDMX a Monterrey para una estancia."
    ),
    entradas=(
        _h(180, "nombre_usuario", "El usuario se llama Ana Torres"),
        _h(180, "edad_usuario", "El usuario tiene 21 años"),
        _h(180, "ciudad_usuario", "El usuario vive en la Ciudad de México, en Coyoacán"),
        _h(
            180,
            "carrera_usuario",
            "El usuario estudia Ingeniería en Inteligencia Artificial en ESCOM",
        ),
        _h(180, "semestre_usuario", "El usuario cursa el quinto semestre"),
        _h(178, "mascota_usuario", "El usuario tiene una perrita llamada Luna"),
        _h(178, "hermana_usuario", "La hermana del usuario se llama Sofía y estudia medicina"),
        _h(175, "comida_favorita", "La comida favorita del usuario son los tacos al pastor"),
        _h(
            175,
            "musica_favorita",
            "Al usuario le gusta el rock alternativo, sobre todo Zoé y Arctic Monkeys",
        ),
        _h(170, "trabajo_usuario", "El usuario trabaja medio tiempo en una cafetería"),
        _h(165, "deporte_usuario", "El usuario juega voleibol los sábados"),
        _h(160, "lenguaje_favorito", "El lenguaje de programación favorito del usuario es Python"),
        _h(
            150,
            "materia_dificil",
            "La materia que más le cuesta al usuario es Ecuaciones Diferenciales",
        ),
        _h(140, "meta_usuario", "El usuario quiere hacer una maestría en visión por computadora"),
        _h(120, "cumpleanos_usuario", "El cumpleaños del usuario es el 14 de marzo"),
        _h(
            95,
            "trabajo_usuario",
            "El usuario dejó la cafetería y es becaria en un laboratorio de visión por computadora",
        ),
        _h(90, "semestre_usuario", "El usuario cursa el sexto semestre"),
        _h(
            60, "ciudad_usuario", "El usuario se mudó a Monterrey por una estancia de investigación"
        ),
        _h(55, "deporte_usuario", "El usuario empezó a nadar tres veces por semana"),
        _h(40, "lenguaje_favorito", "El usuario ahora prefiere Rust para proyectos de sistemas"),
        _h(30, "meta_usuario", "El usuario quiere hacer el doctorado en Canadá"),
        _h(25, "pareja_usuario", "La pareja del usuario se llama Diego y estudia diseño"),
        _e(179, "Fui a la primera clase de Aprendizaje Automático y me encantó"),
        _e(177, "Llevé a Luna al veterinario para ponerle una vacuna"),
        _e(172, "Fui a un concierto de Zoé en el Palacio de los Deportes"),
        _e(168, "Me quedé estudiando hasta las 3 de la mañana para el examen de Probabilidad"),
        _e(166, "Saqué 9 en el examen de Probabilidad"),
        _e(163, "Mi equipo de voleibol ganó el torneo interno de la escuela"),
        _e(158, "Fui al cine con Sofía a ver una película de terror"),
        _e(155, "Empecé un curso en línea de redes neuronales convolucionales"),
        _e(150, "Reprobé el primer parcial de Ecuaciones Diferenciales"),
        _e(147, "Fui a asesorías de Ecuaciones Diferenciales con el profesor Ramírez"),
        _e(144, "Participé en un hackathon de 24 horas y quedamos en tercer lugar"),
        _e(140, "Comí con mis papás en un restaurante de mariscos por su aniversario"),
        _e(136, "Presenté mi proyecto de clasificación de imágenes de perros y gatos"),
        _e(133, "Luna se escapó del departamento y la encontré en el parque"),
        _e(129, "Fui a una conferencia sobre ética en inteligencia artificial"),
        _e(125, "Terminé el capítulo de optimización del libro Deep Learning de Goodfellow"),
        _e(120, "Celebré mi cumpleaños con una cena de tacos con mis amigos"),
        _e(116, "Pasé el segundo parcial de Ecuaciones Diferenciales con 8"),
        _e(112, "Fui a Puebla con mi familia y comimos chiles en nogada"),
        _e(108, "Me entrevistaron para la beca del laboratorio de visión por computadora"),
        _e(104, "Me aceptaron como becaria en el laboratorio de visión"),
        _e(100, "Último turno en la cafetería; mis compañeros me hicieron una despedida"),
        _e(96, "Primer día en el laboratorio: configuré el servidor con GPUs"),
        _e(
            92,
            "Inscribí el sexto semestre y elegí la optativa de Procesamiento de Lenguaje Natural",
        ),
        _e(88, "Entrené mi primer modelo YOLO para detectar baches en las calles"),
        _e(85, "Me enfermé de gripa y falté dos días a clases"),
        _e(82, "Fui con Sofía a un museo de arte contemporáneo"),
        _e(78, "El modelo de detección de baches llegó a 82% de precisión"),
        _e(75, "Me invitaron a una estancia de investigación en Monterrey"),
        _e(70, "Empaqué mis cosas para mudarme a Monterrey"),
        _e(62, "Llegué a Monterrey y me instalé en un departamento cerca del Tec"),
        _e(58, "Conocí al equipo de investigación de la estancia"),
        _e(56, "Primera clase de natación en la alberca de la universidad"),
        _e(52, "Subí el Cerro de la Silla con compañeros del laboratorio"),
        _e(48, "Presenté los avances del proyecto de detección de baches al grupo"),
        _e(45, "Probé el cabrito por primera vez y no me gustó tanto"),
        _e(41, "Empecé a aprender Rust con el libro oficial"),
        _e(38, "Diego vino a visitarme a Monterrey un fin de semana"),
        _e(35, "Escribí mi primer programa concurrente en Rust"),
        _e(32, "Me rechazaron un artículo en un congreso, pero con buenos comentarios"),
        _e(28, "Investigué programas de doctorado en Toronto y Montreal"),
        _e(24, "Fui a un concierto de Arctic Monkeys en el Estadio Banorte"),
        _e(21, "Corregí el artículo con los comentarios de los revisores"),
        _e(18, "Hablé por videollamada con mi mamá; Luna se quedó con ella en la CDMX"),
        _e(15, "Me dieron una mención en el seminario del laboratorio por mi presentación"),
        _e(12, "Nadé 1.5 kilómetros sin parar por primera vez"),
        _e(9, "Mandé el artículo corregido a otro congreso"),
        _e(7, "Fui a cenar con Diego a un restaurante italiano"),
        _e(5, "Empecé a preparar el examen TOEFL para el doctorado"),
        _e(3, "Tuve una reunión con mi asesor sobre el tema de tesis"),
        _e(2, "Me quedé hasta tarde etiquetando imágenes para el dataset"),
        _e(
            1, "Fui al cine con Sofía a ver una película de terror"
        ),  # repetido: lo filtra la saliencia
        _e(0, "Terminé de entrenar la nueva versión del modelo de baches"),
    ),
    preguntas=(
        PreguntaPersona("¿Dónde vive?", "Monterrey", "Coyoacán", primera_persona="¿Dónde vivo?"),
        PreguntaPersona("¿Cómo se llama?", "Ana Torres", primera_persona="Hola como me llamo"),
        PreguntaPersona(
            "¿Cómo se llama su mascota?", "Luna", primera_persona="¿Cómo se llama mi mascota?"
        ),
        PreguntaPersona(
            "¿Qué deporte hace?",
            "nadar",
            "voleibol los sábados",
            primera_persona="¿Qué deporte hago?",
        ),
        PreguntaPersona(
            "¿En qué trabaja?",
            "becaria",
            "trabaja medio tiempo",
            primera_persona="¿En qué trabajo?",
        ),
        PreguntaPersona(
            "¿Qué estudia?", "Inteligencia Artificial", primera_persona="¿Qué estudio?"
        ),
        PreguntaPersona(
            "¿En qué semestre va?", "sexto", "quinto", primera_persona="¿En qué semestre voy?"
        ),
        PreguntaPersona(
            "¿Cómo se llama su pareja?", "Diego", primera_persona="¿Cómo se llama mi pareja?"
        ),
        PreguntaPersona(
            "¿Qué lenguaje de programación prefiere?",
            "Rust",
            "favorito del usuario es Python",
            primera_persona="¿Qué lenguaje de programación prefiero?",
        ),
        PreguntaPersona(
            "¿Qué le pasó con el artículo del congreso?",
            "rechazaron",
            primera_persona="¿Qué pasó con mi artículo del congreso?",
        ),
        PreguntaPersona(
            "¿Qué quiere estudiar después?",
            "doctorado",
            "maestría",
            primera_persona="¿Qué quiero estudiar después?",
        ),
    ),
)

CARLOS = MemoriaEjemplo(
    clave="carlos",
    nombre="Carlos Méndez · ingeniero y papá",
    descripcion=(
        "34 años, ingeniero de software en Guadalajara. Nace su segunda hija, cambia de "
        "empresa a líder técnico, pasa de Java a Go, corre su primer maratón y se muda a Zapopan."
    ),
    entradas=(
        _h(180, "nombre_usuario", "El usuario se llama Carlos Méndez"),
        _h(180, "edad_usuario", "El usuario tiene 34 años"),
        _h(180, "ciudad_usuario", "El usuario vive en Guadalajara, en la colonia Chapalita"),
        _h(180, "trabajo_usuario", "El usuario es ingeniero de software backend en una fintech"),
        _h(180, "pareja_usuario", "El usuario está casado con Mariana, que es arquitecta"),
        _h(178, "hijos_usuario", "El usuario tiene un hijo, Mateo, de 5 años"),
        _h(175, "auto_usuario", "El usuario maneja un Mazda 3 modelo 2018"),
        _h(172, "deporte_usuario", "El usuario corre 30 kilómetros por semana"),
        _h(170, "comida_favorita", "La comida favorita del usuario es la birria"),
        _h(168, "pasatiempo_usuario", "El usuario toca la guitarra acústica"),
        _h(165, "lenguaje_favorito", "El usuario programa principalmente en Java con Spring"),
        _h(160, "equipo_favorito", "El usuario le va a las Chivas"),
        _h(150, "cafe_usuario", "El usuario toma dos tazas de café al día"),
        _h(130, "meta_usuario", "El usuario quiere correr su primer maratón"),
        _h(
            110,
            "hijos_usuario",
            "El usuario tiene dos hijos: Mateo, de 5 años, y Valentina, recién nacida",
        ),
        _h(
            90,
            "trabajo_usuario",
            "El usuario es líder técnico en una empresa de comercio electrónico",
        ),
        _h(85, "lenguaje_favorito", "El usuario ahora programa principalmente en Go"),
        _h(70, "auto_usuario", "El usuario cambió el Mazda por una camioneta Kia Seltos"),
        _h(50, "cafe_usuario", "El usuario dejó el café y ahora toma té verde"),
        _h(30, "ciudad_usuario", "El usuario se mudó a Zapopan, a una casa más grande"),
        _h(
            20,
            "meta_usuario",
            "El usuario terminó su primer maratón y quiere bajar de 3 horas 30 minutos",
        ),
        _e(179, "Arreglé un bug de pagos duplicados en producción un viernes en la noche"),
        _e(176, "Llevé a Mateo a su primer día de kínder"),
        _e(173, "Corrí 15 kilómetros en el bosque de La Primavera"),
        _e(170, "Mariana y yo fuimos a cenar birria al mercado de Santa Tere"),
        _e(166, "Di una presentación sobre microservicios a mi equipo"),
        _e(162, "Fui al estadio Akron a ver a las Chivas contra el América; perdimos 2 a 1"),
        _e(158, "Aprendí a tocar Wonderwall completa en la guitarra"),
        _e(154, "Tuvimos una caída del sistema de pagos de dos horas"),
        _e(150, "Escribí el reporte de la caída del sistema de pagos"),
        _e(146, "Mateo se cayó en el parque y le pusieron tres puntos en la frente"),
        _e(142, "Me inscribí al Maratón de Guadalajara"),
        _e(138, "Corrí mi primer medio maratón en 1 hora 52 minutos"),
        _e(134, "Pintamos el cuarto del bebé de color verde"),
        _e(128, "Fui a una entrevista en una empresa de comercio electrónico"),
        _e(124, "Me ofrecieron el puesto de líder técnico"),
        _e(118, "Nació Valentina en el hospital a las 4 de la mañana"),
        _e(114, "Pedí dos semanas de permiso de paternidad"),
        _e(108, "Mateo conoció a su hermana y le regaló un dibujo"),
        _e(102, "Renuncié a la fintech; me hicieron una comida de despedida"),
        _e(96, "Primer día como líder técnico en la nueva empresa"),
        _e(92, "Empecé a aprender Go con un curso en línea"),
        _e(87, "Migramos el servicio de inventario de Java a Go"),
        _e(83, "Corrí 25 kilómetros, mi entrenamiento más largo hasta ahora"),
        _e(79, "Mateo empezó clases de natación"),
        _e(74, "Vendí el Mazda y compramos una camioneta Kia Seltos"),
        _e(68, "Fuimos de fin de semana a Tapalpa con la familia"),
        _e(63, "Me lesioné la rodilla y el fisioterapeuta me mandó una semana de descanso"),
        _e(58, "Volví a correr después de la lesión, 10 kilómetros suaves"),
        _e(53, "Dejé el café porque me causaba insomnio"),
        _e(49, "Toqué la guitarra en la fiesta de cumpleaños de mi suegro"),
        _e(45, "Contratamos a dos ingenieros nuevos en mi equipo"),
        _e(40, "Compramos una casa en Zapopan"),
        _e(36, "Hicimos la mudanza a Zapopan con ayuda de mis hermanos"),
        _e(32, "Valentina dijo su primera palabra: papá"),
        _e(27, "Corrí el Maratón de Guadalajara en 3 horas 48 minutos"),
        _e(24, "Me salió una ampolla terrible en el pie después del maratón"),
        _e(19, "Mi equipo lanzó el nuevo sistema de recomendaciones de productos"),
        _e(15, "Fui a una conferencia de Go en la Ciudad de México"),
        _e(11, "A Mateo se le cayó su primer diente"),
        _e(8, "Fui al estadio con Mateo; ganaron las Chivas 3 a 0"),
        _e(5, "Empecé un plan de entrenamiento para bajar de 3 horas 30 minutos"),
        _e(3, "Hicimos una carne asada en la casa nueva con los vecinos"),
        _e(1, "Revisé el presupuesto del equipo para el próximo año"),
        _e(0, "Llevé a Valentina a su vacuna de los cuatro meses"),
    ),
    preguntas=(
        PreguntaPersona("¿Dónde vive?", "Zapopan", "Chapalita", primera_persona="¿Dónde vivo?"),
        PreguntaPersona(
            "¿Cuántos hijos tiene?",
            "Valentina",
            "un hijo, Mateo",
            primera_persona="¿Cuántos hijos tengo?",
        ),
        PreguntaPersona("¿Qué deporte hace?", "corre", primera_persona="¿Qué deporte hago?"),
        PreguntaPersona(
            "¿En qué trabaja?",
            "líder técnico",
            "backend en una fintech",
            primera_persona="¿En qué trabajo?",
        ),
        PreguntaPersona(
            "¿Qué auto tiene?", "Kia", "maneja un Mazda", primera_persona="¿Qué auto tengo?"
        ),
        PreguntaPersona(
            "¿Con quién está casado?", "Mariana", primera_persona="¿Con quién estoy casado?"
        ),
        PreguntaPersona(
            "¿Qué toma en las mañanas?",
            "té verde",
            "dos tazas de café",
            primera_persona="¿Qué tomo en las mañanas?",
        ),
        PreguntaPersona(
            "¿Cómo le fue en el maratón?",
            "3 horas 48",
            primera_persona="¿Cómo me fue en el maratón?",
        ),
        PreguntaPersona("¿A qué equipo le va?", "Chivas", primera_persona="¿A qué equipo le voy?"),
        PreguntaPersona(
            "¿Qué lenguaje de programación usa?",
            "Go",
            "Java con Spring",
            primera_persona="¿Qué lenguaje de programación uso?",
        ),
    ),
)

LUCIA = MemoriaEjemplo(
    clave="lucia",
    nombre="Lucía Ramírez · médica residente",
    descripcion=(
        "28 años, residente de pediatría en Puebla. Empieza a salir con Andrés, adopta un "
        "tercer gato, cambia la bici por un auto eléctrico y se muda a Cholula."
    ),
    entradas=(
        _h(180, "nombre_usuario", "El usuario se llama Lucía Ramírez"),
        _h(180, "edad_usuario", "El usuario tiene 28 años"),
        _h(180, "ciudad_usuario", "El usuario vive en Puebla, cerca del centro histórico"),
        _h(
            180,
            "trabajo_usuario",
            "El usuario es médica residente de pediatría en el Hospital General de Puebla",
        ),
        _h(178, "mascota_usuario", "El usuario tiene dos gatos: Miso y Tofu"),
        _h(176, "idioma_usuario", "El usuario estudia inglés en nivel intermedio"),
        _h(174, "comida_favorita", "La comida favorita del usuario es el mole poblano"),
        _h(172, "pasatiempo_usuario", "Al usuario le gusta pintar con acuarelas"),
        _h(170, "transporte_usuario", "El usuario se mueve en bicicleta"),
        _h(165, "libro_favorito", "El libro favorito del usuario es Cien años de soledad"),
        _h(160, "pareja_usuario", "El usuario no tiene pareja"),
        _h(155, "alergia_usuario", "El usuario es alérgica a la penicilina"),
        _h(130, "idioma_usuario", "El usuario estudia inglés en nivel avanzado"),
        _h(110, "pareja_usuario", "El usuario sale con Andrés, que es ingeniero civil"),
        _h(100, "mascota_usuario", "El usuario tiene tres gatos: Miso, Tofu y Wasabi"),
        _h(
            80,
            "trabajo_usuario",
            "El usuario es residente de segundo año de pediatría y rota en urgencias",
        ),
        _h(60, "transporte_usuario", "El usuario se compró un auto eléctrico pequeño"),
        _h(45, "meta_usuario", "El usuario quiere hacer la subespecialidad en neonatología"),
        _h(30, "ciudad_usuario", "El usuario se mudó a Cholula, a un departamento con jardín"),
        _h(
            15, "pasatiempo_usuario", "Al usuario ahora le gusta pintar al óleo; dejó las acuarelas"
        ),
        _e(179, "Tuve una guardia de 36 horas en urgencias pediátricas"),
        _e(175, "Atendí mi primer parto de emergencia durante la guardia"),
        _e(171, "En la clase de inglés hablamos de viajes"),
        _e(168, "Pinté una acuarela de la catedral de Puebla"),
        _e(163, "Miso se comió un listón y lo llevé al veterinario de urgencia"),
        _e(159, "Comí mole poblano en casa de mi abuela por su cumpleaños"),
        _e(154, "Me tocó dar la noticia de un diagnóstico difícil a unos papás"),
        _e(149, "Presenté un caso clínico de bronquiolitis en la sesión académica"),
        _e(144, "Fui en bicicleta hasta Cholula y subí a la pirámide"),
        _e(139, "Aprobé el examen de nivel de inglés y pasé a avanzado"),
        _e(134, "Leí otra vez Cien años de soledad en las vacaciones"),
        _e(128, "Conocí a Andrés en la boda de una amiga"),
        _e(122, "Primera cita con Andrés en un café del centro"),
        _e(117, "Me desvelé estudiando para el examen de residencia"),
        _e(112, "Adopté a Wasabi, un gatito que encontré afuera del hospital"),
        _e(106, "Tofu y Wasabi se pelearon el primer día, pero luego se hicieron amigos"),
        _e(101, "Aprobé el examen de primer año de residencia"),
        _e(95, "Empecé la rotación de urgencias pediátricas"),
        _e(90, "Tuve una guardia muy pesada con cinco niños con neumonía"),
        _e(84, "Andrés y yo fuimos a Atlixco a ver las flores"),
        _e(78, "Me robaron la bicicleta afuera del hospital"),
        _e(72, "Fui a ver autos eléctricos con Andrés"),
        _e(66, "Compré un auto eléctrico pequeño"),
        _e(61, "Hice una guardia de Navidad en el hospital"),
        _e(56, "Vi un documental sobre neonatología que me inspiró"),
        _e(50, "Hablé con la jefa de neonatología sobre la subespecialidad"),
        _e(44, "Viajé a Oaxaca con Andrés y probé el mole negro"),
        _e(39, "Busqué departamentos en Cholula"),
        _e(34, "Firmé el contrato del departamento en Cholula"),
        _e(29, "Me mudé a Cholula; los gatos estaban asustados con la mudanza"),
        _e(25, "Planté hierbas de olor en el jardín del departamento nuevo"),
        _e(20, "Tomé mi primera clase de pintura al óleo"),
        _e(16, "Terminé mi primer cuadro al óleo: un paisaje de volcanes"),
        _e(12, "Di una plática en una primaria sobre lavarse las manos"),
        _e(8, "Tuve una reacción alérgica leve a un medicamento y me revisaron en urgencias"),
        _e(4, "Andrés me regaló un caballete para pintar"),
        _e(2, "Me tocó una guardia tranquila y pude estudiar neonatología"),
        _e(0, "Atendí a un recién nacido prematuro en la guardia"),
    ),
    preguntas=(
        PreguntaPersona(
            "¿Dónde vive?", "Cholula", "centro histórico", primera_persona="¿Dónde vivo?"
        ),
        PreguntaPersona(
            "¿Cómo se llaman sus gatos?",
            "Wasabi",
            "dos gatos",
            primera_persona="¿Cómo se llaman mis gatos?",
        ),
        PreguntaPersona(
            "¿En qué año de la residencia va?",
            "segundo año",
            primera_persona="¿En qué año de la residencia voy?",
        ),
        PreguntaPersona(
            "¿Con quién sale?", "Andrés", "no tiene pareja", primera_persona="¿Con quién salgo?"
        ),
        PreguntaPersona(
            "¿Cómo se transporta?",
            "eléctrico",
            "se mueve en bicicleta",
            primera_persona="¿Cómo me transporto?",
        ),
        PreguntaPersona(
            "¿A qué es alérgica?", "penicilina", primera_persona="¿A qué soy alérgica?"
        ),
        PreguntaPersona(
            "¿Con qué técnica pinta?",
            "óleo",
            "pintar con acuarelas",
            primera_persona="¿Con qué técnica pinto?",
        ),
        PreguntaPersona(
            "¿Qué subespecialidad quiere hacer?",
            "neonatología",
            primera_persona="¿Qué subespecialidad quiero hacer?",
        ),
        PreguntaPersona(
            "¿Cuál es su comida favorita?", "mole", primera_persona="¿Cuál es mi comida favorita?"
        ),
        PreguntaPersona(
            "¿Qué nivel de inglés tiene?",
            "avanzado",
            "intermedio",
            primera_persona="¿Qué nivel de inglés tengo?",
        ),
    ),
)

EJEMPLOS: dict[str, MemoriaEjemplo] = {m.clave: m for m in (ANA, CARLOS, LUCIA)}


def cargar_memoria_ejemplo(
    motor: MotorMemoria, ejemplo: MemoriaEjemplo, ahora: datetime | None = None
) -> ResumenCarga:
    """Escribe todas las entradas del ejemplo en `motor`, de la más vieja a la más
    reciente, con su fecha. No borra lo que ya hubiera en la memoria."""
    ahora = (ahora or datetime.now()).replace(microsecond=0)
    resumen = ResumenCarga()
    ordenadas = sorted(enumerate(ejemplo.entradas), key=lambda par: (-par[1].dias_atras, par[0]))
    for orden, (_, entrada) in enumerate(ordenadas):
        # Mismo día, distinta hora: conserva el orden de las entradas de un mismo día.
        fecha = ahora - timedelta(days=entrada.dias_atras, minutes=len(ordenadas) - orden)
        if entrada.tipo == "hecho":
            anterior = motor.semantica.obtener_vigente(entrada.clave)
            motor.escribir(entrada.contenido, tipo="hecho", clave=entrada.clave, fecha=fecha)
            resumen.hechos += 1
            resumen.reemplazos += anterior is not None
        else:
            resultado = motor.escribir(entrada.contenido, fecha=fecha)
            if resultado.guardado:
                resumen.episodios += 1
            else:
                resumen.descartados += 1
    return resumen
