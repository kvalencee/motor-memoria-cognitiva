from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

from mmc.almacenes.episodica import AlmacenEpisodico
from mmc.almacenes.frio import AlmacenFrio
from mmc.almacenes.semantica import AlmacenSemantico
from mmc.consolidacion.patrones import (
    MINIMO_POR_GRUPO,
    agrupar_episodios,
    proponer_hecho,
    resolver_propuesta,
)
from mmc.consulta import a_tercera_persona
from mmc.controlador.claves import etiqueta_de_clave, normalizar_clave
from mmc.controlador.saliencia import UTILIDAD_MINIMA, ResultadoSaliencia, calcular_prioridad
from mmc.embeddings import SIN_CALIBRAR, ProveedorEmbeddings
from mmc.modelos import (
    CandidatoRecuperado,
    Episodio,
    Hecho,
    Recuerdo,
    ResultadoConsolidacion,
    ResultadoEscritura,
    TrazaEscritura,
    TrazaRecuperacion,
)
from mmc.olvido.retencion import DIAS_SIN_USO_DEFECTO, identificar_candidatos_olvido
from mmc.utilidades import estimar_tokens

# Bono por frescura al ordenar recuerdos: un episodio de hoy suma PESO_RECENCIA a su
# similitud, uno de hace VIDA_MEDIA_DIAS la mitad, y así. Los hechos vigentes cuentan como
# de hoy: describen cómo son las cosas ahora.
# Cambia cuando cambia la forma de vectorizar (no el modelo): obliga a recalcular los
# vectores de las bases ya creadas. v2: los hechos llevan el nombre de su atributo.
VERSION_VECTORES = 2

PESO_RECENCIA_DEFECTO = 0.05
VIDA_MEDIA_DIAS_DEFECTO = 30.0


class MotorMemoria:
    """Expone las cinco herramientas de memoria al agente: escribir, recordar,
    olvidar, consolidar y verificar."""

    def __init__(
        self,
        proveedor_embeddings: ProveedorEmbeddings,
        llm: Any | None = None,
        ruta_db: str = "mmc.db",
        umbral_saliencia: float | None = None,
        dias_sin_uso: int = DIAS_SIN_USO_DEFECTO,
        peso_recencia: float = PESO_RECENCIA_DEFECTO,
        vida_media_dias: float = VIDA_MEDIA_DIAS_DEFECTO,
        *,
        reescribir_consulta: bool = True,
        vectorizar_atributo: bool = True,
        solo_vigentes: bool = True,
    ):
        """`reescribir_consulta`, `vectorizar_atributo` y `solo_vigentes` existen para
        medir cuánto aporta cada pieza (ablaciones) y por defecto están encendidas. Sin
        `solo_vigentes`, la búsqueda también ve las versiones superadas de cada hecho."""
        self.embeddings = proveedor_embeddings
        self.llm = llm
        self.reescribir_consulta = reescribir_consulta
        self.vectorizar_atributo = vectorizar_atributo
        self.solo_vigentes = solo_vigentes
        self._con = sqlite3.connect(ruta_db, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self.episodica = AlmacenEpisodico(self._con)
        self.semantica = AlmacenSemantico(self._con)
        self.frio = AlmacenFrio(self._con)
        self._revectorizar_si_cambio_el_modelo()
        # El umbral de novedad depende del modelo de embeddings; sin valor explícito, se
        # usa el calibrado para el modelo en uso.
        calibracion = getattr(proveedor_embeddings, "calibracion", SIN_CALIBRAR)
        self.umbral_saliencia = (
            calibracion.novedad_minima if umbral_saliencia is None else umbral_saliencia
        )
        self.umbral_consolidacion = calibracion.similitud_consolidacion
        self.peso_recencia = peso_recencia
        self.vida_media_dias = vida_media_dias
        self.dias_sin_uso = dias_sin_uso

    def escribir(
        self,
        contenido: str,
        *,
        tipo: str = "episodio",
        clave: str | None = None,
        fecha: datetime | None = None,
        fuente: str = "usuario",
        confianza: float = 1.0,
        utilidad: float | None = None,
    ) -> ResultadoEscritura:
        return self._escribir(
            contenido,
            tipo=tipo,
            clave=clave,
            fecha=fecha,
            fuente=fuente,
            confianza=confianza,
            utilidad=utilidad,
            con_comparaciones=False,
        ).resultado

    def escribir_con_traza(
        self,
        contenido: str,
        *,
        tipo: str = "episodio",
        clave: str | None = None,
        fecha: datetime | None = None,
        fuente: str = "usuario",
        confianza: float = 1.0,
        utilidad: float | None = None,
    ) -> TrazaEscritura:
        """Igual que `escribir`, pero devuelve también el proceso: el vector,
        las comparaciones con los episodios existentes y la versión reemplazada.

        Un episodio se guarda si es novedoso (no repite otro) y, cuando el clasificador
        estimó su `utilidad`, si es útil; lo prioritario se guarda aunque parezca poco útil."""
        return self._escribir(
            contenido,
            tipo=tipo,
            clave=clave,
            fecha=fecha,
            fuente=fuente,
            confianza=confianza,
            utilidad=utilidad,
            con_comparaciones=True,
        )

    def _escribir(
        self,
        contenido: str,
        *,
        tipo: str,
        clave: str | None,
        fecha: datetime | None,
        fuente: str,
        confianza: float,
        utilidad: float | None,
        con_comparaciones: bool,
    ) -> TrazaEscritura:
        """`escribir` no necesita la lista de comparaciones (una por episodio), solo la
        similitud máxima; la traza sí la arma."""
        fecha = fecha or datetime.now()
        embedding = self.embeddings.codificar(self._texto_para_vector(contenido, tipo, clave))

        if tipo == "hecho":
            if clave is None:
                raise ValueError("escribir(tipo='hecho') requiere una 'clave'")
            anterior = self.semantica.obtener_vigente(clave)
            hecho = Hecho(
                contenido=contenido,
                fecha=fecha,
                fuente=fuente,
                confianza=confianza,
                embedding=embedding.tolist(),
                clave=clave,
            )
            self.semantica.escribir(hecho)
            return TrazaEscritura(
                contenido=contenido,
                tipo=tipo,
                embedding=embedding.tolist(),
                resultado=ResultadoEscritura(
                    guardado=True,
                    id=hecho.id,
                    saliencia=None,
                    motivo="hecho escrito (sin filtro de saliencia)",
                ),
                clave=clave,
                version_anterior=anterior,
                numero_version=len(self.semantica.historial(clave)),
            )

        if tipo != "episodio":
            raise ValueError(f"tipo desconocido: {tipo!r} (use 'episodio' o 'hecho')")

        # Novedad = 1 − similitud con el episodio más parecido (como `calcular_novedad`),
        # calculada sobre la matriz de vectores en memoria.
        comparaciones = (
            self.episodica.buscar_por_similitud(embedding, k=self.episodica.contar())
            if con_comparaciones
            else []
        )
        maxima = self.episodica.maxima_similitud(embedding)
        saliencia = ResultadoSaliencia(
            novedad=1.0 if maxima is None else 1.0 - maxima,
            utilidad=utilidad,
            prioridad=calcular_prioridad(contenido),
        )
        if saliencia.novedad < self.umbral_saliencia:
            motivo = "saliencia por debajo del umbral"
        elif saliencia.prioridad > 0:
            motivo = "prioritario"
        elif saliencia.utilidad is not None and saliencia.utilidad < UTILIDAD_MINIMA:
            motivo = "poco útil según el clasificador"
        else:
            motivo = "saliencia supera el umbral"
        traza = TrazaEscritura(
            contenido=contenido,
            tipo=tipo,
            embedding=embedding.tolist(),
            resultado=ResultadoEscritura(
                guardado=False, id=None, saliencia=saliencia.total, motivo=motivo
            ),
            comparaciones=comparaciones,
            umbral=self.umbral_saliencia,
            novedad=saliencia.novedad,
            utilidad=saliencia.utilidad,
            prioridad=saliencia.prioridad,
        )
        if motivo not in ("prioritario", "saliencia supera el umbral"):
            return traza

        episodio = Episodio(
            contenido=contenido,
            fecha=fecha,
            fuente=fuente,
            confianza=confianza,
            embedding=embedding.tolist(),
            ultimo_acceso=fecha,
        )
        self.episodica.agregar(episodio)
        traza.resultado = ResultadoEscritura(
            guardado=True, id=episodio.id, saliencia=saliencia.total, motivo=motivo
        )
        return traza

    def recordar(
        self,
        consulta: str,
        *,
        k: int = 5,
        presupuesto_tokens: int | None = None,
        incluir_semantica: bool = True,
        ahora: datetime | None = None,
    ) -> list[Recuerdo]:
        return self.recordar_con_traza(
            consulta,
            k=k,
            presupuesto_tokens=presupuesto_tokens,
            incluir_semantica=incluir_semantica,
            ahora=ahora,
        ).seleccionados

    def recordar_con_traza(
        self,
        consulta: str,
        *,
        k: int = 5,
        presupuesto_tokens: int | None = None,
        incluir_semantica: bool = True,
        ahora: datetime | None = None,
    ) -> TrazaRecuperacion:
        """Igual que `recordar`, pero devuelve también el proceso: qué se
        comparó, la similitud y el puntaje de cada candidato y por qué se usó o no.

        Los candidatos se ordenan por puntaje: similitud + bono por frescura."""
        ahora = ahora or datetime.now()
        # Se busca con la pregunta en tercera persona, como están escritos los hechos.
        consulta_buscada = a_tercera_persona(consulta) if self.reescribir_consulta else consulta
        embedding_consulta = self.embeddings.codificar_consulta(consulta_buscada)

        # Se consideran más que k por almacén, porque la frescura puede reordenarlos.
        reserva = max(4 * k, 20)
        candidatos: list[tuple[Recuerdo, float]] = list(
            self.episodica.buscar_por_similitud(embedding_consulta, k=reserva)
        )
        hechos_comparados = 0
        superados: list[Hecho] = []
        if incluir_semantica:
            candidatos += self.semantica.buscar_por_similitud(
                embedding_consulta, k=reserva, solo_vigentes=self.solo_vigentes
            )
            hechos_comparados = self.semantica.contar_vigentes()
            superados = self.semantica.superados(con_embedding=False) if self.solo_vigentes else []

        puntuados = sorted(
            (
                (
                    recuerdo,
                    similitud,
                    similitud + self.peso_recencia * self._frescura(recuerdo, ahora),
                )
                for recuerdo, similitud in candidatos
            ),
            key=lambda trio: trio[2],
            reverse=True,
        )

        evaluados: list[CandidatoRecuperado] = []
        n_seleccionados = 0
        tokens_usados = 0
        for recuerdo, similitud, puntaje in puntuados:
            costo = estimar_tokens(recuerdo.contenido)
            if n_seleccionados >= k:
                motivo = "fuera de los k más similares"
            elif presupuesto_tokens is not None and tokens_usados + costo > presupuesto_tokens:
                motivo = "excede el presupuesto de tokens"
            else:
                motivo = "entre los k más similares"
                n_seleccionados += 1
                tokens_usados += costo
            evaluados.append(
                CandidatoRecuperado(
                    recuerdo=recuerdo,
                    similitud=similitud,
                    seleccionado=motivo == "entre los k más similares",
                    motivo=motivo,
                    puntaje=puntaje,
                )
            )

        traza = TrazaRecuperacion(
            consulta=consulta,
            consulta_buscada=consulta_buscada,
            candidatos=evaluados,
            episodios_comparados=self.episodica.contar(),
            hechos_comparados=hechos_comparados,
            hechos_superados_omitidos=superados,
            tokens_usados=tokens_usados,
        )

        for recuerdo in traza.seleccionados:
            if isinstance(recuerdo, Episodio):
                self.episodica.marcar_acceso(recuerdo.id, ahora=ahora)

        return traza

    def _frescura(self, recuerdo: Recuerdo, ahora: datetime) -> float:
        """1 para lo de hoy y para los hechos vigentes; se reduce a la mitad cada
        `vida_media_dias` para los episodios."""
        if isinstance(recuerdo, Hecho) or self.vida_media_dias <= 0:
            return 1.0
        dias = max(0.0, (ahora - recuerdo.fecha).total_seconds() / 86400)
        return 0.5 ** (dias / self.vida_media_dias)

    def olvidar(self, dias_umbral: int | None = None, ahora: datetime | None = None) -> int:
        dias_umbral = dias_umbral if dias_umbral is not None else self.dias_sin_uso
        ahora = ahora or datetime.now()
        candidatos = identificar_candidatos_olvido(self.episodica.todos(), dias_umbral, ahora)
        for episodio in candidatos:
            self.frio.congelar(
                episodio, tabla_origen="episodica", motivo="sin uso reciente", ahora=ahora
            )
            self.episodica.eliminar(episodio.id)
        return len(candidatos)

    def verificar(self, id: str) -> dict | None:
        episodio = self.episodica.obtener(id)
        if episodio is not None:
            return {
                "almacen": "episodica",
                "fuente": episodio.fuente,
                "fecha": episodio.fecha,
                "confianza": episodio.confianza,
            }

        hecho = self.semantica.obtener(id)
        if hecho is not None:
            return {
                "almacen": "semantica",
                "fuente": hecho.fuente,
                "fecha": hecho.fecha,
                "confianza": hecho.confianza,
                "vigente": hecho.vigente,
                "superado_por": hecho.superado_por,
                "valido_desde": hecho.valido_desde,
                "valido_hasta": hecho.valido_hasta,
            }

        congelado = self.frio.obtener(id)
        if congelado is not None:
            return {
                "almacen": "frio",
                "fuente": congelado["fuente"],
                "fecha": congelado["fecha"],
                "confianza": congelado["confianza"],
                "motivo": congelado["motivo"],
                "tabla_origen": congelado["tabla_origen"],
            }

        return None

    @staticmethod
    def texto_a_vectorizar(contenido: str, tipo: str, clave: str | None = None) -> str:
        """Lo que se convierte en vector. A un hecho se le antepone el nombre de su
        atributo ("deporte: El usuario empezó a nadar…"): así "¿qué deporte hace?"
        encuentra el hecho aunque su texto no diga "deporte"."""
        if tipo != "hecho" or not clave:
            return contenido
        etiqueta = etiqueta_de_clave(clave)
        if normalizar_clave(contenido).startswith(normalizar_clave(etiqueta)):
            return contenido  # ya empieza con su atributo ("Ciudad donde vive: …")
        return f"{etiqueta}: {contenido}"

    def _texto_para_vector(self, contenido: str, tipo: str, clave: str | None) -> str:
        if not self.vectorizar_atributo:
            return contenido
        return self.texto_a_vectorizar(contenido, tipo, clave)

    def _revectorizar_si_cambio_el_modelo(self) -> None:
        """Los vectores de dos modelos distintos no se pueden comparar (aunque midan lo
        mismo, como e5 y MiniLM con 384). Si la base se llenó con otro modelo, o con uno
        desconocido, se recalculan los vectores de episodios y hechos con el actual."""
        modelo = getattr(self.embeddings, "nombre_modelo", None)
        if modelo is None:
            return
        modelo = f"{modelo}#v{VERSION_VECTORES}" + (
            "" if self.vectorizar_atributo else "-sin-atributo"
        )
        self._con.execute("CREATE TABLE IF NOT EXISTS meta (clave TEXT PRIMARY KEY, valor TEXT)")
        fila = self._con.execute(
            "SELECT valor FROM meta WHERE clave = 'modelo_embeddings'"
        ).fetchone()
        if fila is None or fila["valor"] != modelo:
            episodios = self.episodica.todos()
            hechos = self.semantica.todos()
            textos = [e.contenido for e in episodios] + [
                self._texto_para_vector(h.contenido, "hecho", h.clave) for h in hechos
            ]
            if textos:
                vectores = self.embeddings.codificar_lote(textos)
                for recuerdo, vector in zip([*episodios, *hechos], vectores):
                    almacen = self.episodica if isinstance(recuerdo, Episodio) else self.semantica
                    almacen.actualizar_embedding(recuerdo.id, vector.tolist())
            self._con.execute(
                "INSERT OR REPLACE INTO meta (clave, valor) VALUES ('modelo_embeddings', ?)",
                (modelo,),
            )
        self._con.commit()

    def esquema(self) -> list[str]:
        """El SQL con que están creadas las tablas de la memoria."""
        filas = self._con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        return [fila["sql"] for fila in filas]

    def vaciar(self) -> None:
        """Borra toda la memoria (episódica, semántica y fría). No hay vuelta atrás."""
        self.episodica.vaciar()
        self.semantica.vaciar()
        self.frio.vaciar()

    def consolidar(
        self,
        *,
        llm: Any | None = None,
        ahora: datetime | None = None,
        minimo: int = MINIMO_POR_GRUPO,
        umbral: float | None = None,
    ) -> list[ResultadoConsolidacion]:
        """Busca grupos de episodios que tratan de lo mismo (al menos `minimo`) y guarda
        un hecho que resume cada patrón. Con un LLM (el de la llamada o el del motor), él
        redacta el hecho; sin LLM, se describe el patrón con su episodio más representativo.

        Los episodios no se borran ni se congelan: consolidar agrega conocimiento sin
        perder el detalle (el olvido normal se encarga de lo que deje de usarse)."""
        ahora = ahora or datetime.now()
        llm = llm or self.llm
        grupos = agrupar_episodios(
            self.episodica.todos(),
            self.umbral_consolidacion if umbral is None else umbral,
            minimo=minimo,
        )
        resultados: list[ResultadoConsolidacion] = []
        for grupo in grupos:
            propuesta = resolver_propuesta(proponer_hecho(grupo, llm), self.semantica.claves())
            vigente = self.semantica.obtener_vigente(propuesta.clave)
            nuevo = vigente is None or vigente.contenido != propuesta.contenido
            if nuevo:
                self.escribir(
                    propuesta.contenido,
                    tipo="hecho",
                    clave=propuesta.clave,
                    fecha=ahora,
                    fuente="consolidacion",
                )
            resultados.append(
                ResultadoConsolidacion(
                    clave=propuesta.clave,
                    contenido=propuesta.contenido,
                    episodios=grupo,
                    guardado=nuevo,
                    con_llm=propuesta.con_llm,
                )
            )
        return resultados
