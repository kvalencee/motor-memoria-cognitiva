from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

import numpy as np

from mmc.almacenes.episodica import AlmacenEpisodico
from mmc.almacenes.frio import AlmacenFrio
from mmc.almacenes.semantica import AlmacenSemantico
from mmc.controlador.saliencia import UMBRAL_SALIENCIA_DEFECTO, calcular_saliencia
from mmc.embeddings import ProveedorEmbeddings
from mmc.modelos import (
    CandidatoRecuperado,
    Episodio,
    Hecho,
    Recuerdo,
    ResultadoEscritura,
    TrazaRecuperacion,
)
from mmc.olvido.retencion import DIAS_SIN_USO_DEFECTO, identificar_candidatos_olvido
from mmc.utilidades import estimar_tokens


class MotorMemoria:
    """Expone las cinco herramientas de memoria al agente: escribir, recordar,
    olvidar, consolidar y verificar."""

    def __init__(
        self,
        proveedor_embeddings: ProveedorEmbeddings,
        llm: Any | None = None,
        ruta_db: str = "mmc.db",
        umbral_saliencia: float = UMBRAL_SALIENCIA_DEFECTO,
        dias_sin_uso: int = DIAS_SIN_USO_DEFECTO,
    ):
        self.embeddings = proveedor_embeddings
        self.llm = llm
        self._con = sqlite3.connect(ruta_db, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self.episodica = AlmacenEpisodico(self._con)
        self.semantica = AlmacenSemantico(self._con)
        self.frio = AlmacenFrio(self._con)
        self.umbral_saliencia = umbral_saliencia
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
    ) -> ResultadoEscritura:
        fecha = fecha or datetime.now()
        embedding = self.embeddings.codificar(contenido)

        if tipo == "hecho":
            if clave is None:
                raise ValueError("escribir(tipo='hecho') requiere una 'clave'")
            hecho = Hecho(
                contenido=contenido,
                fecha=fecha,
                fuente=fuente,
                confianza=confianza,
                embedding=embedding.tolist(),
                clave=clave,
            )
            self.semantica.escribir(hecho)
            return ResultadoEscritura(
                guardado=True,
                id=hecho.id,
                saliencia=None,
                motivo="hecho escrito (sin filtro de saliencia)",
            )

        if tipo != "episodio":
            raise ValueError(f"tipo desconocido: {tipo!r} (use 'episodio' o 'hecho')")

        existentes = [
            np.asarray(e.embedding, dtype=np.float32)
            for e in self.episodica.todos()
            if e.embedding is not None
        ]
        resultado_saliencia = calcular_saliencia(embedding, existentes)
        if resultado_saliencia.total < self.umbral_saliencia:
            return ResultadoEscritura(
                guardado=False,
                id=None,
                saliencia=resultado_saliencia.total,
                motivo="saliencia por debajo del umbral",
            )

        episodio = Episodio(
            contenido=contenido,
            fecha=fecha,
            fuente=fuente,
            confianza=confianza,
            embedding=embedding.tolist(),
            ultimo_acceso=fecha,
        )
        self.episodica.agregar(episodio)
        return ResultadoEscritura(
            guardado=True,
            id=episodio.id,
            saliencia=resultado_saliencia.total,
            motivo="saliencia supera el umbral",
        )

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
        comparó, la similitud de cada candidato y por qué se usó o no."""
        embedding_consulta = self.embeddings.codificar(consulta)

        candidatos: list[tuple[Recuerdo, float]] = list(
            self.episodica.buscar_por_similitud(embedding_consulta, k=k)
        )
        hechos_comparados = 0
        superados: list[Hecho] = []
        if incluir_semantica:
            candidatos += self.semantica.buscar_por_similitud(
                embedding_consulta, k=k, solo_vigentes=True
            )
            for clave in self.semantica.claves():
                for hecho in self.semantica.historial(clave):
                    if hecho.vigente:
                        hechos_comparados += 1
                    else:
                        superados.append(hecho)

        candidatos.sort(key=lambda par: par[1], reverse=True)

        evaluados: list[CandidatoRecuperado] = []
        n_seleccionados = 0
        tokens_usados = 0
        for recuerdo, similitud in candidatos:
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
                )
            )

        traza = TrazaRecuperacion(
            consulta=consulta,
            candidatos=evaluados,
            episodios_comparados=len(self.episodica.todos()),
            hechos_comparados=hechos_comparados,
            hechos_superados_omitidos=superados,
            tokens_usados=tokens_usados,
        )

        ahora = ahora or datetime.now()
        for recuerdo in traza.seleccionados:
            if isinstance(recuerdo, Episodio):
                self.episodica.marcar_acceso(recuerdo.id, ahora=ahora)

        return traza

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

    def vaciar(self) -> None:
        """Borra toda la memoria (episódica, semántica y fría). No hay vuelta atrás."""
        self.episodica.vaciar()
        self.semantica.vaciar()
        self.frio.vaciar()

    def consolidar(self) -> None:
        """No-op documentado: la consolidación real (episodios->hechos,
        trayectorias->procedimientos, compresión) se implementa en Fase 3."""
        return
