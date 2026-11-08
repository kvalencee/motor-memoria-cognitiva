from __future__ import annotations

import numpy as np

from mmc.consulta import a_tercera_persona
from mmc.embeddings import ProveedorEmbeddings
from mmc.utilidades import estimar_tokens, similitud_coseno


class RAGVectorial:
    """Baseline de RAG plano: indexa cada documento tal cual (sin jerarquía de
    memoria) y recupera por similitud coseno, con el mismo modelo de embeddings
    y el mismo presupuesto de tokens que MotorMemoria.recordar, para que la
    comparación sea justa."""

    def __init__(self, proveedor_embeddings: ProveedorEmbeddings):
        self.embeddings = proveedor_embeddings
        self._textos: list[str] = []
        self._vectores: list[np.ndarray] = []

    def indexar_documento(self, texto: str) -> None:
        self._textos.append(texto)
        self._vectores.append(self.embeddings.codificar(texto))

    def recuperar(
        self, consulta: str, k: int = 5, presupuesto_tokens: int | None = None
    ) -> list[str]:
        if not self._textos:
            return []

        # Igual que MotorMemoria, para que la comparación siga siendo justa.
        embedding_consulta = self.embeddings.codificar_consulta(a_tercera_persona(consulta))
        puntuados = [
            (texto, similitud_coseno(embedding_consulta, vector))
            for texto, vector in zip(self._textos, self._vectores)
        ]
        puntuados.sort(key=lambda par: par[1], reverse=True)

        seleccionados: list[str] = []
        tokens_usados = 0
        for texto, _score in puntuados:
            if len(seleccionados) >= k:
                break
            costo = estimar_tokens(texto)
            if presupuesto_tokens is not None and tokens_usados + costo > presupuesto_tokens:
                continue
            seleccionados.append(texto)
            tokens_usados += costo

        return seleccionados
