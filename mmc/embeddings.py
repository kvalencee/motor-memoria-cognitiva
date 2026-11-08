from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

# Multilingüe y entrenado para emparejar preguntas con los textos que las responden. Con
# las personas de ejemplo encuentra la respuesta en 25 de 30 preguntas; all-MiniLM-L6-v2
# (solo inglés, para comparar frases parecidas) en 14. Se cambia con MMC_EMBEDDINGS.
MODELO_DEFECTO = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Calibracion:
    """Umbrales que dependen del modelo: cada uno reparte sus similitudes en un rango
    distinto (con e5 casi todo se parece al menos 0.7; con MiniLM, mucho menos)."""

    novedad_minima: float  # por debajo, un episodio se considera repetido
    similitud_consolidacion: float  # desde aquí, dos episodios tratan de lo mismo


# Medidas con las personas de ejemplo (ver docs/decisiones.md). Con e5, las paráfrasis
# dan una novedad de 0.031 a 0.043 y dos episodios distintos, 0.048 o más; y con 0.91 los
# grupos de episodios salen coherentes (entrenamientos, guardias, exámenes…). En MiniLM
# solo la novedad está calibrada.
CALIBRACIONES = {
    "intfloat/multilingual-e5-small": Calibracion(
        novedad_minima=0.045, similitud_consolidacion=0.91
    ),
    "all-MiniLM-L6-v2": Calibracion(novedad_minima=0.15, similitud_consolidacion=0.8),
}
SIN_CALIBRAR = Calibracion(novedad_minima=0.15, similitud_consolidacion=0.8)


def _prefijos(nombre_modelo: str) -> tuple[str, str]:
    """Prefijos (consulta, pasaje) con que se entrenó el modelo. Los E5 distinguen la
    pregunta ("query: ") del texto donde se busca ("passage: "); los demás no usan."""
    if "e5" in nombre_modelo.lower():
        return "query: ", "passage: "
    return "", ""


@dataclass
class DetalleVector:
    """Los pasos intermedios con que el modelo convierte un texto en vector."""

    piezas: list[str]
    ids: list[int]
    por_pieza: np.ndarray  # (piezas, dimensión): un vector por pieza, ya con contexto
    promedio: np.ndarray  # (dimensión,): promedio de los vectores de las piezas
    vector: np.ndarray  # (dimensión,): el promedio normalizado a longitud 1

    @property
    def norma_promedio(self) -> float:
        return float(np.linalg.norm(self.promedio))


class ProveedorEmbeddings:
    """Envuelve un modelo de sentence-transformers para codificar texto a vectores."""

    def __init__(self, nombre_modelo: str | None = None):
        self.nombre_modelo = nombre_modelo or os.environ.get("MMC_EMBEDDINGS", MODELO_DEFECTO)
        self._modelo = SentenceTransformer(self.nombre_modelo)
        self._prefijo_consulta, self._prefijo_pasaje = _prefijos(self.nombre_modelo)

    def _prefijo(self, consulta: bool) -> str:
        return self._prefijo_consulta if consulta else self._prefijo_pasaje

    def codificar(self, texto: str) -> np.ndarray:
        """Vector de un texto que se va a guardar (un recuerdo)."""
        return np.asarray(self._modelo.encode(self._prefijo(False) + texto), dtype=np.float32)

    def codificar_consulta(self, texto: str) -> np.ndarray:
        """Vector de una pregunta con la que se busca en la memoria."""
        return np.asarray(self._modelo.encode(self._prefijo(True) + texto), dtype=np.float32)

    def codificar_lote(self, textos: list[str], *, consulta: bool = False) -> np.ndarray:
        prefijo = self._prefijo(consulta)
        return np.asarray(self._modelo.encode([prefijo + t for t in textos]), dtype=np.float32)

    def detallar(self, texto: str, *, consulta: bool = False) -> DetalleVector:
        """Lo mismo que `codificar` (o `codificar_consulta`), paso por paso: piezas, sus
        IDs en el vocabulario, el vector de cada pieza a la salida del Transformer, su
        promedio y el vector final normalizado."""
        texto = self._prefijo(consulta) + texto
        tokenizador = self._modelo.tokenizer
        ids = tokenizador(texto)["input_ids"]
        por_pieza = self._modelo.encode(texto, output_value="token_embeddings")
        por_pieza = np.asarray(por_pieza.cpu(), dtype=np.float32)
        promedio = por_pieza.mean(axis=0)
        return DetalleVector(
            piezas=tokenizador.convert_ids_to_tokens(ids),
            ids=list(ids),
            por_pieza=por_pieza,
            promedio=promedio,
            vector=promedio / np.linalg.norm(promedio),
        )

    @property
    def calibracion(self) -> Calibracion:
        return CALIBRACIONES.get(self.nombre_modelo, SIN_CALIBRAR)

    @property
    def tamano_vocabulario(self) -> int:
        return self._modelo.tokenizer.vocab_size

    @property
    def capas(self) -> int:
        return self._modelo[0].auto_model.config.num_hidden_layers

    @property
    def dimension(self) -> int:
        return self._modelo.get_embedding_dimension()
