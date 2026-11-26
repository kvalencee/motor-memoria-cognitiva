"""Prueba de punta a punta: Agente(motor, ClienteLocal()) con una conversación corta
(Ana se presenta, dice dónde vive, se muda y pregunta dónde vive).

  python -m entrenamiento.prueba_agente_local [--adaptador <carpeta>]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta

from mmc.agente import Agente
from mmc.embeddings import ProveedorEmbeddings
from mmc.llm_local import ClienteLocal
from mmc.motor import MotorMemoria

MENSAJES = (
    "Hola, me llamo Ana Torres y estudio Inteligencia Artificial en ESCOM",
    "Vivo en la Ciudad de México, en Coyoacán",
    "Te cuento que ya me mudé a Monterrey por una estancia de investigación",
    "¿Dónde vivo?",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptador", default=None)
    args = parser.parse_args()

    llm = ClienteLocal(adaptador=args.adaptador)
    agente = Agente(MotorMemoria(ProveedorEmbeddings(), ruta_db=":memory:"), llm)
    inicio = datetime(2026, 6, 1, 12, 0)
    for i, mensaje in enumerate(MENSAJES):
        turno = agente.conversar(mensaje, ahora=inicio + timedelta(days=i))
        print(f"\nUsuario: {mensaje}")
        for e in turno.eventos:
            antes = f" (antes: {e.reemplaza})" if e.reemplaza else ""
            print(f"  [{e.tipo}] {e.clave or ''} {e.contenido} -> {e.resultado.motivo}{antes}")
        print(f"Agente: {turno.respuesta}")
        print(f"  tokens última llamada: {llm.tokens_entrada} entrada, {llm.tokens_salida} salida")
    vigente = agente.motor.semantica.obtener_vigente("ciudad_usuario")
    print(f"\nciudad_usuario vigente: {vigente.contenido if vigente else None}")
    print(f"versiones: {len(agente.motor.semantica.historial('ciudad_usuario'))}")


if __name__ == "__main__":
    main()
