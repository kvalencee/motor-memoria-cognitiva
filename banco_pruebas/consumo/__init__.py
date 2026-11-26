"""Cuánto consume cada enfoque de memoria: tokens de entrada por turno del LLM y RAM del
proceso. Se corre con `python -m banco_pruebas.consumo` (ver `__main__.py`).

Este paquete no importa nada pesado al cargarse: los procesos que miden RAM arrancan
desde aquí y lo que importen cuenta en su medición."""
