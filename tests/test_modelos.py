from datetime import datetime

from mmc.modelos import Episodio, Hecho, ResultadoEscritura


def test_episodio_genera_id_unico():
    a = Episodio(contenido="a", fecha=datetime(2024, 1, 1), fuente="usuario")
    b = Episodio(contenido="b", fecha=datetime(2024, 1, 1), fuente="usuario")
    assert a.id != b.id


def test_episodio_valores_por_defecto():
    e = Episodio(contenido="a", fecha=datetime(2024, 1, 1), fuente="usuario")
    assert e.confianza == 1.0
    assert e.ultimo_acceso is None
    assert e.veces_accedido == 0


def test_hecho_vigente_por_defecto():
    h = Hecho(
        clave="ciudad_usuario", contenido="CDMX", fecha=datetime(2024, 1, 1), fuente="usuario"
    )
    assert h.vigente is True
    assert h.superado_por is None


def test_resultado_escritura_campos():
    r = ResultadoEscritura(guardado=True, id="abc", saliencia=0.9, motivo="ok")
    assert r.guardado is True
    assert r.id == "abc"
