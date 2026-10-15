import pytest
from google.genai import errors

from mmc import llm
from mmc.llm import ClienteGemini, ErrorLLM


class _Respuesta:
    text = "ok"


class _ModelosGuionados:
    """Devuelve (o lanza) lo programado en cada llamada a generate_content."""

    def __init__(self, resultados):
        self._resultados = iter(resultados)
        self.llamadas = 0

    def generate_content(self, **_):
        self.llamadas += 1
        resultado = next(self._resultados)
        if isinstance(resultado, Exception):
            raise resultado
        return resultado


def _cliente(resultados) -> ClienteGemini:
    cliente = object.__new__(ClienteGemini)
    cliente.modelo = "modelo-de-prueba"
    cliente._cliente = type("Cliente", (), {"models": _ModelosGuionados(resultados)})()
    return cliente


def _error(codigo: int, retry_delay: str | None = None) -> errors.APIError:
    detalles = []
    if retry_delay is not None:
        detalles.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    return errors.APIError(
        codigo, {"error": {"code": codigo, "message": "x", "status": "X", "details": detalles}}
    )


@pytest.fixture
def esperas(monkeypatch):
    registradas: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", registradas.append)
    return registradas


def test_reintenta_un_503_y_devuelve_la_respuesta(esperas):
    cliente = _cliente([_error(503), _Respuesta()])

    assert cliente.generar("hola") == "ok"
    assert esperas == [1.5]


def test_reintenta_un_429_de_limite_por_minuto_respetando_la_espera_sugerida(esperas):
    cliente = _cliente([_error(429, retry_delay="4s"), _Respuesta()])

    assert cliente.generar("hola") == "ok"
    assert esperas == [4.0]


def test_no_reintenta_un_429_de_cuota_diaria_agotada(esperas):
    cliente = _cliente([_error(429, retry_delay="2559s")])

    with pytest.raises(ErrorLLM):
        cliente.generar("hola")
    assert esperas == []


def test_un_403_se_reintenta_solo_una_vez(esperas):
    cliente = _cliente([_error(403), _error(403)])

    with pytest.raises(ErrorLLM):
        cliente.generar("hola")
    assert esperas == [1.5]


def test_un_400_falla_de_inmediato(esperas):
    cliente = _cliente([_error(400)])

    with pytest.raises(ErrorLLM):
        cliente.generar("hola")
    assert esperas == []


def test_se_rinde_tras_agotar_los_reintentos_de_un_503(esperas):
    cliente = _cliente([_error(503)] * 4)

    with pytest.raises(ErrorLLM):
        cliente.generar("hola")
    assert esperas == [1.5, 3.0, 6.0]
