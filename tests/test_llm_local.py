"""ClienteLocal sin descargar ningún modelo: se simula el módulo mlx_lm."""

import json
import sys
import types
from dataclasses import dataclass

import pytest

from mmc.llm import ErrorLLM
from mmc.llm_local import ClienteLocal, _reparar_json


@dataclass
class _Pedazo:
    text: str
    prompt_tokens: int
    generation_tokens: int
    peak_memory: float = 1.5


class _Tokenizador:
    def __init__(self):
        self.mensajes = []

    def apply_chat_template(self, mensajes, add_generation_prompt, tokenize):
        self.mensajes.append(mensajes)
        return "|".join(f"{m['role']}:{m['content']}" for m in mensajes) + "|assistant:"


@pytest.fixture
def mlx_falso(monkeypatch):
    """Instala un mlx_lm falso que devuelve, en orden, las salidas programadas."""
    estado = {"salidas": [], "prompts": [], "cargas": []}
    tokenizador = _Tokenizador()

    def load(modelo, adapter_path=None):
        estado["cargas"].append((modelo, adapter_path))
        return object(), tokenizador

    def stream_generate(modelo, tok, prompt, max_tokens, sampler):
        estado["prompts"].append(prompt)
        texto = estado["salidas"].pop(0)
        for i, palabra in enumerate(texto.split(" ")):
            yield _Pedazo(palabra if i == 0 else " " + palabra, len(prompt), i + 1)

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load, mlx_lm.stream_generate = load, stream_generate
    utils = types.ModuleType("mlx_lm.sample_utils")
    utils.make_sampler = lambda temp: None
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", utils)
    estado["tokenizador"] = tokenizador
    return estado


def test_genera_texto_con_sistema_y_cuenta_tokens(mlx_falso):
    mlx_falso["salidas"] = ["Vives en Monterrey."]
    cliente = ClienteLocal(adaptador="/ruta/lora")

    respuesta = cliente.generar("¿Dónde vivo?", sistema="Eres un asistente")

    assert respuesta == "Vives en Monterrey."
    assert mlx_falso["cargas"] == [(cliente.modelo, "/ruta/lora")]
    assert mlx_falso["tokenizador"].mensajes[0][0] == {
        "role": "system",
        "content": "Eres un asistente",
    }
    assert cliente.tokens_salida == 3
    assert cliente.tokens_entrada == len(mlx_falso["prompts"][0])
    assert cliente.ultimo_uso.intentos == 1


def test_sin_sistema_solo_manda_el_mensaje_del_usuario(mlx_falso):
    mlx_falso["salidas"] = ["hola"]
    cliente = ClienteLocal()
    cliente.generar("hola")
    assert [m["role"] for m in mlx_falso["tokenizador"].mensajes[0]] == ["user"]


def test_el_modelo_se_carga_una_sola_vez(mlx_falso):
    mlx_falso["salidas"] = ["a", "b"]
    cliente = ClienteLocal()
    cliente.generar("x")
    cliente.generar("y")
    assert len(mlx_falso["cargas"]) == 1


def test_como_json_devuelve_json_valido_aunque_venga_envuelto(mlx_falso):
    mlx_falso["salidas"] = ['```json {"memorias": [{"tipo": "hecho", "clave": "c"},]} ```']
    salida = ClienteLocal().generar("x", como_json=True)
    assert json.loads(salida) == {"memorias": [{"tipo": "hecho", "clave": "c"}]}


def test_como_json_reintenta_abriendo_la_llave(mlx_falso):
    mlx_falso["salidas"] = ["no sé qué decir", '"memorias": []}']
    cliente = ClienteLocal()

    salida = cliente.generar("x", como_json=True)

    assert json.loads(salida) == {"memorias": []}
    assert mlx_falso["prompts"][1].endswith("{")
    assert cliente.ultimo_uso.intentos == 2


def test_como_json_sin_json_lanza_error_llm(mlx_falso):
    mlx_falso["salidas"] = ["nada", "tampoco"]
    with pytest.raises(ErrorLLM):
        ClienteLocal().generar("x", como_json=True)


def test_un_fallo_del_modelo_se_vuelve_error_llm(mlx_falso):
    with pytest.raises(ErrorLLM):  # sin salidas programadas: el generador falla
        ClienteLocal().generar("x")


def test_sin_mlx_instalado_lanza_error_llm(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    with pytest.raises(ErrorLLM, match="mlx-lm"):
        ClienteLocal().generar("x")


def test_reparar_json_cierra_lo_que_quedo_abierto():
    assert _reparar_json('{"memorias": [{"tipo": "episodio", "contenido": "fue') == {
        "memorias": [{"tipo": "episodio", "contenido": "fue"}]
    }
    assert _reparar_json("sin llaves") is None


def test_funciona_con_el_agente(mlx_falso, proveedor_fake):
    from datetime import datetime

    from mmc.agente import Agente
    from mmc.motor import MotorMemoria

    mlx_falso["salidas"] = [
        '{"memorias": [{"tipo": "hecho", "clave": "ciudad", "contenido": "Vive en Puebla"}]}',
        "Anotado: vives en Puebla.",
    ]
    agente = Agente(MotorMemoria(proveedor_fake, ruta_db=":memory:"), ClienteLocal())

    turno = agente.conversar("vivo en Puebla", ahora=datetime(2024, 1, 3))

    assert turno.respuesta == "Anotado: vives en Puebla."
    assert agente.motor.semantica.obtener_vigente("ciudad_usuario").contenido == "Vive en Puebla"
