"""Redação de PII/segredos no feedback repassado ao PRecog.

O endpoint `POST /v1/llmrouter/feedback` aceita `outcome` como dicionário livre
(`dict[str, Any]`) e o repassa ao PRecog via
`precog_publisher.update_observation()`, que faz `PATCH /internal/llmrouter/
observations/{request_id}` com `{"outcome": outcome}` cru.

O repositório já tem `llmrouter.core.redaction.redact()` (usado pelo evaluator),
mas o caminho do feedback não passava por ele: qualquer texto que o cliente
mandasse — e-mail, telefone, CPF, token — ia para um serviço terceiro sem
tratamento. Estes testes fixam o comportamento esperado.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from llmrouter.api.routes import create_app
from llmrouter.core.redaction import PromptRedactionLevel, redact


class _PublisherSpy:
    """Substitui o PRecogPublisher e guarda o que seria enviado."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def update_observation(self, request_id: str, outcome: dict[str, Any]) -> None:
        self.calls.append((request_id, outcome))


def _client(publisher: _PublisherSpy | None) -> TestClient:
    """App real com o publisher espião — mesmo padrão de tests/test_api.py."""
    return TestClient(create_app(precog_publisher=publisher))


@pytest.fixture()
def spy() -> _PublisherSpy:
    return _PublisherSpy()


def test_feedback_redige_email_e_telefone_do_outcome(spy: _PublisherSpy) -> None:
    client = _client(spy)
    resp = client.post(
        "/v1/llmrouter/feedback",
        json={
            "request_id": "req-1",
            "outcome": {
                "accepted": False,
                "note": "cliente reclamou, contato eduardo@vielitech.com.br ou +55 51 99390-0202",
            },
        },
    )
    assert resp.status_code == 200
    assert len(spy.calls) == 1
    enviado = spy.calls[0][1]

    texto = str(enviado)
    assert "eduardo@vielitech.com.br" not in texto, "e-mail vazou para o PRecog"
    assert "99390" not in texto, "telefone vazou para o PRecog"
    # O valor não some: vira marcador, para a estatística continuar possível.
    assert "EMAIL" in texto
    assert "PHONE" in texto


def test_feedback_redige_segredos_em_chaves_aninhadas(spy: _PublisherSpy) -> None:
    client = _client(spy)
    resp = client.post(
        "/v1/llmrouter/feedback",
        json={
            "request_id": "req-2",
            "outcome": {
                "meta": {
                    "chamadas": [
                        {"detalhe": "token sk-abcdefghijklmnopqrstuvwxyz012345"},
                        {"detalhe": "cpf 529.982.247-25"},
                    ]
                }
            },
        },
    )
    assert resp.status_code == 200
    texto = str(spy.calls[0][1])
    assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in texto
    assert "529.982.247-25" not in texto


def test_feedback_preserva_estrutura_e_valores_nao_sensiveis(spy: _PublisherSpy) -> None:
    client = _client(spy)
    payload_outcome = {
        "accepted": True,
        "score": 0.87,
        "tentativas": 3,
        "modelo": "zhipu/glm-5.4",
        "tags": ["rapido", "barato"],
        "nulo": None,
    }
    resp = client.post(
        "/v1/llmrouter/feedback",
        json={"request_id": "req-3", "outcome": payload_outcome},
    )
    assert resp.status_code == 200
    assert spy.calls[0][1] == payload_outcome, "a redação não pode alterar dados não sensíveis"


def test_redact_nunca_lanca_em_tipo_inesperado() -> None:
    """A rota não pode devolver 500 por causa de um valor estranho no outcome."""
    from llmrouter.api.routes import _redact_outcome

    estranho = {"a": {"b": [1, None, True, {"c": "x@y.com"}]}, "d": 3.14}
    resultado = _redact_outcome(estranho)
    assert isinstance(resultado, dict)
    assert resultado["a"]["b"][0] == 1
    assert "@" not in str(resultado["a"]["b"][3]["c"])


def test_redact_outcome_e_idempotente() -> None:
    """Redigir duas vezes não pode degradar o marcador já aplicado."""
    from llmrouter.api.routes import _redact_outcome

    uma = _redact_outcome({"note": "falar com eduardo@vielitech.com.br"})
    duas = _redact_outcome(uma)
    assert uma == duas


def test_redact_respeita_nivel_none() -> None:
    """Com redaction desligada, o texto passa intacto (comportamento explícito)."""
    texto = "contato eduardo@vielitech.com.br"
    assert redact(texto, level=PromptRedactionLevel.NONE) == texto
