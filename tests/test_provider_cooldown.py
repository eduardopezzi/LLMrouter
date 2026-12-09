"""Tests for provider cooldowns and client provider affinity."""

from __future__ import annotations

import asyncio
import socket
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from llmrouter.api.routes import create_app
from llmrouter.config import Settings
from llmrouter.core.cooldown import (
    CooldownScope,
    ProviderCooldownStore,
    is_quota_exhaustion_error,
    quota_reset_timestamp,
)
from llmrouter.core.proxy import ProviderProxy
from llmrouter.core.registry import ModelRegistry
from llmrouter.core.router import MultiModelRouter
from llmrouter.core.scorer import PromptScorer
from llmrouter.core.types import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    FinishReason,
    ModelInfo,
    Provider,
    RoutingDecision,
    RoutingStrategy,
    Tier,
    Usage,
)
from llmrouter.providers.base import BaseProvider, ProviderConnectionError, ProviderError
from llmrouter.providers.ollama_provider import OllamaProvider
from llmrouter.runtime import build_app

UTC = timezone.utc  # noqa: UP017 - keep Python 3.10 compatibility.


class StubProvider(BaseProvider):
    def __init__(self, name: str, *, error: ProviderError | None = None) -> None:
        super().__init__(name)
        self.error = error
        self.calls: list[str] = []
        self.requests: list[ChatRequest] = []

    async def chat_completion(self, request: ChatRequest, model: str) -> ChatResponse:
        self.calls.append(model)
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return ChatResponse(
            id="id",
            model=model,
            choices=[{"message": {"role": "assistant", "content": "ok"}}],
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            finish_reason=FinishReason.STOP,
        )

    async def stream_completion(self, request: ChatRequest, model: str):
        self.calls.append(model)
        if self.error is not None:
            raise self.error
        yield {"choices": [{"delta": {"content": "ok"}}]}


def _model(name: str, provider: Provider, tier: Tier = Tier.T3) -> ModelInfo:
    return ModelInfo(name=name, provider=provider, tier=tier)


def _request(*, client_ip: str = "10.0.0.1") -> ChatRequest:
    return ChatRequest(
        model=None,
        messages=[ChatMessage(role="user", content="review this code architecture")],
        extra={"_llmrouter_client_ip": client_ip, "_llmrouter_client_id": client_ip},
    )


def _decision(
    primary: ModelInfo,
    fallbacks: list[ModelInfo],
    *,
    probe_models: tuple[ModelInfo, ...] = (),
) -> RoutingDecision:
    return RoutingDecision(
        primary=primary,
        fallbacks=fallbacks,
        score=0.5,
        tier=primary.tier,
        reason="test",
        probe_models=probe_models,
    )


def test_detects_zai_usage_limit_error() -> None:
    exc = ProviderError(
        'zai returned HTTP 429: {"error":{"message":"Usage limit reached for 5 hour. '
        'Your limit will reset at 2026-07-08 07:41:15"}}',
        status_code=429,
        provider="zai",
    )

    assert is_quota_exhaustion_error(exc) is True


def test_detects_ollama_session_usage_limit_error() -> None:
    exc = ProviderError(
        "ollama returned HTTP 429: you have reached your session usage limit",
        status_code=429,
        provider="ollama",
    )

    assert is_quota_exhaustion_error(exc) is True


def test_parses_reset_timestamp_as_utc() -> None:
    reset = quota_reset_timestamp(
        "Usage limit reached. Your limit will reset at 2026-07-08 07:41:15",
        default_seconds=300,
    )

    expected = datetime(2026, 7, 8, 7, 41, 15, tzinfo=UTC).timestamp()
    assert reset == pytest.approx(expected, abs=1)


@pytest.mark.asyncio
async def test_proxy_records_quota_cooldown_and_uses_fallback() -> None:
    zai = _model("zhipu/glm-5.2", Provider.ZAI)
    ollama = _model("ollama/deepseek-v4-pro:cloud", Provider.OLLAMA)
    cooldowns = ProviderCooldownStore(default_seconds=3600)
    proxy = ProviderProxy(
        {
            Provider.ZAI: StubProvider(
                "zai",
                error=ProviderError(
                    "Usage limit reached for 5 hour",
                    status_code=429,
                    provider="zai",
                ),
            ),
            Provider.OLLAMA: StubProvider("ollama"),
        },
        provider_cooldowns=cooldowns,
    )

    response = await proxy.chat_completion(_request(), _decision(zai, [ollama]))

    assert response.model == ollama.provider_model_name
    assert cooldowns.provider_cooldown(Provider.ZAI) is not None
    assert Provider.ZAI not in proxy.providers


@pytest.mark.asyncio
async def test_router_skips_provider_in_cooldown() -> None:
    zai = _model("zhipu/glm-5.2", Provider.ZAI)
    ollama = _model("ollama/deepseek-v4-pro:cloud", Provider.OLLAMA)
    cooldowns = ProviderCooldownStore(default_seconds=3600)
    cooldowns.put_provider(Provider.ZAI, until=9999999999, reason="quota")
    router = MultiModelRouter(
        ModelRegistry(models=(zai, ollama)),
        PromptScorer(),
        RoutingStrategy.QUALITY,
        provider_cooldowns=cooldowns,
    )

    decision = await router.route(_request())

    assert decision.primary.provider == Provider.OLLAMA


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["connect", "connect_timeout", "cloud_auth"])
async def test_ollama_failure_uses_fallback_and_recovers(
    monkeypatch: pytest.MonkeyPatch, stream: bool, failure: str
) -> None:
    now = 1000.0
    monkeypatch.setattr("llmrouter.core.cooldown.time", SimpleNamespace(time=lambda: now))
    cloud = _model("ollama/glm:cloud", Provider.OLLAMA)
    sibling = _model("ollama/deepseek:cloud", Provider.OLLAMA)
    local = _model("ollama/local:latest", Provider.OLLAMA)
    fallback = _model("deepseek/fallback", Provider.DEEPSEEK)
    registry = ModelRegistry(models=(cloud, sibling, fallback))
    cooldowns = ProviderCooldownStore()
    router = MultiModelRouter(
        registry, PromptScorer(), provider_cost_order=["ollama", "deepseek"],
        provider_cooldowns=cooldowns, client_provider_affinity=False,
    )
    ollama_calls: list[str] = []
    recovered = False

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        ollama_calls.append(request.url.path)
        if not recovered:
            if failure == "connect":
                raise httpx.ConnectError("Connection refused", request=request)
            if failure == "connect_timeout":
                raise httpx.ConnectTimeout("Connection timed out", request=request)
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    ollama = OllamaProvider()
    ollama._client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))
    proxy = ProviderProxy(
        {Provider.OLLAMA: ollama, Provider.DEEPSEEK: StubProvider("deepseek")},
        provider_cooldowns=cooldowns,
    )
    app = create_app(registry=registry, router=router, proxy=proxy)
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
    }
    try:
        assert (await router.route(_request())).primary.provider == Provider.OLLAMA
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router.test"
        ) as client:
            first = await client.post("/v1/chat/completions", json=payload)
            assert first.status_code == 200
            assert '"error"' not in first.text
            if stream:
                assert '"content": "ok"' in first.text
                assert "data: [DONE]" in first.text
            else:
                assert first.json()["model"] == fallback.provider_model_name
            assert cooldowns.is_model_available(local) == (failure == "cloud_auth")
            assert not cooldowns.is_model_available(cloud)
            assert not cooldowns.is_model_available(sibling)

            second = await client.post("/v1/chat/completions", json=payload)
            assert second.status_code == 200
            assert len(ollama_calls) == 1

            now += 60
            recovered = True
            assert (await client.post("/v1/chat/completions", json=payload)).status_code == 200
            await proxy.wait_for_probes()
            assert len(ollama_calls) == 2
            assert (await router.route(_request())).primary.provider == Provider.OLLAMA
    finally:
        await proxy.close()


@pytest.mark.parametrize("stream", [False, True])
async def test_auto_schedules_recovery_when_all_models_are_blocked(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr("llmrouter.core.cooldown.time", SimpleNamespace(time=lambda: 1100.0))
    model = _model("ollama/local:latest", Provider.OLLAMA)
    registry = ModelRegistry(models=(model,))
    cooldowns = ProviderCooldownStore()
    cooldowns.record_error(model, ProviderConnectionError("Connection refused"), now=1000)
    router = MultiModelRouter(registry, PromptScorer(), provider_cooldowns=cooldowns)
    provider = StubProvider("ollama")
    proxy = ProviderProxy({Provider.OLLAMA: provider}, provider_cooldowns=cooldowns)
    app = create_app(registry=registry, router=router, proxy=proxy)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router.test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto", "stream": stream,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert response.status_code == 503
            await proxy.wait_for_probes()
            assert provider.calls == [model.provider_model_name]
            assert (await router.route(_request())).primary == model
    finally:
        await proxy.close()


def test_ollama_recovers_connectivity_before_cloud_authentication() -> None:
    cloud = _model("ollama/glm:cloud", Provider.OLLAMA)
    local = _model("ollama/local:latest", Provider.OLLAMA)
    cooldowns = ProviderCooldownStore()
    cooldowns.record_error(cloud, ProviderConnectionError("Connection refused"), now=1000)
    assert cooldowns.claim_due_probes([cloud], now=1060) == (cloud,)

    unauthorized = ProviderError("Unauthorized", status_code=401)
    entry = cooldowns.probe_failed(cloud, unauthorized, now=1060)

    assert entry is not None and entry.scope == CooldownScope.CLOUD
    assert cooldowns.is_model_available(local)
    assert not cooldowns.is_model_available(cloud)
    assert cooldowns.claim_due_probes([cloud, local], now=1120) == (cloud,)
    cooldowns.probe_failed(cloud, unauthorized, now=1120)
    assert cooldowns.claim_due_probes([cloud, local], now=1180) == (cloud,)


async def test_ollama_socket_refuses_connections_and_proxy_uses_fallback() -> None:
    ollama_model = _model("ollama/glm:cloud", Provider.OLLAMA)
    fallback_model = _model("deepseek/fallback", Provider.DEEPSEEK)
    cooldowns = ProviderCooldownStore()
    fallback = StubProvider("deepseek")

    # Release the loopback port to simulate the daemon having stopped.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        _, port = reservation.getsockname()

    ollama = OllamaProvider(base_url=f"http://127.0.0.1:{port}", timeout=1)
    ollama._client = httpx.AsyncClient(timeout=1, trust_env=False)
    errors: list[ProviderError] = []
    proxy = ProviderProxy(
        {Provider.OLLAMA: ollama, Provider.DEEPSEEK: fallback},
        provider_cooldowns=cooldowns,
        on_provider_error=lambda _model, error: errors.append(error),
    )
    try:
        response = await proxy.chat_completion(
            _request(), _decision(ollama_model, [fallback_model])
        )
        entry = cooldowns.provider_cooldown(Provider.OLLAMA)

        assert response.model == fallback_model.provider_model_name
        assert fallback.calls == [fallback_model.provider_model_name]
        assert len(errors) == 1 and isinstance(errors[0], ProviderConnectionError)
        assert errors[0].status_code == 503
        assert entry is not None
        assert entry.scope == CooldownScope.PROVIDER
    finally:
        await proxy.close()


async def test_concurrent_chat_requests_share_one_ollama_recovery_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1000.0
    monkeypatch.setattr("llmrouter.core.cooldown.time", SimpleNamespace(time=lambda: now))
    ollama_model = _model("ollama/glm:cloud", Provider.OLLAMA)
    fallback_model = _model("deepseek/fallback", Provider.DEEPSEEK)
    registry = ModelRegistry(models=(ollama_model, fallback_model))
    cooldowns = ProviderCooldownStore(ollama_failure_cooldown_seconds=17)
    cooldowns.record_error(ollama_model, ProviderConnectionError("Connection refused"), now=now)
    router = MultiModelRouter(registry, PromptScorer(), provider_cooldowns=cooldowns)
    probe_started = asyncio.Event()
    finish_probe = asyncio.Event()
    probe_requests: list[httpx.Request] = []

    async def ollama_handler(request: httpx.Request) -> httpx.Response:
        probe_requests.append(request)
        probe_started.set()
        await finish_probe.wait()
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    ollama = OllamaProvider()
    ollama._client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))
    proxy = ProviderProxy(
        {Provider.OLLAMA: ollama, Provider.DEEPSEEK: StubProvider("deepseek")},
        provider_cooldowns=cooldowns,
    )
    app = create_app(registry=registry, router=router, proxy=proxy)
    payload = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router.test"
        ) as client:
            now += 16
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 200
            assert response.json()["model"] == fallback_model.provider_model_name
            await asyncio.sleep(0)
            assert not probe_requests

            now += 1
            async with asyncio.timeout(3):
                responses = await asyncio.gather(
                    client.post("/v1/chat/completions", json=payload),
                    client.post("/v1/chat/completions", json={**payload, "stream": True}),
                    client.post("/v1/chat/completions", json=payload),
                )
                await probe_started.wait()
            assert len(probe_requests) == 1
            assert all(response.status_code == 200 for response in responses)
            assert responses[0].json()["model"] == fallback_model.provider_model_name
            assert "data: [DONE]" in responses[1].text
            assert responses[2].json()["model"] == fallback_model.provider_model_name
            assert not cooldowns.is_model_available(ollama_model)

            finish_probe.set()
            await asyncio.wait_for(proxy.wait_for_probes(), timeout=3)
            assert len(probe_requests) == 1
            assert cooldowns.is_model_available(ollama_model)
    finally:
        await proxy.close()


def test_failed_ollama_probe_restarts_configured_cooldown() -> None:
    model = _model("ollama/glm:cloud", Provider.OLLAMA)
    cooldowns = ProviderCooldownStore(ollama_failure_cooldown_seconds=17)
    error = ProviderConnectionError("Connection refused", status_code=503)
    cooldowns.record_error(model, error, now=1000)

    assert cooldowns.claim_due_probes([model], now=1017) == (model,)
    entry = cooldowns.probe_failed(model, error, now=1017)

    assert entry is not None
    assert entry.failures == 2
    assert not cooldowns.is_model_available(model)
    assert cooldowns.claim_due_probes([model], now=1033) == ()
    assert cooldowns.claim_due_probes([model], now=1034) == (model,)
    cooldowns.probe_succeeded(model)
    assert cooldowns.is_model_available(model)


@pytest.mark.parametrize(
    ("failed_host", "failed_name", "healthy_host", "healthy_name"),
    [
        ("gpu.test", "local:latest", "ollama.test", "glm:cloud"),
        ("ollama.test", "glm-cloud", "gpu.test", "local:latest"),
    ],
)
async def test_runtime_uses_healthy_ollama_endpoint_when_other_endpoint_is_down(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    failed_host: str,
    failed_name: str,
    healthy_host: str,
    healthy_name: str,
) -> None:
    failed = _model(f"ollama/{failed_name}", Provider.OLLAMA)
    healthy = _model(f"ollama/{healthy_name}", Provider.OLLAMA)
    registry = ModelRegistry(models=(failed, healthy))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("llmrouter.runtime.build_registry", lambda *args, **kwargs: registry)
    settings = Settings(_env_file=None)
    settings.evaluator.enabled = False
    settings.providers.ollama.base_url = "http://ollama.test"
    settings.providers.ollama.local_base_url = "http://gpu.test"
    app = build_app(settings)
    proxy = app.state.proxy
    ollama = proxy._providers[Provider.OLLAMA]
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.host)
        if request.url.host == failed_host:
            raise httpx.ConnectError("Connection refused", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    ollama._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        request = ChatRequest(model=failed.name, messages=_request().messages)
        decision = await app.state.router.route(request)
        response = await proxy.chat_completion(request, decision)

        assert response.model == healthy.provider_model_name
        assert attempts == [failed_host, healthy_host]
        next_decision = await app.state.router.route(_request())
        assert next_decision.primary == healthy
        assert failed not in next_decision.fallbacks
    finally:
        await proxy.close()


def test_client_provider_affinity_can_choose_different_providers() -> None:
    providers_seen: set[Provider] = set()
    models = [
        _model("zhipu/glm-5.2", Provider.ZAI),
        _model("ollama/deepseek-v4-pro:cloud", Provider.OLLAMA),
        _model("deepseek/deepseek-chat", Provider.DEEPSEEK),
    ]
    router = MultiModelRouter(
        ModelRegistry(models=tuple(models)),
        PromptScorer(),
        RoutingStrategy.QUALITY,
        client_provider_affinity=True,
    )

    for index in range(30):
        ordered = router._apply_client_provider_affinity(
            models,
            _request(client_ip=f"10.0.0.{index}"),
            constraints=type("Constraints", (), {"preferred_provider": None})(),
        )
        providers_seen.add(ordered[0].provider)

    assert len(providers_seen) >= 2
