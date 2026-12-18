from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from llmrouter.benchmark_research import (
    BenchmarkResearcher,
    BenchmarkResearchReport,
    _canonical_model_name,
)
from llmrouter.benchmark_scheduler import BenchmarkRefreshScheduler
from llmrouter.config import Settings
from llmrouter.core.registry import ModelRegistry
from llmrouter.core.types import ChatResponse, ModelInfo, Provider, Tier, Usage
from llmrouter.providers.base import ProviderError
from llmrouter.runtime import build_app


class _FakeResearcher(BenchmarkResearcher):
    async def _ask_llm(self, prompt: str):  # type: ignore[no-untyped-def]
        assert "Source excerpts" in prompt
        return {
            "source_reviews": [
                {
                    "url": "https://example.test/card",
                    "assessment": "approved_candidate",
                    "reason": "Official model card with a table.",
                }
            ],
            "source_proposals": [
                {
                    "model": "ollama/candidate:cloud",
                    "url": "https://example.test/candidate",
                    "source_type": "official_model_card",
                    "reason": "Candidate source.",
                    "confidence": 0.8,
                }
            ],
            "model_proposals": [
                {
                    "name": "ollama/candidate:cloud",
                    "provider": "ollama",
                    "reason": "Published benchmarks found.",
                    "source_urls": ["https://example.test/candidate"],
                    "confidence": 0.8,
                }
            ],
        }, self.model


def test_researcher_writes_review_only_proposals(tmp_path) -> None:
    sources = tmp_path / "sources.yaml"
    catalog = tmp_path / "catalog.yaml"
    proposals = tmp_path / "proposals.json"
    sources.write_text(
        "sources:\n  - model: ollama/example:cloud\n    url: https://example.test/card\n"
    )
    catalog.write_text("schema_version: 1\nmodels: {}\n")
    researcher = _FakeResearcher(
        base_url="http://localhost:11434",
        model="research-model",
        proposal_path=str(proposals),
    )

    report = asyncio.run(
        researcher.research(
            sources,
            catalog,
            fetch_source=lambda _url: _async_value("<table>official benchmark evidence</table>"),
        )
    )

    saved = json.loads(proposals.read_text())
    assert report == BenchmarkResearchReport(1, 1, 1, proposals)
    assert saved["status"] == "pending_human_review"
    assert saved["source_proposals"][0]["model"] == "ollama/candidate:cloud"
    assert "non-authoritative" in saved["notice"]


def test_scheduler_runs_research_after_a_refresh(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, str]] = []

    class FakeResearcher:
        async def research(self, sources_path: str, catalog_path: str) -> BenchmarkResearchReport:
            calls.append((sources_path, catalog_path))
            return BenchmarkResearchReport(0, 0, 0, tmp_path / "proposals.json")

    monkeypatch.setattr(
        "llmrouter.benchmark_scheduler.refresh_benchmark_catalog",
        lambda *_args, **_kwargs: _refresh_report(tmp_path),
    )
    scheduler = BenchmarkRefreshScheduler(
        sources_path="sources.yaml",
        catalog_path="catalog.yaml",
        interval_seconds=1,
        researcher=FakeResearcher(),  # type: ignore[arg-type]
    )

    asyncio.run(scheduler.refresh_once())

    assert calls == [("sources.yaml", "catalog.yaml")]


def test_researcher_searches_uncovered_cloud_models_with_canonical_name(tmp_path) -> None:
    sources = tmp_path / "sources.yaml"
    catalog = tmp_path / "catalog.yaml"
    models = tmp_path / "models.yaml"
    proposals = tmp_path / "proposals.json"
    sources.write_text("sources: []\n")
    catalog.write_text("schema_version: 1\nmodels: {}\n")
    models.write_text("models:\n  - name: ollama/deepseek-v4-pro:cloud\n")
    researcher = _FakeResearcher(
        base_url="http://localhost:11434",
        model="research-model",
        proposal_path=str(proposals),
        models_path=str(models),
    )
    queries: list[str] = []

    async def search(query: str) -> list[dict[str, str]]:
        queries.append(query)
        return [
            {
                "url": "https://langdb.ai/app/models/deepseek-chat/",
                "title": "x",
                "snippet": "y",
            }
        ]

    asyncio.run(
        researcher.research(
            sources,
            catalog,
            fetch_source=lambda _url: _async_value(""),
            search_web=search,
        )
    )

    saved = json.loads(proposals.read_text())
    assert queries == ["deepseek v4 pro benchmark results"]
    assert saved["uncovered_models_checked"] == 1


def test_canonical_model_name_removes_cloud_provider_syntax() -> None:
    assert _canonical_model_name("ollama/deepseek-v4-pro:cloud") == "deepseek v4 pro"
    assert _canonical_model_name("ollama/deepseek-v4-flash:0731-cloud") == "deepseek v4 flash"


async def _async_value(value: str) -> str:
    return value


def _refresh_report(tmp_path):  # type: ignore[no-untyped-def]
    from llmrouter.benchmark_catalog import RefreshReport

    return RefreshReport(0, 0, False, tmp_path / "catalog.yaml")

@pytest.mark.asyncio
async def test_runtime_research_and_judge_use_provider_fallback(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    primary = ModelInfo("deepseek/primary", Provider.DEEPSEEK, Tier.T1, priority=1)
    fallback = ModelInfo(
        "zhipu/fallback", Provider.ZAI, Tier.T1, priority=2, cost_per_1k_input=1
    )
    primary_provider = AsyncMock()
    primary_provider.chat_completion.side_effect = ProviderError(
        "Insufficient Balance", status_code=402, provider="deepseek"
    )
    fallback_provider = AsyncMock()
    fallback_provider.chat_completion.side_effect = [
        ChatResponse(
            id="research",
            model="fallback",
            choices=[{"message": {"content": json.dumps({
                "source_reviews": [],
                "source_proposals": [],
                "model_proposals": [],
            })}}],
            usage=Usage(),
        ),
        ChatResponse(
            id="judge",
            model="fallback",
            choices=[{"message": {"content": '{"relevance": 5, "rationale": "ok"}'}}],
            usage=Usage(),
        ),
    ]
    monkeypatch.setattr(
        "llmrouter.runtime.build_registry",
        lambda *_args, **_kwargs: ModelRegistry((primary, fallback)),
    )
    monkeypatch.setattr(
        "llmrouter.runtime.build_providers",
        lambda *_args: {Provider.DEEPSEEK: primary_provider, Provider.ZAI: fallback_provider},
    )
    settings = Settings()
    settings.evaluator.use_router = True
    settings.semantic.enabled = False
    settings.semantic_cache.enabled = False
    settings.health.enabled = False
    settings.benchmarks.research_internet_search_enabled = False
    sources = tmp_path / "sources.yaml"
    catalog = tmp_path / "catalog.yaml"
    sources.write_text("sources: []\n")
    catalog.write_text("models: {}\n")
    app = build_app(settings)
    try:
        researcher = app.state.benchmark_scheduler.researcher
        report = await researcher.research(sources, catalog)
        assert json.loads(report.output_path.read_text())["research_model"] == "fallback"
        primary_provider.chat_completion.assert_awaited_once()
        quality = await app.state.feedback_loop._judge.evaluate(
            "Prompt from user@example.com", "Response to user@example.com", "primary"
        )
        assert quality.relevance == 5
        assert fallback_provider.chat_completion.await_count == 2
        request = fallback_provider.chat_completion.await_args.args[0]
        assert request.model is None
        assert "user@example.com" not in request.prompt_text
        assert "[EMAIL]" in request.prompt_text
    finally:
        await app.state.proxy.close()


@pytest.mark.asyncio
async def test_routed_research_batches_preserve_evidence_and_model_provenance(tmp_path) -> None:
    sources = tmp_path / "sources.yaml"
    catalog = tmp_path / "catalog.yaml"
    models = tmp_path / "models.yaml"
    proposals = tmp_path / "proposals.json"
    sources.write_text(json.dumps({"sources": [
        {"model": f"source-{n}", "url": f"https://example.test/{n}"} for n in range(3)
    ]}))
    catalog.write_text(json.dumps({"models": {
        f"source-{n}": {"benchmark_scores": {"score": n}} for n in range(3)
    }}))
    models.write_text(json.dumps({"models": [
        {"name": f"new-model-{n}"} for n in range(4)
    ]}))
    requests = []

    async def complete(request, timeout, validator):
        requests.append(request)
        name = f"model-{len(requests)}"
        response = ChatResponse(
            id=name,
            model=name,
            choices=[{"message": {"content": json.dumps({
                "source_reviews": [{"reason": name}],
                "source_proposals": [],
                "model_proposals": [],
            })}}],
            usage=Usage(),
        )
        validator(response)
        return response

    researcher = BenchmarkResearcher(
        proposal_path=str(proposals),
        models_path=str(models),
        completion=complete,
        internet_search_enabled=False,
    )
    report = await researcher.research(
        sources, catalog, fetch_source=lambda _url: _async_value("public evidence")
    )
    saved = json.loads(proposals.read_text())
    assert len(requests) == 4
    assert report.source_reviews == 4
    assert len(saved["research_models"]) == 4
    assert saved["source_excerpts_available"] == 3
    assert saved["uncovered_models_checked"] == 4
    for n in range(3):
        assert any(f"https://example.test/{n}" in r.prompt_text for r in requests)
    for n in range(4):
        assert any(f"new-model-{n}" in r.prompt_text for r in requests)
