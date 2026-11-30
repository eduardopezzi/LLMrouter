"""CLI panel for routing configuration and local statistics."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import termios
import time
import tty
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from llmrouter.core.benchmark_scorer import _normalize_benchmark_value, score_model
from llmrouter.core.registry import ModelRegistry, load_model_registry
from llmrouter.core.types import ChatMessage, ChatRequest, ModelInfo, Provider, RoutingStrategy
from llmrouter.utils import resolve_api_key

if TYPE_CHECKING:
    from llmrouter.config import Settings
    from llmrouter.core.health import ModelHealthTracker
    from llmrouter.providers.base import BaseProvider

logger = logging.getLogger(__name__)

ROUTING_STRATEGY_ENV = "LLMROUTER_ROUTING__STRATEGY"
FALLBACK_COUNT_ENV = "LLMROUTER_ROUTING__FALLBACK_COUNT"
PROVIDER_COST_ORDER_ENV = "LLMROUTER_ROUTING__PROVIDER_COST_ORDER"
DEBUG_ENV = "LLMROUTER_DEBUG"
LOG_LEVEL_ENV = "LLMROUTER_LOG_LEVEL"
DEFAULT_LOG_PATH = "logs/llmrouter.log"


@dataclass(frozen=True)
class RoutingPanelConfig:
    """Current routing configuration shown by the CLI panel."""

    strategy: str
    fallback_count: int
    provider_cost_order: tuple[str, ...]


@dataclass(frozen=True)
class ModelPriority:
    """Display row for catalog priority ordering."""

    rank: int
    priority: int
    name: str
    provider: str
    tier: str
    roles: tuple[str, ...]
    rollout_percentage: float
    enabled: bool = True


@dataclass
class _ModelBlock:
    name: str
    priority: int
    name_line_index: int
    priority_line_index: int | None
    enabled_line_index: int | None
    rollout_line_index: int | None
    enabled: bool = True
    rollout_percentage: float = 100.0


@dataclass(frozen=True)
class _RankerModel:
    display_name: str
    provider: Provider
    provider_model_name: str


def routing_panel_config(settings: Settings) -> RoutingPanelConfig:
    """Build display-friendly routing settings."""
    return RoutingPanelConfig(
        strategy=settings.routing.strategy.value,
        fallback_count=settings.routing.fallback_count,
        provider_cost_order=tuple(settings.routing.provider_cost_order),
    )


def set_routing_strategy(env_path: str | Path, strategy: str) -> None:
    """Persist routing strategy in the .env file."""
    parsed_strategy = RoutingStrategy(strategy)
    update_env_file(env_path, {ROUTING_STRATEGY_ENV: parsed_strategy.value})


def set_fallback_count(env_path: str | Path, fallback_count: int) -> None:
    """Persist fallback count in the .env file."""
    if fallback_count < 0:
        raise ValueError("fallback count must be zero or greater")
    update_env_file(env_path, {FALLBACK_COUNT_ENV: str(fallback_count)})


def set_provider_cost_order(env_path: str | Path, providers: list[str]) -> None:
    """Persist provider cost tie-break order in the .env file."""
    normalized = _normalize_provider_order(providers)
    update_env_file(env_path, {PROVIDER_COST_ORDER_ENV: json.dumps(normalized)})


def model_priorities(
    registry: ModelRegistry, *, limit: int | None = 10
) -> list[ModelPriority]:
    """Return models ordered by catalog priority."""
    ordered = sorted(registry.all(), key=lambda model: (model.priority, model.name))
    selected = ordered if limit is None else ordered[: max(limit, 0)]
    rows: list[ModelPriority] = []
    for rank, model in enumerate(selected, 1):
        rows.append(
            ModelPriority(
                rank=rank,
                priority=model.priority,
                name=model.name,
                provider=model.provider.value,
                tier=f"T{model.tier.value}",
                roles=tuple(sorted(model.capabilities)),
                rollout_percentage=model.rollout_percentage,
                enabled=model.enabled,
            )
        )
    return rows


def render_model_priorities(
    registry: ModelRegistry, *, limit: int | None = 10
) -> str:
    """Render the highest-priority models in the catalog."""
    rows = model_priorities(registry, limit=limit)
    title = (
        f"All {len(rows)} model priorities"
        if limit is None
        else f"Top {len(rows)} model priorities"
    )
    lines = [title]
    if not rows:
        lines.append("  (catalog is empty)")
        return "\n".join(lines)
    if limit is None:
        providers = Counter(model.provider.value for model in registry.all())
        provider_summary = ", ".join(
            f"{provider}={count}" for provider, count in sorted(providers.items())
        )
        lines.append(f"  Catalog providers: {provider_summary}")
    for row in rows:
        roles = ", ".join(row.roles) if row.roles else "-"
        lines.append(
            f"  {row.rank:>2}. priority={row.priority:<3} {row.name} "
            f"provider={row.provider} tier={row.tier} rollout={row.rollout_percentage:g}% "
            f"roles={roles}"
            + (" status=disabled" if not row.enabled else "")
        )
    return "\n".join(lines)


def render_benchmark_leaderboards(registry: ModelRegistry, *, limit: int = 3) -> str:
    """Render the highest-scoring configured models for every benchmark.

    Scores are normalized only for ordering; the output retains the published
    raw value so users can compare it with the source catalog.
    """
    top_n = max(limit, 1)
    entries: dict[str, list[tuple[ModelInfo, float, float]]] = {}
    for model in registry.all():
        for benchmark, raw_score in model.benchmark_scores:
            normalized = _normalize_benchmark_value(benchmark, raw_score)
            entries.setdefault(benchmark, []).append((model, raw_score, normalized))

    if not entries:
        return "Benchmark leaders: no published scores loaded."

    scored_models = {model.name for models in entries.values() for model, _, _ in models}
    total_models = len(registry.all())
    lines = [
        f"Benchmark leaders (top {top_n} by normalized score)",
        f"Coverage: {len(scored_models)}/{total_models} configured model(s) have published scores.",
    ]
    for benchmark in sorted(entries, key=str.casefold):
        candidates = entries[benchmark]
        ranked = sorted(
            candidates,
            key=lambda entry: (-entry[2], entry[0].priority, entry[0].name),
        )[:top_n]
        if len(candidates) < 2:
            lines.append(f"\n{benchmark} — insufficient coverage: 1 candidate")
        else:
            lines.append(
                f"\n{benchmark} — {len(candidates)} candidates, showing top {len(ranked)}"
            )
        for rank, (model, raw_score, normalized) in enumerate(ranked, 1):
            lines.append(f"  {rank}. {model.name} — raw={raw_score:g}, normalized={normalized:.3f}")
    return "\n".join(lines)


def promote_model_priority(
    models_file: str | Path,
    model_name: str,
    *,
    include_disabled: bool = False,
) -> None:
    """Move a model to priority 1 and shift the remaining catalog priorities down."""
    path = Path(models_file)
    blocks = _model_blocks(path, include_disabled=include_disabled)
    if not blocks:
        raise ValueError("models file does not contain model entries")
    if model_name not in {block.name for block in blocks}:
        raise ValueError(f"model not found in catalog: {model_name}")

    ordered = sorted(blocks, key=lambda block: (block.priority, block.name))
    promoted = next(block for block in ordered if block.name == model_name)
    reordered = [promoted] + [block for block in ordered if block.name != model_name]
    new_priorities = {block.name: index for index, block in enumerate(reordered, 1)}

    lines = path.read_text(encoding="utf-8").splitlines()
    for block in blocks:
        priority = new_priorities[block.name]
        if block.priority_line_index is None:
            name_line = lines[block.name_line_index]
            indent = _line_indent(name_line)
            lines.insert(block.name_line_index + 1, f"{indent}  priority: {priority}")
            for other in blocks:
                if other.name_line_index > block.name_line_index:
                    other.name_line_index += 1
                if (
                    other.priority_line_index is not None
                    and other.priority_line_index > block.name_line_index
                ):
                    other.priority_line_index += 1
            continue
        current = lines[block.priority_line_index]
        indent = _line_indent(current)
        lines[block.priority_line_index] = f"{indent}priority: {priority}"

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def set_model_priority_order(
    models_file: str | Path,
    ordered_model_names: list[str],
    *,
    include_disabled: bool = False,
) -> None:
    """Apply a complete priority order to the catalog."""
    path = Path(models_file)
    blocks = _model_blocks(path, include_disabled=include_disabled)
    if not blocks:
        raise ValueError("models file does not contain model entries")

    catalog_names = [block.name for block in blocks]
    _validate_model_order(ordered_model_names, catalog_names)
    new_priorities = {name: index for index, name in enumerate(ordered_model_names, 1)}

    lines = path.read_text(encoding="utf-8").splitlines()
    for block in blocks:
        priority = new_priorities[block.name]
        if block.priority_line_index is None:
            name_line = lines[block.name_line_index]
            indent = _line_indent(name_line)
            lines.insert(block.name_line_index + 1, f"{indent}  priority: {priority}")
            for other in blocks:
                if other.name_line_index > block.name_line_index:
                    other.name_line_index += 1
                if (
                    other.priority_line_index is not None
                    and other.priority_line_index > block.name_line_index
                ):
                    other.priority_line_index += 1
            continue
        current = lines[block.priority_line_index]
        indent = _line_indent(current)
        lines[block.priority_line_index] = f"{indent}priority: {priority}"

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def reset_model_priorities_to_catalog_order(
    models_file: str | Path,
    *,
    include_disabled: bool = False,
) -> None:
    """Reset priorities to the original model order in the YAML catalog."""
    blocks = _model_blocks(Path(models_file), include_disabled=include_disabled)
    if not blocks:
        raise ValueError("models file does not contain model entries")
    set_model_priority_order(
        models_file,
        [block.name for block in blocks],
        include_disabled=include_disabled,
    )


def demote_model_priority(
    models_file: str | Path,
    model_name: str,
    *,
    include_disabled: bool = False,
) -> bool:
    """Move a model to the lowest catalog priority.

    Returns ``True`` when the model was found and rewritten, or ``False`` when
    it was already the lowest-priority model.
    """
    blocks = _model_blocks(Path(models_file), include_disabled=include_disabled)
    if not blocks:
        raise ValueError("models file does not contain model entries")
    if model_name not in {block.name for block in blocks}:
        raise ValueError(f"model not found in catalog: {model_name}")

    ordered = sorted(blocks, key=lambda block: (block.priority, block.name))
    if ordered[-1].name == model_name:
        return False
    reordered = [block.name for block in ordered if block.name != model_name] + [model_name]
    set_model_priority_order(models_file, reordered, include_disabled=include_disabled)
    return True


def set_model_enabled(models_file: str | Path, model_name: str, enabled: bool) -> None:
    """Enable or disable one catalog model while preserving YAML formatting."""
    path = Path(models_file)
    blocks = _model_blocks(path, include_disabled=True)
    target = next((block for block in blocks if block.name == model_name), None)
    if target is None:
        raise ValueError(f"model not found in catalog: {model_name}")

    lines = path.read_text(encoding="utf-8").splitlines()
    value = "true" if enabled else "false"
    if target.enabled_line_index is not None:
        current = lines[target.enabled_line_index]
        lines[target.enabled_line_index] = f"{_line_indent(current)}enabled: {value}"
    else:
        name_line = lines[target.name_line_index]
        lines.insert(
            target.name_line_index + 1,
            f"{_line_indent(name_line)}  enabled: {value}",
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def set_model_reasoning_modes(
    models_file: str | Path, selections: dict[str, str | None],
) -> None:
    """Save selected reasoning defaults while preserving the catalog layout."""
    path = Path(models_file)
    registry = load_model_registry(path, include_disabled=True)
    blocks = _model_blocks(path, include_disabled=True)
    lines = path.read_text(encoding="utf-8").splitlines()
    for index in reversed(range(len(blocks))):
        block = blocks[index]
        if block.name not in selections:
            continue
        mode = selections[block.name]
        model = registry.get(block.name)
        if model is None or (mode is not None and mode not in model.reasoning_modes):
            raise ValueError(f"{block.name}: invalid reasoning mode {mode!r}")
        start = block.name_line_index + 1
        end = blocks[index + 1].name_line_index if index + 1 < len(blocks) else len(lines)
        indent = _line_indent(lines[start - 1]) + "  "
        for line_index in range(end - 1, start - 1, -1):
            if lines[line_index].startswith(f"{indent}reasoning_mode:"):
                del lines[line_index]
        if mode is not None:
            lines.insert(start, f"{indent}reasoning_mode: {json.dumps(mode)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def request_llm_model_priority_order(
    settings: Settings,
    registry: ModelRegistry,
    *,
    llm_model: str | None = None,
    ranker_model: _RankerModel | None = None,
) -> list[str]:
    """Ask the evaluator LLM for a complete model priority order.

    If the LLM returns an invalid JSON, retry once with a stricter reminder.
    If the second attempt also fails, fall back to a deterministic benchmark
    ranking instead of leaving the catalog unchanged.
    """
    models = registry.all()
    if not models:
        raise ValueError("models file does not contain model entries")
    if ranker_model is None:
        ranker_model = _RankerModel(
            display_name=llm_model or settings.evaluator.ollama.model,
            provider=Provider.OLLAMA,
            provider_model_name=llm_model or settings.evaluator.ollama.model,
        )

    provider = _build_ranker_provider(settings, ranker_model.provider)
    base_prompt = _build_llm_priority_prompt(
        models,
        strategy=settings.routing.strategy.value,
        provider_cost_order=settings.routing.provider_cost_order,
    )

    for attempt in range(2):
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You rank LLM router model catalogs. Return only strict JSON, "
                    "with no markdown or commentary."
                ),
            ),
            ChatMessage(
                role="user",
                content=(base_prompt if attempt == 0 else _json_reminder_prompt(base_prompt)),
            ),
        ]
        try:
            response = await provider.chat_completion(
                ChatRequest(
                    model=ranker_model.provider_model_name,
                    messages=messages,
                    temperature=settings.evaluator.ollama.temperature,
                    max_tokens=4096,
                    extra={"response_format": {"type": "json_object"}},
                ),
                ranker_model.provider_model_name,
            )
            content = _response_text(response.choices)
            if settings.debug:
                logger.debug(
                    "LLM priority response (attempt %d, model=%s): %s",
                    attempt + 1,
                    ranker_model.provider_model_name,
                    content[:2000],
                )
            ordered_names = _parse_llm_priority_order(content)
            _validate_model_order(ordered_names, [model.name for model in models])
            return ordered_names
        except ValueError:
            if attempt == 0:
                logger.warning(
                    "LLM priority response was invalid JSON on first attempt; retrying once."
                )
                continue
            raise
    # Defensive fallback: should not be reachable because the loop re-raises.
    return [model.name for model in models]


def _json_reminder_prompt(base_prompt: str) -> str:
    return (
        base_prompt
        + "\n\nIMPORTANT: Your previous response could not be parsed as JSON. "
        "Return ONLY a single JSON object in this exact format, with no additional text, "
        "markdown, code fences, or commentary:\n"
        '{"models":["exact model name 1","exact model name 2",...]}'
    )


def update_env_file(env_path: str | Path, updates: dict[str, str]) -> None:
    """Update or append keys in a .env file while preserving unrelated lines."""
    path = Path(env_path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    seen: set[str] = set()
    updated_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            updated_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in updates:
            updated_lines.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            updated_lines.append(line)

    for key, value in updates.items():
        if key not in seen:
            updated_lines.append(f"{key}={value}")

    path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def catalog_stats(registry: ModelRegistry) -> dict[str, object]:
    """Return model catalog statistics."""
    models = registry.all()
    provider_counts = Counter(model.provider.value for model in models)
    tier_counts = Counter(f"T{model.tier.value}" for model in models)
    role_counts = Counter(role for model in models for role in model.capabilities)
    return {
        "models": len(models),
        "providers": dict(sorted(provider_counts.items())),
        "tiers": dict(sorted(tier_counts.items())),
        "roles": dict(sorted(role_counts.items())),
    }


async def model_health(tracker: ModelHealthTracker | None) -> list[dict[str, object]]:
    """Return aggregated health metrics for all models in the current window."""
    if tracker is None:
        return []
    return [h.to_dict() for h in await tracker.list_health()]


def render_model_health(
    tracker: ModelHealthTracker | None,
    registry: ModelRegistry | None = None,
) -> str:
    """Render model health metrics for the CLI panel."""
    if tracker is None:
        return "Model health: unavailable (tracker not configured)"
    rows = asyncio.run(model_health(tracker))
    if not rows:
        if registry is not None:
            stats = catalog_stats(registry)
            providers = ", ".join(
                f"{provider}={count}" for provider, count in stats["providers"].items()
            )
            return "\n".join(
                [
                    f"Model health (window={tracker.window_minutes}m): no traffic recorded",
                    f"  Configured catalog: {stats['models']} models ({providers})",
                    "  Metrics appear after the first routed request in this window.",
                ]
            )
        return f"Model health (window={tracker.window_minutes}m): no data yet"
    lines = [f"Model health (window={tracker.window_minutes}m)"]
    for row in rows:
        lines.append(
            f"  {row['model']}: requests={row['request_count']} "
            f"p50={row['p50_ms']:.0f}ms p95={row['p95_ms']:.0f}ms "
            f"err={row['error_rate']:.1%} "
            f"quality={row['avg_quality']:.2f} "
            f"cost={row['avg_cost_usd']:.6f}"
        )
    return "\n".join(lines)


def observation_stats(db_path: str | Path) -> dict[str, object]:
    """Return persisted routing observation statistics."""
    path = Path(db_path)
    if not path.exists():
        return {"database": str(path), "observations": 0, "reviews": 0}

    with sqlite3.connect(path) as db:
        if not _table_exists(db, "observations"):
            return {"database": str(path), "observations": 0, "reviews": 0}
        observations = int(db.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
        reviews = (
            int(db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
            if _table_exists(db, "reviews")
            else 0
        )
        row = db.execute(
            """
            SELECT
                COALESCE(AVG(latency_ms), 0),
                COALESCE(SUM(cost_usd), 0),
                COALESCE(SUM(prompt_tokens), 0),
                COALESCE(SUM(completion_tokens), 0)
            FROM observations
            """
        ).fetchone()
        model_rows = db.execute(
            """
            SELECT chosen_model, COUNT(*), COALESCE(AVG(latency_ms), 0)
            FROM observations
            GROUP BY chosen_model
            ORDER BY COUNT(*) DESC, chosen_model ASC
            LIMIT 5
            """
        ).fetchall()

    return {
        "database": str(path),
        "observations": observations,
        "reviews": reviews,
        "avg_latency_ms": round(float(row[0]), 2),
        "total_cost_usd": round(float(row[1]), 6),
        "prompt_tokens": int(row[2]),
        "completion_tokens": int(row[3]),
        "top_models": [
            {"model": str(model), "requests": int(count), "avg_latency_ms": round(float(avg), 2)}
            for model, count, avg in model_rows
        ],
    }


def usage_report(
    db_path: str | Path,
    *,
    hours: int = 6,
    now: datetime | None = None,
) -> dict[str, object]:
    """Aggregate model usage and routing telemetry for the recent time window.

    The report intentionally reads the persisted observation store instead of
    process-local counters, so it remains useful after a service restart.
    Older observations without the newer metadata are grouped under
    ``unknown`` rather than being discarded.
    """
    if hours <= 0:
        raise ValueError("hours must be positive")
    path = Path(db_path)
    empty = {
        "database": str(path),
        "window_hours": hours,
        "requests": 0,
        "total_cost_usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "avg_latency_ms": 0.0,
        "models": [],
        "strategies": {},
        "tiers": {},
        "rag": {
            "requests": 0,
            "usage_rate_pct": 0.0,
            "context_tokens": 0,
            "collections": {},
        },
        "memory": {"requests": 0, "usage_rate_pct": 0.0},
    }
    if not path.exists():
        return empty

    reference = now or datetime.now(timezone.utc)  # noqa: UP017 (Python 3.10 support)
    cutoff = (reference - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    try:
        with sqlite3.connect(path) as db:
            if not _table_exists(db, "observations"):
                return empty
            rows = db.execute(
                """
                SELECT chosen_model, latency_ms, cost_usd, prompt_tokens,
                       completion_tokens, scorer_score, scorer_tier, metadata_json
                FROM observations
                WHERE created_at >= ?
                ORDER BY created_at ASC, id ASC
                """,
                (cutoff,),
            ).fetchall()
    except sqlite3.Error:
        logger.exception("Unable to read usage report database: %s", path)
        return empty

    model_data: dict[str, dict[str, float | int]] = {}
    strategies: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    rag_requests = 0
    rag_context_tokens = 0
    rag_collections: Counter[str] = Counter()
    memory_requests = 0
    total_cost = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    latency_total = 0.0

    for row in rows:
        model = str(row[0])
        latency = float(row[1] or 0.0)
        cost = float(row[2] or 0.0)
        prompt_count = int(row[3] or 0)
        completion_count = int(row[4] or 0)
        metadata = _usage_metadata(row[7])
        model_row = model_data.setdefault(
            model,
            {
                "requests": 0,
                "total_tokens": 0,
                "avg_latency_ms": 0.0,
                "cost_usd": 0.0,
                "avg_score": 0.0,
            },
        )
        model_row["requests"] = int(model_row["requests"]) + 1
        model_row["total_tokens"] = (
            int(model_row["total_tokens"]) + prompt_count + completion_count
        )
        model_row["avg_latency_ms"] = float(model_row["avg_latency_ms"]) + latency
        model_row["cost_usd"] = float(model_row["cost_usd"]) + cost
        score = row[5]
        if score is not None:
            model_row["avg_score"] = float(model_row["avg_score"]) + float(score)
        strategy = str(metadata.get("routing_strategy") or "unknown")
        strategies[strategy] += 1
        tier = row[6]
        tiers[f"T{tier}" if tier is not None else "unknown"] += 1
        if _metadata_bool(metadata, "rag_used"):
            rag_requests += 1
            rag_context_tokens += _metadata_int(metadata, "rag_context_tokens")
            collection = str(metadata.get("rag_collection") or "unknown")
            rag_collections[collection] += 1
        if _metadata_bool(metadata, "memory_used") or bool(metadata.get("memory_ids")):
            memory_requests += 1
        total_cost += cost
        prompt_tokens += prompt_count
        completion_tokens += completion_count
        latency_total += latency

    request_count = len(rows)
    for row in model_data.values():
        row["avg_latency_ms"] = round(
            float(row["avg_latency_ms"]) / max(int(row["requests"]), 1),
            2,
        )
        row["cost_usd"] = round(float(row["cost_usd"]), 6)
        row["avg_score"] = round(float(row["avg_score"]) / max(int(row["requests"]), 1), 4)

    return {
        "database": str(path),
        "window_hours": hours,
        "since": cutoff,
        "requests": request_count,
        "total_cost_usd": round(total_cost, 6),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "avg_latency_ms": round(latency_total / max(request_count, 1), 2),
        "models": [
            {"model": model, **model_data[model]}
            for model in sorted(
                model_data,
                key=lambda name: (-int(model_data[name]["requests"]), name),
            )
        ],
        "strategies": dict(sorted(strategies.items())),
        "tiers": dict(sorted(tiers.items())),
        "rag": {
            "requests": rag_requests,
            "usage_rate_pct": round(rag_requests / max(request_count, 1) * 100, 2),
            "context_tokens": rag_context_tokens,
            "collections": dict(sorted(rag_collections.items())),
        },
        "memory": {
            "requests": memory_requests,
            "usage_rate_pct": round(memory_requests / max(request_count, 1) * 100, 2),
        },
    }


def render_usage_report(db_path: str | Path, *, hours: int = 6) -> str:
    """Render the recent usage report for the interactive panel."""
    return format_usage_report(usage_report(db_path, hours=hours), hours=hours)


def format_usage_report(report: dict[str, object], *, hours: int = 6) -> str:
    """Format an already loaded usage report."""
    lines = [
        f"LLMrouter usage report (last {hours}h)",
        f"  database: {report['database']}",
        f"  requests: {report['requests']}",
        f"  avg_latency_ms: {report['avg_latency_ms']}",
        f"  total_cost_usd: {report['total_cost_usd']}",
        f"  tokens: {report['prompt_tokens']} prompt, {report['completion_tokens']} completion",
        "  strategies: " + _format_mapping(report["strategies"]),
        "  tiers: " + _format_mapping(report["tiers"]),
        "  models:",
    ]
    models = report["models"]
    if isinstance(models, list) and models:
        for item in models:
            lines.append(
                f"    - {item['model']}: requests={item['requests']} "
                f"avg={item['avg_latency_ms']}ms score={item['avg_score']:.4f} "
                f"cost=${item['cost_usd']:.6f}"
            )
    else:
        lines.append("    - none")
    rag = report["rag"]
    memory = report["memory"]
    lines.extend(
        [
            f"  RAG: {rag['requests']} requests ({rag['usage_rate_pct']:.2f}%), "
            f"context_tokens={rag['context_tokens']}, "
            f"collections={_format_mapping(rag['collections'])}",
            f"  memory: {memory['requests']} requests ({memory['usage_rate_pct']:.2f}%)",
        ]
    )
    return "\n".join(lines)


def render_panel_summary(settings: Settings, registry: ModelRegistry) -> str:
    """Render current routing configuration and stats."""
    routing = routing_panel_config(settings)
    catalog = catalog_stats(registry)
    observations = observation_stats(settings.evaluator.db_path)
    lines = [
        "LLMrouter CLI Panel",
        "",
        "Routing",
        f"  strategy: {routing.strategy}",
        f"  fallback_count: {routing.fallback_count}",
        f"  provider_cost_order: {', '.join(routing.provider_cost_order)}",
        "",
        "Catalog",
        f"  models: {catalog['models']}",
        f"  providers: {_format_mapping(catalog['providers'])}",
        f"  tiers: {_format_mapping(catalog['tiers'])}",
        "",
        "Observations",
        f"  database: {observations['database']}",
        f"  observations: {observations['observations']}",
        f"  reviews: {observations['reviews']}",
    ]
    if observations.get("observations"):
        lines.extend(
            [
                f"  avg_latency_ms: {observations['avg_latency_ms']}",
                f"  total_cost_usd: {observations['total_cost_usd']}",
                f"  tokens: {observations['prompt_tokens']} prompt, "
                f"{observations['completion_tokens']} completion",
            ]
        )
        top_models = observations.get("top_models", [])
        if isinstance(top_models, list) and top_models:
            lines.append("  top_models:")
            for item in top_models:
                if isinstance(item, dict):
                    lines.append(
                        f"    - {item['model']}: {item['requests']} requests, "
                        f"{item['avg_latency_ms']}ms avg"
                    )
    return "\n".join(lines)


def run_interactive_panel(
    settings: Settings,
    registry: ModelRegistry,
    *,
    env_path: str | Path = ".env",
    health_tracker: ModelHealthTracker | None = None,
) -> None:
    """Run an interactive terminal panel with grouped submenus.

    The previous flat 12-option list is reorganised into three context-aware
    submenus -- Routing, Models, and Logs & Stats -- reducing the top-level
    surface to 4 entries plus exit.
    """
    while True:
        print()
        print(render_panel_summary(settings, registry))
        print()
        print("1. Routing ............ strategy, fallback, cost order, rollout")
        print("2. Models ............. priorities, promote, health, benchmarks")
        print("3. Logs & Stats ....... logs, 6h usage report, refresh, debug")
        print("4. Show full settings . dump all configuration values")
        print("0. Exit")
        try:
            choice = input("Select an option: ").strip()
        except EOFError:
            return

        if choice == "1":
            settings, registry = _routing_submenu(
                settings, registry, env_path=env_path
            )
        elif choice == "2":
            registry = _models_submenu(
                settings, registry, health_tracker=health_tracker
            )
        elif choice == "3":
            settings = _logs_submenu(settings, registry, env_path=env_path)
        elif choice == "4":
            print()
            print(render_current_settings(settings, registry))
            _pause_for_enter()
        elif choice in {"", "r"}:
            continue
        elif choice == "0":
            return
        else:
            print("Invalid option")


# ---------------------------------------------------------------------------
# Submenus
# ---------------------------------------------------------------------------

_ROUTING_BANNER = "=== Routing ==="
_MODELS_BANNER = "=== Models ==="
_LOGS_BANNER = "=== Logs & Stats ==="


def _routing_submenu(
    settings: Settings,
    registry: ModelRegistry,
    *,
    env_path: str | Path,
) -> tuple[Settings, ModelRegistry]:
    """Submenu for strategy, fallback count, cost order and rollout %."""
    while True:
        routing = routing_panel_config(settings)
        print()
        print(_ROUTING_BANNER)
        print(f"  a) Strategy ........... {routing.strategy}")
        print(f"  b) Fallback count ..... {routing.fallback_count}")
        print(f"  c) Provider cost order  {', '.join(routing.provider_cost_order)}")
        print("  d) Rollout % .......... per model")
        print()
        print("  0. Back")
        try:
            choice = input("Select an option: ").strip().lower()
        except EOFError:
            return settings, registry

        if choice in {"a", "1"}:
            _prompt_routing_strategy(env_path, settings)
            settings = _reload(settings)
        elif choice in {"b", "2"}:
            _prompt_fallback_count(env_path, settings)
            settings = _reload(settings)
        elif choice in {"c", "3"}:
            _prompt_provider_cost_order(env_path, settings, registry)
            settings = _reload(settings)
        elif choice in {"d", "4"}:
            _prompt_rollout_percentage(settings.models_file, registry)
            registry = _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
            )
        elif choice in {"0", ""}:
            return settings, registry
        else:
            print("Invalid option")


def _models_submenu(
    settings: Settings,
    registry: ModelRegistry,
    *,
    health_tracker: ModelHealthTracker | None,
) -> ModelRegistry:
    """Submenu for priorities, promotion, health and benchmark leaders."""
    catalog = catalog_stats(registry)
    while True:
        print()
        print(_MODELS_BANNER)
        print(f"  ({catalog['models']} models in catalog)")
        print("  a) Show priorities ..... all catalog providers")
        print("  b) Promote model ....... promote / reset / LLM reorder")
        print("  c) Health .............. per-model metrics")
        print("  d) Top 3 per benchmark . leaderboard")
        print("  e) Update model catalog . fetch official provider inventories")
        print()
        print("  0. Back")
        try:
            choice = input("Select an option: ").strip().lower()
        except EOFError:
            return registry

        if choice in {"a", "1"}:
            print()
            print(render_model_priorities(registry, limit=None))
            _pause_for_enter()
        elif choice in {"b", "2"}:
            registry = _prompt_model_priority_panel(settings, registry)
        elif choice in {"c", "3"}:
            print()
            print(render_model_health(health_tracker, registry))
            _pause_for_enter()
        elif choice in {"d", "4"}:
            print()
            print(render_benchmark_leaderboards(registry))
            _pause_for_enter()
        elif choice in {"e", "5"}:
            from llmrouter.provider_catalog import refresh_provider_catalog

            print()
            print("Checking official provider model sources...")
            try:
                report = refresh_provider_catalog(
                    settings.benchmarks.provider_sources_path,
                    settings.models_file,
                    settings.benchmarks.provider_snapshot_path,
                    settings.benchmarks.provider_report_path,
                    strategy=settings.routing.strategy.value,
                    provider_cost_order=settings.routing.provider_cost_order,
                    benchmark_catalog_path=settings.benchmarks.catalog_path,
                    apply_catalog=True,
                )
            except Exception as exc:
                print(f"Model catalog update failed: {exc}")
                _pause_for_enter()
                continue
            print(
                f"Provider sync: {report.sources_checked} source(s), "
                f"{report.sources_changed} changed; "
                f"{len(report.new_models)} added, "
                f"{len(report.reactivated_models)} reactivated, "
                f"{len(report.removed_models)} retired"
            )
            for item in report.new_models:
                print(f"  Added: {item['model']} (rollout 0% — increase after review)")
            for item in report.reactivated_models:
                print(f"  Reactivated: {item['model']}")
            for item in report.removed_models:
                print(f"  Retired: {item['model']}")
            for error in report.source_errors:
                print(f"  Source error [{error['provider']}]: {error['url']} — {error['error']}")
            print(f"  Report: {report.report_path}")
            registry = _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
            )
            catalog = catalog_stats(registry)
            _pause_for_enter()
        elif choice in {"0", ""}:
            return registry
        else:
            print("Invalid option")


def _logs_submenu(
    settings: Settings,
    registry: ModelRegistry,
    *,
    env_path: str | Path,
) -> Settings:
    """Submenu for logs, usage report, stats refresh and debug toggle."""
    while True:
        print()
        print(_LOGS_BANNER)
        print("  a) View recent logs")
        print("  b) Refresh stats")
        print(f"  c) Debug mode .......... {'ON' if settings.debug else 'OFF'}")
        print("  d) Usage report ......... last 6 hours")
        print()
        print("  0. Back")
        try:
            choice = input("Select an option: ").strip().lower()
        except EOFError:
            return settings

        if choice in {"a", "1"}:
            _prompt_view_logs(settings)
        elif choice in {"b", "2"}:
            print()
            print(render_panel_summary(_reload(settings), registry))
            _pause_for_enter()
        elif choice in {"c", "3"}:
            _prompt_toggle_debug(env_path, settings)
            settings = _reload(settings)
        elif choice in {"d", "4"}:
            print()
            print(render_usage_report(settings.evaluator.db_path, hours=6))
            _pause_for_enter()
        elif choice in {"0", ""}:
            return settings
        else:
            print("Invalid option")


def render_current_settings(settings: Settings, registry: ModelRegistry) -> str:
    """Render all current configuration values for inspection."""
    routing = routing_panel_config(settings)
    catalog = catalog_stats(registry)
    models = registry.all()
    providers_in_catalog = sorted({model.provider.value for model in models})

    lines = [
        "=== Current Settings ===",
        "",
        "Routing",
        f"  strategy:           {routing.strategy}",
        f"  fallback_count:     {routing.fallback_count}",
        f"  provider_cost_order: {', '.join(routing.provider_cost_order)}",
        f"  max_cost_per_request: {settings.routing.max_cost_per_request or 'unlimited'}",
        "",
        "Scorer weights",
    ]
    for name, weight in sorted(settings.routing.scorer_weights.items()):
        lines.append(f"  {name}: {weight}")

    lines.extend(
        [
            "",
            "Server",
            f"  host: {settings.server.host}",
            f"  port: {settings.server.port}",
            f"  api_key: {'(set)' if settings.server.api_key else '(not set)'}",
            "",
            "Evaluator",
            f"  enabled: {settings.evaluator.enabled}",
            f"  db_path: {settings.evaluator.db_path}",
            f"  ollama_model: {settings.evaluator.ollama.model}",
            f"  ollama_base_url: {settings.evaluator.ollama.base_url}",
            "",
        "Debug",
        f"  debug: {settings.debug}",
        f"  log_level: {settings.log_level.value}",
            "",
            "Catalog summary",
            f"  total_models: {catalog['models']}",
            f"  providers_in_catalog: {', '.join(providers_in_catalog)}",
            f"  tiers: {_format_mapping(catalog['tiers'])}",
            f"  roles: {_format_mapping(catalog['roles'])}",
        ]
    )
    return "\n".join(lines)


def _prompt_routing_strategy(env_path: str | Path, settings: Settings) -> None:
    """Interactive prompt for routing strategy selection."""
    strategies = list(RoutingStrategy)
    current = settings.routing.strategy.value

    print()
    print(f"Current strategy: {current}")
    print("Available strategies:")
    for idx, strategy in enumerate(strategies, 1):
        marker = " (current)" if strategy.value == current else ""
        print(f"  {idx}) {strategy.value}{marker}")

    value = input(f"Select strategy [1-{len(strategies)}] or press Enter to keep current: ").strip()

    if not value:
        print("No changes.")
        return

    try:
        idx = int(value)
        if 1 <= idx <= len(strategies):
            selected = strategies[idx - 1].value
            set_routing_strategy(env_path, selected)
            print(f"Updated {ROUTING_STRATEGY_ENV}={selected}")
            return
    except ValueError:
        pass

    try:
        set_routing_strategy(env_path, value)
        print(f"Updated {ROUTING_STRATEGY_ENV}={value}")
    except Exception as exc:
        print(f"Error: {exc}")


def _prompt_fallback_count(env_path: str | Path, settings: Settings) -> None:
    """Interactive prompt for fallback count."""
    current = settings.routing.fallback_count
    print()
    print(f"Current fallback count: {current}")
    value = input("New fallback count (>=0) or press Enter to keep current: ").strip()

    if not value:
        print("No changes.")
        return

    try:
        count = int(value)
        set_fallback_count(env_path, count)
        print(f"Updated {FALLBACK_COUNT_ENV}={count}")
    except ValueError as exc:
        print(f"Error: {exc}")


def _prompt_provider_cost_order(
    env_path: str | Path,
    settings: Settings,
    registry: ModelRegistry,
) -> None:
    """Interactive prompt for provider cost order with numbered selection."""
    models = registry.all()
    available = sorted({model.provider.value for model in models})
    current = list(settings.routing.provider_cost_order)

    print()
    print(f"Current order: {', '.join(current) if current else '(empty)'}")
    print("Available providers in catalog:")
    for idx, provider in enumerate(available, 1):
        marker = ""
        if provider in current:
            marker = f" (position {current.index(provider) + 1})"
        print(f"  {idx}) {provider}{marker}")

    all_providers = sorted(provider.value for provider in Provider)
    missing = [p for p in all_providers if p not in available]
    if missing:
        print("Other supported providers (not in catalog):")
        offset = len(available)
        for idx, provider in enumerate(missing, 1):
            marker = ""
            if provider in current:
                marker = f" (position {current.index(provider) + 1})"
            print(f"  {offset + idx}) {provider}{marker}")
        available = available + missing

    print()
    value = input(
        "Enter numbers comma-separated (e.g. 2,5,3) or names (e.g. deepseek,zai,ollama).\n"
        "Press Enter to keep current: "
    ).strip()

    if not value:
        print("No changes.")
        return

    providers = _parse_provider_selection(value, available)
    if not providers:
        print("No valid providers parsed. No changes.")
        return

    try:
        set_provider_cost_order(env_path, providers)
        print(f"Updated {PROVIDER_COST_ORDER_ENV}={providers}")
    except Exception as exc:
        print(f"Error: {exc}")


def _prompt_model_priority_panel(settings: Settings, registry: ModelRegistry) -> ModelRegistry:
    """Submenu for model priority operations."""
    priority_registry = _reload_registry(
        settings.models_file,
        benchmark_catalog_path=settings.benchmarks.catalog_path,
        include_disabled=True,
    )
    while True:
        print()
        print("=== Model priority order ===")
        print(render_model_priorities(priority_registry, limit=None))
        print()
        print("1. Reorder models with ↑/↓ (j/k), Enter saves")
        print("2. Reset priorities to original catalog order")
        print("3. Ask evaluator LLM to reorder for current strategy")
        print("0. Return to main menu")
        try:
            choice = input("Select an option: ").strip()
        except EOFError:
            return registry

        if choice == "1":
            _prompt_reorder_model_priorities(settings.models_file, priority_registry)
            priority_registry = _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
                include_disabled=True,
            )
        elif choice == "2":
            _prompt_reset_model_priorities(settings.models_file, include_disabled=True)
            priority_registry = _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
                include_disabled=True,
            )
        elif choice == "3":
            _prompt_llm_model_priority_order(settings, priority_registry)
            priority_registry = _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
                include_disabled=True,
            )
        elif choice in {"0", ""}:
            return _reload_registry(
                settings.models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
            )
        else:
            print("Invalid option")


def _prompt_promote_model_priority(models_file: str | Path, registry: ModelRegistry) -> None:
    """Interactive prompt for moving a model to the top catalog priority."""
    rows = model_priorities(registry, limit=20)
    print()
    value = input("Model number or exact name to promote, Enter to cancel: ").strip()
    if not value:
        print("No changes.")
        return

    model_name = value
    if value.isdigit():
        index = int(value)
        if 1 <= index <= len(rows):
            model_name = rows[index - 1].name
        else:
            print("Invalid model number.")
            return

    try:
        promote_model_priority(models_file, model_name)
        print(f"Promoted {model_name} to priority 1 in {models_file}")
    except Exception as exc:
        print(f"Error: {exc}")


def _prompt_reorder_model_priorities(models_file: str | Path, registry: ModelRegistry) -> None:
    """Interactively reorder the complete catalog with keyboard navigation."""
    rows = model_priorities(registry, limit=None)
    if not rows:
        print("No models in catalog.")
        return
    if not sys.stdin.isatty():
        print("Interactive keyboard ordering requires a terminal (TTY). No changes.")
        return

    selected = 0
    order = [row.name for row in rows]
    enabled_by_name = {row.name: row.enabled for row in rows}
    print()
    print("Use ↑/↓ or k/j to move; e toggles enabled; Enter saves; q cancels.")
    try:
        while True:
            _clear_priority_editor()
            current_rows = {row.name: row for row in rows}
            print("=== Edit model priority order ===")
            for index, name in enumerate(order):
                row = current_rows[name]
                marker = "▶" if index == selected else " "
                status = "disabled" if not enabled_by_name[name] else "enabled"
                print(
                    f"{marker} {index + 1:>3}. {name} "
                    f"provider={row.provider} tier={row.tier} {status}"
                )

            key = _read_priority_editor_key()
            if key in {"up", "k"}:
                selected = max(selected - 1, 0)
            elif key in {"down", "j"}:
                selected = min(selected + 1, len(order) - 1)
            elif key == "enter":
                set_model_priority_order(
                    models_file,
                    order,
                    include_disabled=True,
                )
                for name, enabled in enabled_by_name.items():
                    if enabled != current_rows[name].enabled:
                        set_model_enabled(models_file, name, enabled)
                print(f"Saved priority order for {len(order)} models in {models_file}")
                return
            elif key == "e":
                name = order[selected]
                enabled_by_name[name] = not enabled_by_name[name]
            elif key in {"q", "escape"}:
                print("No changes.")
                return
    except (EOFError, KeyboardInterrupt):
        print("\nNo changes.")


def _clear_priority_editor() -> None:
    if sys.stdout.isatty():
        print("\033[2J\033[H", end="")


def _read_priority_editor_key() -> str:
    """Read one normalized key from a terminal in cbreak mode."""
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        first = sys.stdin.read(1)
        if first in {"\r", "\n"}:
            return "enter"
        if first == "\x03":
            raise KeyboardInterrupt
        if first == "\x1b":
            sequence = sys.stdin.read(2)
            return {"[A": "up", "[B": "down", "[D": "left", "[C": "right"}.get(
                sequence,
                "escape",
            )
        return first.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def _prompt_reset_model_priorities(
    models_file: str | Path,
    *,
    include_disabled: bool = False,
) -> None:
    """Interactive prompt for resetting priorities to catalog order."""
    value = input("Reset priorities to the original YAML order? [y/N]: ").strip().lower()
    if value not in {"y", "yes", "s", "sim"}:
        print("No changes.")
        return

    try:
        reset_model_priorities_to_catalog_order(
            models_file,
            include_disabled=include_disabled,
        )
        print(f"Reset priorities to original catalog order in {models_file}")
    except Exception as exc:
        print(f"Error: {exc}")


def _prompt_llm_model_priority_order(settings: Settings, registry: ModelRegistry) -> None:
    """Ask the configured evaluator LLM to reorder model priorities."""
    default_llm_model = settings.evaluator.ollama.model
    print()
    print(
        "This will ask an LLM "
        f"(default: {default_llm_model} at {settings.evaluator.ollama.base_url}) "
        f"to reorder models for strategy '{settings.routing.strategy.value}'."
    )
    ranker_model = _prompt_ranker_model(settings, registry, default_llm_model)
    if ranker_model is None:
        print("No changes.")
        return
    value = input("Apply the LLM-suggested order if valid? [y/N]: ").strip().lower()
    if value not in {"y", "yes", "s", "sim"}:
        print("No changes.")
        return

    try:
        ordered_names = asyncio.run(
            request_llm_model_priority_order(settings, registry, ranker_model=ranker_model)
        )
        set_model_priority_order(
            settings.models_file,
            ordered_names,
            include_disabled=True,
        )
        print(f"Applied LLM-suggested priority order to {settings.models_file}")
        print("New priorities:")
        print(
            render_model_priorities(
                _reload_registry(
                    settings.models_file,
                    benchmark_catalog_path=settings.benchmarks.catalog_path,
                ),
                limit=None,
            )
        )
    except Exception as exc:
        print(f"Error: {exc}")


def _prompt_ranker_model(
    settings: Settings,
    registry: ModelRegistry,
    default_model: str,
) -> _RankerModel | None:
    """Prompt for the model/API used to rank priorities."""
    rankers = _available_ranker_models(settings, registry)
    catalog_providers = Counter(model.provider.value for model in registry.all())
    provider_summary = ", ".join(
        f"{provider}={count}" for provider, count in sorted(catalog_providers.items())
    )
    print(f"Priority catalog (all providers): {provider_summary or 'empty'}")
    if rankers:
        print("Selectable evaluator models/APIs (enabled and credentialed):")
        for idx, ranker in enumerate(rankers, 1):
            print(f"  {idx}) {ranker.display_name} provider={ranker.provider.value}")
    unavailable = [
        model
        for model in registry.all()
        if model.provider != Provider.GEMINI
        and not _ranker_provider_available(settings, model.provider)
    ]
    if unavailable:
        unavailable_providers = Counter(model.provider.value for model in unavailable)
        missing_summary = ", ".join(
            f"{provider}={count}" for provider, count in sorted(unavailable_providers.items())
        )
        print(f"Not selectable until configured: {missing_summary}")
        print("  Add the provider API key to .env (for example ZAI_API_KEY=...).")
    if any(model.provider == Provider.GEMINI for model in registry.all()):
        print(
            "Google/Gemini models remain catalog candidates; "
            "Gemini is not an evaluator adapter yet."
        )
    value = input(
        f"LLM model to ask, number/name, Enter for {default_model}, or 0 to cancel: "
    ).strip()
    if value == "0":
        return None
    if not value:
        return _RankerModel(
            display_name=default_model,
            provider=Provider.OLLAMA,
            provider_model_name=default_model,
        )
    if value.isdigit():
        index = int(value)
        if 1 <= index <= len(rankers):
            return rankers[index - 1]
        print("Invalid model number.")
        return None
    matched = next((ranker for ranker in rankers if ranker.display_name == value), None)
    if matched is not None:
        return matched
    catalog_model = next(
        (
            model
            for model in registry.all()
            if value in {model.name, model.provider_model_name}
        ),
        None,
    )
    if catalog_model is not None:
        if catalog_model.provider == Provider.GEMINI:
            print("Gemini cannot be used as evaluator until its provider adapter is implemented.")
            return None
        if not _ranker_provider_available(settings, catalog_model.provider):
            print(
                f"Provider '{catalog_model.provider.value}' is not configured for evaluator use. "
                f"Set its API key before selecting {catalog_model.name}."
            )
            return None
        return _RankerModel(
            display_name=catalog_model.name,
            provider=catalog_model.provider,
            provider_model_name=catalog_model.provider_model_name,
        )
    print(f"Unknown evaluator model '{value}'; choose a model from the catalog.")
    return None


def _available_ranker_models(settings: Settings, registry: ModelRegistry) -> list[_RankerModel]:
    rankers: list[_RankerModel] = []
    for model in sorted(registry.all(), key=lambda item: (item.priority, item.name)):
        if not _ranker_provider_available(settings, model.provider):
            continue
        if model.provider == Provider.GEMINI:
            continue
        rankers.append(
            _RankerModel(
                display_name=model.name,
                provider=model.provider,
                provider_model_name=model.provider_model_name,
            )
        )
    return rankers


def _ranker_provider_available(settings: Settings, provider: Provider) -> bool:
    if provider == Provider.OLLAMA:
        return settings.providers.ollama.enabled
    if provider == Provider.OPENAI:
        return (
            settings.providers.openai.enabled
            and resolve_api_key(settings.providers.openai, "OPENAI_API_KEY") is not None
        )
    if provider == Provider.ZAI:
        return (
            settings.providers.zai.enabled
            and resolve_api_key(settings.providers.zai, "ZAI_API_KEY") is not None
        )
    if provider == Provider.DEEPSEEK:
        return (
            settings.providers.deepseek.enabled
            and resolve_api_key(settings.providers.deepseek, "DEEPSEEK_API_KEY") is not None
        )
    return False


def _build_ranker_provider(settings: Settings, provider: Provider) -> BaseProvider:
    from llmrouter.providers.deepseek_provider import DeepSeekProvider
    from llmrouter.providers.ollama_provider import OllamaProvider
    from llmrouter.providers.openai_provider import OpenAIProvider
    from llmrouter.providers.zai_provider import ZaiProvider

    if provider == Provider.OLLAMA:
        return OllamaProvider(
            api_key=resolve_api_key(settings.providers.ollama, "OLLAMA_API_KEY"),
            base_url=settings.providers.ollama.base_url,
            timeout=settings.providers.ollama.timeout,
            max_retries=settings.providers.ollama.max_retries,
            local_base_url=settings.providers.ollama.local_base_url,
        )
    if provider == Provider.OPENAI:
        api_key = resolve_api_key(settings.providers.openai, "OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key is not configured")
        return OpenAIProvider(
            api_key=api_key,
            base_url=settings.providers.openai.base_url,
            timeout=settings.providers.openai.timeout,
            max_retries=settings.providers.openai.max_retries,
        )
    if provider == Provider.ZAI:
        api_key = resolve_api_key(settings.providers.zai, "ZAI_API_KEY")
        if not api_key:
            raise ValueError("ZAI API key is not configured")
        return ZaiProvider(
            api_key=api_key,
            base_url=settings.providers.zai.base_url,
            timeout=settings.providers.zai.timeout,
            max_retries=settings.providers.zai.max_retries,
        )
    if provider == Provider.DEEPSEEK:
        api_key = resolve_api_key(settings.providers.deepseek, "DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DeepSeek API key is not configured")
        return DeepSeekProvider(
            api_key=api_key,
            base_url=settings.providers.deepseek.base_url,
            timeout=settings.providers.deepseek.timeout,
            max_retries=settings.providers.deepseek.max_retries,
        )
    raise ValueError(f"Provider {provider.value} cannot be used for priority ranking")


def _prompt_view_logs(settings: Settings) -> None:
    """Follow recent log entries until interrupted."""
    import os

    log_path = os.environ.get("LLMROUTER_LOG_FILE")
    journal_unit = os.environ.get("LLMROUTER_JOURNAL_UNIT", "llmrouter")

    print()
    print("Showing last 25 lines. Press Ctrl+C to return to the panel.")

    try:
        if log_path:
            print(f"Log file: {log_path}")
            follow_log_file(log_path, lines_count=25)
        elif _journalctl_available():
            follow_journal_logs(journal_unit, lines_count=25)
        else:
            print(f"Log file: {DEFAULT_LOG_PATH}")
            follow_log_file(DEFAULT_LOG_PATH, lines_count=25)
    except KeyboardInterrupt:
        print()
        print("Stopped following logs.")


def _prompt_toggle_debug(env_path: str | Path, settings: Settings) -> None:
    """Toggle debug mode in the .env file."""
    current = settings.debug
    new_value = not current
    update_env_file(env_path, {DEBUG_ENV: "true" if new_value else "false"})
    print(f"Debug mode: {'ENABLED' if new_value else 'DISABLED'}")
    print(f"Updated {DEBUG_ENV}={'true' if new_value else 'false'}")


def _build_llm_priority_prompt(
    models: list[ModelInfo],
    *,
    strategy: str,
    provider_cost_order: list[str],
) -> str:
    provider_order = " > ".join(provider_cost_order) or "none configured"
    provider_guidance = (
        f"Provider preference, highest to lowest: {provider_order}. Treat this as a meaningful "
        "secondary preference in every strategy: among models with similar fit for the selected "
        "strategy, rank the earlier provider higher. Providers absent from the list come after "
        "listed providers. Do not override a clear, material advantage in the strategy's main "
        "objective just to follow provider order."
    )
    strategy_guidance = {
        "cost": (
            "Prefer the lowest total token cost. When costs are equal or close, prefer providers "
            "earlier in provider_cost_order, then prefer smaller/faster models."
        ),
        "quality": (
            "Prefer the strongest and most capable models first, even when that changes the "
            "current order substantially. Use the benchmark composite scores below as the "
            "primary quality signal, then roles, context window, tier, and descriptions. When "
            "models have similar quality and capability, prefer the model from the earlier "
            "provider in provider_cost_order."
        ),
        "balanced": (
            "Re-rank the models using the computed strategy_score shown for each model; higher "
            "means higher priority. When strategy_scores are close, prefer the earlier provider "
            "in provider_cost_order. Do not preserve the original order by default."
        ),
        "latency": (
            "Prefer likely faster models first and use strategy_score as a guide. When latency "
            "and quality are similar, prefer the earlier provider in provider_cost_order; do "
            "not give a blanket preference to any single provider."
        ),
    }.get(strategy, "Rank models according to the selected routing strategy.")
    rows = []
    for model in sorted(models, key=lambda item: (item.priority, item.name)):
        score = score_model(
            model, strategy=strategy, provider_cost_order=provider_cost_order
        )
        rows.append(
            {
                "name": model.name,
                "provider": model.provider.value,
                "tier": model.tier.value,
                "priority": model.priority,
                "roles": sorted(model.capabilities),
                "context_window": model.context_window,
                "max_tokens": model.max_tokens,
                "cost_ratio": model.cost_ratio,
                "description": model.description,
                "scores": {
                    "benchmark_score": score.benchmark_score,
                    "tier_score": score.tier_score,
                    "context_window_score": score.context_window_score,
                    "cost_score": score.cost_score,
                    "provider_multiplier": score.provider_multiplier,
                    "strategy_score": score.strategy_score,
                },
            }
        )
    return (
        f"Current routing strategy: {strategy}\n"
        f"Provider cost order: {', '.join(provider_cost_order) or 'none configured'}\n"
        f"Provider order guidance: {provider_guidance}\n"
        f"Strategy guidance: {strategy_guidance}\n\n"
        "Return a complete priority order for every model below. Lower position means higher "
        "priority. Reorder models to follow the strategy and provider order guidance above; "
        "do not preserve the current priority by default. Do not add, remove, rename, or "
        "duplicate models.\n\n"
        "Respond ONLY as a single JSON object with this exact shape, no markdown, no prose:\n"
        '{"models":["exact model name","exact model name",...]}\n\n'
        f"Models (with benchmark-derived scores):\n{json.dumps(rows, ensure_ascii=False, indent=2)}"
    )


def _response_text(choices: object) -> str:
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM response did not include choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("LLM response choice is not a mapping")
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    text = first.get("text")
    if isinstance(text, str):
        return text
    raise ValueError("LLM response did not include text content")


def _parse_llm_priority_order(content: str) -> list[str]:
    parsed: object
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        extracted = _extract_json_object(content)
        if extracted is None:
            raise ValueError(
                f"LLM response was not valid JSON. Raw response snippet: {content[:200]!r}"
            ) from None
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LLM response was not valid JSON. Extracted snippet: {extracted[:200]!r}"
            ) from exc

    if isinstance(parsed, dict):
        models = parsed.get("models")
    else:
        models = parsed
    if not isinstance(models, list) or not all(isinstance(item, str) for item in models):
        raise ValueError('LLM response must contain a "models" list of strings')
    return list(models)


def _extract_json_object(content: str) -> str | None:
    """Try to extract a JSON object from a possibly-markdown-wrapped response."""
    # First try a fenced json code block.
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", content, flags=re.DOTALL)
    if fenced is not None:
        return fenced.group(1).strip()
    # Then look for the first '{' ... last '}' span.
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        return content[start : end + 1]
    return None


def _validate_model_order(ordered_model_names: list[str], catalog_names: list[str]) -> None:
    expected = set(catalog_names)
    received = set(ordered_model_names)
    if len(ordered_model_names) != len(catalog_names):
        raise ValueError(
            f"model order must include exactly {len(catalog_names)} models; "
            f"received {len(ordered_model_names)}"
        )
    if received != expected:
        missing = sorted(expected - received)
        extra = sorted(received - expected)
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unknown: {', '.join(extra)}")
        raise ValueError("model order does not match catalog (" + "; ".join(details) + ")")
    if len(received) != len(ordered_model_names):
        raise ValueError("model order contains duplicate models")


def _parse_provider_selection(value: str, available: list[str]) -> list[str]:
    """Parse user input into a list of provider names.

    Accepts either comma-separated numbers (indices into ``available``) or
    comma-separated provider names.
    """
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens:
        return []

    # Detect numeric selection
    if all(token.isdigit() for token in tokens):
        result: list[str] = []
        for token in tokens:
            idx = int(token)
            if 1 <= idx <= len(available):
                provider = available[idx - 1]
                if provider not in result:
                    result.append(provider)
        return result

    # Name-based selection
    return _normalize_provider_order(tokens)


def _read_log_tail(log_path: str, lines_count: int) -> str | None:
    """Read the last N lines from a log file. Returns None if file missing."""
    path = Path(log_path)
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-lines_count:])


def follow_log_file(
    log_path: str,
    *,
    lines_count: int = 25,
    poll_interval_seconds: float = 1.0,
) -> None:
    """Print the last lines of a log file and follow appended content."""
    path = Path(log_path)
    if not path.exists():
        print(f"Log file not found: {log_path}")
        print("Tip: logs are written to stderr by default. Set LLMROUTER_LOG_FILE to persist.")
        return

    content = _read_log_tail(log_path, lines_count)
    print()
    print(f"=== Last {lines_count} lines of {log_path} ===")
    if content:
        print(content)
    else:
        print("(log is empty)")
    print("=== Following log ===")

    offset = _log_file_end_offset(path)
    while True:
        chunk, offset = _read_log_since(path, offset)
        if chunk:
            print(chunk, end="" if chunk.endswith("\n") else "\n", flush=True)
        time.sleep(max(poll_interval_seconds, 0.1))


def _log_file_end_offset(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as file:
        file.seek(0, 2)
        return file.tell()


def _read_log_since(path: Path, offset: int) -> tuple[str, int]:
    if not path.exists():
        return "", 0
    with path.open("r", encoding="utf-8", errors="replace") as file:
        file.seek(0, 2)
        end = file.tell()
        if end < offset:
            offset = 0
        file.seek(offset)
        chunk = file.read()
        return chunk, file.tell()


def follow_journal_logs(unit: str = "llmrouter", *, lines_count: int = 25) -> None:
    """Follow systemd journal logs for the LLMrouter service."""
    command = _journalctl_follow_command(unit, lines_count)
    print(f"Journal unit: {unit}")
    print("$ " + " ".join(command))
    subprocess.run(command, check=False)


def _journalctl_follow_command(unit: str, lines_count: int = 25) -> list[str]:
    return ["journalctl", "-u", unit, "-n", str(max(lines_count, 1)), "-f"]


def _journalctl_available() -> bool:
    return shutil.which("journalctl") is not None


def _pause_for_enter() -> None:
    try:
        input("\nPress Enter to return to the menu...")
    except EOFError:
        return


def _reload(settings: Settings) -> Settings:
    """Reload settings after env file changes."""
    from llmrouter.config import reload_settings

    return reload_settings()


def _reload_registry(
    models_file: str | Path,
    *,
    benchmark_catalog_path: str | Path | None = None,
    include_disabled: bool = False,
) -> ModelRegistry:

    return load_model_registry(
        models_file,
        benchmark_catalog_path=benchmark_catalog_path,
        include_disabled=include_disabled,
    )


def _normalize_provider_order(providers: list[str]) -> list[str]:
    if not providers:
        raise ValueError("provider order cannot be empty")
    normalized: list[str] = []
    for provider in providers:
        value = Provider(provider.strip().lower()).value
        if value not in normalized:
            normalized.append(value)
    return normalized


def _model_blocks(path: Path, *, include_disabled: bool = False) -> list[_ModelBlock]:
    lines = path.read_text(encoding="utf-8").splitlines()
    starts: list[int] = []
    name_pattern = re.compile(r"^(\s*)-\s+name:\s+(.+?)\s*$")
    priority_pattern = re.compile(r"^\s+priority:\s+(\d+)\s*$")

    for index, line in enumerate(lines):
        if name_pattern.match(line):
            starts.append(index)

    blocks: list[_ModelBlock] = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        name_match = name_pattern.match(lines[start])
        if name_match is None:
            continue
        name = _strip_yaml_scalar(name_match.group(2))
        priority = 10
        priority_line_index: int | None = None
        enabled_line_index: int | None = None
        rollout_pct: float = 100.0
        rollout_line_index: int | None = None
        enabled = True
        rollout_pattern = re.compile(r"^\s+rollout_percentage:\s+([\d.]+)\s*$")
        enabled_pattern = re.compile(r"^\s+enabled:\s*(true|false)\s*$", re.IGNORECASE)

        for index in range(start + 1, end):
            enabled_match = enabled_pattern.match(lines[index])
            if enabled_match is not None:
                enabled = enabled_match.group(1).lower() != "false"
                enabled_line_index = index
            if priority_line_index is None:
                priority_match = priority_pattern.match(lines[index])
                if priority_match is not None:
                    priority = int(priority_match.group(1))
                    priority_line_index = index
                    continue
            if rollout_line_index is None:
                rollout_match = rollout_pattern.match(lines[index])
                if rollout_match is not None:
                    rollout_pct = float(rollout_match.group(1))
                    rollout_line_index = index
                    continue
        if not include_disabled and not enabled:
            continue
        block = _ModelBlock(
            name=name,
            priority=priority,
            name_line_index=start,
            priority_line_index=priority_line_index,
            enabled_line_index=enabled_line_index,
            rollout_line_index=rollout_line_index,
            enabled=enabled,
            rollout_percentage=rollout_pct,
        )
        duplicate_index = next(
            (index for index, existing in enumerate(blocks) if existing.name == name),
            None,
        )
        if duplicate_index is None:
            blocks.append(block)
        elif not blocks[duplicate_index].enabled and enabled:
            blocks[duplicate_index] = block
    return blocks


def _strip_yaml_scalar(value: str) -> str:
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1]
    return stripped


def _line_indent(value: str) -> str:
    match = re.match(r"^(\s*)", value)
    return match.group(1) if match is not None else ""


def _table_exists(db: sqlite3.Connection, table: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def set_model_rollout_percentage(
    models_file: str | Path, model_name: str, percentage: float
) -> None:
    """Persist ``rollout_percentage`` for a model in the YAML catalog.

    If the field already exists, its value is replaced in place; otherwise it is
    inserted right after the model ``name:`` line.

    Uses advisory file locking (``fcntl.flock``) and an atomic temp-file + rename
    strategy to prevent concurrent writes from corrupting the catalog.
    """
    if not 0.0 <= percentage <= 100.0:
        raise ValueError("rollout percentage must be between 0 and 100")

    import fcntl
    import os

    path = Path(models_file)
    blocks = _model_blocks(path)
    if not blocks:
        raise ValueError("models file does not contain model entries")
    if model_name not in {block.name for block in blocks}:
        raise ValueError(f"model not found in catalog: {model_name}")

    target = next(block for block in blocks if block.name == model_name)

    # Read, modify, write atomically under file lock
    with open(path) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            lines = f.read().splitlines()

            new_value = f"{percentage:g}"

            if target.rollout_line_index is not None:
                current = lines[target.rollout_line_index]
                indent = _line_indent(current)
                lines[target.rollout_line_index] = f"{indent}rollout_percentage: {new_value}"
            else:
                name_line = lines[target.name_line_index]
                indent = _line_indent(name_line)
                insert_at = target.name_line_index + 1
                lines.insert(insert_at, f"{indent}  rollout_percentage: {new_value}")

            # Atomic write via temp file + rename
            tmp_path = path.with_suffix(".yaml.tmp")
            tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(str(tmp_path), str(path))
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _prompt_rollout_percentage(models_file: str | Path, registry: ModelRegistry) -> None:
    """Interactive prompt for setting model rollout percentage."""
    print()
    print(render_model_priorities(registry, limit=None))
    value = input("Model number or exact name, Enter to cancel: ").strip()
    if not value:
        print("No changes.")
        return

    rows = model_priorities(registry, limit=20)
    model_name = value
    if value.isdigit():
        index = int(value)
        if 1 <= index <= len(rows):
            model_name = rows[index - 1].name
        else:
            print("Invalid model number.")
            return

    pct_input = input("Rollout percentage (0-100, Enter for 100): ").strip()
    if not pct_input:
        pct = 100.0
    else:
        try:
            pct = float(pct_input)
        except ValueError:
            print(f"Error: invalid percentage: {pct_input}")
            return

    try:
        set_model_rollout_percentage(models_file, model_name, pct)
        print(f"Set rollout_percentage={pct:g} for {model_name} in {models_file}")
    except Exception as exc:
        print(f"Error: {exc}")


def _usage_metadata(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _metadata_bool(metadata: dict[str, object], key: str) -> bool:
    value = metadata.get(key)
    return value is True or str(value).strip().lower() in {"1", "true", "yes", "sim"}


def _metadata_int(metadata: dict[str, object], key: str) -> int:
    try:
        return max(int(float(str(metadata.get(key, 0)))), 0)
    except (TypeError, ValueError):
        return 0


def _format_mapping(value: object) -> str:
    if not isinstance(value, dict):
        return ""
    return ", ".join(f"{key}={item}" for key, item in value.items())
