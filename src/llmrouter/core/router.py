"""Multi-model router — selects the best model for a given request.

The router combines the :class:`PromptScorer` (complexity assessment) with
the :class:`ModelRegistry` (available models) to produce a
:class:`RoutingDecision` containing the primary model and ordered fallbacks.

Design goals:
- Functional style: pure functions where possible, no hidden state.
- Strategy pattern: pluggable selection strategy (cost, quality, balanced, latency).
- Extensible: the scorer can be swapped for an ML-based one without changing
  the router interface.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Protocol

from llmrouter.config import RolloutConfig
from llmrouter.core.benchmark_scorer import score_model
from llmrouter.core.cooldown import ProviderCooldownStore
from llmrouter.core.health import ModelHealthTracker
from llmrouter.core.peak_pricing import PeakPricingPriorityPolicy
from llmrouter.core.registry import ModelRegistry
from llmrouter.core.scorer import PromptScorer, ScoringResult
from llmrouter.core.types import (
    ChatRequest,
    ModelInfo,
    Provider,
    RoutingConstraints,
    RoutingDecision,
    RoutingStrategy,
    Tier,
)
from llmrouter.logging_config import get_logger

_logger = get_logger("llmrouter.router")
_SCORING_TIMEOUT_ERRORS = tuple({TimeoutError, asyncio.TimeoutError})

# Per-process counters for routing metrics
_RoutingMetrics: dict[str, int] = {
    "total_requests": 0,
    "tier_T0": 0,
    "tier_T1": 0,
    "tier_T2": 0,
    "tier_T3": 0,
    "explicit_model": 0,
    "fallback_available": 0,
}
_RoutingMetrics_lock: asyncio.Lock | None = None
_last_metrics_log: float = 0.0
_METRICS_LOG_INTERVAL: float = 120.0  # seconds


class NoModelsAvailableError(RuntimeError):
    """Raised when no configured model is currently available for routing."""

    def __init__(self, message: str, *, probe_models: tuple[ModelInfo, ...] = ()) -> None:
        super().__init__(message)
        self.probe_models = probe_models


async def _log_routing_metrics() -> None:
    """Log aggregated routing metrics periodically."""
    global _last_metrics_log
    now = time.monotonic()
    if now - _last_metrics_log < _METRICS_LOG_INTERVAL:
        return
    _last_metrics_log = now
    async with _get_routing_metrics_lock():
        total = _RoutingMetrics["total_requests"]
        if total == 0:
            return
        t0_pct = _RoutingMetrics["tier_T0"] / total * 100
        t1_pct = _RoutingMetrics["tier_T1"] / total * 100
        t2_pct = _RoutingMetrics["tier_T2"] / total * 100
        t3_pct = _RoutingMetrics["tier_T3"] / total * 100
        explicit_pct = _RoutingMetrics["explicit_model"] / total * 100
        fallback_available_pct = _RoutingMetrics["fallback_available"] / total * 100
        _logger.info(
            "RoutingMetrics total=%d tiers=[T0=%.1f%% T1=%.1f%% T2=%.1f%% T3=%.1f%%] "
            "explicit=%.1f%% fallback_available=%.1f%%",
            total,
            t0_pct,
            t1_pct,
            t2_pct,
            t3_pct,
            explicit_pct,
            fallback_available_pct,
        )


def _get_routing_metrics_lock() -> asyncio.Lock:
    global _RoutingMetrics_lock
    if _RoutingMetrics_lock is None:
        _RoutingMetrics_lock = asyncio.Lock()
    return _RoutingMetrics_lock


async def _increment_routing_metric(key: str, delta: int = 1) -> None:
    async with _get_routing_metrics_lock():
        _RoutingMetrics[key] = _RoutingMetrics.get(key, 0) + delta
    await _log_routing_metrics()


class SelectionStrategy(Protocol):
    """Protocol for tier-internal model selection strategies."""

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        """Optionally wire a health tracker for adaptive routing."""
        ...


class PromptScoringStrategy(Protocol):
    """Structural interface implemented by rule-based and hybrid scorers."""

    def score(self, prompt: str) -> ScoringResult:
        """Score one prompt and return routing signals."""
        ...

    def select(self, models: list[ModelInfo], constraints: RoutingConstraints) -> list[ModelInfo]:
        """Order models by preference. Returns the full sorted list."""
        ...


# ---------------------------------------------------------------------------
# Built-in strategies
# ---------------------------------------------------------------------------

_PROVIDER_COST_RANK = {
    Provider.ZAI: 0,
    Provider.OLLAMA: 1,
}


def asyncio_run(coro: Any) -> Any:
    """Run an async coroutine regardless of whether an event loop is running."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # If we are inside a running loop (e.g. pytest-asyncio), create a new
    # event loop in a dedicated thread to avoid blocking the current one.
    if loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result(timeout=5)
    return loop.run_until_complete(coro)


def _health_scores_from_tracker(
    tracker: ModelHealthTracker | None, models: list[ModelInfo]
) -> dict[str, float]:
    """Load composite health scores for the given models."""
    if tracker is None:
        return {}

    async def _fetch() -> dict[str, float]:
        score_map = await tracker.score_map()
        return {name: score.score for name, score in score_map.items()}

    return asyncio_run(_fetch())


class CostStrategy:
    """Prefer the cheapest model within the tier.

    Numeric model costs are primary. When the catalog has equal or zero costs,
    providers are ranked by the current commercial preference:
    Zhipu, then Ollama.

    When a health tracker is wired, the composite HealthScore (0-1, higher is
    better) is used to demote sick models before the final priority tie-break.
    """

    def __init__(self, provider_cost_order: list[str] | None = None) -> None:
        self._provider_cost_rank = _provider_cost_rank(provider_cost_order)
        self._health_tracker: ModelHealthTracker | None = None

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        self._health_tracker = tracker

    def select(self, models: list[ModelInfo], constraints: RoutingConstraints) -> list[ModelInfo]:
        scores = _health_scores_from_tracker(self._health_tracker, models)
        return sorted(
            models,
            key=lambda m: (
                m.cost_ratio,
                -scores.get(m.name, 1.0),  # higher score is better
                self._provider_cost_rank.get(m.provider, 99),
                m.priority,
            ),
        )


class QualityStrategy:
    """Prefer the highest-tier / most capable model.

    Within a tier, uses lower priority number as a proxy for higher quality.
    When a health tracker is wired, healthier models are preferred between
    models with the same catalog priority.
    """

    def __init__(self) -> None:
        self._health_tracker: ModelHealthTracker | None = None

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        self._health_tracker = tracker

    def select(self, models: list[ModelInfo], constraints: RoutingConstraints) -> list[ModelInfo]:
        scores = _health_scores_from_tracker(self._health_tracker, models)
        return sorted(
            models,
            key=lambda m: (
                m.priority,
                -scores.get(m.name, 1.0),
                -m.max_tokens,
            ),
        )


class LatencyStrategy:
    """Prefer models that are likely faster (lower cost ratio as proxy).

    Local models (Ollama) are preferred when available since they have no
    network latency. When a health tracker is wired, real P95 latency is used
    as a tie-break instead of the static cost ratio.
    """

    def __init__(self) -> None:
        self._health_tracker: ModelHealthTracker | None = None

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        self._health_tracker = tracker

    def select(self, models: list[ModelInfo], constraints: RoutingConstraints) -> list[ModelInfo]:
        scores = _health_scores_from_tracker(self._health_tracker, models)
        # Prefer real P95 from health tracker when available
        health_map = self._health_p95_map(models)
        return sorted(
            models,
            key=lambda m: (
                health_map.get(m.name, float("inf")),
                m.provider != Provider.OLLAMA,
                -scores.get(m.name, 1.0),
                m.cost_ratio,
            ),
        )

    def _health_p95_map(self, models: list[ModelInfo]) -> dict[str, float]:
        if self._health_tracker is None:
            return {}

        async def _fetch() -> dict[str, float]:
            health_list = await self._health_tracker.list_health()
            return {h.model_name: h.p95_ms for h in health_list if h.p95_ms > 0}

        return asyncio_run(_fetch())


class BalancedStrategy:
    """Balance cost and quality using a composite score.

    Score = normalized_cost * 0.5 + normalized_priority * 0.5
    Lower score is better. When a health tracker is wired, priority is
    replaced by (1 - HealthScore) so unhealthy models are penalized.
    """

    def __init__(self) -> None:
        self._health_tracker: ModelHealthTracker | None = None

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        self._health_tracker = tracker

    def select(self, models: list[ModelInfo], constraints: RoutingConstraints) -> list[ModelInfo]:
        if not models:
            return []

        scores = _health_scores_from_tracker(self._health_tracker, models)
        max_cost = max(m.cost_ratio for m in models) or 1.0
        return sorted(
            models,
            key=lambda m: (
                (m.cost_ratio / max_cost) * 0.5
                + ((1.0 - scores.get(m.name, 1.0)) * 0.25)
                + (m.priority / 10.0) * 0.25
            ),
        )


_STRATEGY_MAP: dict[RoutingStrategy, type[SelectionStrategy]] = {
    RoutingStrategy.COST: CostStrategy,
    RoutingStrategy.QUALITY: QualityStrategy,
    RoutingStrategy.LATENCY: LatencyStrategy,
    RoutingStrategy.BALANCED: BalancedStrategy,
}


def get_strategy(
    strategy: RoutingStrategy,
    provider_cost_order: list[str] | None = None,
) -> SelectionStrategy:
    """Return the selection strategy implementation for the given enum value."""
    cls = _STRATEGY_MAP.get(strategy, BalancedStrategy)
    if cls is CostStrategy:
        return cls(provider_cost_order)
    return cls()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class MultiModelRouter:
    """Routes requests to the best available model.

    Workflow:
    1. Score the prompt complexity → determines the tier.
    2. Get all models in that tier (and higher tiers as fallbacks).
    3. Apply constraints (max cost, required capabilities).
    4. Use the selection strategy to order models within the tier.
    5. Build fallback chain from remaining models + adjacent tiers.

    The router is stateless (uses injected scorer and registry) and safe
    to share across async tasks.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        scorer: PromptScoringStrategy,
        strategy: RoutingStrategy = RoutingStrategy.COST,
        fallback_count: int = 2,
        provider_cost_order: list[str] | None = None,
        health_tracker: ModelHealthTracker | None = None,
        rollout_config: RolloutConfig | None = None,
        provider_cooldowns: ProviderCooldownStore | None = None,
        client_provider_affinity: bool = True,
        dynamic_benchmark_routing: bool = True,
        intent_routing: bool = True,
        peak_pricing_policy: PeakPricingPriorityPolicy | None = None,
        routing_context_chars: int = 12_000,
        scoring_timeout_ms: int = 750,
        fallback_scorer: PromptScoringStrategy | None = None,
        last_resort_providers: list[Provider] | None = None,
    ) -> None:
        self._registry = registry
        self._scorer = scorer
        self._routing_strategy = RoutingStrategy(strategy)
        self._provider_cost_order = provider_cost_order or ["zai", "ollama"]
        self._last_resort_providers = frozenset(last_resort_providers or ())
        self._strategy = get_strategy(self._routing_strategy, self._provider_cost_order)
        self._fallback_count = fallback_count
        self._unavailable_providers: set[Provider] = set()
        self._health_tracker = health_tracker
        self._rollout_config = rollout_config
        self._provider_cooldowns = provider_cooldowns
        self._client_provider_affinity = client_provider_affinity
        self._dynamic_benchmark_routing = dynamic_benchmark_routing
        self._intent_routing = intent_routing
        self._peak_pricing_policy = peak_pricing_policy
        if routing_context_chars <= 0:
            raise ValueError("routing_context_chars must be positive")
        self._routing_context_chars = routing_context_chars
        if scoring_timeout_ms < 1:
            raise ValueError("scoring_timeout_ms must be positive")
        self._scoring_timeout_seconds = scoring_timeout_ms / 1000
        self._fallback_scorer = fallback_scorer or PromptScorer()
        if health_tracker is not None:
            self._strategy.set_health_tracker(health_tracker)

    def set_rollout_config(self, config: RolloutConfig | None) -> None:
        """Inject canary/blue-green rollout configuration."""
        self._rollout_config = config

    @property
    def routing_strategy(self) -> RoutingStrategy:
        """Return the strategy currently used to order eligible models."""
        return self._routing_strategy

    def set_provider_cooldowns(self, cooldowns: ProviderCooldownStore | None) -> None:
        """Inject provider/model cooldown memory."""
        self._provider_cooldowns = cooldowns

    def replace_registry(self, registry: ModelRegistry) -> None:
        """Replace the live model registry used for future routing decisions."""
        self._registry = registry

    def mark_provider_unavailable(self, provider: Provider) -> None:
        """Exclude a provider from future automatic routing decisions."""
        self._unavailable_providers.add(provider)

    def set_health_tracker(self, tracker: ModelHealthTracker | None) -> None:
        """Wire the health tracker into the selection strategy for adaptive routing."""
        self._health_tracker = tracker
        self._strategy.set_health_tracker(tracker)

    def score_prompt(self, prompt: str) -> ScoringResult:
        """Return the configured scorer result for a prompt without routing it."""
        return self._scorer.score(prompt)

    async def route(
        self,
        request: ChatRequest,
        constraints: RoutingConstraints | None = None,
    ) -> RoutingDecision:
        """Route a chat request to the best model.

        Args:
            request: The incoming chat request.
            constraints: Optional routing constraints (cost, capabilities).

        Returns:
            A :class:`RoutingDecision` with primary model + fallbacks.
        """
        constraints = constraints or RoutingConstraints()
        _route_start = time.monotonic()

        # If the request specifies a model, use it directly
        if request.model is not None and request.model in self._registry:
            primary = self._registry.get(request.model)
            assert primary is not None
            fallbacks = self._build_fallbacks(primary, constraints)
            probe_models = self._claim_due_probe_models()
            _route_elapsed = (time.monotonic() - _route_start) * 1000
            _logger.debug(
                "Explicit model selection: %s | fallbacks=%s (decision=%.1fms)",
                primary.name,
                [m.name for m in fallbacks] or "none",
                _route_elapsed,
            )
            await _increment_routing_metric("explicit_model")
            await _increment_routing_metric("total_requests")
            return RoutingDecision(
                primary=primary,
                fallbacks=fallbacks,
                score=0.0,
                tier=primary.tier,
                reason=f"Explicit model selection: {request.model}",
                probe_models=probe_models,
            )

        # Score the prompt
        prompt_text = request.routing_prompt_text(self._routing_context_chars)
        try:
            scoring = await asyncio.wait_for(
                asyncio.to_thread(self._scorer.score, prompt_text),
                timeout=self._scoring_timeout_seconds,
            )
        except _SCORING_TIMEOUT_ERRORS:
            _logger.warning(
                "Routing scorer timed out after %.0fms; using rule fallback",
                self._scoring_timeout_seconds * 1000,
            )
            scoring = self._fallback_scorer.score(prompt_text)

        # Debug: log scoring details
        _logger.debug(
            "Scoring: score=%.2f tier=%s | signals: %s",
            scoring.score,
            scoring.tier.name,
            ", ".join(
                f"{k}={v:.2f}" if isinstance(v, (int, float)) else f"{k}={v}"
                for k, v in sorted(
                    scoring.signals.items(),
                    key=lambda x: x[1] if isinstance(x[1], (int, float)) else 0.0,
                    reverse=True,
                )
            )
            or "none",
        )

        # Get candidate models for the recommended tier
        candidates = self._get_candidates(scoring.tier, constraints)
        available = self._available_models(self._registry.all())
        # Expanding the candidate pool must respect explicitly configured routing tiers.
        expansion_pool = [
            model for model in available
            if not model.routing_tiers or scoring.tier in model.routing_tiers
        ]
        candidates = self._augment_inferred_task_candidates(
            candidates, scoring, constraints, expansion_pool
        )
        candidates = self._augment_provider_family_candidates(
            candidates,
            expansion_pool,
            constraints,
        )

        # Apply canary/blue-green rollout filter (pre-strategy eligibility)
        candidates = self._apply_rollout(candidates, request)
        emergency_models = self._rollout_zero_models(available, constraints)

        if not candidates:
            # Search the full catalog when the recommended tier has no
            # available models, while still honoring each model's rollout.
            candidates = self._apply_rollout(available, request)
            _logger.debug(
                "No candidates after rollout filter in tier %s; checked %d available models",
                scoring.tier.name,
                len(available),
            )

        if not candidates:
            if emergency_models:
                candidates = emergency_models
                _logger.warning(
                    "No rollout-eligible models are available; using rollout=0 models "
                    "as last-resort candidates: %s",
                    [model.name for model in emergency_models],
                )
            else:
                raise NoModelsAvailableError(
                    "No models are currently available after provider and rollout filtering",
                    probe_models=self._claim_due_probe_models(),
                )

        last_resort_candidates: list[ModelInfo] = []
        if self._last_resort_providers:
            # Preserve the selected tier (or its existing adjacent-tier
            # fallback) and capability requirements when looking for other
            # providers. A last-resort provider is only selected first when
            # no eligible alternative is available.
            minimum_tier = min(model.tier.value for model in candidates)
            if constraints.preferred_tier is not None:
                minimum_tier = max(minimum_tier, constraints.preferred_tier.value)
            compatible = [
                model for model in expansion_pool
                if model.tier.value >= minimum_tier
                and constraints.required_capabilities <= model.capabilities
            ]
            rollout_eligible = self._apply_rollout(compatible, request)
            regular_alternatives = [
                model for model in rollout_eligible
                if model.provider not in self._last_resort_providers
            ]
            last_resort_candidates = [
                model for model in rollout_eligible
                if model.provider in self._last_resort_providers
            ]
            if regular_alternatives:
                candidates = _unique_models([*candidates, *regular_alternatives])

        # Debug: log candidates
        _logger.debug(
            "Candidates (%d in tier %s): %s",
            len(candidates),
            scoring.tier.name,
            [m.name for m in candidates],
        )

        # Apply selection strategy
        ordered = _unique_models(self._strategy.select(candidates, constraints))
        ordered = self._apply_dynamic_benchmark_ranking(ordered, scoring)
        ordered = self._apply_inferred_task_affinity(ordered, scoring)
        ordered = self._apply_client_provider_affinity(ordered, request, constraints)
        ordered = self._apply_peak_pricing_priority(ordered)
        ordered = self._apply_provider_family_preference(ordered)
        ordered = self._defer_last_resort_providers(ordered)
        primary = ordered[0]
        normal_fallback_candidates = [
            model for model in ordered[1:]
            if model.provider not in self._last_resort_providers
        ]
        fallbacks = _provider_diverse_fallbacks(
            primary,
            normal_fallback_candidates,
            self._fallback_count,
        )

        # Rollout 0% models stay out of normal selection, but remain available
        # after every rollout-eligible fallback has failed. Keep this emergency
        # chain bounded while guaranteeing one emergency slot when one exists.
        if emergency_models and primary.rollout_percentage > 0.0:
            emergency_ordered = _unique_models(
                self._strategy.select(emergency_models, constraints)
            )
            emergency_ordered = self._apply_client_provider_affinity(
                emergency_ordered,
                request,
                constraints,
            )
            emergency_ordered = self._apply_peak_pricing_priority(emergency_ordered)
            emergency_ordered = self._apply_provider_family_preference(emergency_ordered)
            if self._last_resort_providers:
                emergency_ordered = [
                    model for model in emergency_ordered
                    if model.provider not in self._last_resort_providers
                ]
            emergency_fallbacks = _provider_diverse_fallbacks(
                primary,
                emergency_ordered,
                max(1, self._fallback_count),
            )
            fallbacks = _unique_models([*fallbacks, *emergency_fallbacks])

        if self._last_resort_providers and self._fallback_count > 0:
            last_models = _unique_models([
                *(model for model in ordered if model.provider in self._last_resort_providers),
                *last_resort_candidates,
                *(
                    model for model in emergency_models
                    if model.provider in self._last_resort_providers
                ),
            ])
            last_ordered = self._strategy.select(last_models, constraints)
            last_fallbacks = _provider_diverse_fallbacks(
                primary, last_ordered, self._fallback_count
            )
            fallbacks = _unique_models([*fallbacks, *last_fallbacks])

        if self._last_resort_providers:
            regular_fallbacks = [
                model for model in fallbacks
                if model.provider not in self._last_resort_providers
            ]
            last_resort_fallbacks = [
                model for model in fallbacks
                if model.provider in self._last_resort_providers
            ]
            if self._fallback_count > 0 and last_resort_fallbacks:
                regular_fallbacks = regular_fallbacks[: self._fallback_count - 1]
                last_resort_fallbacks = last_resort_fallbacks[:1]
            else:
                regular_fallbacks = regular_fallbacks[: self._fallback_count]
                last_resort_fallbacks = []
            fallbacks = [*regular_fallbacks, *last_resort_fallbacks]

        # Debug: log final selection
        _logger.debug(
            "Strategy=%s → primary=%s (priority=%d) | fallbacks=%s",
            type(self._strategy).__name__,
            primary.name,
            primary.priority,
            [m.name for m in fallbacks] or "none",
        )

        # rollout_sampled is set only when the _primary_ model has rollout < 100
        rollout_sampled: str | None = None
        if primary.rollout_percentage < 100.0:
            rollout_sampled = f"{primary.name}:{primary.rollout_percentage:.1f}"

        _route_elapsed = (time.monotonic() - _route_start) * 1000
        _logger.debug(
            "Route decision: decision_ms=%.1f primary=%s tier=%s score=%.2f "
            "candidates=%d fallbacks=%d health_tracker=%s",
            _route_elapsed,
            primary.name,
            scoring.tier.name,
            scoring.score,
            len(candidates),
            len(fallbacks),
            "yes" if self._health_tracker else "no",
        )

        # Record routing metrics
        await _increment_routing_metric("total_requests")
        tier_key = f"tier_{scoring.tier.name}"
        await _increment_routing_metric(tier_key)
        if any(m.name != primary.name for m in fallbacks):
            await _increment_routing_metric("fallback_available")

        return RoutingDecision(
            primary=primary,
            fallbacks=fallbacks,
            score=scoring.score,
            tier=scoring.tier,
            reason=(
                f"Last-resort rollout=0 model selected; {self._build_reason(scoring, primary)}"
                if primary.rollout_percentage <= 0.0
                else self._build_reason(scoring, primary)
            ),
            rollout_sampled=rollout_sampled,
            probe_models=self._claim_due_probe_models(),
        )

    def _claim_due_probe_models(self) -> tuple[ModelInfo, ...]:
        """Claim half-open canaries that the proxy should run in background."""
        if self._provider_cooldowns is None:
            return ()
        return self._provider_cooldowns.claim_due_probes(self._registry.all())

    def _get_candidates(self, tier: Tier, constraints: RoutingConstraints) -> list[ModelInfo]:
        """Get candidate models for a tier, filtered by constraints."""
        # Start with models in the recommended tier
        candidates = self._available_models(self._registry.by_tier(tier))

        # If no models in tier, try adjacent tiers
        if not candidates:
            fallback_tiers = [candidate_tier for candidate_tier in Tier if candidate_tier != tier]
            fallback_tiers.sort(
                key=lambda candidate_tier: (
                    candidate_tier.value < tier.value,
                    abs(candidate_tier.value - tier.value),
                )
            )
            for fallback_tier in fallback_tiers:
                candidates = self._available_models(self._registry.by_tier(fallback_tier))
                if candidates:
                    break

        # Filter by required capabilities
        if constraints.required_capabilities:
            candidates = [
                m for m in candidates if constraints.required_capabilities <= m.capabilities
            ]
            if not candidates:
                candidates = [
                    m
                    for m in self._registry.all()
                    if constraints.required_capabilities <= m.capabilities
                ]
                candidates = self._available_models(candidates)

        return candidates

    def _build_fallbacks(
        self,
        primary: ModelInfo,
        constraints: RoutingConstraints,
    ) -> list[ModelInfo]:
        """Build a provider-diverse fallback chain excluding the primary model."""
        all_models = self._available_models(self._registry.all())
        if primary in all_models:
            all_models = [m for m in all_models if m.name != primary.name]
        ordered = _unique_models(self._strategy.select(all_models, constraints))
        if self._last_resort_providers:
            regular = [m for m in ordered if m.provider not in self._last_resort_providers]
            last = [m for m in ordered if m.provider in self._last_resort_providers]
            regular_fallbacks = _provider_diverse_fallbacks(
                primary, regular, self._fallback_count
            )
            last_fallbacks = _provider_diverse_fallbacks(
                primary, last, self._fallback_count
            )
            if self._fallback_count > 0 and last_fallbacks:
                regular_fallbacks = regular_fallbacks[: self._fallback_count - 1]
                last_fallbacks = last_fallbacks[:1]
            else:
                regular_fallbacks = regular_fallbacks[: self._fallback_count]
                last_fallbacks = []
            return _unique_models([
                *regular_fallbacks,
                *last_fallbacks,
            ])
        return _provider_diverse_fallbacks(primary, ordered, self._fallback_count)

    def _defer_last_resort_providers(self, models: list[ModelInfo]) -> list[ModelInfo]:
        if not self._last_resort_providers:
            return models
        return [
            *(model for model in models if model.provider not in self._last_resort_providers),
            *(model for model in models if model.provider in self._last_resort_providers),
        ]

    def _augment_inferred_task_candidates(
        self,
        candidates: list[ModelInfo],
        scoring: ScoringResult,
        constraints: RoutingConstraints,
        available: list[ModelInfo],
    ) -> list[ModelInfo]:
        """Include specialists when the inferred task has none in the selected tier."""
        if not self._intent_routing or constraints.required_capabilities:
            return candidates
        task_type = _inferred_task_type(scoring)
        if task_type is None or any(task_type in model.capabilities for model in candidates):
            return candidates
        specialists = [model for model in available if task_type in model.capabilities]
        return _unique_models([*specialists, *candidates]) if specialists else candidates

    @staticmethod
    def _augment_provider_family_candidates(
        candidates: list[ModelInfo],
        available: list[ModelInfo],
        constraints: RoutingConstraints,
    ) -> list[ModelInfo]:
        """Include eligible provider variants of already selected model families.

        A provider catalog may assign different operational tiers to the same
        underlying model (for example, a subscription offer optimized for
        simple prompts versus a cloud offer with a larger rollout). Once one
        variant is a task candidate, all eligible variants of that explicit
        family must be compared before the provider preference is applied.
        """
        families = {model.model_family for model in candidates if model.model_family}
        if not families:
            return candidates

        family_variants = [
            model
            for model in available
            if model.model_family in families
            and (
                not constraints.required_capabilities
                or constraints.required_capabilities <= model.capabilities
            )
        ]
        return _unique_models([*candidates, *family_variants])

    def _apply_inferred_task_affinity(
        self,
        ordered: list[ModelInfo],
        scoring: ScoringResult,
    ) -> list[ModelInfo]:
        """Prefer matching specialists while retaining non-matches as fallbacks."""
        if not self._intent_routing:
            return ordered
        task_type = _inferred_task_type(scoring)
        if task_type is None:
            return ordered
        matching = [model for model in ordered if task_type in model.capabilities]
        if not matching:
            return ordered
        remaining = [model for model in ordered if task_type not in model.capabilities]
        return [*matching, *remaining]

    def _apply_dynamic_benchmark_ranking(
        self,
        ordered: list[ModelInfo],
        scoring: ScoringResult,
    ) -> list[ModelInfo]:
        """Reorder candidates using prompt-specific benchmark affinity weights."""
        if not self._dynamic_benchmark_routing or len(ordered) < 2:
            return ordered
        raw_weights = scoring.signals.get("benchmark_affinities")
        if not isinstance(raw_weights, dict) or not raw_weights:
            return ordered
        weights = {
            str(name): float(value)
            for name, value in raw_weights.items()
            if isinstance(name, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        }
        if not weights:
            return ordered

        scored = [
            (
                model,
                score_model(
                    model,
                    strategy=self._routing_strategy.value,
                    provider_cost_order=self._provider_cost_order,
                    benchmark_weights=weights,
                ),
            )
            for model in ordered
        ]
        if not any(item.details.get("benchmark_coverage", 0.0) > 0 for _, item in scored):
            return ordered
        base_index = {model.name: index for index, model in enumerate(ordered)}
        scored.sort(
            key=lambda pair: (
                -pair[1].strategy_score,
                base_index[pair[0].name],
            )
        )
        reranked = [model for model, _ in scored]
        _logger.debug(
            "Dynamic benchmark routing weights=%s order=%s",
            weights,
            [model.name for model in reranked],
        )
        return reranked

    def _apply_client_provider_affinity(
        self,
        ordered: list[ModelInfo],
        request: ChatRequest,
        constraints: RoutingConstraints,
    ) -> list[ModelInfo]:
        """Prefer a stable provider for each caller when alternatives exist."""
        if not ordered:
            return ordered
        preferred = constraints.preferred_provider
        if preferred is None and self._client_provider_affinity:
            preferred = self._client_affinity_provider(ordered, request)
        if preferred is None:
            return ordered
        if all(model.provider != preferred for model in ordered):
            return ordered
        preferred_models = [model for model in ordered if model.provider == preferred]
        other_models = [model for model in ordered if model.provider != preferred]
        if preferred_models and other_models:
            client = (
                request.extra.get("_llmrouter_client_id")
                or request.extra.get("_llmrouter_client_ip")
                or "unknown"
            )
            _logger.debug(
                "Client provider affinity preferred provider '%s' for client=%s",
                preferred.value,
                client,
            )
        return [*preferred_models, *other_models]

    def _apply_peak_pricing_priority(self, ordered: list[ModelInfo]) -> list[ModelInfo]:
        """Demote peak-priced providers while retaining them as fallbacks."""
        if not ordered or self._peak_pricing_policy is None:
            return ordered
        reprioritized = self._peak_pricing_policy.prioritize(ordered)
        if reprioritized != ordered:
            _logger.debug(
                "Peak pricing priority changed model order: %s -> %s",
                [model.name for model in ordered],
                [model.name for model in reprioritized],
            )
        return reprioritized

    def _apply_provider_family_preference(self, ordered: list[ModelInfo]) -> list[ModelInfo]:
        """Choose the most cost-effective provider within equivalent models.

        Task quality and capability ranking happen before this step. Only
        models with an explicit ``model_family`` are reordered, so a cheap
        model from a different family cannot displace a better model for the
        task. Numeric catalog cost wins first; ``provider_cost_order`` is the
        deterministic tie-break for equal or zero prices (normally Zhipu,
        then Ollama).
        """
        if len(ordered) < 2:
            return ordered

        provider_rank = _provider_cost_rank(self._provider_cost_order)
        family_positions: dict[str, list[int]] = {}
        for position, model in enumerate(ordered):
            if model.model_family:
                family_positions.setdefault(model.model_family, []).append(position)

        if not family_positions:
            return ordered

        result = list(ordered)
        for positions in family_positions.values():
            if len(positions) < 2:
                continue
            members = [(result[position], position) for position in positions]
            members.sort(
                key=lambda pair: (
                    pair[0].cost_ratio,
                    provider_rank.get(pair[0].provider, 99),
                    pair[1],
                )
            )
            for position, (model, _) in zip(positions, members):
                result[position] = model
        return result

    @staticmethod
    def _client_affinity_provider(
        models: list[ModelInfo],
        request: ChatRequest,
    ) -> Provider | None:
        client_id = (
            request.extra.get("_llmrouter_client_id")
            or request.extra.get("_llmrouter_client_ip")
            or request.extra.get("user")
        )
        if not client_id:
            return None
        providers = sorted(
            {model.provider for model in models},
            key=lambda provider: provider.value,
        )
        if len(providers) < 2:
            return None
        digest = hashlib.sha256(str(client_id).encode("utf-8", errors="replace")).digest()
        return providers[int.from_bytes(digest[:8], "big") % len(providers)]

    def _apply_rollout(
        self,
        candidates: list[ModelInfo],
        request: ChatRequest,
    ) -> list[ModelInfo]:
        """Filter candidates by ``rollout_percentage`` using deterministic hash.

        This is a **pre-strategy eligibility filter**: models with
        ``rollout_percentage == 0`` are excluded entirely; models with
        ``0 < rollout_percentage < 100`` are only eligible for a deterministic
        percentage of prompts (based on SHA-256 hash of prompt + model name).
        Models with ``rollout_percentage == 100`` are always eligible.

        When the global rollout setting is disabled, all percentages are ignored
        and every otherwise-available candidate remains eligible.

        Returns the filtered candidate list. When all candidates are removed,
        route() searches the full catalog and applies this filter again.
        """
        if self._rollout_config and not self._rollout_config.enabled:
            return candidates

        if all(m.rollout_percentage >= 100.0 for m in candidates):
            return candidates

        prompt_seed = int(
            hashlib.sha256(request.prompt_text.encode("utf-8", errors="replace")).hexdigest(),
            16,
        )

        filtered: list[ModelInfo] = []

        for model in candidates:
            if model.rollout_percentage >= 100.0:
                filtered.append(model)
                continue
            if model.rollout_percentage <= 0.0:
                continue

            model_seed = int(
                hashlib.sha256(
                    f"{model.name}:{prompt_seed}".encode(),
                ).hexdigest(),
                16,
            )
            bucket = model_seed % 100

            if bucket < int(model.rollout_percentage):
                filtered.append(model)

        if not filtered:
            _logger.warning(
                "Rollout filter removed all %d candidates; no models eligible in this tier",
                len(candidates),
            )
            return []

        if len(filtered) != len(candidates):
            _logger.debug(
                "Rollout filter: %d → %d candidates",
                len(candidates),
                len(filtered),
            )

        return filtered

    def _available_models(self, models: list[ModelInfo]) -> list[ModelInfo]:
        available: list[ModelInfo] = []
        for model in models:
            if model.provider in self._unavailable_providers:
                continue
            if (
                self._provider_cooldowns is not None
                and not self._provider_cooldowns.is_model_available(model)
            ):
                continue
            available.append(model)
        return available

    def _rollout_zero_models(
        self,
        models: list[ModelInfo],
        constraints: RoutingConstraints,
    ) -> list[ModelInfo]:
        """Return available 0% models for emergency use after normal candidates."""
        if self._rollout_config and not self._rollout_config.enabled:
            return []
        return [
            model
            for model in models
            if model.rollout_percentage <= 0.0
            and constraints.required_capabilities <= model.capabilities
        ]

    @staticmethod
    def _build_reason(scoring: ScoringResult, model: ModelInfo) -> str:
        """Build a human-readable reason string."""
        numeric_signals = {k: v for k, v in scoring.signals.items() if isinstance(v, (int, float))}
        top_signals = sorted(numeric_signals.items(), key=lambda x: x[1], reverse=True)[:2]
        signal_str = ", ".join(f"{name}={val:.2f}" for name, val in top_signals)
        semantic_role = scoring.signals.get("semantic_role")
        role_part = (
            f"role={semantic_role}, "
            if isinstance(semantic_role, str) and semantic_role != "none"
            else ""
        )
        benchmark_top = scoring.signals.get("benchmark_top")
        benchmark_part = (
            f"benchmark={benchmark_top}, "
            if isinstance(benchmark_top, str)
            and benchmark_top not in {"none", "unknown", "unavailable"}
            else ""
        )
        task_type = scoring.signals.get("task_type")
        task_part = (
            f"task={task_type}, "
            if isinstance(task_type, str) and task_type != "general"
            else ""
        )
        complexity_level = scoring.signals.get("complexity_level")
        complexity_part = (
            f"complexity={complexity_level}, "
            if isinstance(complexity_level, str)
            else ""
        )
        return (
            f"Prompt scored {scoring.score:.2f} (tier {scoring.tier.name}), "
            f"{complexity_part}{task_part}{role_part}{benchmark_part}signals: {signal_str}. "
            f"Selected {model.name} via {model.provider.value}."
        )


def _provider_cost_rank(provider_cost_order: list[str] | None) -> dict[Provider, int]:
    if not provider_cost_order:
        return _PROVIDER_COST_RANK
    result: dict[Provider, int] = {}
    for index, provider_name in enumerate(provider_cost_order):
        try:
            result[Provider(provider_name)] = index
        except ValueError:
            continue
    for provider, rank in _PROVIDER_COST_RANK.items():
        result.setdefault(provider, len(result) + rank)
    return result


def _unique_models(models: list[ModelInfo]) -> list[ModelInfo]:
    unique: list[ModelInfo] = []
    seen: set[str] = set()
    for model in models:
        if model.name in seen:
            continue
        unique.append(model)
        seen.add(model.name)
    return unique


def _provider_diverse_fallbacks(
    primary: ModelInfo,
    candidates: list[ModelInfo],
    limit: int,
) -> list[ModelInfo]:
    """Prefer fallbacks from providers not already present in the chain.

    Candidate quality order is retained within each pass. Once every available
    provider is represented, remaining slots are filled from the original order.
    This prevents an account-wide outage from consuming a short fallback chain
    with several models hosted by the same provider.
    """
    if limit <= 0:
        return []

    candidates = [
        model
        for model in _unique_models(candidates)
        if model.name != primary.name
    ]
    selected: list[ModelInfo] = []
    selected_names: set[str] = set()
    represented_providers = {primary.provider}

    for model in candidates:
        if model.provider in represented_providers:
            continue
        selected.append(model)
        selected_names.add(model.name)
        represented_providers.add(model.provider)
        if len(selected) == limit:
            return selected

    for model in candidates:
        if model.name in selected_names:
            continue
        selected.append(model)
        if len(selected) == limit:
            break

    return selected


def _inferred_task_type(scoring: ScoringResult) -> str | None:
    task_type = scoring.signals.get("task_type")
    if isinstance(task_type, str) and task_type != "general":
        return task_type
    semantic_role = scoring.signals.get("semantic_role")
    semantic_confidence = scoring.signals.get("semantic_confidence", 0.0)
    if scoring.signals.get("semantic_reliable") is False:
        return None
    if (
        isinstance(semantic_role, str)
        and semantic_role not in {"none", "unknown"}
        and isinstance(semantic_confidence, (int, float))
        and semantic_confidence >= 0.5
    ):
        return semantic_role
    return None
