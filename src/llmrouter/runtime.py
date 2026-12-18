"""Runtime assembly from settings and model catalog."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from llmrouter.api.routes import create_app
from llmrouter.benchmark_catalog import RefreshReport
from llmrouter.benchmark_research import BenchmarkResearcher
from llmrouter.benchmark_scheduler import BenchmarkRefreshScheduler
from llmrouter.cli_panel import demote_model_priority
from llmrouter.config import ProviderConfig, Settings, get_settings
from llmrouter.core.benchmark_affinity import BenchmarkAffinityScorer
from llmrouter.core.budget import BudgetManager
from llmrouter.core.cache import CacheManager, SQLiteCacheBackend
from llmrouter.core.cooldown import (
    ProviderCooldownStore,
    is_model_unavailable_error,
    is_quota_exhaustion_error,
)
from llmrouter.core.health import (
    HealthBackend,
    HealthWeights,
    InMemoryHealthStore,
    ModelHealthTracker,
    ReviewQualitySource,
    SQLiteHealthStore,
)
from llmrouter.core.peak_pricing import (
    PeakPricingPriorityPolicy,
    ProviderPricingRule,
)
from llmrouter.core.proxy import ProviderProxy
from llmrouter.core.registry import ModelRegistry, load_model_registry
from llmrouter.core.router import MultiModelRouter, NoModelsAvailableError
from llmrouter.core.scorer import PromptScorer, ScorerWeights
from llmrouter.core.semantic_cache import SemanticCache
from llmrouter.core.semantic_scorer import HybridScorer, SemanticPromptScorer
from llmrouter.core.stats import MetricsCollector
from llmrouter.core.types import ChatRequest, ChatResponse, ModelInfo, Provider
from llmrouter.evaluator.collector import ObservationCollector
from llmrouter.evaluator.feedback import FeedbackLoop
from llmrouter.evaluator.grader import RoutingDecisionGrader
from llmrouter.evaluator.judge import QualityJudge
from llmrouter.memory import (
    HybridMemoryStore,
    MemoryConfig,
    PrecogMemoryConfig,
    PrecogMemoryStore,
    SQLiteMemoryStore,
)
from llmrouter.precog import PrecogPublisher
from llmrouter.providers import (
    BaseProvider,
    DeepSeekProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    ZaiProvider,
)
from llmrouter.providers.base import ProviderError
from llmrouter.utils import resolve_api_key

# Number of consecutive embedding failures after which the semantic cache
# gives up calling the embedder for the rest of the process lifetime.
_SEMANTIC_EMBED_FAILURE_LIMIT = 3

_runtime_logger = logging.getLogger("llmrouter.runtime")


class _CircuitBrokenEmbedderAdapter:
    """Async embedding adapter with timeout and a session circuit breaker.

    The production embedder (``OllamaEmbedder`` / sentence-transformers) is
    synchronous and would block the event loop if called directly.  This
    adapter wraps every call in :func:`asyncio.to_thread` and enforces a
    deadline via :func:`asyncio.wait_for`.

    A simple circuit breaker opens after ``failure_limit`` consecutive
    failures: further calls return ``None`` immediately (no thread, no
    timeout), the structured warning is logged exactly once, and the
    ``semantic_unavailable`` counter keeps increasing on the
    :class:`~llmrouter.core.semantic_cache.SemanticCache` that consumes the
    ``None`` result.  A success resets the consecutive-failure counter.
    """

    def __init__(
        self,
        embedder: Any,
        *,
        timeout_seconds: float,
        failure_limit: int = _SEMANTIC_EMBED_FAILURE_LIMIT,
        logger: logging.Logger | None = None,
    ) -> None:
        self._embedder = embedder
        self._timeout_seconds = timeout_seconds
        self._failure_limit = failure_limit
        self._consecutive_failures = 0
        self._circuit_open = False
        self._logger = logger or _runtime_logger

    @property
    def circuit_open(self) -> bool:
        """Whether the breaker has disabled embedder calls for this session."""
        return self._circuit_open

    @property
    def consecutive_failures(self) -> int:
        """Consecutive embedding failures observed so far."""
        return self._consecutive_failures

    async def embed(self, texts: list[str]) -> list[list[float]] | None:
        """Embed ``texts`` off the event loop, or ``None`` when unavailable.

        Never raises: failures (exception, timeout, breaker open, empty
        result) are logged and surfaced as ``None`` so the semantic cache
        degrades to a miss instead of failing the request.
        """
        if self._circuit_open:
            return None
        try:
            vectors = await asyncio.wait_for(
                asyncio.to_thread(self._embedder.encode, texts),
                timeout=self._timeout_seconds,
            )
        except TimeoutError:
            self._register_failure(
                "SemanticCacheEmbedTimeout",
                "semantic cache embedder timed out after %.2fs",
                self._timeout_seconds,
            )
            return None
        except Exception as exc:
            self._register_failure(
                "SemanticCacheEmbedError",
                "semantic cache embedder call failed: %s",
                exc,
            )
            return None
        if not isinstance(vectors, list) or not vectors:
            self._register_failure(
                "SemanticCacheEmbedEmpty",
                "semantic cache embedder returned no vectors",
            )
            return None
        self._consecutive_failures = 0
        return vectors

    def _register_failure(self, event: str, message: str, *args: Any) -> None:
        self._consecutive_failures += 1
        if self._circuit_open:
            return
        if self._consecutive_failures >= self._failure_limit:
            self._circuit_open = True
            self._logger.warning(
                "event=%s semantic_cache_embedder_disabled=true "
                "consecutive_failures=%d limit=%d "
                "(embeddings disabled for the semantic cache this session)",
                event,
                self._consecutive_failures,
                self._failure_limit,
            )
            return
        self._logger.warning("event=%s detail=%r", event, args[0] if args else None)


def build_app(settings: Settings | None = None) -> FastAPI:
    """Create a fully wired FastAPI app from configuration."""
    resolved_settings = settings or get_settings()
    _ensure_runtime_logging(debug=resolved_settings.debug)
    registry = build_registry(
        resolved_settings.models_file,
        benchmark_catalog_path=resolved_settings.benchmarks.catalog_path,
    )
    health_tracker = (
        _build_health_tracker(resolved_settings) if resolved_settings.health.enabled else None
    )
    providers = build_providers(resolved_settings, registry)
    ollama = providers.get(Provider.OLLAMA)
    provider_cooldowns = ProviderCooldownStore(
        default_seconds=resolved_settings.routing.quota_cooldown_seconds,
        probe_retry_seconds=resolved_settings.routing.quota_probe_retry_seconds,
        credit_cooldown_seconds=resolved_settings.routing.credit_cooldown_seconds,
        credit_probe_retry_seconds=resolved_settings.routing.credit_probe_retry_seconds,
        ollama_failure_cooldown_seconds=resolved_settings.routing.ollama_failure_cooldown_seconds,
        ollama_has_separate_local_endpoint=(
            isinstance(ollama, OllamaProvider) and ollama.has_separate_local_endpoint
        ),
    )
    router = MultiModelRouter(
        registry=registry,
        scorer=_build_scorer(resolved_settings),
        strategy=resolved_settings.routing.strategy,
        fallback_count=resolved_settings.routing.fallback_count,
        provider_cost_order=resolved_settings.routing.provider_cost_order,
        last_resort_providers=resolved_settings.routing.last_resort_providers,
        health_tracker=health_tracker,
        rollout_config=resolved_settings.rollout,
        provider_cooldowns=provider_cooldowns,
        client_provider_affinity=resolved_settings.routing.client_provider_affinity,
        dynamic_benchmark_routing=resolved_settings.routing.dynamic_benchmark_routing,
        intent_routing=resolved_settings.routing.intent_routing,
        peak_pricing_policy=_build_peak_pricing_policy(resolved_settings),
        routing_context_chars=resolved_settings.routing.routing_context_chars,
        scoring_timeout_ms=resolved_settings.routing.scoring_timeout_ms,
        fallback_scorer=PromptScorer(
            _scorer_weights(resolved_settings.routing.scorer_weights),
            simple_threshold=resolved_settings.routing.simple_prompt_threshold,
            complex_threshold=resolved_settings.routing.complex_prompt_threshold,
        ),
    )
    app_holder: dict[str, FastAPI] = {}
    proxy_holder: dict[str, ProviderProxy] = {}
    metrics_collector = MetricsCollector()
    budget_manager = (
        BudgetManager(resolved_settings.budgets.db_path)
        if resolved_settings.budgets.enabled
        else None
    )
    cache_manager = CacheManager(
        SQLiteCacheBackend("data/cache.db"),
    )
    semantic_cache = _build_semantic_cache(resolved_settings, scorer=router._scorer)
    proxy = ProviderProxy(
        providers,
        on_provider_error=_priority_demoter(
            resolved_settings.models_file,
            router,
            benchmark_catalog_path=resolved_settings.benchmarks.catalog_path,
            provider_cooldowns=provider_cooldowns,
            app_holder=app_holder,
            proxy_holder=proxy_holder,
        ),
        health_tracker=health_tracker,
        provider_cooldowns=provider_cooldowns,
        metrics_collector=metrics_collector,
        cache_manager=cache_manager,
        semantic_cache=semantic_cache,
        semantic_cache_background_store=resolved_settings.semantic_cache.background_store,
        probe_max_tokens=resolved_settings.routing.quota_probe_max_tokens,
    )
    proxy_holder["proxy"] = proxy
    completion = partial(routed_completion, router, proxy)
    collector = (
        ObservationCollector(
            db_path=resolved_settings.evaluator.db_path,
            buffer_size=resolved_settings.evaluator.collection.buffer_size,
            sample_rate=resolved_settings.evaluator.collection.sample_rate,
        )
        if resolved_settings.evaluator.enabled
        else None
    )
    feedback_loop = (
        FeedbackLoop(
            collector=collector,
            judge=QualityJudge(
                completion=completion if resolved_settings.evaluator.use_router else None,
                base_url=resolved_settings.evaluator.ollama.base_url,
                api_key=resolve_api_key(resolved_settings.evaluator.ollama, "OLLAMA_API_KEY"),
                model=resolved_settings.evaluator.ollama.model,
                timeout=resolved_settings.evaluator.ollama.timeout,
                temperature=resolved_settings.evaluator.ollama.temperature,
            ),
            grader=RoutingDecisionGrader(),
            registry=registry,
        )
        if collector is not None
        else None
    )
    benchmark_scheduler = (
        BenchmarkRefreshScheduler(
            sources_path=resolved_settings.benchmarks.sources_path,
            catalog_path=resolved_settings.benchmarks.catalog_path,
            interval_seconds=resolved_settings.benchmarks.refresh_interval_hours * 60 * 60,
            timeout=resolved_settings.benchmarks.refresh_timeout_seconds,
            on_catalog_changed=_benchmark_catalog_reloader(
                resolved_settings,
                router,
                app_holder,
            ),
            researcher=(
                BenchmarkResearcher(
                    completion=completion,
                    timeout=resolved_settings.benchmarks.research_timeout_seconds,
                    proposal_path=resolved_settings.benchmarks.research_proposals_path,
                    models_path=resolved_settings.models_file,
                    internet_search_enabled=(
                        resolved_settings.benchmarks.research_internet_search_enabled
                    ),
                    internet_search_max_results=(
                        resolved_settings.benchmarks.research_internet_search_max_results
                    ),
                )
                if resolved_settings.benchmarks.research_enabled
                else None
            ),
        )
        if resolved_settings.benchmarks.refresh_enabled
        else None
    )
    precog_api_key = _resolve_precog_api_key(resolved_settings)
    precog_publisher = (
        PrecogPublisher(
            base_url=resolved_settings.precog.base_url,
            api_key=precog_api_key,
            timeout=resolved_settings.precog.timeout,
            auth_failure_cooldown_seconds=resolved_settings.precog.auth_failure_cooldown_seconds,
        )
        if resolved_settings.precog.enabled
        else None
    )
    memory_store = _build_memory_store(
        resolved_settings,
        precog_api_key=precog_api_key,
    )
    app = create_app(
        registry=registry,
        router=router,
        proxy=proxy,
        collector=collector,
        feedback_loop=feedback_loop,
        evaluator_interval_seconds=resolved_settings.evaluator.collection.flush_interval_seconds
        if feedback_loop is not None
        else None,
        api_key=resolved_settings.server.api_key,
        cors_origins=resolved_settings.server.cors_origins,
        precog_publisher=precog_publisher,
        precog_project=resolved_settings.precog.project,
        memory_store=memory_store,
        health_tracker=health_tracker,
        metrics_collector=metrics_collector,
        cache_manager=cache_manager,
        semantic_cache=semantic_cache,
        budget_manager=budget_manager,
        benchmark_scheduler=benchmark_scheduler,
        ragflow_client=_build_ragflow_client(resolved_settings),
    )
    app_holder["app"] = app
    return app


async def routed_completion(
    router: MultiModelRouter,
    proxy: ProviderProxy,
    request: ChatRequest,
    timeout: float,
    response_validator: Callable[[ChatResponse], object],
) -> ChatResponse:
    """Use the normal selection and fallback pipeline for internal tasks."""
    try:
        decision = await router.route(request)
    except NoModelsAvailableError as exc:
        proxy.schedule_probes(exc.probe_models)
        raise
    return await proxy.chat_completion(
        request, decision, attempt_timeout_seconds=timeout, response_validator=response_validator
    )


def _build_peak_pricing_policy(settings: Settings) -> PeakPricingPriorityPolicy | None:
    """Build the configured DeepSeek weekday peak-pricing priority policy."""
    pricing = settings.routing.deepseek_pricing
    if not pricing.enabled:
        return None
    rule = ProviderPricingRule(
        provider=Provider.DEEPSEEK,
        timezone_name=pricing.timezone,
        off_peak_start=pricing.off_peak_start,
        off_peak_end=pricing.off_peak_end,
        weekend_off_peak_from=pricing.weekend_off_peak_from,
    )
    # Resolve the timezone during startup so a bad setting fails immediately.
    rule.is_peak(datetime.now(timezone.utc))  # noqa: UP017 - Python 3.10 support.
    return PeakPricingPriorityPolicy([rule])


def _resolve_precog_api_key(settings: Settings) -> str | None:
    """Resolve the shared PRecog token using both projects' supported names."""
    return resolve_api_key(settings.precog) or settings.precog_api_key_alias


def _precog_memory_config(
    settings: Settings,
    *,
    api_key: str | None = None,
) -> PrecogMemoryConfig:
    return PrecogMemoryConfig(
        enabled=True,
        base_url=settings.precog.base_url,
        api_key=api_key if api_key is not None else _resolve_precog_api_key(settings),
        timeout=settings.precog.timeout,
        default_project=settings.memory.default_project,
        no_repository_scope=settings.memory.no_repository_scope,
        top_k=settings.memory.top_k,
        min_score=settings.memory.min_score,
        max_context_chars=settings.memory.max_context_chars,
        query_max_chars=settings.memory.query_max_chars,
        auth_failure_cooldown_seconds=settings.memory.auth_failure_cooldown_seconds,
        query_path=settings.memory.query_path,
        record_path=settings.memory.record_path,
    )


def _local_memory_config(settings: Settings) -> MemoryConfig:
    return MemoryConfig(
        enabled=True,
        backend="local",
        db_path=settings.memory.db_path,
        default_project=settings.memory.default_project,
        no_repository_scope=settings.memory.no_repository_scope,
        top_k=settings.memory.top_k,
        min_score=settings.memory.min_score,
        max_context_chars=settings.memory.max_context_chars,
        query_max_chars=settings.memory.query_max_chars,
        auth_failure_cooldown_seconds=settings.memory.auth_failure_cooldown_seconds,
        min_prompt_chars=settings.memory.min_prompt_chars,
        min_response_chars=settings.memory.min_response_chars,
    )


def _build_memory_store(
    settings: Settings,
    *,
    precog_api_key: str | None = None,
) -> SQLiteMemoryStore | PrecogMemoryStore | HybridMemoryStore | None:
    if not settings.memory.enabled:
        return None
    backend = settings.memory.backend.lower()
    if backend == "precog":
        return PrecogMemoryStore(_precog_memory_config(settings, api_key=precog_api_key))
    if backend == "hybrid":
        return HybridMemoryStore(
            _precog_memory_config(settings, api_key=precog_api_key),
            _local_memory_config(settings),
        )
    return SQLiteMemoryStore(_local_memory_config(settings))


def _build_scorer(settings: Settings) -> PromptScorer | HybridScorer:
    """Build the configured prompt scorer.

    Semantic scoring is lazy: enabling it wires the hybrid scorer, but the
    embedding model is only loaded when a prompt is scored.
    """
    rule_scorer = PromptScorer(
        _scorer_weights(settings.routing.scorer_weights),
        simple_threshold=settings.routing.simple_prompt_threshold,
        complex_threshold=settings.routing.complex_prompt_threshold,
    )
    if not settings.semantic.enabled:
        return rule_scorer

    try:
        semantic_scorer = SemanticPromptScorer(
            model_name=settings.semantic.model_name,
            device=settings.semantic.device,
            cache_dir=settings.semantic.cache_dir,
            embedding_cache_path=settings.semantic.embedding_cache_path,
            backend=settings.semantic.backend,
            ollama_base_url=(
                settings.semantic.ollama_base_url
                or settings.providers.ollama.base_url
                or "http://localhost:11434"
            ),
            ollama_timeout=settings.semantic.ollama_timeout_seconds,
            ollama_api_key=resolve_api_key(settings.providers.ollama, "OLLAMA_API_KEY"),
            fallback_to_sentence_transformers=settings.semantic.fallback_to_sentence_transformers,
            sentence_transformers_model_name=settings.semantic.sentence_transformers_model_name,
        )
        benchmark_scorer = BenchmarkAffinityScorer(
            semantic_scorer.embedder,
            knowledge_base_path=settings.semantic.benchmark_knowledge_base_path,
            embedding_cache_path=settings.semantic.benchmark_embedding_cache_path,
            similarity_threshold=settings.semantic.benchmark_similarity_threshold,
            top_k=settings.semantic.benchmark_top_k,
        )
        return HybridScorer(
            rule_scorer=rule_scorer,
            semantic_scorer=semantic_scorer,
            benchmark_scorer=benchmark_scorer,
            rule_weight=settings.hybrid.rule_weight,
            semantic_weight=settings.hybrid.semantic_weight,
            semantic_confidence_threshold=settings.hybrid.semantic_confidence_threshold,
            semantic_min_confidence=settings.hybrid.semantic_min_confidence,
            semantic_margin_threshold=settings.hybrid.semantic_margin_threshold,
        )
    except Exception:
        if not settings.semantic.fallback_to_rule_based:
            raise
        logging.getLogger("llmrouter.runtime").warning(
            "Semantic scorer unavailable; falling back to rule-based scorer",
            exc_info=True,
        )
        return rule_scorer


def _scorer_embedder(scorer: object) -> Any | None:
    """Return the shared synchronous embedder behind a hybrid scorer, if any.

    ``semantic_scorer`` is intentionally untouched by this card, so its
    internals are reached duck-typed: ``HybridScorer._semantic_scorer``
    (a :class:`~llmrouter.core.semantic_scorer.SemanticPromptScorer`) exposes
    the shared ``embedder`` property.  Returns ``None`` for rule-based scorers
    or any scorer without an accessible embedder.
    """
    semantic_scorer = getattr(scorer, "_semantic_scorer", None)
    if semantic_scorer is None:
        return None
    embedder = getattr(semantic_scorer, "embedder", None)
    return embedder if embedder is not None else None


def _build_ragflow_client(settings: Settings) -> Any | None:
    """Build the RAGFlow client when the feature flag is on.

    Returns ``None`` when ``settings.ragflow.enabled`` is ``False`` — the
    API then returns 404 for ``/v1/llmrouter/rag/*`` and no client exists
    in the process.
    """
    if not settings.ragflow.enabled:
        return None

    from llmrouter.core.ragflow_client import RagflowClient

    return RagflowClient(settings.ragflow)


def _build_semantic_cache(
    settings: Settings,
    *,
    scorer: object,
) -> SemanticCache | None:
    """Build the opt-in semantic cache wired to the shared scorer embedder.

    Returns ``None`` when the feature flag is off or when no embedder is
    available — the proxy then serves the exact cache only, exactly as before
    (zero regression when the flag is off, no errors when Ollama is down).
    """
    cache_config = settings.semantic_cache
    if not cache_config.enabled:
        return None
    embedder = _scorer_embedder(scorer)
    if embedder is None:
        _runtime_logger.warning(
            "event=SemanticCacheDisabled reason=no_embedder_available "
            "(enable llmrouter.semantic and ensure the hybrid scorer loaded; "
            "serving the exact cache only)"
        )
        return None
    adapter = _CircuitBrokenEmbedderAdapter(
        embedder,
        timeout_seconds=cache_config.embed_timeout_seconds,
    )
    return SemanticCache(
        cache_config.db_path,
        adapter,
        threshold=cache_config.threshold,
        ttl_seconds=cache_config.ttl_seconds,
        hit_log_enabled=cache_config.hit_log_enabled,
        hit_log_retention_days=cache_config.hit_log_retention_days,
        stream_cache_enabled=cache_config.stream_cache_enabled,
        stream_ttl_seconds=cache_config.stream_ttl_seconds,
        stream_probe_k=cache_config.stream_probe_k,
        stream_probe_timeout_seconds=cache_config.stream_probe_timeout_seconds,
        stream_probe_soft_circuit_threshold=cache_config.stream_probe_soft_circuit_threshold,
        stream_probe_soft_circuit_seconds=cache_config.stream_probe_soft_circuit_seconds,
    )


def _benchmark_catalog_reloader(
    settings: Settings,
    router: MultiModelRouter,
    app_holder: dict[str, FastAPI],
) -> Callable[[RefreshReport], None]:
    """Reload scores atomically after a background catalog update."""

    def reload_catalog(_report: RefreshReport) -> None:
        registry = build_registry(
            settings.models_file,
            benchmark_catalog_path=settings.benchmarks.catalog_path,
        )
        router.replace_registry(registry)
        app = app_holder.get("app")
        if app is not None:
            app.state.registry = registry

    return reload_catalog


def _ensure_runtime_logging(*, debug: bool) -> None:
    """Ensure LLMrouter logs are visible when loaded directly by Uvicorn."""
    logger = logging.getLogger("llmrouter")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)


def build_registry(
    models_file: str,
    *,
    benchmark_catalog_path: str | None = None,
) -> ModelRegistry:
    """Load the model registry, returning an empty registry when no file exists."""
    path = _ensure_models_file(Path(models_file))
    if not path.exists():
        return ModelRegistry()
    return load_model_registry(path, benchmark_catalog_path=benchmark_catalog_path)


def _ensure_models_file(path: Path) -> Path:
    if path.exists():
        return path
    template = path.with_name(f"{path.stem}.example{path.suffix}")
    if not template.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(template, path)
    return path


def _priority_demoter(
    models_file: str,
    router: MultiModelRouter,
    provider_cooldowns: ProviderCooldownStore | None = None,
    app_holder: dict[str, FastAPI] | None = None,
    proxy_holder: dict[str, ProviderProxy] | None = None,
    *,
    benchmark_catalog_path: str | None = None,
) -> Callable[[ModelInfo, ProviderError], None]:
    def demoter(model: ModelInfo, exc: ProviderError) -> None:
        if not (_is_insufficient_balance_error(exc) or is_model_unavailable_error(exc)):
            return
        cooldown_entry = None
        if provider_cooldowns is not None:
            cooldown_entry = provider_cooldowns.cooldown_for_model(model)
            if cooldown_entry is None:
                cooldown_entry = provider_cooldowns.record_error(model, exc)
        if cooldown_entry is None:
            router.mark_provider_unavailable(model.provider)
            proxy = proxy_holder.get("proxy") if proxy_holder is not None else None
            if proxy is not None:
                proxy.disable_provider(model.provider)
            demoted = demote_model_priority(models_file, model.name)
            if demoted:
                registry = build_registry(
                    models_file,
                    benchmark_catalog_path=benchmark_catalog_path,
                )
                router.replace_registry(registry)
                app = app_holder.get("app") if app_holder is not None else None
                if app is not None:
                    app.state.registry = registry
        logging.getLogger("llmrouter.runtime").warning(
            "%s provider '%s' for model '%s' after upstream error: %s",
            (
                f"Recorded {cooldown_entry.scope.value} cooldown"
                if cooldown_entry is not None
                else "Disabled"
            ),
            model.provider.value,
            model.name,
            exc,
        )

    return demoter


def _is_insufficient_balance_error(exc: ProviderError) -> bool:
    return is_quota_exhaustion_error(exc)


def build_providers(settings: Settings, registry: ModelRegistry) -> dict[Provider, BaseProvider]:
    """Instantiate providers required by the configured model catalog."""
    needed = {model.provider for model in registry.all()}
    providers: dict[Provider, BaseProvider] = {}

    if Provider.OLLAMA in needed and settings.providers.ollama.enabled:
        providers[Provider.OLLAMA] = _ollama(settings.providers.ollama)
    if Provider.OPENAI in needed and settings.providers.openai.enabled:
        api_key = resolve_api_key(settings.providers.openai, "OPENAI_API_KEY")
        if api_key:
            providers[Provider.OPENAI] = OpenAIProvider(
                api_key=api_key,
                base_url=settings.providers.openai.base_url,
                timeout=settings.providers.openai.timeout,
                max_retries=settings.providers.openai.max_retries,
            )
    if Provider.ZAI in needed and settings.providers.zai.enabled:
        api_key = resolve_api_key(settings.providers.zai, "ZAI_API_KEY")
        if api_key:
            providers[Provider.ZAI] = ZaiProvider(
                api_key=api_key,
                base_url=settings.providers.zai.base_url,
                timeout=settings.providers.zai.timeout,
                max_retries=settings.providers.zai.max_retries,
            )
    if Provider.GEMINI in needed and settings.providers.gemini.enabled:
        api_key = resolve_api_key(settings.providers.gemini, "GEMINI_API_KEY", "GOOGLE_API_KEY")
        if api_key:
            providers[Provider.GEMINI] = GeminiProvider(
                api_key=api_key,
                base_url=settings.providers.gemini.base_url,
                timeout=settings.providers.gemini.timeout,
                max_retries=settings.providers.gemini.max_retries,
            )
    if Provider.DEEPSEEK in needed and settings.providers.deepseek.enabled:
        api_key = resolve_api_key(settings.providers.deepseek, "DEEPSEEK_API_KEY")
        if api_key:
            providers[Provider.DEEPSEEK] = DeepSeekProvider(
                api_key=api_key,
                base_url=settings.providers.deepseek.base_url,
                timeout=settings.providers.deepseek.timeout,
                max_retries=settings.providers.deepseek.max_retries,
            )

    return providers


def _ollama(config: ProviderConfig) -> OllamaProvider:
    return OllamaProvider(
        api_key=resolve_api_key(config, "OLLAMA_API_KEY"),
        base_url=config.base_url,
        timeout=config.timeout,
        max_retries=config.max_retries,
        local_base_url=config.local_base_url,
    )


def _build_health_tracker(settings: Settings) -> ModelHealthTracker:
    """Create a health tracker from settings, choosing the right backend."""
    weights = HealthWeights(
        latency=settings.health.latency_weight,
        error=settings.health.error_weight,
        quality=settings.health.quality_weight,
        cost=settings.health.cost_weight,
    )
    backend = HealthBackend(settings.health.backend.lower())
    if backend == HealthBackend.SQLITE:
        store = SQLiteHealthStore(
            db_path=settings.health.db_path,
            ttl_minutes=settings.health.ttl_minutes,
        )
    elif backend == HealthBackend.REDIS:
        # Redis backend not yet implemented; fall back to memory with a warning.
        logging.getLogger("llmrouter.runtime").warning(
            "Redis health backend is not implemented yet; falling back to in-memory store"
        )
        store = InMemoryHealthStore()
    else:
        store = InMemoryHealthStore()

    quality_source = None
    if settings.evaluator.enabled:
        quality_source = ReviewQualitySource(
            db_path=settings.evaluator.db_path,
            window_minutes=settings.health.ttl_minutes,
        )
    return ModelHealthTracker(
        store=store,
        window_minutes=settings.health.window_minutes,
        weights=weights,
        quality_source=quality_source,
    )


def _scorer_weights(raw_weights: dict[str, float]) -> ScorerWeights:
    return ScorerWeights(
        length=raw_weights.get("length", 0.15),
        code_detection=raw_weights.get("code_detection", 0.25),
        complexity_keywords=raw_weights.get("complexity_keywords", 0.20),
        math_detection=raw_weights.get("math_detection", 0.20),
        language_complexity=raw_weights.get("language_complexity", 0.20),
    )
