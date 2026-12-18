"""Application entrypoint."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmrouter.config import Settings
    from llmrouter.core.health import ModelHealthTracker


class _LazyASGIApp:
    """Build the web application only when an ASGI server receives a request.

    Keeping module import side-effect free lets maintenance commands, such as
    ``benchmarks-refresh``, run without parsing the independent model catalog.
    """

    def __init__(self) -> None:
        self._application: Any | None = None

    def _get_application(self) -> Any:
        if self._application is None:
            from llmrouter.runtime import build_app

            self._application = build_app()
        return self._application

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        await self._get_application()(scope, receive, send)


app = _LazyASGIApp()


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="LLMrouter — Multi-model LLM gateway with intelligent routing",
    )
    subparsers = parser.add_subparsers(dest="command")

    export_parser = subparsers.add_parser(
        "export-contracts",
        help="Export a cross-repository contract snapshot.",
    )
    export_parser.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="Model catalog path (default: from config).",
    )
    export_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="contracts/llmrouter.contract.json",
        help="Output JSON snapshot path.",
    )
    export_parser.add_argument(
        "--contracts-root",
        type=str,
        default=None,
        help="Shared contracts repository root. When set, output is PROJECT/FILENAME.",
    )
    export_parser.add_argument(
        "--project",
        type=str,
        default="llmrouter",
        help="Project folder inside --contracts-root; matched case-insensitively.",
    )
    export_parser.add_argument(
        "--filename",
        type=str,
        default="llmrouter.contract.json",
        help="Current contract filename inside the project folder.",
    )
    export_parser.add_argument(
        "--service",
        type=str,
        default="llmrouter",
        help="Logical service name in the snapshot.",
    )

    check_parser = subparsers.add_parser(
        "check-contracts",
        help="Fail when a new contract snapshot breaks a previous snapshot.",
    )
    check_parser.add_argument("previous", type=str, help="Previous JSON snapshot path.")
    check_parser.add_argument("current", type=str, help="Current JSON snapshot path.")

    diff_parser = subparsers.add_parser(
        "diff-contracts",
        help="Print contract differences without failing on breaking changes.",
    )
    diff_parser.add_argument("previous", type=str, help="Previous JSON snapshot path.")
    diff_parser.add_argument("current", type=str, help="Current JSON snapshot path.")

    publish_parser = subparsers.add_parser(
        "publish-contracts",
        help="Publish the current contract to the shared GitHub versions repository.",
    )
    publish_parser.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="Model catalog path (default: from config).",
    )
    publish_parser.add_argument(
        "--repo",
        type=str,
        default="https://github.com/Vieli-Tech/phoenix_versions.git",
        help="Shared GitHub versions repository URL.",
    )
    publish_parser.add_argument("--branch", type=str, default="main", help="Repository branch.")
    publish_parser.add_argument(
        "--project",
        type=str,
        default="llmrouter",
        help="Project folder; matched case-insensitively.",
    )
    publish_parser.add_argument(
        "--filename",
        type=str,
        default="llmrouter.contract.json",
        help="Current contract filename inside the project folder.",
    )
    publish_parser.add_argument(
        "--service",
        type=str,
        default="llmrouter",
        help="Logical service name in the snapshot.",
    )

    panel_parser = subparsers.add_parser(
        "panel",
        help="Open the routing configuration and statistics CLI panel.",
    )
    panel_parser.add_argument(
        "--tui",
        action="store_true",
        help="Open the full-screen Textual interface instead of the line CLI.",
    )
    panel_parser.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="Model catalog path (default: from config).",
    )
    panel_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Environment file updated by configuration actions.",
    )
    panel_parser.add_argument(
        "--stats",
        action="store_true",
        help="Print current routing configuration and statistics, then exit.",
    )
    panel_parser.add_argument(
        "--list-model-priorities",
        action="store_true",
        help="Print the highest-priority models, then exit.",
    )
    panel_parser.add_argument(
        "--benchmark-leaderboard",
        action="store_true",
        help="Print the top three configured models for each benchmark, then exit.",
    )
    panel_parser.add_argument(
        "--priority-limit",
        type=int,
        default=10,
        help="Number of model priorities to print with --list-model-priorities.",
    )
    panel_parser.add_argument(
        "--promote-model",
        type=str,
        default=None,
        help="Move a model to priority 1 in the model catalog, then exit.",
    )
    panel_parser.add_argument(
        "--set-strategy",
        choices=["cost", "quality", "balanced", "latency"],
        default=None,
        help="Persist routing strategy to the env file, then exit.",
    )
    panel_parser.add_argument(
        "--set-fallback-count",
        type=int,
        default=None,
        help="Persist fallback count to the env file, then exit.",
    )
    panel_parser.add_argument(
        "--set-provider-cost-order",
        type=str,
        default=None,
        help="Persist provider cost order, e.g. deepseek,zai,ollama.",
    )
    panel_parser.add_argument(
        "--set-rollout",
        nargs=2,
        metavar=("MODEL", "PCT"),
        default=None,
        help="Set rollout percentage for a model (0-100), e.g. glm-5.2 25.",
    )

    tui_parser = subparsers.add_parser(
        "tui",
        help="Open the full-screen interactive Textual operator console.",
    )
    tui_parser.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="Model catalog path (default: from config).",
    )
    tui_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Environment file updated by configuration actions.",
    )

    health_parser = subparsers.add_parser(
        "health",
        help="Show realtime per-model health metrics and HealthScore.",
    )
    health_parser.add_argument(
        "--backend",
        choices=["memory", "sqlite"],
        default="memory",
        help="Health storage backend to use.",
    )
    health_parser.add_argument(
        "--db-path",
        type=str,
        default="data/health.db",
        help="SQLite DB path when backend is sqlite.",
    )
    health_parser.add_argument(
        "--window-minutes",
        type=int,
        default=15,
        help="Sliding window in minutes for aggregation.",
    )
    health_parser.add_argument(
        "--json",
        action="store_true",
        help="Output metrics as JSON for scripting.",
    )

    semantic_parser = subparsers.add_parser(
        "semantic-inspect",
        help="Inspect the configured prompt scorer for a prompt.",
    )
    semantic_parser.add_argument("prompt", type=str, help="Prompt text to inspect.")
    semantic_parser.add_argument(
        "--json",
        action="store_true",
        help="Output scorer details as JSON.",
    )

    refresh_parser = subparsers.add_parser(
        "benchmarks-refresh",
        help="Refresh the local benchmark catalog from declared official sources.",
    )
    refresh_parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="Source definitions YAML (default: from config).",
    )
    refresh_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Generated local score catalog YAML (default: from config).",
    )
    refresh_parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; return status 1 when a catalog update is available.",
    )
    refresh_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-source network timeout in seconds.",
    )

    research_parser = subparsers.add_parser(
        "benchmarks-research",
        help="Research web evidence for configured models without benchmark scores.",
    )
    research_parser.add_argument(
        "--no-internet-search",
        action="store_true",
        help="Assess configured sources only; do not search the web for uncovered models.",
    )

    catalog_sync_parser = subparsers.add_parser(
        "catalog-sync",
        help="Discover local Ollama model changes and write review-only proposals.",
    )
    catalog_sync_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Proposal JSON path (default: from config).",
    )
    catalog_sync_parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; return status 1 when proposals are found.",
    )

    provider_sync_parser = subparsers.add_parser(
        "providers-sync",
        help="Check official provider docs/models and optionally rerank priorities.",
    )
    provider_sync_parser.add_argument(
        "--apply-priority",
        action="store_true",
        help="Apply the validated deterministic priority order to the model catalog.",
    )
    provider_sync_parser.add_argument(
        "--apply-catalog",
        action="store_true",
        help=(
            "Add discovered models and retire models absent from complete inventories "
            "or excluded by source allowlists/denylists."
        ),
    )
    provider_sync_parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; return status 1 when source or priority changes are found.",
    )
    provider_sync_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-source network timeout in seconds.",
    )

    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        default=False,
        help="Enable debug mode with detailed request/routing/decision logging.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Server host (default: from config, usually 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=None,
        help="Server port (default: from config, usually 12345).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        default=False,
        help="Enable auto-reload on file changes.",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=None,
        help="Number of Uvicorn worker processes (default: from config, usually 1).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the development server."""
    args = _parse_args()
    from llmrouter.config import get_settings, reload_settings

    settings = get_settings()

    if args.command == "export-contracts":
        from llmrouter.cross_repository import ContractRegistry, resolve_project_contract_path
        from llmrouter.runtime import build_registry

        registry = build_registry(
            args.models_file or settings.models_file,
            benchmark_catalog_path=settings.benchmarks.catalog_path,
        )
        output = (
            resolve_project_contract_path(
                args.contracts_root,
                args.project,
                args.filename,
                create=True,
            )
            if args.contracts_root
            else args.output
        )
        ContractRegistry(registry=registry, service_name=args.service).write_snapshot(output)
        print(f"Exported contract snapshot to {output}")
        return

    if args.command in {"check-contracts", "diff-contracts"}:
        from llmrouter.cross_repository import BreakingChangeDetector, format_contract_changes

        result = BreakingChangeDetector().compare_files(args.previous, args.current)
        print(format_contract_changes(result))
        if args.command == "check-contracts" and not result.is_compatible:
            sys.exit(1)
        return

    if args.command == "tui" or (args.command == "panel" and args.tui):
        try:
            from llmrouter.tui import run_tui
        except ModuleNotFoundError as exc:
            if exc.name == "textual":
                print(
                    "The Textual TUI is not installed. "
                    "Install it with: pip install textual"
                )
                return
            raise
        run_tui(
            settings,
            models_file=args.models_file,
            env_file=args.env_file,
        )
        return

    if args.command == "publish-contracts":
        from llmrouter.contract_publisher import ContractPublisher
        from llmrouter.runtime import build_registry

        registry = build_registry(
            args.models_file or settings.models_file,
            benchmark_catalog_path=settings.benchmarks.catalog_path,
        )
        result = ContractPublisher(
            repository_url=args.repo,
            branch=args.branch,
            project=args.project,
            filename=args.filename,
            service_name=args.service,
        ).publish(registry)
        if result.changed:
            print(f"Published contract {result.contract_path} at {result.commit_sha}")
        else:
            print(f"Contract already up to date: {result.contract_path}")
        return

    if args.command == "panel":
        from llmrouter.cli_panel import (
            promote_model_priority,
            render_benchmark_leaderboards,
            render_model_priorities,
            render_panel_summary,
            run_interactive_panel,
            set_fallback_count,
            set_model_rollout_percentage,
            set_provider_cost_order,
            set_routing_strategy,
        )
        from llmrouter.runtime import build_registry

        models_file = args.models_file or settings.models_file
        registry = build_registry(
            models_file,
            benchmark_catalog_path=settings.benchmarks.catalog_path,
        )
        health_tracker = (
            _build_health_tracker_from_settings(settings) if settings.health.enabled else None
        )
        changed = False
        if args.list_model_priorities:
            print(render_model_priorities(registry, limit=args.priority_limit))
            return
        if args.benchmark_leaderboard:
            print(render_benchmark_leaderboards(registry, limit=3))
            return
        if args.promote_model:
            promote_model_priority(models_file, args.promote_model)
            print(f"Promoted model to priority 1: {args.promote_model}")
            registry = build_registry(
                models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
            )
            print(render_model_priorities(registry, limit=args.priority_limit))
            return
        if args.set_strategy:
            set_routing_strategy(args.env_file, args.set_strategy)
            print(f"Updated routing strategy: {args.set_strategy}")
            changed = True
        if args.set_fallback_count is not None:
            set_fallback_count(args.env_file, args.set_fallback_count)
            print(f"Updated fallback count: {args.set_fallback_count}")
            changed = True
        if args.set_provider_cost_order:
            providers = [
                item.strip() for item in args.set_provider_cost_order.split(",") if item.strip()
            ]
            set_provider_cost_order(args.env_file, providers)
            print(f"Updated provider cost order: {', '.join(providers)}")
            changed = True
        if args.set_rollout:
            rollout_model, rollout_pct_str = args.set_rollout
            try:
                rollout_pct = float(rollout_pct_str)
            except ValueError:
                print(f"Error: invalid percentage '{rollout_pct_str}'")
                return
            set_model_rollout_percentage(models_file, rollout_model, rollout_pct)
            print(f"Set rollout_percentage={rollout_pct:g} for {rollout_model}")
            registry = build_registry(
                models_file,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
            )
            print(render_model_priorities(registry, limit=args.priority_limit))
            return
        if args.stats or changed:
            if changed:
                settings = reload_settings()
            print(render_panel_summary(settings, registry))
            return
        run_interactive_panel(
            settings, registry, health_tracker=health_tracker, env_path=args.env_file
        )
        return

    if args.command == "health":
        import asyncio
        import json

        from llmrouter.cli_panel import render_model_health

        tracker = _build_health_tracker(args)
        rows = asyncio.run(tracker.list_health())
        scores = asyncio.run(tracker.score_map())
        if args.json:
            payload = {
                "window_minutes": tracker.window_minutes,
                "models": [{**h.to_dict(), "score": scores.get(h.model_name, None)} for h in rows],
            }
            print(json.dumps(payload, indent=2, default=str))
        else:
            print(render_model_health(tracker))
            if rows:
                print()
                print("Composite HealthScore (higher is better)")
                for h in rows:
                    score = scores.get(h.model_name)
                    score_str = f"{score.score:.4f}" if score else "n/a"
                    print(f"  {h.model_name}: {score_str}")
        return

    if args.command == "semantic-inspect":
        import json

        from llmrouter.runtime import _build_scorer

        scoring = _build_scorer(settings).score(args.prompt)
        payload = _semantic_inspect_payload(scoring)
        if args.json:
            print(json.dumps(payload, indent=2, default=str))
        else:
            print(f"score: {payload['score']}")
            print(f"tier: {payload['tier']}")
            print(f"complexity_level: {payload['complexity_level']}")
            print(f"task_type: {payload['task_type']}")
            print(f"semantic_role: {payload['semantic_role']}")
            print(f"semantic_confidence: {payload['semantic_confidence']}")
            print(f"semantic_used: {payload['semantic_used']}")
            print(f"benchmark_top: {payload['benchmark_top']}")
            print(f"benchmark_affinities: {payload['benchmark_affinities']}")
            print(f"benchmark_used: {payload['benchmark_used']}")
        return

    if args.command == "benchmarks-refresh":
        from llmrouter.benchmark_catalog import BenchmarkRefreshError, refresh_benchmark_catalog

        try:
            report = refresh_benchmark_catalog(
                args.sources or settings.benchmarks.sources_path,
                args.output or settings.benchmarks.catalog_path,
                timeout=args.timeout,
                write=not args.check,
            )
        except BenchmarkRefreshError as exc:
            print(f"Benchmark refresh failed: {exc}", file=sys.stderr)
            sys.exit(2)
        status = "changed" if report.changed else "up to date"
        print(
            f"Benchmark catalog {status}: {report.models_updated} model(s), "
            f"{report.scores_updated} score(s) checked ({report.output_path})"
        )
        if args.check and report.changed:
            sys.exit(1)
        return

    if args.command == "benchmarks-research":
        import asyncio
        from functools import partial

        from llmrouter.benchmark_research import BenchmarkResearcher, BenchmarkResearchReport
        from llmrouter.runtime import build_app, routed_completion

        async def run_research() -> BenchmarkResearchReport:
            runtime = build_app(settings)
            try:
                researcher = BenchmarkResearcher(
                    completion=partial(
                        routed_completion, runtime.state.router, runtime.state.proxy
                    ),
                    timeout=settings.benchmarks.research_timeout_seconds,
                    proposal_path=settings.benchmarks.research_proposals_path,
                    models_path=settings.models_file,
                    internet_search_enabled=(
                        settings.benchmarks.research_internet_search_enabled
                        and not args.no_internet_search
                    ),
                    internet_search_max_results=settings.benchmarks.research_internet_search_max_results,
                )
                return await researcher.research(
                    settings.benchmarks.sources_path,
                    settings.benchmarks.catalog_path,
                )
            finally:
                await runtime.state.proxy.close()

        try:
            report = asyncio.run(run_research())
        except Exception as exc:
            print(f"Benchmark research failed: {exc}", file=sys.stderr)
            sys.exit(2)
        print(
            "Benchmark research proposals written: "
            f"{report.source_proposals} source(s), {report.model_proposals} model(s) "
            f"({report.output_path})"
        )
        return

    if args.command == "catalog-sync":
        import httpx

        from llmrouter.model_catalog import (
            configured_models,
            fetch_ollama_local_inventory,
            reconcile_ollama_local_models,
            write_catalog_proposals,
        )

        models = configured_models(settings.models_file)
        base_url = settings.providers.ollama.base_url or "http://localhost:11434"
        try:
            inventory = fetch_ollama_local_inventory(base_url)
        except httpx.HTTPError as exc:
            print(f"Ollama inventory failed: {exc}", file=sys.stderr)
            sys.exit(2)
        proposals = reconcile_ollama_local_models(models, inventory)
        if args.check:
            print(
                f"Catalog inventory: {len(inventory)} local model(s), "
                f"{len(proposals)} proposal(s)"
            )
            if proposals:
                sys.exit(1)
            return
        report = write_catalog_proposals(
            args.output or settings.benchmarks.model_catalog_proposals_path,
            configured_models=len(models),
            inventory=inventory,
            proposals=proposals,
        )
        print(
            f"Catalog proposals written: {len(report.proposals)} proposal(s) "
            f"({report.output_path}); active catalog unchanged"
        )
        return

    if args.command == "providers-sync":
        from llmrouter.provider_catalog import refresh_provider_catalog

        try:
            report = refresh_provider_catalog(
                settings.benchmarks.provider_sources_path,
                settings.models_file,
                settings.benchmarks.provider_snapshot_path,
                settings.benchmarks.provider_report_path,
                strategy=settings.routing.strategy.value,
                provider_cost_order=settings.routing.provider_cost_order,
                benchmark_catalog_path=settings.benchmarks.catalog_path,
                timeout=args.timeout,
                apply_priority=args.apply_priority and not args.check,
                apply_catalog=args.apply_catalog and not args.check,
                write=not args.check,
            )
        except Exception as exc:
            print(f"Provider catalog sync failed: {exc}", file=sys.stderr)
            sys.exit(2)
        additions_label = (
            "added" if args.apply_catalog and not args.check else "new model proposal(s)"
        )
        print(
            f"Provider sync: {report.sources_checked} source(s), "
            f"{report.sources_changed} changed, {len(report.new_models)} {additions_label}, "
            f"{len(report.reactivated_models)} reactivated, "
            f"{len(report.removed_models)} retired/possible removal(s), "
            f"{len(report.priority_changes)} priority change(s)"
        )
        for item in report.new_models:
            label = "Added" if args.apply_catalog and not args.check else "Proposal"
            print(f"  {label}: {item['model']} (initial rollout 0%)")
        if report.source_errors:
            for error in report.source_errors:
                print(
                    f"  source error [{error['provider']}]: {error['url']} — {error['error']}",
                    file=sys.stderr,
                )
        if args.check and report.changed:
            sys.exit(1)
        return

    # Configure logging based on --debug flag
    import uvicorn

    from llmrouter.logging_config import setup_logging

    setup_logging(debug=args.debug)
    if args.debug:
        logging.getLogger("llmrouter").info("Debug mode ENABLED — detailed logging active")

    host = args.host or settings.server.host
    port = args.port or settings.server.port
    reload = args.reload or settings.debug
    workers = max(args.workers or settings.server.workers, 1)
    if reload and workers > 1:
        logging.getLogger("llmrouter").warning(
            "Reload mode does not support multiple workers; using workers=1"
        )
        workers = 1

    uvicorn.run(
        "llmrouter.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_level="debug" if args.debug else "info",
    )


def _build_health_tracker_from_settings(settings: Settings) -> ModelHealthTracker:
    """Build a tracker using the same health backend as the running service."""
    from llmrouter.runtime import _build_health_tracker as build_configured_health_tracker

    return build_configured_health_tracker(settings)


def _build_health_tracker(args: argparse.Namespace) -> ModelHealthTracker:
    """Build a health tracker from CLI arguments."""
    from llmrouter.core.health import (
        HealthWeights,
        InMemoryHealthStore,
        ModelHealthTracker,
        SQLiteHealthStore,
    )

    if args.backend == "sqlite":
        store = SQLiteHealthStore(db_path=args.db_path)
    else:
        store = InMemoryHealthStore()
    return ModelHealthTracker(
        store=store,
        window_minutes=args.window_minutes,
        weights=HealthWeights(),
    )


def _semantic_inspect_payload(scoring: object) -> dict[str, object]:
    signals = dict(getattr(scoring, "signals", {}) or {})
    confidence = signals.get("semantic_confidence", 0.0)
    try:
        semantic_confidence = float(confidence or 0.0)
    except (TypeError, ValueError):
        semantic_confidence = 0.0
    return {
        "score": getattr(scoring, "score", 0.0),
        "tier": getattr(getattr(scoring, "tier", None), "value", None),
        "complexity_level": signals.get("complexity_level", "unknown"),
        "task_type": signals.get("task_type", "general"),
        "semantic_role": signals.get("semantic_role", "none"),
        "semantic_confidence": semantic_confidence,
        "semantic_used": bool(signals.get("semantic_used", False)),
        "benchmark_top": signals.get("benchmark_top", "none"),
        "benchmark_affinities": signals.get("benchmark_affinities", {}),
        "benchmark_used": bool(signals.get("benchmark_used", False)),
        "signals": signals,
    }


if __name__ == "__main__":
    main()
