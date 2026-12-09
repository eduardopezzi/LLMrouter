"""Ollama provider using the local OpenAI-compatible endpoint."""

from __future__ import annotations

from typing import Any

import httpx

from llmrouter.core.types import OLLAMA_CLOUD_MODEL_SUFFIXES
from llmrouter.providers.base import ProviderError, RetryableProviderError
from llmrouter.providers.openai_compatible import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    """Provider for a local Ollama server.

    Cloud models (``*:cloud`` or ``*-cloud``) are served by ``base_url`` (the Ollama that holds
    the cloud account).  When ``local_base_url`` is set, every other model is
    routed to that second Ollama (for example a GPU box on the LAN).  Without
    ``local_base_url`` everything goes through ``base_url`` as before.
    """

    DEFAULT_BASE_URL = "http://localhost:11434/v1"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        local_base_url: str | None = None,
    ) -> None:
        resolved_base_url = self._normalize_base_url(base_url or self.DEFAULT_BASE_URL)
        super().__init__(
            name="ollama",
            api_key=api_key,
            base_url=resolved_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        self._local_base_url = (
            self._normalize_base_url(local_base_url) if local_base_url else None
        )

    @property
    def has_separate_local_endpoint(self) -> bool:
        """Return whether local models use a different base URL from Cloud models."""
        return self._local_base_url is not None and self._local_base_url != self._base_url

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        """Normalize an Ollama root URL into its OpenAI-compatible ``/v1`` base."""
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = f"{normalized}/v1"
        return normalized

    def _resolve_base_url(self, model: str) -> str:
        """Return the OpenAI-compatible base URL that serves ``model``.

        Cloud models always stay on ``base_url``; local models use
        ``local_base_url`` when configured.  The URL is resolved per call, so
        concurrent requests never mutate shared provider state.
        """
        if self._local_base_url and not model.endswith(OLLAMA_CLOUD_MODEL_SUFFIXES):
            return self._local_base_url
        return self._base_url or self.DEFAULT_BASE_URL

    def _chat_base_url(self, model: str) -> str:
        """Hook used by the inherited OpenAI-compatible chat/stream/probe calls."""
        return self._resolve_base_url(model)

    def _build_headers(self) -> dict[str, str]:
        headers = super()._build_headers()
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def embeddings(
        self,
        *,
        model: str,
        inputs: list[str],
        dimensions: int | None = None,
        truncate: bool = True,
    ) -> tuple[list[list[float]], int]:
        """Generate embeddings with Ollama's native batch API.

        Ollama's chat API is OpenAI-compatible, but embeddings use its native
        ``/api/embed`` route. LLMrouter normalizes that response at its public
        OpenAI-compatible ``/v1/embeddings`` endpoint.  The target Ollama is
        resolved from ``model`` (cloud → ``base_url``, local →
        ``local_base_url`` when set).
        """
        native_base_url = self._resolve_base_url(model).removesuffix("/v1")
        payload: dict[str, Any] = {"model": model, "input": inputs, "truncate": truncate}
        if dimensions is not None:
            payload["dimensions"] = dimensions

        try:
            response = await self.client.post(
                f"{native_base_url}/api/embed",
                json=payload,
                headers=self._build_headers(),
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise RetryableProviderError(
                f"Could not connect to Ollama at {native_base_url}: {exc}",
                status_code=503,
                provider=self._name,
            ) from exc
        except httpx.TimeoutException as exc:
            raise RetryableProviderError(
                f"Ollama embedding request timed out after {self._timeout}s: {exc}",
                status_code=504,
                provider=self._name,
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text[:500]}",
                status_code=exc.response.status_code,
                provider=self._name,
            ) from exc
        except httpx.HTTPError as exc:
            raise RetryableProviderError(
                f"Transport error contacting Ollama embeddings: {exc}",
                status_code=502,
                provider=self._name,
            ) from exc

        body = response.json()
        raw_embeddings = body.get("embeddings") if isinstance(body, dict) else None
        if (
            not isinstance(raw_embeddings, list)
            or len(raw_embeddings) != len(inputs)
            or any(not isinstance(vector, list) or not vector for vector in raw_embeddings)
        ):
            raise ProviderError(
                "Ollama returned an invalid embedding batch",
                status_code=502,
                provider=self._name,
            )
        try:
            embeddings = [[float(value) for value in vector] for vector in raw_embeddings]
        except (TypeError, ValueError) as exc:
            raise ProviderError(
                "Ollama returned a non-numeric embedding value",
                status_code=502,
                provider=self._name,
            ) from exc

        prompt_tokens = body.get("prompt_eval_count", 0)
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
            prompt_tokens = 0
        return embeddings, max(0, prompt_tokens)
