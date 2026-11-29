"""Keenable provider — optional web search for DeepSearch.

Opt-in only: used when ``KEENABLE_API_KEY`` is set *and* ``keenable`` appears in
``WEB_SEARCH_PROVIDERS``. The default provider order is unchanged.

API contract (https://docs.keenable.ai):

* ``POST https://api.keenable.ai/v1/search``
* key goes in the ``X-API-Key`` header
* body ``{"query", "max_results"}`` plus optional ``published_after``, which
  takes a relative delta such as ``1d``, ``1w``, ``1mo`` or ``1y``; unknown
  parameters return HTTP 400
* page text is in ``snippet``; ``description`` is empty; ``published_at`` is
  the publish date when known
* keyed requests are logged under Keenable's default data policy; only an
  Enterprise zero-data-retention agreement differs
  (https://docs.keenable.ai/data-privacy)
"""

from __future__ import annotations

import os
import threading
from typing import Any

import httpx

from backend.app.tools.web_search.base import (
    SearchResult,
    WebSearchProvider,
    normalize_time_range,
)

KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
KEENABLE_TIMEOUT_SECONDS = 15.0
KEENABLE_TITLE = "CiteProof"
# normalize_time_range values -> Keenable relative ``published_after`` deltas.
KEENABLE_PUBLISHED_AFTER = {"day": "1d", "week": "1w", "month": "1mo", "year": "1y"}

_client: httpx.Client | None = None
_client_lock = threading.Lock()


class KeenableError(RuntimeError):
    """Raised when Keenable reports a transport or API failure."""


def http_client() -> httpx.Client:
    """Return the shared HTTP client, creating it on first use."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(timeout=KEENABLE_TIMEOUT_SECONDS)
    return _client


def _api_key() -> str:
    return (os.getenv("KEENABLE_API_KEY") or "").strip()


def map_keenable_response(payload: Any) -> list[SearchResult]:
    """Map Keenable ``results`` onto ``SearchResult``."""
    if not isinstance(payload, dict):
        return []
    results: list[SearchResult] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        snippet = str(item.get("snippet") or item.get("description") or "").strip()
        published = item.get("published_at")
        results.append(
            SearchResult(
                title=str(item.get("title") or url).strip(),
                url=url,
                snippet=snippet,
                provider="keenable",
                published_date=str(published) if published else None,
            )
        )
    return results


class KeenableProvider(WebSearchProvider):
    """Keenable web search. Opt-in via ``WEB_SEARCH_PROVIDERS``."""

    name = "keenable"
    display_name = "Keenable"

    def __init__(self, client: httpx.Client | None = None) -> None:
        # ``client`` is a test seam; production code uses the lazy shared client.
        self._client = client

    def is_configured(self) -> bool:
        return bool(_api_key())

    def search(
        self,
        query: str,
        *,
        max_results: int = 4,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        """Return Keenable results, or fail so ``run_search`` can fall back."""
        key = _api_key()
        if not key:
            raise KeenableError("KEENABLE_API_KEY is not set")
        body: dict[str, Any] = {"query": query, "max_results": max_results}
        window = normalize_time_range(time_range)
        if window is not None:
            body["published_after"] = KEENABLE_PUBLISHED_AFTER[window]
        client = self._client or http_client()
        try:
            response = client.post(
                KEENABLE_SEARCH_URL,
                headers={
                    "X-API-Key": key,
                    "Content-Type": "application/json",
                    "X-Keenable-Title": KEENABLE_TITLE,
                },
                json=body,
            )
        except httpx.HTTPError as exc:
            raise KeenableError(f"Keenable request failed: {exc}") from exc
        if response.status_code != 200:
            detail = response.text[:200]
            raise KeenableError(
                f"Keenable search failed (HTTP {response.status_code}): {detail}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise KeenableError("Keenable returned a non-JSON response") from exc
        return map_keenable_response(payload)
