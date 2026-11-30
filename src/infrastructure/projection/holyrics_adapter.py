# src/infrastructure/projection/holyrics_adapter.py
from __future__ import annotations

from typing import Any

import httpx

from src.domain.bible.models import BibleReference
from src.usecase.ports.projection import (
    ProjectionAuthError,
    ProjectionError,
    ProjectionOfflineError,
    ProjectionPort,
    ProjectionTimeoutError,
    VerseLimitExceededError,
)


class HolyricsAdapter(ProjectionPort):
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8091,
        token: str = "",
        timeout_seconds: float = 2.0,
        max_verses_per_request: int = 100,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = f"http://{host}:{port}/api"
        self._token = token
        self._max_verses = max_verses_per_request
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def show_verses(self, ref: BibleReference) -> None:
        if ref.verse_count > self._max_verses:
            raise VerseLimitExceededError(
                f"{ref.format_display()} contem {ref.verse_count} versiculos (maximo {self._max_verses})."
            )
        ids = ref.to_holyrics_ids(max_verses=self._max_verses)
        await self._post_action("ShowVerse", {"ids": ids})

    async def next_slide(self) -> None:
        await self._post_action("ActionNext", {})

    async def previous_slide(self) -> None:
        await self._post_action("ActionPrevious", {})

    async def clear_screen(self) -> None:
        await self._post_action("CloseCurrentPresentation", {})

    async def health_check(self) -> bool:
        try:
            await self._post_action("GetCurrentPresentation", {})
            return True
        except ProjectionError:
            return False

    async def _post_action(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}/{action}"
        try:
            resp = await self._client.post(
                url,
                params={"token": self._token},
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ProjectionTimeoutError(f"Timeout ao chamar Holyrics ({action}).") from exc
        except httpx.ConnectError as exc:
            raise ProjectionOfflineError("Holyrics API Server offline ou porta incorreta.") from exc
        except httpx.HTTPError as exc:
            raise ProjectionError(f"Erro HTTP ao comunicar com Holyrics: {exc}") from exc

        if resp.status_code in (401, 403):
            raise ProjectionAuthError("Token recusado pela API Server do Holyrics.")
        if resp.status_code >= 400:
            raise ProjectionError(f"Holyrics retornou HTTP {resp.status_code} em {action}.")

        data: dict[str, Any] = resp.json() if resp.content else {}
        if data.get("status") == "error":
            msg = str(data.get("error", "erro desconhecido"))
            if "token" in msg.lower() or "permission" in msg.lower():
                raise ProjectionAuthError(f"Holyrics recusou credencial/permissao: {msg}")
            raise ProjectionError(f"Erro reportado pelo Holyrics em {action}: {msg}")
        return data
