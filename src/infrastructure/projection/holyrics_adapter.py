# src/infrastructure/projection/holyrics_adapter.py
from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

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

_TOKEN_QUERY_PATTERN = re.compile(r"([?&]token=)[^&\s\"']+", flags=re.IGNORECASE)
_REDACTED = "***REDACTED***"


def redact_holyrics_token(text: str, token: str = "") -> str:
    """Remove o token de query strings e ocorrencias literais em logs ou excecoes."""
    sanitized = _TOKEN_QUERY_PATTERN.sub(rf"\1{_REDACTED}", text)
    if token:
        sanitized = sanitized.replace(token, _REDACTED)
        encoded = quote(token, safe="")
        if encoded and encoded != token:
            sanitized = sanitized.replace(encoded, _REDACTED)
    return sanitized


class HolyricsTokenRedactionFilter(logging.Filter):
    """Filtro de logging que mascara tokens do Holyrics mantendo mensagens INFO."""

    def __init__(self) -> None:
        super().__init__()
        self._tokens: set[str] = set()

    def register_token(self, token: str) -> None:
        cleaned = token.strip()
        if cleaned:
            self._tokens.add(cleaned)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True

        sanitized = redact_holyrics_token(message)
        for token in self._tokens:
            sanitized = redact_holyrics_token(sanitized, token)

        if sanitized != message:
            record.msg = sanitized
            record.args = ()
        return True


_REDACTION_FILTER = HolyricsTokenRedactionFilter()


def install_holyrics_log_redaction_filter(token: str = "") -> None:
    """Instala de forma idempotente o filtro de redacao nos loggers HTTP e do adapter."""
    if token:
        _REDACTION_FILTER.register_token(token)
    for logger_name in ("httpx", "httpcore", __name__):
        target = logging.getLogger(logger_name)
        if _REDACTION_FILTER not in target.filters:
            target.addFilter(_REDACTION_FILTER)


class HolyricsAdapter(ProjectionPort):
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8091,
        token: str = "",
        timeout_seconds: float = 2.0,
        max_verses_per_request: int = 100,
        bible_version: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = f"http://{host}:{port}/api"
        self._token = token
        self._max_verses = max_verses_per_request
        cleaned_version = bible_version.strip() if bible_version is not None else ""
        self._bible_version: str | None = cleaned_version or None
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)
        install_holyrics_log_redaction_filter(token)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def show_verses(self, ref: BibleReference) -> None:
        if ref.verse_count > self._max_verses:
            raise VerseLimitExceededError(
                f"{ref.format_display()} contem {ref.verse_count} versiculos "
                f"(maximo {self._max_verses})."
            )
        ids = ref.to_holyrics_ids(max_verses=self._max_verses)
        payload: dict[str, Any] = {"ids": ids}
        if self._bible_version is not None:
            payload["version"] = self._bible_version
        await self._post_action("ShowVerse", payload)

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
            safe_detail = redact_holyrics_token(str(exc), self._token)
            raise ProjectionError(f"Erro HTTP ao comunicar com Holyrics: {safe_detail}") from exc

        if resp.status_code in (401, 403):
            raise ProjectionAuthError("Token recusado pela API Server do Holyrics.")
        if resp.status_code >= 400:
            raise ProjectionError(f"Holyrics retornou HTTP {resp.status_code} em {action}.")

        try:
            parsed: Any = resp.json() if resp.content else {}
        except ValueError as exc:
            raise ProjectionError(f"Resposta JSON invalida do Holyrics em {action}.") from exc
        if not isinstance(parsed, dict):
            raise ProjectionError(f"Formato inesperado na resposta do Holyrics em {action}.")

        if parsed.get("status") == "error":
            raw_msg = str(parsed.get("error", "erro desconhecido"))
            msg = redact_holyrics_token(raw_msg, self._token)
            if "token" in msg.lower() or "permission" in msg.lower():
                raise ProjectionAuthError(f"Holyrics recusou credencial/permissao: {msg}")
            raise ProjectionError(f"Erro reportado pelo Holyrics em {action}: {msg}")
        return parsed
