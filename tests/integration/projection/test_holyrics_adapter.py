# tests/integration/projection/test_holyrics_adapter.py
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from src.domain.bible.models import BibleReference
from src.infrastructure.projection.holyrics_adapter import HolyricsAdapter
from src.infrastructure.projection.registry import (
    NullProjectionAdapter,
    ProjectionRegistryError,
    UnknownProjectionAdapterError,
    create_default_projection_registry,
)
from src.usecase.ports.projection import (
    ProjectionAuthError,
    ProjectionError,
    ProjectionOfflineError,
    ProjectionPort,
    ProjectionTimeoutError,
    VerseLimitExceededError,
)
from tests.simulators.holyrics_mock_server import HolyricsMockServer

CONTRACT_TOKEN = "contract-secret-token"


async def test_holyrics_adapter_bbcccvvv_and_navigation_contract() -> None:
    async with HolyricsMockServer(expected_token=CONTRACT_TOKEN) as server:
        adapter = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token=CONTRACT_TOKEN,
            timeout_seconds=1.5,
        )

        assert await adapter.health_check() is True

        ref = BibleReference(
            book_id=19,
            book_name="Salmos",
            chapter=23,
            verse_start=1,
            verse_end=6,
        )
        await adapter.show_verses(ref)

        show_calls = server.get_calls("ShowVerse")
        assert len(show_calls) == 1
        assert show_calls[0].token == CONTRACT_TOKEN
        assert show_calls[0].payload == {
            "ids": [
                "19023001",
                "19023002",
                "19023003",
                "19023004",
                "19023005",
                "19023006",
            ]
        }

        await adapter.next_slide()
        assert server.current_slide_index == 1

        await adapter.previous_slide()
        assert server.current_slide_index == 0

        await adapter.clear_screen()
        assert server.is_displaying is False
        assert len(server.get_calls("CloseCurrentPresentation")) == 1


async def test_holyrics_adapter_enforces_100_verse_limit() -> None:
    async with HolyricsMockServer(expected_token=CONTRACT_TOKEN) as server:
        adapter = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token=CONTRACT_TOKEN,
            max_verses_per_request=100,
        )

        # Exatos 100 versiculos -> permitido pela API do Holyrics
        exact_100 = BibleReference(19, "Salmos", 119, 1, 100)
        await adapter.show_verses(exact_100)
        assert len(server.displayed_verse_ids) == 100
        assert server.displayed_verse_ids[0] == "19119001"
        assert server.displayed_verse_ids[-1] == "19119100"

        server.clear_calls()

        # 101 versiculos -> bloqueado localmente sem enviar requisicao HTTP
        over_limit = BibleReference(19, "Salmos", 119, 1, 101)
        with pytest.raises(VerseLimitExceededError):
            await adapter.show_verses(over_limit)
        assert server.get_calls("ShowVerse") == []


async def test_holyrics_adapter_maps_auth_http_timeout_and_offline_errors() -> None:
    async with HolyricsMockServer(expected_token=CONTRACT_TOKEN) as server:
        # 1. Erro de token retornado como JSON {"status": "error"} (padrao Holyrics)
        bad_token_adapter = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token="wrong-token",
            timeout_seconds=1.0,
        )
        with pytest.raises(ProjectionAuthError):
            await bad_token_adapter.next_slide()

        # 2. Erro de token retornado como HTTP 401
        server.set_expected_token(CONTRACT_TOKEN, as_http_401=True)
        with pytest.raises(ProjectionAuthError):
            await bad_token_adapter.next_slide()

        # 3. Erro interno HTTP 500 -> ProjectionError tipado
        ok_adapter = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token=CONTRACT_TOKEN,
            timeout_seconds=0.15,
        )
        server.inject_next_failure(http_status=500, holyrics_error="internal error")
        with pytest.raises(ProjectionError):
            await ok_adapter.next_slide()

        # 4. Resposta lenta acima do timeout configurado -> ProjectionTimeoutError
        server.set_response_delay(0.45)
        with pytest.raises(ProjectionTimeoutError):
            await ok_adapter.next_slide()
        server.set_response_delay(0.0)

        # 5. Holyrics fechado -> ProjectionOfflineError e health_check() == False
        closed_host = server.host
        closed_port = server.port
    offline_adapter = HolyricsAdapter(
        host=closed_host,
        port=closed_port,
        token=CONTRACT_TOKEN,
        timeout_seconds=0.3,
    )
    assert await offline_adapter.health_check() is False
    with pytest.raises(ProjectionOfflineError):
        await offline_adapter.clear_screen()


def test_projection_registry_validation_and_extensibility() -> None:
    registry = create_default_projection_registry()
    assert registry.available_adapters == ("holyrics", "null")

    # Recusa token placeholder do config.example.yaml (fail-closed)
    with pytest.raises(ProjectionRegistryError):
        registry.create_from_projection_section(
            {
                "active_adapter": "holyrics",
                "holyrics": {
                    "host": "127.0.0.1",
                    "port": 8091,
                    "token": "PREENCHER_TOKEN_LOCAL",
                },
            }
        )

    # Recusa host placeholder (fail-closed)
    with pytest.raises(ProjectionRegistryError):
        registry.create_from_projection_section(
            {
                "active_adapter": "holyrics",
                "holyrics": {
                    "host": "[IP_ADDRESS]",
                    "port": 8091,
                    "token": "valid-token",
                },
            }
        )

    # Recusa adapter inexistente
    with pytest.raises(UnknownProjectionAdapterError):
        registry.create("freeshow")

    # Permite plugar novo adapter (ex.: FreeShow) sem alterar use cases
    def _fake_freeshow_factory(_cfg: Mapping[str, Any]) -> ProjectionPort:
        return NullProjectionAdapter()

    registry.register("freeshow", _fake_freeshow_factory)
    name, instance = registry.create_from_projection_section(
        {"active_adapter": "FreeShow", "freeshow": {"port": 5505}}
    )
    assert name == "freeshow"
    assert isinstance(instance, NullProjectionAdapter)


async def test_holyrics_token_redacted_in_info_logs_and_exceptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_token = "super-secret-holyrics-token-98765"
    async with HolyricsMockServer(expected_token=secret_token) as server:
        adapter = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token=secret_token,
            timeout_seconds=1.5,
        )
        try:
            with caplog.at_level(logging.INFO, logger="httpx"):
                await adapter.show_verses(BibleReference(43, "João", 3, 16, 16))
        finally:
            await adapter.aclose()

        # Token real alcancou o mock HTTP
        calls = server.get_calls("ShowVerse")
        assert len(calls) == 1
        assert calls[0].token == secret_token

        # Logs INFO do httpx permanecem ativos, mas token foi redigido
        httpx_records = [r.getMessage() for r in caplog.records if r.name == "httpx"]
        assert any("ShowVerse" in msg for msg in httpx_records)
        assert any("***REDACTED***" in msg for msg in httpx_records)
        assert all(secret_token not in msg for msg in httpx_records)

    # Erro generico httpx.HTTPError tambem redige o token na mensagem da excecao
    async def _raise_http_error(request: httpx.Request) -> httpx.Response:
        raise httpx.HTTPError(f"boom calling {request.url}")

    transport = httpx.MockTransport(_raise_http_error)
    async with httpx.AsyncClient(transport=transport) as custom_client:
        err_adapter = HolyricsAdapter(
            host="127.0.0.1",
            port=8091,
            token=secret_token,
            client=custom_client,
        )
        with pytest.raises(ProjectionError) as exc_info:
            await err_adapter.next_slide()
        assert secret_token not in str(exc_info.value)
        assert "***REDACTED***" in str(exc_info.value)


async def test_holyrics_adapter_optional_bible_version_payload() -> None:
    async with HolyricsMockServer(expected_token=CONTRACT_TOKEN) as server:
        ref = BibleReference(43, "João", 3, 16, 16)
        adapter_with_ver = HolyricsAdapter(
            host=server.host,
            port=server.port,
            token=CONTRACT_TOKEN,
            bible_version="NVI",
        )
        try:
            await adapter_with_ver.show_verses(ref)
        finally:
            await adapter_with_ver.aclose()

        calls = server.get_calls("ShowVerse")
        assert len(calls) == 1
        assert calls[0].payload == {"ids": ["43003016"], "version": "NVI"}
