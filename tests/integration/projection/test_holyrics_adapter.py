# tests/integration/projection/test_holyrics_adapter.py
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
                    "host": "[IP_ADDRESS]",
                    "port": 8091,
                    "token": "PREENCHER_TOKEN_LOCAL",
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
