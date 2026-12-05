# tests/e2e/test_manual_demo.py
from __future__ import annotations

import logging

import httpx
import pytest

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.projection.registry import NullProjectionAdapter
from src.interface.web.server import create_app
from src.usecase.session.queue_manager import SessionOrchestrator
from tests.simulators.fake_transcript_source import FakeTranscriptSource
from tests.simulators.manual_demo import (
    DEMO_HOLYRICS_TOKEN,
    cli_main,
    create_demo_app,
    validate_loopback_host,
)


def test_demo_rejects_non_loopback_hosts() -> None:
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert validate_loopback_host("localhost") == "localhost"

    for bad_host in ("0.0.0.0", "192.168.1.50", "example.com"):
        with pytest.raises(ValueError, match="loopback"):
            validate_loopback_host(bad_host)
        assert cli_main(["--host", bad_host]) == 2


async def test_production_app_exposes_no_demo_routes() -> None:
    catalog = BibleCatalog([BookEntry(43, "João", ("joao",), (51, 25, 36))])
    projection = NullProjectionAdapter()
    orchestrator = SessionOrchestrator(catalog, TranscriptParser(catalog), projection)
    app = create_app(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=FakeTranscriptSource(),
        projection=projection,
        health_poll_seconds=0.0,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost",
        ) as client,
    ):
        assert (await client.get("/")).status_code == 200
        assert (await client.get("/demo")).status_code == 404
        assert (await client.post("/demo/next")).status_code == 404
        assert (await client.get("/demo/mock")).status_code == 404


async def test_manual_demo_steps_16_segments_redacts_token_and_resets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app1, ctx1 = create_demo_app(health_poll_seconds=0.0)
    try:
        async with (
            app1.router.lifespan_context(app1),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app1),
                base_url="http://127.0.0.1",
            ) as client,
        ):
            demo_page = await client.get("/demo")
            assert demo_page.status_code == 200
            assert "operator-frame" in demo_page.text
            assert (await client.get("/")).status_code == 200

            health = await client.get("/api/health?refresh=true")
            assert health.status_code == 200
            assert health.json()["projection"]["online"] is True

            status_0 = (await client.get("/demo/status")).json()
            assert status_0["index"] == 0
            assert status_0["total"] == 16
            assert status_0["done"] is False
            assert DEMO_HOLYRICS_TOKEN not in str(status_0)

            with caplog.at_level(logging.INFO, logger="httpx"):
                for expected_idx in range(1, 17):
                    step = await client.post("/demo/next")
                    assert step.status_code == 200
                    payload = step.json()
                    assert payload["done"] is False
                    assert payload["index"] == expected_idx
                    assert payload["total"] == 16
                    assert payload["segment_id"]
                    assert payload["text"]
                    assert payload["phase"]

                    if payload["segment_id"] == "seg-010" and payload["is_final"] is True:
                        q_item = (await client.get("/api/state")).json()["queue"][0]
                        assert (
                            await client.post(f"/api/queue/{q_item['item_id']}/confirm")
                        ).status_code == 200

            # Pos-conclusao retorna done=True sem erro
            after_end = (await client.post("/demo/next")).json()
            assert after_end["done"] is True
            assert after_end["remaining"] == 0

            # Inspecao do mock mostra chamadas sem expor o token
            mock_resp = await client.get("/demo/mock")
            assert mock_resp.status_code == 200
            mock_json = mock_resp.json()
            assert mock_json["call_count"] >= 2
            assert DEMO_HOLYRICS_TOKEN not in mock_resp.text

        # Shutdown limpou servidor mock
        with pytest.raises(RuntimeError):
            _ = ctx1.mock_server.port

        # Logs HTTP INFO nao vazam token
        for rec in caplog.records:
            assert DEMO_HOLYRICS_TOKEN not in rec.getMessage()
    finally:
        ctx1.close()

    # Nova instancia reinicia sequencia do zero
    app2, ctx2 = create_demo_app(health_poll_seconds=0.0)
    try:
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2),
                base_url="http://127.0.0.1",
            ) as client2,
        ):
            status_reset = (await client2.get("/demo/status")).json()
            assert status_reset["index"] == 0
            assert status_reset["total"] == 16
            assert (await client2.get("/demo/mock")).json()["call_count"] == 0
    finally:
        ctx2.close()
