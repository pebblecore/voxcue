# tests/e2e/test_sermon_flow.py
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.projection.holyrics_adapter import HolyricsAdapter
from src.interface.web.server import create_app
from src.usecase.ports.transcript_source import TranscriptSegment
from src.usecase.session.queue_manager import SessionOrchestrator
from tests.simulators.fake_transcript_source import FakeTranscriptSource
from tests.simulators.holyrics_mock_server import HolyricsMockServer

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "sermon_transcripts.json"
TEST_TOKEN = "holyrics-local-e2e-token"


@pytest.fixture
def sermon_catalog() -> BibleCatalog:
    """Catalogo canonico cobrindo os livros exercitados na sessao de sermao."""
    psalms_verses = [6] * 150
    psalms_verses[22] = 6  # Salmo 23
    psalms_verses[118] = 176  # Salmo 119

    romans_verses = [32, 29, 31, 25, 21, 23, 25, 39, 33, 21, 36, 21, 14, 23, 33, 27]
    first_cor_verses = [31, 16, 23, 21, 13, 20, 40, 13, 27, 33, 34, 31, 13, 40, 58, 24]
    john_verses = [
        51,
        25,
        36,
        54,
        47,
        71,
        53,
        59,
        41,
        42,
        57,
        50,
        38,
        31,
        27,
        33,
        26,
        40,
        42,
        31,
        25,
    ]

    return BibleCatalog(
        books=[
            BookEntry(
                book_id=19,
                name="Salmos",
                aliases=("salmo", "salmos"),
                chapter_verses=tuple(psalms_verses),
            ),
            BookEntry(
                book_id=43,
                name="João",
                aliases=("joao", "evangelho de joao"),
                chapter_verses=tuple(john_verses),
                requires_context_without_verse=True,
            ),
            BookEntry(
                book_id=45,
                name="Romanos",
                aliases=("romanos", "carta aos romanos"),
                chapter_verses=tuple(romans_verses),
            ),
            BookEntry(
                book_id=46,
                name="1 Coríntios",
                aliases=("1 corintios", "primeira carta aos corintios"),
                chapter_verses=tuple(first_cor_verses),
            ),
            BookEntry(
                book_id=57,
                name="Filemom",
                aliases=("filemom",),
                chapter_verses=(25,),
            ),
            BookEntry(
                book_id=65,
                name="Judas",
                aliases=("judas",),
                chapter_verses=(25,),
                requires_context_without_verse=True,
            ),
        ]
    )


async def test_full_sermon_session_e2e(sermon_catalog: BibleCatalog) -> None:
    """Valida a jornada E2E completa com FakeTranscriptSource, UI API e HolyricsMockServer."""
    fake_source, phases = FakeTranscriptSource.from_fixture_file(FIXTURE_PATH, preload_all=False)

    async with HolyricsMockServer(expected_token=TEST_TOKEN) as mock_holyrics:
        adapter = HolyricsAdapter(
            host=mock_holyrics.host,
            port=mock_holyrics.port,
            token=TEST_TOKEN,
            timeout_seconds=1.5,
        )
        parser = TranscriptParser(sermon_catalog)
        orchestrator = SessionOrchestrator(
            catalog=sermon_catalog,
            parser=parser,
            projection=adapter,
            cooldown_seconds=45.0,
            ignore_commands_when_idle=True,
        )
        app = create_app(
            catalog=sermon_catalog,
            orchestrator=orchestrator,
            transcript_source=fake_source,
            projection=adapter,
            health_poll_seconds=0.0,  # Controle explicito no teste
        )

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
            ) as client,
        ):
            # 0. Health check inicial entre FastAPI e HolyricsMockServer
            health_resp = await client.get("/api/health?refresh=true")
            assert health_resp.status_code == 200
            assert health_resp.json()["projection"]["online"] is True
            assert health_resp.json()["audio"]["online"] is True

            # 1. Fase 1: comando em IDLE, homonimo ("Joao falou tres vezes") e versiculo 90
            await fake_source.push_many_and_wait(phases["phase_1_noise_and_rejections"])
            state_p1 = (await client.get("/api/state")).json()
            assert len(state_p1["transcripts"]) == 4
            assert state_p1["queue"] == []
            assert state_p1["projection_state"] == "IDLE"
            assert mock_holyrics.get_calls("ShowVerse") == []
            assert mock_holyrics.get_calls("ActionNext") == []

            # 2. Fase 2a: transcricao parcial entra como rascunho na fila
            await fake_source.push_many_and_wait(phases["phase_2_partial_reading"])
            state_p2a = (await client.get("/api/state")).json()
            assert len(state_p2a["queue"]) == 1
            draft_item = state_p2a["queue"][0]
            item_id = draft_item["item_id"]
            assert draft_item["status"] == "DRAFT_PARTIAL"
            assert draft_item["reference"]["formatted"] == "1 Coríntios 13:4"

            # 3. Fase 2b: transcricao final consolida o mesmo item in-place para 13:4-6
            await fake_source.push_many_and_wait(phases["phase_2_final_reading"])
            state_p2b = (await client.get("/api/state")).json()
            assert len(state_p2b["queue"]) == 1
            pending_item = state_p2b["queue"][0]
            assert pending_item["item_id"] == item_id
            assert pending_item["status"] == "PENDING"
            assert pending_item["reference"]["formatted"] == "1 Coríntios 13:4-6"
            assert "primeira Coríntios" in pending_item["source_text"]

            # 4. Operador ajusta verse_end (+1 -> 4-7) e sistema protege contra parcial atrasada
            patch_resp = await client.patch(
                f"/api/queue/{item_id}/interval",
                json={"chapter": 13, "verse_start": 4, "verse_end": 7},
            )
            assert patch_resp.status_code == 200
            patched = patch_resp.json()
            assert patched["operator_modified"] is True
            assert patched["reference"]["formatted"] == "1 Coríntios 13:4-7"

            await fake_source.push_and_wait(
                TranscriptSegment(
                    segment_id="seg-010",
                    text="Abram comigo em primeira Coríntios capítulo treze versículo quatro",
                    timestamp=1013.5,
                    is_final=False,
                    confidence=0.75,
                )
            )
            state_after_stale = (await client.get("/api/state")).json()
            assert state_after_stale["queue"][0]["reference"]["formatted"] == "1 Coríntios 13:4-7"

            # Operador confirma envio ao Holyrics
            confirm_resp = await client.post(f"/api/queue/{item_id}/confirm")
            assert confirm_resp.status_code == 200
            assert mock_holyrics.is_displaying is True
            assert mock_holyrics.displayed_verse_ids == [
                "46013004",
                "46013005",
                "46013006",
                "46013007",
            ]

            # 5. Fase 3: repeticoes do pregador dentro do cooldown de 45s nao inundam a fila
            await fake_source.push_many_and_wait(phases["phase_3_cooldown_duplicates"])
            state_p3 = (await client.get("/api/state")).json()
            assert state_p3["queue"] == []
            assert len(mock_holyrics.get_calls("ShowVerse")) == 1

            # 6. Fase 4: comandos ao vivo (NEXT / PREVIOUS) exigem confirmacao + descarte
            await fake_source.push_many_and_wait(phases["phase_4_live_navigation"])
            state_nav1 = (await client.get("/api/state")).json()
            assert len(state_nav1["queue"]) == 1
            next_cmd_item = state_nav1["queue"][0]
            assert next_cmd_item["kind"] == "command"
            assert next_cmd_item["command"] == "NEXT"
            assert mock_holyrics.get_calls("ActionNext") == []  # Nao executou as cegas

            await client.post(f"/api/queue/{next_cmd_item['item_id']}/confirm")
            assert len(mock_holyrics.get_calls("ActionNext")) == 1
            assert mock_holyrics.current_slide_index == 1

            await fake_source.push_many_and_wait(phases["phase_4_live_previous"])
            prev_cmd_item = (await client.get("/api/state")).json()["queue"][0]
            assert prev_cmd_item["command"] == "PREVIOUS"
            await client.post(f"/api/queue/{prev_cmd_item['item_id']}/confirm")
            assert len(mock_holyrics.get_calls("ActionPrevious")) == 1
            assert mock_holyrics.current_slide_index == 0

            # Atalho direto de teclado do operador (Seta Direita)
            direct_next = await client.post("/api/projection/next")
            assert direct_next.status_code == 200
            assert len(mock_holyrics.get_calls("ActionNext")) == 2

            # Citacao tangencial descartada pelo operador (Del)
            await fake_source.push_many_and_wait(phases["phase_4_distractor_reference"])
            distractor = (await client.get("/api/state")).json()["queue"][0]
            assert distractor["reference"]["formatted"] == "João 3:16"
            discard_resp = await client.post(f"/api/queue/{distractor['item_id']}/discard")
            assert discard_resp.status_code == 200
            assert len(mock_holyrics.get_calls("ShowVerse")) == 1

            # Re-citacao de Joao 3:16 apenas 3s apos descarte reentra normalmente na fila
            await fake_source.push_many_and_wait(phases["phase_4_recitation_after_discard"])
            recited = (await client.get("/api/state")).json()["queue"][0]
            assert recited["reference"]["formatted"] == "João 3:16"
            await client.post(f"/api/queue/{recited['item_id']}/discard")

            # 7. Fase 5: leitura do Salmo 119:105 seguida de comando CLEAR e retorno a IDLE
            await fake_source.push_many_and_wait(phases["phase_5_closing_psalm"])
            psalm_item = (await client.get("/api/state")).json()["queue"][0]
            assert psalm_item["reference"]["formatted"] == "Salmos 119:105"
            await client.post(f"/api/queue/{psalm_item['item_id']}/confirm")
            assert mock_holyrics.displayed_verse_ids == ["19119105"]

            await fake_source.push_many_and_wait(phases["phase_5_clear_screen"])
            clear_item = (await client.get("/api/state")).json()["queue"][0]
            assert clear_item["command"] == "CLEAR"
            await client.post(f"/api/queue/{clear_item['item_id']}/confirm")

            assert len(mock_holyrics.get_calls("CloseCurrentPresentation")) == 1
            assert mock_holyrics.is_displaying is False
            state_after_clear = (await client.get("/api/state")).json()
            assert state_after_clear["projection_state"] == "IDLE"
            assert state_after_clear["active_reference"] is None

            # Comando NEXT apos retorno ao estado IDLE volta a ser ignorado
            await fake_source.push_many_and_wait(phases["phase_5_post_clear_idle_command"])
            assert (await client.get("/api/state")).json()["queue"] == []

            # 8. Fase 6: repeticao apos janela de 45s volta a ser aceita normalmente
            await fake_source.push_many_and_wait(phases["phase_6_after_cooldown_window"])
            state_p6 = (await client.get("/api/state")).json()
            assert len(state_p6["queue"]) == 1
            assert state_p6["queue"][0]["reference"]["formatted"] == "1 Coríntios 13:4-7"


async def test_e2e_holyrics_errors_are_observable_and_preserve_pending_item(
    sermon_catalog: BibleCatalog,
) -> None:
    """Garante que erro de token e Holyrics offline aparecem na UI sem perder item da fila."""
    fake_source = FakeTranscriptSource()

    async with HolyricsMockServer(expected_token="token-correto-no-servidor") as mock_holyrics:
        adapter_wrong_token = HolyricsAdapter(
            host=mock_holyrics.host,
            port=mock_holyrics.port,
            token="token-incorreto",
            timeout_seconds=1.0,
        )
        orchestrator = SessionOrchestrator(
            catalog=sermon_catalog,
            parser=TranscriptParser(sermon_catalog),
            projection=adapter_wrong_token,
        )
        app = create_app(
            catalog=sermon_catalog,
            orchestrator=orchestrator,
            transcript_source=fake_source,
            projection=adapter_wrong_token,
            health_poll_seconds=0.0,
        )

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
            ) as client,
        ):
            await fake_source.push_and_wait(
                TranscriptSegment(
                    segment_id="seg-err-1",
                    text="João capítulo três versículo dezesseis",
                    timestamp=2000.0,
                    is_final=True,
                    confidence=0.98,
                )
            )
            item_id = (await client.get("/api/state")).json()["queue"][0]["item_id"]

            # 1. Falha de autenticacao no Holyrics -> HTTP 502 tipado + item preservado na fila
            auth_fail = await client.post(f"/api/queue/{item_id}/confirm")
            assert auth_fail.status_code == 502
            assert auth_fail.json()["detail"]["code"] == "PROJECTION_AUTH"

            snap_after_auth = (await client.get("/api/state")).json()
            assert snap_after_auth["projection_health"]["online"] is False
            assert snap_after_auth["last_error"]["code"] == "PROJECTION_AUTH"
            assert len(snap_after_auth["queue"]) == 1

            # 2. Corrige token no servidor -> operador reenvia o mesmo item com sucesso
            mock_holyrics.set_expected_token("token-incorreto")
            retry_ok = await client.post(f"/api/queue/{item_id}/confirm")
            assert retry_ok.status_code == 200
            assert mock_holyrics.displayed_verse_ids == ["43003016"]

            # 3. Derruba o HolyricsMockServer -> acao subsequente falha com PROJECTION_OFFLINE (503)
            mock_holyrics.stop()
            offline_resp = await client.post("/api/projection/next")
            assert offline_resp.status_code == 503
            assert offline_resp.json()["detail"]["code"] == "PROJECTION_OFFLINE"


def test_e2e_websocket_realtime_events(sermon_catalog: BibleCatalog) -> None:
    """Verifica emissao de snapshot, ajuste e projecao via WebSocket da UI do operador."""
    preloaded = [
        TranscriptSegment(
            segment_id="seg-ws-1",
            text="Filemom seis",
            timestamp=3000.0,
            is_final=True,
            confidence=0.95,
        )
    ]
    fake_source = FakeTranscriptSource(initial_segments=preloaded, auto_close=False)

    with HolyricsMockServer(expected_token=TEST_TOKEN) as mock_holyrics:
        adapter = HolyricsAdapter(
            host=mock_holyrics.host,
            port=mock_holyrics.port,
            token=TEST_TOKEN,
        )
        orchestrator = SessionOrchestrator(
            catalog=sermon_catalog,
            parser=TranscriptParser(sermon_catalog),
            projection=adapter,
        )
        app = create_app(
            catalog=sermon_catalog,
            orchestrator=orchestrator,
            transcript_source=fake_source,
            projection=adapter,
            health_poll_seconds=0.0,
        )

        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "session_snapshot"

            # Caso o segmento inicial ainda estivesse sendo consumido, aguarda queue_updated
            queue = initial["payload"]["queue"]
            while not queue:
                evt = ws.receive_json()
                if evt["type"] == "queue_updated":
                    queue = evt["payload"]["queue"]

            item_id = queue[0]["item_id"]
            assert queue[0]["reference"]["formatted"] == "Filemom 1:6"

            # Operador confirma via REST e WebSocket recebe queue_updated + projection_updated
            resp = client.post(f"/api/queue/{item_id}/confirm")
            assert resp.status_code == 200

            received_types: set[str] = set()
            for _ in range(3):
                evt = ws.receive_json()
                received_types.add(evt["type"])
                if evt["type"] == "projection_updated":
                    assert evt["payload"]["projection_state"] == "DISPLAYING"
                    assert evt["payload"]["active_reference"]["formatted"] == "Filemom 1:6"

            assert "queue_updated" in received_types
            assert "projection_updated" in received_types
            assert mock_holyrics.displayed_verse_ids == ["57001006"]


async def test_e2e_invalid_patch_preserves_pending_and_auto_commands_setting(
    sermon_catalog: BibleCatalog,
) -> None:
    """Valida erro 422 preservando item pendente e execucao automatica de comandos em DISPLAYING."""
    fake_source = FakeTranscriptSource()

    async with HolyricsMockServer(expected_token=TEST_TOKEN) as mock_holyrics:
        adapter = HolyricsAdapter(
            host=mock_holyrics.host,
            port=mock_holyrics.port,
            token=TEST_TOKEN,
            timeout_seconds=1.5,
        )
        orchestrator = SessionOrchestrator(
            catalog=sermon_catalog,
            parser=TranscriptParser(sermon_catalog),
            projection=adapter,
            cooldown_seconds=45.0,
            ignore_commands_when_idle=True,
            require_operator_confirm_for_commands=False,
        )
        app = create_app(
            catalog=sermon_catalog,
            orchestrator=orchestrator,
            transcript_source=fake_source,
            projection=adapter,
            health_poll_seconds=0.0,
        )

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
            ) as client,
        ):
            # Em IDLE, comando e ignorado mesmo com require_operator_confirm_for_commands=False
            await fake_source.push_and_wait(
                TranscriptSegment("seg-auto-1", "próximo slide", 10.0, True, 0.95)
            )
            assert mock_holyrics.get_calls("ActionNext") == []

            # Referencia biblica entra na fila (nunca auto-projeta)
            await fake_source.push_and_wait(
                TranscriptSegment(
                    "seg-auto-2",
                    "Abram em primeira Coríntios capítulo treze versículo quatro",
                    20.0,
                    True,
                    0.96,
                )
            )
            item_id = (await client.get("/api/state")).json()["queue"][0]["item_id"]

            # PATCH invalido (versiculo 99) retorna 422 com banner e preserva item pendente
            bad_patch = await client.patch(
                f"/api/queue/{item_id}/interval",
                json={"chapter": 13, "verse_start": 4, "verse_end": 99},
            )
            assert bad_patch.status_code == 422
            snap = (await client.get("/api/state")).json()
            assert snap["last_error"]["code"] == "INVALID_INTERVAL"
            assert len(snap["queue"]) == 1
            assert snap["queue"][0]["reference"]["formatted"] == "1 Coríntios 13:4"

            # Confirma referencia para entrar em DISPLAYING
            assert (await client.post(f"/api/queue/{item_id}/confirm")).status_code == 200
            # Re-editar item ja projetado retorna 404
            stale_patch = await client.patch(
                f"/api/queue/{item_id}/interval",
                json={"chapter": 13, "verse_start": 4, "verse_end": 5},
            )
            assert stale_patch.status_code == 404

            # Em DISPLAYING com confirmacao desabilitada, NEXT, PREVIOUS e CLEAR auto-executam
            await fake_source.push_and_wait(
                TranscriptSegment("seg-auto-3", "próximo versículo", 30.0, True, 0.95)
            )
            assert len(mock_holyrics.get_calls("ActionNext")) == 1

            await fake_source.push_and_wait(
                TranscriptSegment("seg-auto-4", "volta um versículo", 35.0, True, 0.95)
            )
            assert len(mock_holyrics.get_calls("ActionPrevious")) == 1

            await fake_source.push_and_wait(
                TranscriptSegment("seg-auto-5", "limpar tela", 40.0, True, 0.95)
            )
            assert len(mock_holyrics.get_calls("CloseCurrentPresentation")) == 1
            assert (await client.get("/api/state")).json()["projection_state"] == "IDLE"
