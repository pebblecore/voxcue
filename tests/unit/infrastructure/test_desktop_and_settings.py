# tests/unit/infrastructure/test_desktop_and_settings.py
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

from src.config import (
    load_app_config,
    load_or_create_plug_and_play_config,
)
from src.desktop_tray import (
    build_app_window_command,
    desktop_main,
    is_voxcue_already_running,
    resolve_desktop_config_path,
)
from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.projection.registry import (
    UnconfiguredProjectionAdapter,
    create_default_projection_registry,
)
from src.interface.web.server import create_app
from src.runtime_paths import (
    get_catalog_path,
    get_default_log_path,
    get_default_models_dir,
    get_default_user_config_path,
    get_static_dir,
)
from src.usecase.ports.projection import ProjectionAuthError
from src.usecase.ports.transcript_source import TranscriptSegment
from src.usecase.session.queue_manager import SessionOrchestrator
from tests.simulators.fake_transcript_source import FakeTranscriptSource
from tests.simulators.holyrics_mock_server import HolyricsMockServer


def test_runtime_paths_user_data_and_frozen_meipass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "voxcue_data"
    monkeypatch.setenv("VOXCUE_DATA_DIR", str(data_dir))
    assert get_default_models_dir() == data_dir / "models"
    assert get_default_user_config_path() == data_dir / "config.yaml"
    assert get_default_log_path() == data_dir / "logs" / "voxcue.log"

    cfg_path = get_default_user_config_path()
    cfg = load_or_create_plug_and_play_config(cfg_path)
    assert cfg_path.exists()
    assert cfg.audio.device_name is None
    assert cfg.to_faster_whisper_config().download_root == str(data_dir / "models")

    # Simula bundle congelado do PyInstaller (_MEIPASS)
    bundle_dir = tmp_path / "meipass"
    (bundle_dir / "src" / "domain" / "bible").mkdir(parents=True)
    (bundle_dir / "src" / "domain" / "bible" / "catalog.json").write_text("{}", encoding="utf-8")
    (bundle_dir / "src" / "interface" / "web" / "static").mkdir(parents=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    assert get_catalog_path() == bundle_dir / "src" / "domain" / "bible" / "catalog.json"
    assert get_static_dir() == bundle_dir / "src" / "interface" / "web" / "static"


async def test_unconfigured_projection_adapter_allows_boot_without_token() -> None:
    registry = create_default_projection_registry()
    name, adapter = registry.create_from_projection_section(
        {"active_adapter": "holyrics", "holyrics": {"host": "127.0.0.1", "token": ""}},
        allow_unconfigured_holyrics=True,
    )
    assert name == "holyrics"
    assert isinstance(adapter, UnconfiguredProjectionAdapter)
    assert await adapter.health_check() is False

    with pytest.raises(ProjectionAuthError, match="Configurar"):
        await adapter.next_slide()


async def test_live_settings_endpoints_mask_token_and_hot_reload_holyrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HOLYRICS_TOKEN", raising=False)
    monkeypatch.setenv("VOXCUE_DATA_DIR", str(tmp_path / "userdata"))

    cfg_path = tmp_path / "userdata" / "config.yaml"
    cfg = load_or_create_plug_and_play_config(cfg_path)

    catalog = BibleCatalog([BookEntry(43, "João", ("joao",), (51, 25, 36))])
    fake_source = FakeTranscriptSource()
    unconfigured = UnconfiguredProjectionAdapter()
    orchestrator = SessionOrchestrator(catalog, TranscriptParser(catalog), unconfigured)

    app = create_app(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=fake_source,
        projection=unconfigured,
        adapter_name="holyrics",
        health_poll_seconds=0.0,
        app_config=cfg,
        config_path=cfg_path,
    )

    secret_token = "live-hotreload-secret-token"
    async with (
        HolyricsMockServer(expected_token=secret_token) as mock_holyrics,
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
        ) as client,
    ):
        # 1. Lista de dispositivos de audio nunca quebra mesmo sem PortAudio no WSL2
        dev_resp = await client.get("/api/audio/devices")
        assert dev_resp.status_code == 200
        assert isinstance(dev_resp.json()["devices"], list)

        # 2. Inicialmente sem token configurado
        st0 = (await client.get("/api/settings")).json()
        assert st0["token_configured"] is False
        assert st0["token_masked"] == ""

        # 3. Salva host/porta/token/versao ao vivo via POST /api/settings (sem reiniciar o app)
        upd = await client.post(
            "/api/settings",
            json={
                "audio_device_name": None,
                "audio_channels": [1],
                "holyrics_host": mock_holyrics.host,
                "holyrics_port": mock_holyrics.port,
                "holyrics_token": secret_token,
                "holyrics_bible_version": "NVI",
                "require_operator_confirm_for_commands": False,
            },
        )
        assert upd.status_code == 200
        upd_json = upd.json()
        assert upd_json["token_configured"] is True
        assert upd_json["token_masked"] == "••••••••"
        assert secret_token not in upd.text

        # Config persistida em disco
        reloaded = load_app_config(cfg_path)
        assert reloaded.projection.holyrics.port == mock_holyrics.port
        assert reloaded.projection.holyrics.bible_version == "NVI"
        assert reloaded.session.require_operator_confirm_for_commands is False

        # Health agora esta online contra o HolyricsMockServer
        health = (await client.get("/api/health")).json()
        assert health["projection"]["online"] is True

        # Envia versiculo e confirma -> projeta no Holyrics sem reiniciar
        await fake_source.push_and_wait(
            TranscriptSegment("seg-hl-1", "João capítulo três versículo dezesseis", 10.0, True, 0.9)
        )
        item_id = (await client.get("/api/state")).json()["queue"][0]["item_id"]
        confirm = await client.post(f"/api/queue/{item_id}/confirm")
        assert confirm.status_code == 200
        calls = mock_holyrics.get_calls("ShowVerse")
        assert len(calls) == 1
        assert calls[0].payload == {"ids": ["43003016"], "version": "NVI"}

        # Controle direto de palco (/api/projection/next) tambem usa o novo adapter trocado
        assert (await client.post("/api/projection/next")).status_code == 200
        assert len(mock_holyrics.get_calls("ActionNext")) == 1


def test_desktop_tray_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmd = build_app_window_command("http://127.0.0.1:8765", browser_path="C:\\Edge\\msedge.exe")
    assert cmd == ["C:\\Edge\\msedge.exe", "--app=http://127.0.0.1:8765"]
    assert build_app_window_command("http://127.0.0.1:8765", browser_path="") is None

    # Porta fechada -> False
    assert is_voxcue_already_running("127.0.0.1", 1, timeout=0.1) is False

    # Resolucao de config padrao no modo desktop
    monkeypatch.setenv("VOXCUE_DATA_DIR", str(tmp_path / "appdir"))
    monkeypatch.chdir(tmp_path)
    assert resolve_desktop_config_path(None) == tmp_path / "appdir" / "config.yaml"
    explicit = tmp_path / "custom.yaml"
    assert resolve_desktop_config_path(explicit) == explicit


def test_desktop_smoke_test_flag_succeeds(tmp_path: Path) -> None:
    out_file = tmp_path / "smoke_result.txt"
    rc = desktop_main(["--smoke-test", "--smoke-test-out", str(out_file)])
    assert rc == 0
    assert out_file.exists()
    assert "SMOKE_TEST_OK" in out_file.read_text(encoding="utf-8")
