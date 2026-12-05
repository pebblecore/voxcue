# tests/unit/infrastructure/test_config_and_health.py
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from src.config import AppConfig, ConfigError, load_app_config
from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.audio.wasapi_capture import AudioHealthSnapshot
from src.infrastructure.projection.registry import NullProjectionAdapter
from src.interface.web.server import WebSessionRuntime, run_local_server
from src.interface.web.ws_hub import WebSocketHub
from src.main import cli_main
from src.usecase.session.queue_manager import SessionOrchestrator
from tests.simulators.fake_transcript_source import FakeTranscriptSource


class _FakePipelineHealth:
    def __init__(
        self,
        audio: AudioHealthSnapshot,
        last_error: str | None = None,
        *,
        stt_status: str = "ready",
        speech_active: bool = False,
    ) -> None:
        self.audio = audio
        self.last_error = last_error
        self.active_device = "cpu"
        self.stt_status = stt_status
        self.speech_active = speech_active


class _FakePipelineTranscriptSource(FakeTranscriptSource):
    def __init__(self, snapshot: _FakePipelineHealth) -> None:
        super().__init__()
        self._snapshot = snapshot

    def set_snapshot(self, snapshot: _FakePipelineHealth) -> None:
        self._snapshot = snapshot

    def health_snapshot(self) -> _FakePipelineHealth:
        return self._snapshot


def test_safe_loopback_defaults_and_placeholder_host_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = AppConfig()
    assert cfg.projection.holyrics.host == "127.0.0.1"
    assert cfg.web.host == "127.0.0.1"
    sig = inspect.signature(run_local_server)
    assert sig.parameters["host"].default == "127.0.0.1"

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        'projection:\n  holyrics:\n    host: "[IP_ADDRESS]"\nweb:\n  host: "127.0.0.1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="placeholder"):
        load_app_config(bad_cfg)

    ok_cfg = tmp_path / "ok.yaml"
    ok_cfg.write_text(
        'projection:\n  holyrics:\n    host: "127.0.0.1"\n    token: "from-yaml"\n',
        encoding="utf-8",
    )
    loaded = load_app_config(ok_cfg)
    monkeypatch.setenv("HOLYRICS_TOKEN", "from-env")
    assert loaded.projection_section_dict()["holyrics"]["token"] == "from-env"


def test_audio_health_detects_stopped_missing_and_stale_frames() -> None:
    catalog = BibleCatalog([BookEntry(43, "João", ("joao",), (51, 25, 36))])
    projection = NullProjectionAdapter()
    orchestrator = SessionOrchestrator(catalog, TranscriptParser(catalog), projection)

    now = 1000.0
    source = _FakePipelineTranscriptSource(
        _FakePipelineHealth(
            AudioHealthSnapshot(
                is_running=False,
                device_index=0,
                device_name="Mic",
                hostapi_name="WASAPI",
                input_sample_rate=48000,
                dropped_chunks=0,
                last_chunk_timestamp=None,
                last_status_warning=None,
            )
        )
    )
    runtime = WebSessionRuntime(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=source,
        projection=projection,
        hub=WebSocketHub(),
        clock=lambda: now,
        audio_max_gap_seconds=3.0,
    )

    # 1. Captura parada -> offline
    stopped = runtime.current_audio_health()
    assert stopped.online is False
    assert stopped.last_error is not None

    # 2. Captura rodando mas sem nenhum frame recebido -> offline
    source.set_snapshot(
        _FakePipelineHealth(
            AudioHealthSnapshot(
                is_running=True,
                device_index=0,
                device_name="Mic",
                hostapi_name="WASAPI",
                input_sample_rate=48000,
                dropped_chunks=0,
                last_chunk_timestamp=None,
                last_status_warning=None,
            )
        )
    )
    missing = runtime.current_audio_health()
    assert missing.online is False
    assert missing.last_error is not None

    # 3. Frame estagnado (> 3s atras) -> offline
    source.set_snapshot(
        _FakePipelineHealth(
            AudioHealthSnapshot(
                is_running=True,
                device_index=0,
                device_name="Mic",
                hostapi_name="WASAPI",
                input_sample_rate=48000,
                dropped_chunks=0,
                last_chunk_timestamp=995.0,
                last_status_warning=None,
            )
        )
    )
    stale = runtime.current_audio_health()
    assert stale.online is False
    assert stale.last_error is not None

    # 4. Frame recente (1s atras) -> online com telemetria RMS e speech_active
    source.set_snapshot(
        _FakePipelineHealth(
            AudioHealthSnapshot(
                is_running=True,
                device_index=0,
                device_name="Mic",
                hostapi_name="WASAPI",
                input_sample_rate=48000,
                dropped_chunks=0,
                last_chunk_timestamp=999.0,
                last_status_warning=None,
                rms_level=0.42,
                peak_level=0.75,
            ),
            stt_status="ready",
            speech_active=True,
        )
    )
    healthy = runtime.current_audio_health()
    assert healthy.online is True
    assert healthy.last_error is None
    assert healthy.rms_level == pytest.approx(0.42)
    assert healthy.speech_active is True

    # 5. Durante loading_model antes da captura abrir -> exibe estado de carregamento sem erro falso
    source.set_snapshot(
        _FakePipelineHealth(
            AudioHealthSnapshot(
                is_running=False,
                device_index=None,
                device_name="uninitialized",
                hostapi_name="uninitialized",
                input_sample_rate=48000,
                dropped_chunks=0,
                last_chunk_timestamp=None,
                last_status_warning=None,
            ),
            stt_status="loading_model",
        )
    )
    loading = runtime.current_audio_health()
    assert loading.online is False
    assert loading.stt_status == "loading_model"
    assert "Carregando modelo STT" in loading.device_detail
    assert loading.last_error is None


def test_cli_preflight_check_dry_run_no_audio(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "missing.yaml"
    assert cli_main(["--check", "--dry-run", "--no-audio", "-c", str(missing_cfg)]) == 0
    assert cli_main(["--check", "-c", str(missing_cfg)]) == 2
