# src/interface/web/server.py
from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import os
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import AppConfig, save_app_config, validate_non_placeholder_host
from src.domain.bible.catalog import BibleCatalog
from src.infrastructure.projection.registry import (
    PLACEHOLDER_TOKENS,
    ProjectionRegistryError,
    create_default_projection_registry,
)
from src.interface.web.schemas import (
    AdjustIntervalRequest,
    AudioDevicesResponseDTO,
    AudioHealthDTO,
    AudioInputDeviceDTO,
    ErrorBannerDTO,
    HealthSummaryDTO,
    ProjectionHealthDTO,
    ProjectionStatusDTO,
    QueueItemDTO,
    RuntimeSettingsDTO,
    SessionSnapshotDTO,
    TranscriptFeedItemDTO,
    UpdateSettingsRequest,
    queue_item_to_dto,
    reference_to_dto,
    segment_to_dto,
)
from src.interface.web.ws_hub import WebSocketHub
from src.runtime_paths import get_default_models_dir, get_static_dir
from src.usecase.ports.projection import (
    ProjectionAuthError,
    ProjectionError,
    ProjectionOfflineError,
    ProjectionPort,
    ProjectionTimeoutError,
    VerseLimitExceededError,
)
from src.usecase.ports.transcript_source import TranscriptSegment, TranscriptSource
from src.usecase.session.queue_manager import (
    ItemNotPendingError,
    ProjectionState,
    SessionOrchestrator,
    SuggestionStatus,
)

logger = logging.getLogger(__name__)

STATIC_DIR = get_static_dir()


@runtime_checkable
class _HasPipelineHealth(Protocol):
    """Protocolo estrutural desacoplado para inspecionar FasterWhisperTranscriptSource."""

    def health_snapshot(self) -> Any: ...


class WebSessionRuntime:
    """Coordena ingestao de STT, acoes do operador, saude dos adapters e eventos WS."""

    def __init__(
        self,
        catalog: BibleCatalog,
        orchestrator: SessionOrchestrator,
        transcript_source: TranscriptSource,
        projection: ProjectionPort,
        hub: WebSocketHub,
        adapter_name: str = "holyrics",
        max_transcript_history: int = 60,
        health_poll_seconds: float = 5.0,
        audio_telemetry_poll_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
        audio_max_gap_seconds: float = 3.0,
        app_config: AppConfig | None = None,
        config_path: Path | None = None,
        transcript_source_factory: Callable[[AppConfig], TranscriptSource] | None = None,
    ) -> None:
        self._catalog = catalog
        self._orchestrator = orchestrator
        self._transcript_source = transcript_source
        self._projection = projection
        self._hub = hub
        self._adapter_name = adapter_name
        self._health_poll_seconds = health_poll_seconds
        self._audio_telemetry_poll_seconds = (
            audio_telemetry_poll_seconds
            if audio_telemetry_poll_seconds is not None
            else (0.35 if health_poll_seconds > 0 else 0.0)
        )
        self._clock = clock
        self._audio_max_gap_seconds = audio_max_gap_seconds
        self._app_config = app_config
        self._config_path = config_path
        self._transcript_source_factory = transcript_source_factory
        self._consumer_task: asyncio.Task[None] | None = None

        self._lock = asyncio.Lock()
        self._transcripts: deque[TranscriptFeedItemDTO] = deque(maxlen=max_transcript_history)
        self._stream_running = False
        self._stream_fatal_error: str | None = None
        self._projection_online = False
        self._projection_checked_at = 0.0
        self._projection_err_code: str | None = None
        self._projection_err_msg: str | None = None
        self._last_error: ErrorBannerDTO | None = None

    @property
    def projection(self) -> ProjectionPort:
        return self._projection

    @property
    def transcript_source(self) -> TranscriptSource:
        return self._transcript_source

    def set_consumer_task(self, task: asyncio.Task[None] | None) -> None:
        self._consumer_task = task

    def list_audio_devices(self) -> AudioDevicesResponseDTO:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            return AudioDevicesResponseDTO(
                available=False,
                devices=[],
                detail=f"sounddevice/PortAudio indisponivel: {exc}",
            )

        hostapis: list[dict[str, Any]] = list(sd.query_hostapis())
        raw_devices: list[dict[str, Any]] = list(sd.query_devices())
        items: list[AudioInputDeviceDTO] = []
        for idx, dev in enumerate(raw_devices):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in <= 0:
                continue
            api_idx = int(dev.get("hostapi", 0))
            api_name = (
                str(hostapis[api_idx].get("name", "Unknown"))
                if 0 <= api_idx < len(hostapis)
                else "Unknown"
            )
            items.append(
                AudioInputDeviceDTO(
                    device_index=idx,
                    name=str(dev.get("name", "")),
                    hostapi=api_name,
                    max_input_channels=max_in,
                    default_samplerate=int(float(dev.get("default_samplerate", 0) or 0)),
                    is_wasapi="wasapi" in api_name.lower(),
                )
            )
        items.sort(key=lambda d: (not d.is_wasapi, d.device_index))
        return AudioDevicesResponseDTO(available=True, devices=items, detail=None)

    def get_settings(self) -> RuntimeSettingsDTO:
        cfg = self._app_config or AppConfig()
        env_token = os.getenv("HOLYRICS_TOKEN", "").strip()
        yaml_token = cfg.projection.holyrics.token.strip()
        effective_token = env_token or yaml_token
        token_configured = effective_token.upper() not in PLACEHOLDER_TOKENS
        models_dir = cfg.stt.download_root or str(get_default_models_dir())
        return RuntimeSettingsDTO(
            audio_device_name=cfg.audio.device_name,
            audio_channels=list(cfg.audio.channels),
            holyrics_host=cfg.projection.holyrics.host,
            holyrics_port=cfg.projection.holyrics.port,
            token_configured=token_configured,
            token_masked="••••••••" if token_configured else "",
            holyrics_bible_version=cfg.projection.holyrics.bible_version,
            require_operator_confirm_for_commands=cfg.session.require_operator_confirm_for_commands,
            models_dir=models_dir,
            config_path=str(self._config_path) if self._config_path is not None else None,
        )

    async def update_settings(self, req: UpdateSettingsRequest) -> RuntimeSettingsDTO:
        try:
            validated_host = validate_non_placeholder_host(
                req.holyrics_host, "projection.holyrics.host"
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        cfg = self._app_config or AppConfig()
        self._app_config = cfg

        cleaned_device = req.audio_device_name.strip() if req.audio_device_name else None
        cleaned_version = req.holyrics_bible_version.strip() if req.holyrics_bible_version else None
        new_token = req.holyrics_token.strip() if req.holyrics_token else ""

        audio_changed = cfg.audio.device_name != cleaned_device or list(cfg.audio.channels) != list(
            req.audio_channels
        )

        cfg.audio.device_name = cleaned_device
        cfg.audio.channels = list(req.audio_channels)
        cfg.projection.holyrics.host = validated_host
        cfg.projection.holyrics.port = req.holyrics_port
        cfg.projection.holyrics.bible_version = cleaned_version
        cfg.session.require_operator_confirm_for_commands = (
            req.require_operator_confirm_for_commands
        )
        if new_token:
            cfg.projection.holyrics.token = new_token

        proj_dict = (
            cfg.projection.model_dump(mode="python") if new_token else cfg.projection_section_dict()
        )
        registry = create_default_projection_registry()
        try:
            adapter_name, new_projection = registry.create_from_projection_section(
                proj_dict,
                allow_unconfigured_holyrics=True,
            )
        except ProjectionRegistryError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        old_projection: ProjectionPort | None = None
        old_source: TranscriptSource | None = None
        old_consumer: asyncio.Task[None] | None = None

        async with self._lock:
            old_projection = self._projection
            self._projection = new_projection
            self._adapter_name = adapter_name
            self._orchestrator.set_projection(new_projection)
            self._orchestrator.set_require_operator_confirm_for_commands(
                req.require_operator_confirm_for_commands
            )
            if self._config_path is not None:
                save_app_config(cfg, self._config_path)

            if audio_changed and self._transcript_source_factory is not None:
                old_source = self._transcript_source
                old_consumer = self._consumer_task
                self._transcript_source = self._transcript_source_factory(cfg)
                self._stream_fatal_error = None

        if old_projection is not None:
            aclose = getattr(old_projection, "aclose", None)
            if callable(aclose):
                res = aclose()
                if inspect.isawaitable(res):
                    await res

        if old_source is not None:
            await old_source.close()
        if old_consumer is not None:
            old_consumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await old_consumer
        if audio_changed and self._transcript_source_factory is not None:
            self._consumer_task = asyncio.create_task(
                self.run_transcript_consumer(), name="transcript-consumer"
            )

        await self.refresh_health()
        return self.get_settings()

    def snapshot(self) -> SessionSnapshotDTO:
        active_dto = (
            reference_to_dto(self._orchestrator.active_reference, self._catalog)
            if self._orchestrator.active_reference is not None
            else None
        )
        queue_dtos = [
            queue_item_to_dto(it, self._catalog) for it in self._orchestrator.pending_items
        ]
        return SessionSnapshotDTO(
            projection_state=self._orchestrator.state,
            active_reference=active_dto,
            queue=queue_dtos,
            transcripts=list(self._transcripts),
            audio_health=self.current_audio_health(),
            projection_health=self.current_projection_health(),
            last_error=self._last_error,
        )

    def current_audio_health(self) -> AudioHealthDTO:
        source_cls = type(self._transcript_source).__name__
        if isinstance(self._transcript_source, _HasPipelineHealth):
            snap = self._transcript_source.health_snapshot()
            audio = snap.audio
            stt_status = str(getattr(snap, "stt_status", "ready"))
            rms_level = float(getattr(audio, "rms_level", 0.0))
            peak_level = float(getattr(audio, "peak_level", 0.0))
            speech_active = bool(getattr(snap, "speech_active", False))
            now = self._clock()
            has_recent_frames = bool(
                audio.is_healthy(now, max_gap_seconds=self._audio_max_gap_seconds)
            )
            online = (
                bool(audio.is_running) and has_recent_frames and self._stream_fatal_error is None
            )
            err = self._stream_fatal_error or snap.last_error or audio.last_status_warning
            detail = f"{audio.device_name} ({audio.hostapi_name} · {snap.active_device})"
            if stt_status in ("initializing", "loading_model") and not audio.is_running:
                if self._stream_fatal_error is None:
                    detail = f"Carregando modelo STT ({snap.active_device})..."
                    err = None
            elif not online and err is None:
                if not audio.is_running:
                    err = "Captura de audio parada."
                elif audio.last_chunk_timestamp is None:
                    err = "Nenhum quadro de audio recebido da captura."
                else:
                    err = "Stream de audio sem quadros recentes (captura estagnada)."
            return AudioHealthDTO(
                online=online,
                source_name=source_cls,
                device_detail=detail,
                dropped_chunks=int(audio.dropped_chunks),
                last_error=err,
                rms_level=rms_level,
                peak_level=peak_level,
                speech_active=speech_active,
                stt_status=stt_status,
            )

        return AudioHealthDTO(
            online=self._stream_running and self._stream_fatal_error is None,
            source_name=source_cls,
            device_detail="TranscriptSource ativa",
            dropped_chunks=0,
            last_error=self._stream_fatal_error,
        )

    def current_projection_health(self) -> ProjectionHealthDTO:
        return ProjectionHealthDTO(
            adapter_name=self._adapter_name,
            online=self._projection_online,
            checked_at=self._projection_checked_at,
            last_error_code=self._projection_err_code,
            last_error_message=self._projection_err_msg,
        )

    def projection_status_dto(self) -> ProjectionStatusDTO:
        active_dto = (
            reference_to_dto(self._orchestrator.active_reference, self._catalog)
            if self._orchestrator.active_reference is not None
            else None
        )
        return ProjectionStatusDTO(
            projection_state=self._orchestrator.state,
            active_reference=active_dto,
        )

    async def refresh_health(self) -> HealthSummaryDTO:
        online = await self._projection.health_check()
        self._projection_checked_at = time.time()
        self._projection_online = online
        if online:
            self._projection_err_code = None
            self._projection_err_msg = None
        elif self._projection_err_code is None:
            self._projection_err_code = "PROJECTION_OFFLINE"
            self._projection_err_msg = "Software de projecao indisponivel no health check."

        summary = HealthSummaryDTO(
            audio=self.current_audio_health(),
            projection=self.current_projection_health(),
        )
        await self._hub.broadcast("health_updated", summary)
        return summary

    async def run_transcript_consumer(self) -> None:
        self._stream_running = True
        await self._hub.broadcast(
            "health_updated",
            HealthSummaryDTO(
                audio=self.current_audio_health(),
                projection=self.current_projection_health(),
            ),
        )
        try:
            async for segment in self._transcript_source.stream():
                await self._handle_segment(segment)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._stream_fatal_error = str(exc)
            logger.exception("Fluxo TranscriptSource interrompido por erro.")
            await self._record_and_broadcast_error("AUDIO_STREAM_ERROR", str(exc))
        finally:
            self._stream_running = False
            await self._hub.broadcast(
                "health_updated",
                HealthSummaryDTO(
                    audio=self.current_audio_health(),
                    projection=self.current_projection_health(),
                ),
            )

    async def run_health_monitor(self) -> None:
        if self._health_poll_seconds <= 0:
            return
        while True:
            with contextlib.suppress(Exception):
                await self.refresh_health()
            await asyncio.sleep(self._health_poll_seconds)

    async def run_audio_telemetry_monitor(self) -> None:
        if self._audio_telemetry_poll_seconds <= 0:
            return
        if not isinstance(self._transcript_source, _HasPipelineHealth):
            return
        while True:
            await asyncio.sleep(self._audio_telemetry_poll_seconds)
            if self._hub.client_count <= 0:
                continue
            with contextlib.suppress(Exception):
                await self._hub.broadcast(
                    "health_updated",
                    HealthSummaryDTO(
                        audio=self.current_audio_health(),
                        projection=self.current_projection_health(),
                    ),
                )

    async def adjust_queue_interval(
        self,
        item_id: str,
        req: AdjustIntervalRequest,
    ) -> QueueItemDTO:
        async with self._lock:
            try:
                updated = self._orchestrator.adjust_interval(
                    item_id=item_id,
                    chapter=req.chapter,
                    verse_start=req.verse_start,
                    verse_end=req.verse_end,
                )
            except (KeyError, ItemNotPendingError) as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado ou nao pendente."
                ) from exc
            except ValueError as exc:
                await self._record_and_broadcast_error("INVALID_INTERVAL", str(exc))
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            dto = queue_item_to_dto(updated, self._catalog)
            queue_payload = {
                "queue": [
                    queue_item_to_dto(it, self._catalog).model_dump(mode="json")
                    for it in self._orchestrator.pending_items
                ]
            }

        await self._hub.broadcast("queue_updated", queue_payload)
        return dto

    async def confirm_queue_item(self, item_id: str) -> QueueItemDTO:
        async with self._lock:
            pending_ids = {it.item_id for it in self._orchestrator.pending_items}
            if item_id not in pending_ids:
                raise HTTPException(
                    status_code=404,
                    detail=f"Sugestao '{item_id}' nao esta mais pendente na fila.",
                )
            try:
                confirmed = await self._orchestrator.confirm_item(item_id)
            except ProjectionError as exc:
                await self._raise_mapped_projection_http_error(exc)
            except (KeyError, ItemNotPendingError) as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado ou nao pendente."
                ) from exc

            self._mark_projection_healthy()
            dto = queue_item_to_dto(confirmed, self._catalog)
            queue_payload = {
                "queue": [
                    queue_item_to_dto(it, self._catalog).model_dump(mode="json")
                    for it in self._orchestrator.pending_items
                ]
            }
            proj_status = self.projection_status_dto()

        await self._hub.broadcast("queue_updated", queue_payload)
        await self._hub.broadcast("projection_updated", proj_status)
        await self._hub.broadcast(
            "health_updated",
            HealthSummaryDTO(
                audio=self.current_audio_health(),
                projection=self.current_projection_health(),
            ),
        )
        return dto

    async def discard_queue_item(self, item_id: str) -> QueueItemDTO:
        async with self._lock:
            try:
                discarded = self._orchestrator.discard_item(item_id)
            except (KeyError, ItemNotPendingError) as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado ou nao pendente."
                ) from exc

            dto = queue_item_to_dto(discarded, self._catalog)
            queue_payload = {
                "queue": [
                    queue_item_to_dto(it, self._catalog).model_dump(mode="json")
                    for it in self._orchestrator.pending_items
                ]
            }

        await self._hub.broadcast("queue_updated", queue_payload)
        return dto

    async def direct_projection_action(
        self,
        action: Callable[[], Awaitable[Any]],
        clears_state: bool = False,
    ) -> ProjectionStatusDTO:
        async with self._lock:
            try:
                await action()
            except ProjectionError as exc:
                await self._raise_mapped_projection_http_error(exc)

            if clears_state:
                self._orchestrator.state = ProjectionState.IDLE
                self._orchestrator.active_reference = None

            self._mark_projection_healthy()
            proj_status = self.projection_status_dto()

        await self._hub.broadcast("projection_updated", proj_status)
        await self._hub.broadcast(
            "health_updated",
            HealthSummaryDTO(
                audio=self.current_audio_health(),
                projection=self.current_projection_health(),
            ),
        )
        return proj_status

    async def _handle_segment(self, segment: TranscriptSegment) -> None:
        feed_dto = segment_to_dto(segment)
        auto_projected_status: ProjectionStatusDTO | None = None
        async with self._lock:
            self._upsert_transcript_feed(feed_dto)
            try:
                changed_item = await self._orchestrator.ingest_segment_async(segment)
            except ProjectionError as exc:
                await self._record_projection_error(exc)
                changed_item = None
            else:
                if changed_item is not None and changed_item.status == SuggestionStatus.PROJECTED:
                    self._mark_projection_healthy()
                    auto_projected_status = self.projection_status_dto()

            queue_payload = (
                {
                    "queue": [
                        queue_item_to_dto(it, self._catalog).model_dump(mode="json")
                        for it in self._orchestrator.pending_items
                    ]
                }
                if changed_item is not None
                else None
            )

        await self._hub.broadcast("transcript_updated", feed_dto)
        if queue_payload is not None:
            await self._hub.broadcast("queue_updated", queue_payload)
        if auto_projected_status is not None:
            await self._hub.broadcast("projection_updated", auto_projected_status)
            await self._hub.broadcast(
                "health_updated",
                HealthSummaryDTO(
                    audio=self.current_audio_health(),
                    projection=self.current_projection_health(),
                ),
            )

    def _upsert_transcript_feed(self, item: TranscriptFeedItemDTO) -> None:
        for idx in range(len(self._transcripts) - 1, -1, -1):
            if self._transcripts[idx].segment_id == item.segment_id:
                self._transcripts[idx] = item
                return
        self._transcripts.append(item)

    def _mark_projection_healthy(self) -> None:
        self._projection_online = True
        self._projection_checked_at = time.time()
        self._projection_err_code = None
        self._projection_err_msg = None

    async def _record_and_broadcast_error(self, code: str, message: str) -> None:
        banner = ErrorBannerDTO(code=code, message=message, occurred_at=time.time())
        self._last_error = banner
        await self._hub.broadcast("error_event", banner)

    async def _record_projection_error(self, exc: ProjectionError) -> tuple[str, int]:
        now = time.time()
        self._projection_checked_at = now
        if isinstance(exc, ProjectionOfflineError):
            code, status_code, mark_offline = "PROJECTION_OFFLINE", 503, True
        elif isinstance(exc, ProjectionTimeoutError):
            code, status_code, mark_offline = "PROJECTION_TIMEOUT", 504, True
        elif isinstance(exc, ProjectionAuthError):
            code, status_code, mark_offline = "PROJECTION_AUTH", 502, True
        elif isinstance(exc, VerseLimitExceededError):
            code, status_code, mark_offline = "VERSE_LIMIT_EXCEEDED", 422, False
        else:
            code, status_code, mark_offline = "PROJECTION_ERROR", 502, False

        if mark_offline:
            self._projection_online = False
        self._projection_err_code = code
        self._projection_err_msg = str(exc)

        await self._record_and_broadcast_error(code, str(exc))
        await self._hub.broadcast(
            "health_updated",
            HealthSummaryDTO(
                audio=self.current_audio_health(),
                projection=self.current_projection_health(),
            ),
        )
        return code, status_code

    async def _raise_mapped_projection_http_error(self, exc: ProjectionError) -> None:
        code, status_code = await self._record_projection_error(exc)
        raise HTTPException(status_code=status_code, detail={"code": code, "message": str(exc)})


def create_app(
    catalog: BibleCatalog,
    orchestrator: SessionOrchestrator,
    transcript_source: TranscriptSource,
    projection: ProjectionPort,
    adapter_name: str = "holyrics",
    health_poll_seconds: float = 5.0,
    audio_telemetry_poll_seconds: float | None = None,
    static_dir: Path = STATIC_DIR,
    app_config: AppConfig | None = None,
    config_path: Path | None = None,
    transcript_source_factory: Callable[[AppConfig], TranscriptSource] | None = None,
) -> FastAPI:
    hub = WebSocketHub()
    runtime = WebSessionRuntime(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=transcript_source,
        projection=projection,
        hub=hub,
        adapter_name=adapter_name,
        health_poll_seconds=health_poll_seconds,
        audio_telemetry_poll_seconds=audio_telemetry_poll_seconds,
        app_config=app_config,
        config_path=config_path,
        transcript_source_factory=transcript_source_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        consumer_task = asyncio.create_task(
            runtime.run_transcript_consumer(), name="transcript-consumer"
        )
        runtime.set_consumer_task(consumer_task)
        health_task = asyncio.create_task(
            runtime.run_health_monitor(), name="projection-health-monitor"
        )
        telemetry_task = asyncio.create_task(
            runtime.run_audio_telemetry_monitor(), name="audio-telemetry-monitor"
        )
        try:
            yield
        finally:
            health_task.cancel()
            telemetry_task.cancel()
            await runtime.transcript_source.close()
            active_consumer = runtime._consumer_task or consumer_task
            active_consumer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(active_consumer, health_task, telemetry_task)
            aclose = getattr(runtime.projection, "aclose", None)
            if callable(aclose):
                res = aclose()
                if inspect.isawaitable(res):
                    await res

    app = FastAPI(
        title="Holyrics Voice Pilot",
        version="0.1.0",
        lifespan=lifespan,
    )

    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_operator_ui() -> FileResponse:
        index_file = static_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="static/index.html nao encontrado.")
        return FileResponse(index_file)

    @app.get("/api/state", response_model=SessionSnapshotDTO)
    async def get_session_state() -> SessionSnapshotDTO:
        return runtime.snapshot()

    @app.get("/api/health", response_model=HealthSummaryDTO)
    async def get_health(refresh: bool = Query(default=False)) -> HealthSummaryDTO:
        if refresh:
            return await runtime.refresh_health()
        return HealthSummaryDTO(
            audio=runtime.current_audio_health(),
            projection=runtime.current_projection_health(),
        )

    @app.get("/api/audio/devices", response_model=AudioDevicesResponseDTO)
    async def get_audio_devices() -> AudioDevicesResponseDTO:
        return runtime.list_audio_devices()

    @app.get("/api/settings", response_model=RuntimeSettingsDTO)
    async def get_runtime_settings() -> RuntimeSettingsDTO:
        return runtime.get_settings()

    @app.post("/api/settings", response_model=RuntimeSettingsDTO)
    async def post_runtime_settings(body: UpdateSettingsRequest) -> RuntimeSettingsDTO:
        return await runtime.update_settings(body)

    @app.patch("/api/queue/{item_id}/interval", response_model=QueueItemDTO)
    async def patch_queue_interval(
        item_id: str,
        body: AdjustIntervalRequest,
    ) -> QueueItemDTO:
        return await runtime.adjust_queue_interval(item_id, body)

    @app.post("/api/queue/{item_id}/confirm", response_model=QueueItemDTO)
    async def confirm_queue_item(item_id: str) -> QueueItemDTO:
        return await runtime.confirm_queue_item(item_id)

    @app.post("/api/queue/{item_id}/discard", response_model=QueueItemDTO)
    async def discard_queue_item(item_id: str) -> QueueItemDTO:
        return await runtime.discard_queue_item(item_id)

    @app.post("/api/projection/next", response_model=ProjectionStatusDTO)
    async def projection_next() -> ProjectionStatusDTO:
        return await runtime.direct_projection_action(runtime.projection.next_slide)

    @app.post("/api/projection/previous", response_model=ProjectionStatusDTO)
    async def projection_previous() -> ProjectionStatusDTO:
        return await runtime.direct_projection_action(runtime.projection.previous_slide)

    @app.post("/api/projection/clear", response_model=ProjectionStatusDTO)
    async def projection_clear() -> ProjectionStatusDTO:
        return await runtime.direct_projection_action(
            runtime.projection.clear_screen, clears_state=True
        )

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await hub.connect(websocket, runtime.snapshot())
        try:
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_text('{"type":"pong"}')
        except WebSocketDisconnect:
            pass
        finally:
            await hub.disconnect(websocket)

    return app


def run_local_server(app: FastAPI, host: str = "127.0.0.1", port: int = 8765) -> None:
    if sys.stdout is None or sys.stderr is None:
        uvicorn.run(app, host=host, port=port, log_level="info", log_config=None)
    else:
        uvicorn.run(app, host=host, port=port, log_level="info")
