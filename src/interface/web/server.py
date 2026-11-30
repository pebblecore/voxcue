# src/interface/web/server.py
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.domain.bible.catalog import BibleCatalog
from src.interface.web.schemas import (
    AdjustIntervalRequest,
    AudioHealthDTO,
    ErrorBannerDTO,
    HealthSummaryDTO,
    ProjectionHealthDTO,
    ProjectionStatusDTO,
    QueueItemDTO,
    SessionSnapshotDTO,
    TranscriptFeedItemDTO,
    queue_item_to_dto,
    reference_to_dto,
    segment_to_dto,
)
from src.interface.web.ws_hub import WebSocketHub
from src.usecase.ports.projection import (
    ProjectionAuthError,
    ProjectionError,
    ProjectionOfflineError,
    ProjectionPort,
    ProjectionTimeoutError,
    VerseLimitExceededError,
)
from src.usecase.ports.transcript_source import TranscriptSegment, TranscriptSource
from src.usecase.session.queue_manager import ProjectionState, SessionOrchestrator

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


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
    ) -> None:
        self._catalog = catalog
        self._orchestrator = orchestrator
        self._transcript_source = transcript_source
        self._projection = projection
        self._hub = hub
        self._adapter_name = adapter_name
        self._health_poll_seconds = health_poll_seconds

        self._lock = asyncio.Lock()
        self._transcripts: deque[TranscriptFeedItemDTO] = deque(maxlen=max_transcript_history)
        self._stream_running = False
        self._stream_fatal_error: str | None = None
        self._projection_online = False
        self._projection_checked_at = 0.0
        self._projection_err_code: str | None = None
        self._projection_err_msg: str | None = None
        self._last_error: ErrorBannerDTO | None = None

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
            err = self._stream_fatal_error or snap.last_error or audio.last_status_warning
            online = bool(audio.is_running) and self._stream_fatal_error is None
            detail = f"{audio.device_name} ({audio.hostapi_name} · {snap.active_device})"
            return AudioHealthDTO(
                online=online,
                source_name=source_cls,
                device_detail=detail,
                dropped_chunks=int(audio.dropped_chunks),
                last_error=err,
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
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado."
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
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado."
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
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail=f"Item '{item_id}' nao encontrado."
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
        action: Callable[[], AsyncIterator[None] | Any],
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
        async with self._lock:
            self._upsert_transcript_feed(feed_dto)
            changed_item = self._orchestrator.ingest_segment(segment)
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

    async def _raise_mapped_projection_http_error(self, exc: ProjectionError) -> None:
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
        raise HTTPException(status_code=status_code, detail={"code": code, "message": str(exc)})


def create_app(
    catalog: BibleCatalog,
    orchestrator: SessionOrchestrator,
    transcript_source: TranscriptSource,
    projection: ProjectionPort,
    adapter_name: str = "holyrics",
    health_poll_seconds: float = 5.0,
    static_dir: Path = STATIC_DIR,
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
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        consumer_task = asyncio.create_task(
            runtime.run_transcript_consumer(), name="transcript-consumer"
        )
        health_task = asyncio.create_task(
            runtime.run_health_monitor(), name="projection-health-monitor"
        )
        try:
            yield
        finally:
            health_task.cancel()
            await transcript_source.close()
            consumer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(consumer_task, health_task)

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
        return await runtime.direct_projection_action(projection.next_slide)

    @app.post("/api/projection/previous", response_model=ProjectionStatusDTO)
    async def projection_previous() -> ProjectionStatusDTO:
        return await runtime.direct_projection_action(projection.previous_slide)

    @app.post("/api/projection/clear", response_model=ProjectionStatusDTO)
    async def projection_clear() -> ProjectionStatusDTO:
        return await runtime.direct_projection_action(
            projection.clear_screen, clears_state=True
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


def run_local_server(app: FastAPI, host: str = "[IP_ADDRESS]", port: int = 8765) -> None:
    uvicorn.run(app, host=host, port=port, log_level="info")
