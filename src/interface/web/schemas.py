from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.domain.bible.catalog import BibleCatalog
from src.domain.bible.models import BibleReference, VoiceCommand
from src.usecase.ports.transcript_source import TranscriptSegment
from src.usecase.session.queue_manager import (
    ProjectionState,
    QueueItem,
    SuggestionStatus,
)

WsEventType = Literal[
    "session_snapshot",
    "transcript_updated",
    "queue_updated",
    "projection_updated",
    "health_updated",
    "error_event",
]


class BibleReferenceDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    book_id: int
    book_name: str
    chapter: int
    verse_start: int
    verse_end: int
    verse_count: int
    canonical_key: str
    formatted: str
    total_chapters: int
    max_verse_in_chapter: int
    chapter_verses: list[int]


class QueueItemDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str
    segment_id: str
    created_at: float
    status: SuggestionStatus
    kind: Literal["reference", "command"]
    reference: BibleReferenceDTO | None = None
    command: VoiceCommand | None = None
    operator_modified: bool = False
    source_text: str | None = None


class TranscriptFeedItemDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    segment_id: str
    text: str
    timestamp: float
    is_final: bool
    confidence: float


class AudioHealthDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    online: bool
    source_name: str
    device_detail: str
    dropped_chunks: int = 0
    last_error: str | None = None
    rms_level: float = 0.0
    peak_level: float = 0.0
    speech_active: bool = False
    stt_status: str = "ready"


class ProjectionHealthDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    adapter_name: str
    online: bool
    checked_at: float
    last_error_code: str | None = None
    last_error_message: str | None = None


class HealthSummaryDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    audio: AudioHealthDTO
    projection: ProjectionHealthDTO


class ProjectionStatusDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    projection_state: ProjectionState
    active_reference: BibleReferenceDTO | None = None


class ErrorBannerDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    occurred_at: float


class SessionSnapshotDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    projection_state: ProjectionState
    active_reference: BibleReferenceDTO | None = None
    queue: list[QueueItemDTO]
    transcripts: list[TranscriptFeedItemDTO]
    audio_health: AudioHealthDTO
    projection_health: ProjectionHealthDTO
    last_error: ErrorBannerDTO | None = None


class AdjustIntervalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chapter: int = Field(ge=1, le=150)
    verse_start: int = Field(ge=1, le=176)
    verse_end: int = Field(ge=1, le=176)


class AudioInputDeviceDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    device_index: int
    name: str
    hostapi: str
    max_input_channels: int
    default_samplerate: int
    is_wasapi: bool


class AudioDevicesResponseDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    available: bool
    devices: list[AudioInputDeviceDTO]
    detail: str | None = None


class RuntimeSettingsDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    audio_device_name: str | None = None
    audio_channels: list[int]
    holyrics_host: str
    holyrics_port: int
    token_configured: bool
    token_masked: str
    holyrics_bible_version: str | None = None
    require_operator_confirm_for_commands: bool
    models_dir: str
    config_path: str | None = None


class UpdateSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_device_name: str | None = None
    audio_channels: list[int] = Field(default_factory=lambda: [1], min_length=1)
    holyrics_host: str = "127.0.0.1"
    holyrics_port: int = Field(default=8091, ge=1, le=65535)
    holyrics_token: str | None = None
    holyrics_bible_version: str | None = None
    require_operator_confirm_for_commands: bool = True

    @field_validator("audio_channels")
    @classmethod
    def _validate_positive_channels(cls, value: list[int]) -> list[int]:
        if any(ch < 1 for ch in value):
            raise ValueError("audio_channels deve conter indices 1-based positivos.")
        return value


class WsEventDTO(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: WsEventType
    timestamp: float
    payload: dict[str, Any]


def reference_to_dto(ref: BibleReference, catalog: BibleCatalog) -> BibleReferenceDTO:
    book = catalog.get_book(ref.book_id)
    if book is None:
        chapter_verses = [max(ref.verse_end, 1)] * ref.chapter
    else:
        chapter_verses = list(book.chapter_verses)

    max_verse = chapter_verses[ref.chapter - 1]
    return BibleReferenceDTO(
        book_id=ref.book_id,
        book_name=ref.book_name,
        chapter=ref.chapter,
        verse_start=ref.verse_start,
        verse_end=ref.verse_end,
        verse_count=ref.verse_count,
        canonical_key=ref.canonical_key,
        formatted=ref.format_display(),
        total_chapters=len(chapter_verses),
        max_verse_in_chapter=max_verse,
        chapter_verses=chapter_verses,
    )


def queue_item_to_dto(item: QueueItem, catalog: BibleCatalog) -> QueueItemDTO:
    if item.reference is not None:
        return QueueItemDTO(
            item_id=item.item_id,
            segment_id=item.segment_id,
            created_at=item.created_at,
            status=item.status,
            kind="reference",
            reference=reference_to_dto(item.reference, catalog),
            command=None,
            operator_modified=item.operator_modified,
            source_text=item.source_text,
        )
    return QueueItemDTO(
        item_id=item.item_id,
        segment_id=item.segment_id,
        created_at=item.created_at,
        status=item.status,
        kind="command",
        reference=None,
        command=item.command,
        operator_modified=item.operator_modified,
        source_text=item.source_text,
    )


def segment_to_dto(segment: TranscriptSegment) -> TranscriptFeedItemDTO:
    return TranscriptFeedItemDTO(
        segment_id=segment.segment_id,
        text=segment.text,
        timestamp=segment.timestamp,
        is_final=segment.is_final,
        confidence=segment.confidence,
    )
