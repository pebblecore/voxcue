# src/usecase/ports/transcript_source.py
from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    segment_id: str
    text: str
    timestamp: float
    is_final: bool
    confidence: float


class TranscriptSource(Protocol):
    def stream(self) -> AsyncIterator[TranscriptSegment]: ...
    async def close(self) -> None: ...
