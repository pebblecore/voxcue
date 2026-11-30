# tests/simulators/fake_transcript_source.py
from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path

from src.usecase.ports.transcript_source import TranscriptSegment, TranscriptSource


@dataclass(frozen=True, slots=True)
class SermonFixtureEntry:
    phase: str
    segment: TranscriptSegment
    note: str = ""


def load_sermon_fixture(path: Path) -> list[SermonFixtureEntry]:
    """Carrega fixture JSON estruturada em fases de sermao."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries: list[SermonFixtureEntry] = []
    for item in raw["segments"]:
        seg = TranscriptSegment(
            segment_id=str(item["segment_id"]),
            text=str(item["text"]),
            timestamp=float(item["timestamp"]),
            is_final=bool(item["is_final"]),
            confidence=float(item.get("confidence", 0.95)),
        )
        entries.append(
            SermonFixtureEntry(
                phase=str(item["phase"]),
                segment=seg,
                note=str(item.get("note", "")),
            )
        )
    return entries


class FakeTranscriptSource(TranscriptSource):
    """Implementacao em memoria de TranscriptSource para testes unitarios e E2E.

    Suporta tanto pre-carga em lote (auto_close=True) quanto injecao interativa passo a passo
    com barreira de confirmacao deterministica (push_and_wait) sem sleeps arbitrarios.
    """

    def __init__(
        self,
        initial_segments: Iterable[TranscriptSegment] = (),
        *,
        auto_close: bool = False,
        pace_seconds: float = 0.0,
    ) -> None:
        self._buffer: deque[TranscriptSegment | None] = deque(initial_segments)
        if auto_close:
            self._buffer.append(None)

        self._pace_seconds = pace_seconds
        self._lock = threading.Lock()
        self._enqueued_count: int = len(initial_segments)
        self._acked_count: int = 0
        self._closed: bool = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._ack_event: asyncio.Event | None = None
        self._started_event = threading.Event()

    @classmethod
    def from_fixture_file(
        cls,
        path: Path,
        *,
        preload_all: bool = False,
        auto_close: bool = False,
    ) -> tuple[FakeTranscriptSource, dict[str, list[TranscriptSegment]]]:
        entries = load_sermon_fixture(path)
        by_phase: dict[str, list[TranscriptSegment]] = {}
        all_segments: list[TranscriptSegment] = []

        for entry in entries:
            by_phase.setdefault(entry.phase, []).append(entry.segment)
            all_segments.append(entry.segment)

        source = cls(
            initial_segments=all_segments if preload_all else (),
            auto_close=auto_close and preload_all,
        )
        return source, by_phase

    @property
    def acked_count(self) -> int:
        with self._lock:
            return self._acked_count

    def push_nowait(self, segment: TranscriptSegment) -> int:
        """Enfileira um segmento (thread-safe) e retorna o ticket sequencial correspondente."""
        with self._lock:
            if self._closed:
                raise RuntimeError("FakeTranscriptSource ja foi encerrada.")
            self._buffer.append(segment)
            self._enqueued_count += 1
            ticket = self._enqueued_count
            loop = self._loop
            wake = self._wake_event

        if loop is not None and wake is not None:
            loop.call_soon_threadsafe(wake.set)
        return ticket

    async def push_and_wait(
        self,
        segment: TranscriptSegment,
        timeout: float = 2.0,
    ) -> None:
        """Enfileira um segmento e aguarda sua ingestao completa pelo consumidor de stream()."""
        await self.wait_until_started(timeout=timeout)
        ticket = self.push_nowait(segment)
        await self.wait_for_ticket(ticket, timeout=timeout)

    async def push_many_and_wait(
        self,
        segments: Iterable[TranscriptSegment],
        timeout: float = 3.0,
    ) -> None:
        """Enfileira multiplos segmentos em ordem e aguarda o processamento do ultimo."""
        seg_list = list(segments)
        if not seg_list:
            return
        await self.wait_until_started(timeout=timeout)
        last_ticket = 0
        for seg in seg_list:
            last_ticket = self.push_nowait(seg)
        await self.wait_for_ticket(last_ticket, timeout=timeout)

    async def wait_until_started(self, timeout: float = 2.0) -> None:
        if self._started_event.is_set():
            return
        started = await asyncio.to_thread(self._started_event.wait, timeout)
        if not started:
            raise TimeoutError("Consumidor nao iniciou FakeTranscriptSource.stream() a tempo.")

    async def wait_for_ticket(self, ticket: int, timeout: float = 2.0) -> None:
        async def _wait_loop() -> None:
            while True:
                with self._lock:
                    if self._acked_count >= ticket or self._closed:
                        return
                    ack_ev = self._ack_event
                if ack_ev is None:
                    await asyncio.sleep(0.005)
                else:
                    await ack_ev.wait()

        await asyncio.wait_for(_wait_loop(), timeout=timeout)

    async def stream(self) -> AsyncIterator[TranscriptSegment]:
        loop = asyncio.get_running_loop()
        wake_event = asyncio.Event()
        ack_event = asyncio.Event()

        with self._lock:
            self._loop = loop
            self._wake_event = wake_event
            self._ack_event = ack_event
            if self._buffer or self._closed:
                wake_event.set()

        self._started_event.set()

        try:
            while True:
                item: TranscriptSegment | None = None
                has_item = False

                with self._lock:
                    if self._buffer:
                        item = self._buffer.popleft()
                        has_item = True
                    elif self._closed:
                        break
                    else:
                        wake_event.clear()

                if not has_item:
                    await wake_event.wait()
                    continue

                if item is None:
                    break

                if self._pace_seconds > 0:
                    await asyncio.sleep(self._pace_seconds)

                yield item

                # Executa imediatamente apos o consumidor concluir _handle_segment(item)
                with self._lock:
                    self._acked_count += 1
                    ack_event.set()
                    ack_event.clear()
        finally:
            with self._lock:
                self._closed = True
                ack_event.set()

    async def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._buffer.append(None)
            loop = self._loop
            wake = self._wake_event
            ack = self._ack_event

        if loop is not None:
            if wake is not None:
                loop.call_soon_threadsafe(wake.set)
            if ack is not None:
                loop.call_soon_threadsafe(ack.set)
