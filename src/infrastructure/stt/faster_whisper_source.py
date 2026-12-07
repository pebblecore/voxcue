# src/infrastructure/stt/faster_whisper_source.py
from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from src.infrastructure.audio.vad import SpeechChunk, VadConfig, VadSpeechSegmenter
from src.infrastructure.audio.wasapi_capture import (
    AudioHealthSnapshot,
    WasapiAudioCapture,
    WasapiCaptureConfig,
)
from src.usecase.ports.transcript_source import TranscriptSegment, TranscriptSource

logger = logging.getLogger(__name__)

DEFAULT_INITIAL_PROMPT = (
    "Leitura bíblica: Gênesis, Êxodo, Levítico, Números, Deuteronômio, Josué, Juízes, Rute, "
    "Samuel, Reis, Crônicas, Esdras, Neemias, Ester, Jó, Salmos, Provérbios, Eclesiastes, "
    "Isaías, Jeremias, Ezequiel, Daniel, Oséias, Amós, Jonas, Miquéias, Habacuque, Sofonias, "
    "Zacarias, Malaquias, Mateus, Marcos, Lucas, João, Atos, Romanos, Coríntios, Gálatas, "
    "Efésios, Filipenses, Colossenses, Tessalonicenses, Timóteo, Tito, Filemom, Hebreus, "
    "Tiago, Pedro, Judas, Apocalipse, capítulo, versículo, próximo slide, limpar tela."
)


@dataclass(frozen=True, slots=True)
class DecodedSpan:
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float


class WhisperEngineProtocol(Protocol):
    """Porta interna do motor Whisper para permitir testes sem modelo pesado."""

    @property
    def active_device(self) -> str: ...
    @property
    def active_compute_type(self) -> str: ...
    def transcribe_pcm16k(self, audio: NDArray[np.float32]) -> list[DecodedSpan]: ...


@dataclass(frozen=True, slots=True)
class FasterWhisperConfig:
    model_size: str = "small"
    device: str = "auto"  # "auto", "cuda" ou "cpu"
    compute_type: str = "int8_float16"  # cai automaticamente para "int8" em CPU
    language: str = "pt"
    beam_size: int = 3
    initial_prompt: str = DEFAULT_INITIAL_PROMPT
    emit_partials: bool = True
    no_speech_threshold: float = 0.65
    compression_ratio_threshold: float = 2.4
    cpu_threads: int = 4
    download_root: str | None = None  # Mantem pesos fora da arvore versionada do repositorio


@dataclass(frozen=True, slots=True)
class SttPipelineHealth:
    audio: AudioHealthSnapshot
    model_loaded: bool
    active_device: str
    active_compute_type: str
    pending_final_jobs: int
    last_error: str | None
    stt_status: str = "unloaded"
    speech_active: bool = False
    vad_probability: float = 0.0


class FasterWhisperEngine(WhisperEngineProtocol):
    """Wrapper resiliente do faster-whisper com fallback automatico CUDA -> CPU no Windows."""

    def __init__(self, config: FasterWhisperConfig) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Pacote 'faster-whisper' nao instalado. Execute: pip install '.[windows-stt]'"
            ) from exc

        self._config = config
        self._model, self._device, self._compute_type = self._init_model_with_fallback(
            WhisperModel, config
        )

    @property
    def active_device(self) -> str:
        return self._device

    @property
    def active_compute_type(self) -> str:
        return self._compute_type

    def transcribe_pcm16k(self, audio: NDArray[np.float32]) -> list[DecodedSpan]:
        segments_iter, _info = self._model.transcribe(
            audio,
            language=self._config.language,
            beam_size=self._config.beam_size,
            initial_prompt=self._config.initial_prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
        )
        return [
            DecodedSpan(
                text=str(seg.text),
                avg_logprob=float(seg.avg_logprob),
                no_speech_prob=float(seg.no_speech_prob),
                compression_ratio=float(seg.compression_ratio),
            )
            for seg in segments_iter
        ]

    @staticmethod
    def _init_model_with_fallback(
        model_cls: Any, config: FasterWhisperConfig
    ) -> tuple[Any, str, str]:
        candidates: list[tuple[str, str]] = []
        if config.device in ("auto", "cuda"):
            candidates.append(("cuda", config.compute_type))
        cpu_compute = "int8" if "float16" in config.compute_type else config.compute_type
        candidates.append(("cpu", cpu_compute))
        if cpu_compute != "float32":
            candidates.append(("cpu", "float32"))

        silence = np.zeros(
            3200, dtype=np.float32
        )  # 200 ms a 16 kHz para validar kernel CTranslate2
        last_err: Exception | None = None
        for dev, ctype in candidates:
            try:
                model = model_cls(
                    config.model_size,
                    device=dev,
                    compute_type=ctype,
                    cpu_threads=config.cpu_threads,
                    download_root=config.download_root,
                )
                segments_iter, _info = model.transcribe(
                    silence,
                    language=config.language,
                    beam_size=1,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    without_timestamps=True,
                )
                list(segments_iter)
                logger.info(
                    "Faster-Whisper inicializado e aquecido: model='%s' device='%s' compute='%s'",
                    config.model_size,
                    dev,
                    ctype,
                )
                return model, dev, ctype
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Nao foi possivel inicializar/aquecer Faster-Whisper em %s (%s): %s. "
                    "Tentando proximo backend.",
                    dev,
                    ctype,
                    exc,
                )

        raise RuntimeError(f"Falha ao inicializar WhisperModel: {last_err}") from last_err


class _CoalescingSpeechQueue:
    """Fila thread-safe que preserva todos os finais (FIFO) e sobrescreve parciais pendentes."""

    def __init__(self, max_final_backlog: int = 32) -> None:
        self._cond = threading.Condition()
        self._finals: deque[SpeechChunk] = deque()
        self._latest_partial: SpeechChunk | None = None
        self._finalized_ids: deque[str] = deque(maxlen=128)
        self._max_final_backlog = max_final_backlog
        self._closed = False

    def put(self, chunk: SpeechChunk) -> None:
        with self._cond:
            if self._closed:
                return
            if chunk.is_final:
                self._finalized_ids.append(chunk.utterance_id)
                if (
                    self._latest_partial is not None
                    and self._latest_partial.utterance_id == chunk.utterance_id
                ):
                    self._latest_partial = None
                if len(self._finals) >= self._max_final_backlog:
                    dropped = self._finals.popleft()
                    logger.warning(
                        "Backlog de STT cheio; descartando trecho antigo %s", dropped.utterance_id
                    )
                self._finals.append(chunk)
            else:
                if chunk.utterance_id in self._finalized_ids:
                    return
                self._latest_partial = chunk
            self._cond.notify()

    def get(self) -> SpeechChunk | None:
        with self._cond:
            while not self._finals and self._latest_partial is None and not self._closed:
                self._cond.wait(timeout=0.25)

            if self._finals:
                return self._finals.popleft()
            if self._latest_partial is not None:
                partial = self._latest_partial
                self._latest_partial = None
                return partial
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._latest_partial = None
            self._cond.notify_all()

    def pending_finals_count(self) -> int:
        with self._cond:
            return len(self._finals)


class FasterWhisperTranscriptSource(TranscriptSource):
    """Implementacao de TranscriptSource integrando WASAPI + Silero VAD + Faster-Whisper."""

    def __init__(
        self,
        capture: WasapiAudioCapture,
        vad: VadSpeechSegmenter,
        stt_config: FasterWhisperConfig,
        engine: WhisperEngineProtocol | None = None,
    ) -> None:
        self._capture = capture
        self._vad = vad
        self._config = stt_config
        self._engine_override = engine
        self._engine: WhisperEngineProtocol | None = engine

        self._speech_queue = _CoalescingSpeechQueue()
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._stt_thread: threading.Thread | None = None
        self._last_error: str | None = None
        self._stt_status: str = "ready" if engine is not None else "initializing"
        self._last_emitted_final_ts: float = 0.0
        self._closed = False

    @classmethod
    def from_configs(
        cls,
        audio_cfg: WasapiCaptureConfig,
        vad_cfg: VadConfig,
        stt_cfg: FasterWhisperConfig,
    ) -> FasterWhisperTranscriptSource:
        effective_vad_cfg = (
            vad_cfg
            if stt_cfg.emit_partials
            else VadConfig(
                sample_rate=vad_cfg.sample_rate,
                frame_samples=vad_cfg.frame_samples,
                threshold=vad_cfg.threshold,
                neg_threshold=vad_cfg.neg_threshold,
                min_speech_ms=vad_cfg.min_speech_ms,
                min_silence_ms=vad_cfg.min_silence_ms,
                pre_speech_pad_ms=vad_cfg.pre_speech_pad_ms,
                post_speech_pad_ms=vad_cfg.post_speech_pad_ms,
                max_segment_seconds=vad_cfg.max_segment_seconds,
                partial_emit_interval_seconds=None,
            )
        )
        return cls(
            capture=WasapiAudioCapture(audio_cfg),
            vad=VadSpeechSegmenter(effective_vad_cfg),
            stt_config=stt_cfg,
        )

    def health_snapshot(self) -> SttPipelineHealth:
        return SttPipelineHealth(
            audio=self._capture.health_snapshot(),
            model_loaded=self._engine is not None,
            active_device=self._engine.active_device if self._engine is not None else "unloaded",
            active_compute_type=(
                self._engine.active_compute_type if self._engine is not None else "unloaded"
            ),
            pending_final_jobs=self._speech_queue.pending_finals_count(),
            last_error=self._last_error,
            stt_status=self._stt_status,
            speech_active=self._vad.is_speech_active,
            vad_probability=self._vad.last_speech_prob,
        )

    async def stream(self) -> AsyncIterator[TranscriptSegment]:
        if self._closed:
            raise RuntimeError("FasterWhisperTranscriptSource ja foi encerrada.")

        if self._engine is None:
            self._stt_status = "loading_model"
            try:
                self._engine = await asyncio.to_thread(FasterWhisperEngine, self._config)
            except Exception as exc:
                self._stt_status = "error"
                self._last_error = f"Falha ao carregar Faster-Whisper: {exc}"
                raise
        self._stt_status = "ready"

        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[TranscriptSegment | BaseException | None] = asyncio.Queue()

        await asyncio.to_thread(self._capture.start)
        self._stop_event.clear()

        self._capture_thread = threading.Thread(
            target=self._run_capture_and_vad_worker,
            name="wasapi-vad-worker",
            daemon=True,
        )
        self._stt_thread = threading.Thread(
            target=self._run_stt_worker,
            args=(loop, out_queue),
            name="faster-whisper-worker",
            daemon=True,
        )
        self._capture_thread.start()
        self._stt_thread.start()

        try:
            while True:
                item = await out_queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self._capture.stop()
        self._speech_queue.close()

        await asyncio.to_thread(self._join_threads)

    def _join_threads(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        if self._stt_thread is not None and self._stt_thread.is_alive():
            self._stt_thread.join(timeout=3.0)

    def _run_capture_and_vad_worker(self) -> None:
        try:
            for frame in self._capture.iter_frames_16k():
                if self._stop_event.is_set():
                    break
                chunks = self._vad.process_frame(frame.samples, frame.timestamp)
                for chunk in chunks:
                    if not chunk.is_final and not self._config.emit_partials:
                        continue
                    self._speech_queue.put(chunk)

            tail = self._vad.flush()
            if tail is not None and not self._stop_event.is_set():
                self._speech_queue.put(tail)
        except Exception as exc:
            self._last_error = f"Erro no worker VAD/Captura: {exc}"
            logger.exception("Falha inesperada no worker de captura/VAD.")
        finally:
            self._speech_queue.close()

    def _run_stt_worker(
        self,
        loop: asyncio.AbstractEventLoop,
        out_queue: asyncio.Queue[TranscriptSegment | BaseException | None],
    ) -> None:
        assert self._engine is not None
        consecutive_errors = 0
        try:
            while not self._stop_event.is_set():
                chunk = self._speech_queue.get()
                if chunk is None:
                    break

                try:
                    segment = self._transcribe_speech_chunk(chunk)
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    self._last_error = f"Erro no STT ({consecutive_errors}/5): {exc}"
                    logger.exception(
                        "Falha ao transcrever trecho de audio (%d/5).",
                        consecutive_errors,
                    )
                    if consecutive_errors >= 5:
                        self._stt_status = "error"
                        loop.call_soon_threadsafe(out_queue.put_nowait, exc)
                        break
                    continue

                if segment is not None:
                    loop.call_soon_threadsafe(out_queue.put_nowait, segment)
        except Exception as exc:
            self._stt_status = "error"
            self._last_error = f"Erro fatal no worker Faster-Whisper: {exc}"
            logger.exception("Falha inesperada no worker de STT.")
            loop.call_soon_threadsafe(out_queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(out_queue.put_nowait, None)

    def _transcribe_speech_chunk(self, chunk: SpeechChunk) -> TranscriptSegment | None:
        assert self._engine is not None
        spans = self._engine.transcribe_pcm16k(chunk.audio)
        valid_texts: list[str] = []
        confidences: list[float] = []

        for span in spans:
            cleaned = span.text.strip()
            if not cleaned:
                continue
            # Filtro estrito contra alucinacoes em pausas silenciosas ou loops de decodificacao
            if span.no_speech_prob > self._config.no_speech_threshold:
                continue
            if span.compression_ratio > self._config.compression_ratio_threshold:
                continue

            token_prob = min(1.0, max(0.0, math.exp(span.avg_logprob)))
            speech_certainty = min(1.0, max(0.0, 1.0 - span.no_speech_prob))
            span_conf = (
                (0.65 * token_prob) + (0.20 * speech_certainty) + (0.15 * chunk.mean_speech_prob)
            )

            valid_texts.append(cleaned)
            confidences.append(round(min(1.0, max(0.0, span_conf)), 4))

        if not valid_texts:
            return None

        merged_text = " ".join(valid_texts)
        avg_conf = round(sum(confidences) / len(confidences), 4)

        ts = chunk.end_timestamp if chunk.end_timestamp > 0 else time.time()
        if chunk.is_final:
            ts = max(ts, self._last_emitted_final_ts + 1e-4)
            self._last_emitted_final_ts = ts

        return TranscriptSegment(
            segment_id=chunk.utterance_id,
            text=merged_text,
            timestamp=ts,
            is_final=chunk.is_final,
            confidence=avg_conf,
        )
