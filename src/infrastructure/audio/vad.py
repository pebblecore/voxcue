# src/infrastructure/audio/vad.py
from __future__ import annotations

import logging
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class VadFrameScorer(Protocol):
    """Porta interna para pontuar probabilidade de voz [0.0..1.0] em janelas de 512 amostras."""

    def score_frame(self, frame_16k: NDArray[np.float32], sample_rate: int) -> float: ...
    def reset_states(self) -> None: ...


class SileroVadScorer(VadFrameScorer):
    """Adapter padrao do Silero VAD (ONNX prioritario com fallback PyTorch JIT)."""

    def __init__(self, prefer_onnx: bool = True) -> None:
        try:
            import torch
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "Pacote 'silero-vad' nao instalado. Execute: pip install '.[windows-stt]'"
            ) from exc

        self._torch: Any = torch
        self._model: Any = self._load_with_fallback(load_silero_vad, prefer_onnx)

    @staticmethod
    def _load_with_fallback(loader: Any, prefer_onnx: bool) -> Any:
        if prefer_onnx:
            try:
                return loader(onnx=True)
            except Exception:
                logger.info(
                    "Runtime ONNX indisponivel para Silero VAD; usando backend PyTorch JIT."
                )
        return loader(onnx=False)

    def score_frame(self, frame_16k: NDArray[np.float32], sample_rate: int) -> float:
        tensor = self._torch.from_numpy(np.ascontiguousarray(frame_16k, dtype=np.float32))
        with self._torch.no_grad():
            prob = self._model(tensor, sample_rate)
        return float(prob.item())

    def reset_states(self) -> None:
        reset_fn = getattr(self._model, "reset_states", None)
        if callable(reset_fn):
            reset_fn()


@dataclass(frozen=True, slots=True)
class VadConfig:
    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms a 16 kHz
    threshold: float = 0.5
    neg_threshold: float | None = None  # Padrao: threshold - 0.15 (histerese anti-picote)
    min_speech_ms: int = 250
    min_silence_ms: int = 450
    pre_speech_pad_ms: int = 192  # 6 frames preservados antes do disparo
    post_speech_pad_ms: int = 160  # 5 frames de cauda suave no fechamento
    max_segment_seconds: float = 12.0
    partial_emit_interval_seconds: float | None = 1.2

    def __post_init__(self) -> None:
        if self.sample_rate != 16000 or self.frame_samples != 512:
            raise ValueError("Silero VAD em 16 kHz exige exatamente frame_samples=512 (32 ms).")
        if not (0.01 <= self.threshold <= 0.99):
            raise ValueError("threshold deve estar entre 0.01 e 0.99.")
        if self.max_segment_seconds <= 1.0:
            raise ValueError("max_segment_seconds deve ser maior que 1.0s.")

    @property
    def effective_neg_threshold(self) -> float:
        if self.neg_threshold is not None:
            return self.neg_threshold
        return max(self.threshold - 0.15, 0.01)


@dataclass(frozen=True, slots=True)
class SpeechChunk:
    utterance_id: str
    audio: NDArray[np.float32]
    start_timestamp: float
    end_timestamp: float
    is_final: bool
    mean_speech_prob: float


class VadSpeechSegmenter:
    """Segmentador deterministico de fala em streaming com pre-roll, parciais e corte maximo."""

    def __init__(self, config: VadConfig, scorer: VadFrameScorer | None = None) -> None:
        self._config = config
        self._scorer: VadFrameScorer = scorer if scorer is not None else SileroVadScorer()

        frame_ms = (config.frame_samples * 1000.0) / config.sample_rate
        self._min_speech_frames = max(1, int(round(config.min_speech_ms / frame_ms)))
        self._min_silence_frames = max(1, int(round(config.min_silence_ms / frame_ms)))
        self._pre_pad_frames = max(1, int(round(config.pre_speech_pad_ms / frame_ms)))
        self._post_pad_frames = max(0, int(round(config.post_speech_pad_ms / frame_ms)))
        self._max_segment_frames = max(
            self._min_speech_frames + 1,
            int(round((config.max_segment_seconds * 1000.0) / frame_ms)),
        )
        self._partial_interval_frames: int | None = (
            max(1, int(round((config.partial_emit_interval_seconds * 1000.0) / frame_ms)))
            if config.partial_emit_interval_seconds is not None
            else None
        )

        self._pre_roll: deque[tuple[NDArray[np.float32], float]] = deque(
            maxlen=self._pre_pad_frames
        )
        self._active_frames: list[NDArray[np.float32]] = []
        self._active_probs: list[float] = []
        self._utterance_id: str | None = None
        self._utterance_start_ts: float = 0.0
        self._utterance_end_ts: float = 0.0
        self._voiced_frames_count: int = 0
        self._silence_run_frames: int = 0
        self._frames_since_last_partial: int = 0
        self._in_speech: bool = False
        self._last_speech_prob: float = 0.0

    @property
    def is_speech_active(self) -> bool:
        return self._in_speech

    @property
    def last_speech_prob(self) -> float:
        return self._last_speech_prob

    def process_frame(self, frame: NDArray[np.float32], timestamp: float) -> list[SpeechChunk]:
        if frame.shape != (self._config.frame_samples,):
            raise ValueError(
                f"Esperado frame com ({self._config.frame_samples},) amostras, "
                f"recebido {frame.shape}."
            )

        prob = self._scorer.score_frame(frame, self._config.sample_rate)
        self._last_speech_prob = float(prob)
        emitted: list[SpeechChunk] = []
        frame_duration_s = self._config.frame_samples / float(self._config.sample_rate)

        if not self._in_speech:
            if prob >= self._config.threshold:
                self._start_utterance(frame, timestamp, prob, frame_duration_s)
            else:
                self._pre_roll.append((frame, timestamp))
            return emitted

        self._active_frames.append(frame)
        self._active_probs.append(prob)
        self._utterance_end_ts = timestamp
        self._frames_since_last_partial += 1

        if prob >= self._config.effective_neg_threshold:
            self._voiced_frames_count += 1
            self._silence_run_frames = 0
        else:
            self._silence_run_frames += 1

        # 1. Fechamento natural por silencio minimo atingido
        if self._silence_run_frames >= self._min_silence_frames:
            chunk = self._finalize_current_utterance(trim_excess_silence=True)
            if chunk is not None:
                emitted.append(chunk)
            return emitted

        # 2. Corte de seguranca por duracao maxima (ex.: 12s sem pausa na pregacao)
        if len(self._active_frames) >= self._max_segment_frames:
            overlap_tail = (
                self._active_frames[-self._post_pad_frames :] if self._post_pad_frames else []
            )
            chunk = self._finalize_current_utterance(trim_excess_silence=False)
            if chunk is not None:
                emitted.append(chunk)
            for idx, tail_frame in enumerate(overlap_tail):
                offset_s = (len(overlap_tail) - idx - 1) * frame_duration_s
                self._pre_roll.append((tail_frame, timestamp - offset_s))
            return emitted

        # 3. Snapshot parcial periodico (is_final=False) mantendo o mesmo utterance_id
        if (
            self._partial_interval_frames is not None
            and self._voiced_frames_count >= self._min_speech_frames
            and self._frames_since_last_partial >= self._partial_interval_frames
        ):
            self._frames_since_last_partial = 0
            assert self._utterance_id is not None
            emitted.append(
                SpeechChunk(
                    utterance_id=self._utterance_id,
                    audio=np.concatenate(self._active_frames),
                    start_timestamp=self._utterance_start_ts,
                    end_timestamp=self._utterance_end_ts,
                    is_final=False,
                    mean_speech_prob=float(np.mean(self._active_probs)),
                )
            )

        return emitted

    def flush(self) -> SpeechChunk | None:
        """Finaliza fala pendente ao encerrar a sessao."""
        if not self._in_speech:
            return None
        return self._finalize_current_utterance(trim_excess_silence=True)

    def reset(self) -> None:
        self._pre_roll.clear()
        self._clear_active_state()
        self._last_speech_prob = 0.0
        self._scorer.reset_states()

    def _start_utterance(
        self,
        trigger_frame: NDArray[np.float32],
        timestamp: float,
        prob: float,
        frame_duration_s: float,
    ) -> None:
        self._in_speech = True
        self._utterance_id = f"seg-{uuid.uuid4().hex[:12]}"
        self._active_frames = [f for f, _ in self._pre_roll]
        if self._pre_roll:
            first_end_ts = self._pre_roll[0][1]
            self._utterance_start_ts = first_end_ts - frame_duration_s
        else:
            self._utterance_start_ts = timestamp - frame_duration_s

        self._pre_roll.clear()
        self._active_frames.append(trigger_frame)
        self._active_probs = [prob]
        self._utterance_end_ts = timestamp
        self._voiced_frames_count = 1
        self._silence_run_frames = 0
        self._frames_since_last_partial = 1

    def _finalize_current_utterance(self, trim_excess_silence: bool) -> SpeechChunk | None:
        if self._voiced_frames_count < self._min_speech_frames or self._utterance_id is None:
            self._clear_active_state()
            self._scorer.reset_states()
            return None

        frames = self._active_frames
        if trim_excess_silence and self._silence_run_frames > self._post_pad_frames:
            excess = self._silence_run_frames - self._post_pad_frames
            keep = max(self._min_speech_frames, len(frames) - excess)
            frames = frames[:keep]

        audio = np.concatenate(frames)
        mean_prob = float(np.mean(self._active_probs)) if self._active_probs else 0.5
        result = SpeechChunk(
            utterance_id=self._utterance_id,
            audio=audio,
            start_timestamp=self._utterance_start_ts,
            end_timestamp=self._utterance_end_ts,
            is_final=True,
            mean_speech_prob=mean_prob,
        )
        self._clear_active_state()
        self._scorer.reset_states()
        return result

    def _clear_active_state(self) -> None:
        self._active_frames = []
        self._active_probs = []
        self._utterance_id = None
        self._voiced_frames_count = 0
        self._silence_run_frames = 0
        self._frames_since_last_partial = 0
        self._in_speech = False
