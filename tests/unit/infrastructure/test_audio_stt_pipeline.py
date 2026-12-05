# tests/unit/infrastructure/test_audio_stt_pipeline.py
from __future__ import annotations

import asyncio
import math
from collections import deque
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import src.infrastructure.audio.wasapi_capture as wasapi_mod
from src.infrastructure.audio.vad import (
    SpeechChunk,
    VadConfig,
    VadFrameScorer,
    VadSpeechSegmenter,
)
from src.infrastructure.audio.wasapi_capture import (
    AudioCaptureError,
    WasapiAudioCapture,
    WasapiCaptureConfig,
    resolve_wasapi_input_device,
)
from src.infrastructure.stt.faster_whisper_source import (
    DecodedSpan,
    FasterWhisperConfig,
    FasterWhisperEngine,
    FasterWhisperTranscriptSource,
    WhisperEngineProtocol,
    _CoalescingSpeechQueue,
)


class FakeWasapiSettings:
    def __init__(self, exclusive: bool = False, auto_convert: bool = True) -> None:
        self.exclusive = exclusive
        self.auto_convert = auto_convert


class FakeInputStream:
    def __init__(
        self,
        *,
        device: int,
        samplerate: float,
        channels: int,
        dtype: str,
        blocksize: int,
        extra_settings: Any,
        callback: Any,
    ) -> None:
        self.device = device
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.extra_settings = extra_settings
        self.callback = callback
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def close(self) -> None:
        self.closed = True

    def emit_pcm(self, indata: NDArray[np.float32], status: str = "") -> None:
        self.callback(indata, indata.shape[0], None, status)


class FakeSoundDeviceModule:
    """Simula o modulo sounddevice/PortAudio no Windows sem tocar em drivers reais."""

    WasapiSettings = FakeWasapiSettings

    def __init__(self) -> None:
        self.active_stream: FakeInputStream | None = None
        self._hostapis: list[dict[str, Any]] = [
            {"name": "MME", "default_input_device": 0},
            {"name": "Windows WASAPI", "default_input_device": 1},
        ]
        self._devices: list[dict[str, Any]] = [
            {
                "name": "Behringer USB Audio",
                "hostapi": 0,
                "max_input_channels": 2,
                "default_samplerate": 44100.0,
            },
            {
                "name": "Behringer USB Audio",
                "hostapi": 1,
                "max_input_channels": 2,
                "default_samplerate": 48000.0,
            },
            {
                "name": "Saida Somente",
                "hostapi": 1,
                "max_input_channels": 0,
                "default_samplerate": 48000.0,
            },
        ]

    def query_hostapis(self) -> list[dict[str, Any]]:
        return list(self._hostapis)

    def query_devices(self) -> list[dict[str, Any]]:
        return list(self._devices)

    def InputStream(self, **kwargs: Any) -> FakeInputStream:  # noqa: N802
        stream = FakeInputStream(**kwargs)
        self.active_stream = stream
        return stream


class ScriptedVadScorer(VadFrameScorer):
    """Retorna probabilidades pre-programadas quadro a quadro para testar o VAD."""

    def __init__(self, probs: list[float], default_prob: float = 0.02) -> None:
        self._probs: deque[float] = deque(probs)
        self._default = default_prob
        self.reset_count: int = 0

    def score_frame(self, frame_16k: NDArray[np.float32], sample_rate: int) -> float:
        assert sample_rate == 16000
        assert frame_16k.shape == (512,)
        return self._probs.popleft() if self._probs else self._default

    def reset_states(self) -> None:
        self.reset_count += 1


class ScriptedWhisperEngine(WhisperEngineProtocol):
    """Substitui o modelo CTranslate2 em memoria com respostas deterministicas."""

    def __init__(self, responses: list[list[DecodedSpan]]) -> None:
        self._responses: deque[list[DecodedSpan]] = deque(responses)
        self.received_audio_lengths: list[int] = []

    @property
    def active_device(self) -> str:
        return "cpu"

    @property
    def active_compute_type(self) -> str:
        return "int8"

    def transcribe_pcm16k(self, audio: NDArray[np.float32]) -> list[DecodedSpan]:
        self.received_audio_lengths.append(int(audio.size))
        if self._responses:
            return self._responses.popleft()
        return []


def test_wasapi_device_resolution_prioritizes_wasapi_hostapi() -> None:
    fake_sd = FakeSoundDeviceModule()

    # Mesmo com nome identico no indice 0 (MME), seleciona o indice 1 (Windows WASAPI)
    idx, name, api_name, max_ch = resolve_wasapi_input_device(fake_sd, "Behringer")
    assert idx == 1
    assert name == "Behringer USB Audio"
    assert api_name == "Windows WASAPI"
    assert max_ch == 2

    with pytest.raises(AudioCaptureError, match="nao encontrado"):
        resolve_wasapi_input_device(fake_sd, "Placa Inexistente")


def test_wasapi_48k_to_16k_resampling_channel_isolation_and_buffer_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = FakeSoundDeviceModule()
    monkeypatch.setattr(wasapi_mod, "_import_sounddevice", lambda: fake_sd)

    current_ts = 100.0
    cfg = WasapiCaptureConfig(
        device_name="Behringer",
        input_sample_rate=48000,
        target_sample_rate=16000,
        channels=(2,),  # Isola canal 2 (440 Hz) descartando canal 1 (3500 Hz)
        frame_samples_16k=512,
        block_duration_ms=32,
    )
    capture = WasapiAudioCapture(cfg, clock=lambda: current_ts)
    capture.start()

    assert fake_sd.active_stream is not None
    assert fake_sd.active_stream.started is True
    assert isinstance(fake_sd.active_stream.extra_settings, FakeWasapiSettings)
    assert fake_sd.active_stream.extra_settings.auto_convert is True

    # Gera 0.32s de audio estereo em 48 kHz (15.360 amostras = 10 blocos de 1.536)
    total_samples_48k = 15360
    t = np.arange(total_samples_48k, dtype=np.float32) / 48000.0
    ch1_interference = (0.9 * np.sin(2.0 * math.pi * 3500.0 * t)).astype(np.float32)
    ch2_clean_voice = (0.8 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo_48k = np.column_stack((ch1_interference, ch2_clean_voice))

    for block_idx in range(10):
        current_ts = 100.0 + ((block_idx + 1) * 0.032)
        reusable_buf = stereo_48k[block_idx * 1536 : (block_idx + 1) * 1536].copy()
        fake_sd.active_stream.emit_pcm(reusable_buf)
        # Simula PortAudio sobrescrevendo o buffer reutilizavel logo apos o callback
        reusable_buf.fill(-999.0)

    frame_gen = capture.iter_frames_16k()
    frames_16k = [next(frame_gen) for _ in range(10)]

    capture.stop()
    assert list(frame_gen) == []
    assert fake_sd.active_stream.closed is True

    # Verifica formato (512 amostras float32) e timestamps monotonicos de 32 ms
    for idx, frame in enumerate(frames_16k):
        assert frame.samples.shape == (512,)
        assert frame.samples.dtype == np.float32
        if idx > 0:
            assert frame.timestamp == pytest.approx(frames_16k[idx - 1].timestamp + 0.032, abs=1e-4)

    # Valida via FFT que o sinal decimado em 16 kHz preservou 440 Hz e rejeitou 3500 Hz
    reconstructed = np.concatenate([f.samples for f in frames_16k])
    assert reconstructed.size == 5120
    spectrum = np.abs(np.fft.rfft(reconstructed))
    freqs = np.fft.rfftfreq(reconstructed.size, d=1.0 / 16000.0)

    dominant_freq = float(freqs[int(np.argmax(spectrum))])
    assert abs(dominant_freq - 440.0) < 6.0

    idx_3500 = int(np.argmin(np.abs(freqs - 3500.0)))
    assert float(spectrum[idx_3500]) < float(np.max(spectrum)) * 0.02


def test_wasapi_backpressure_drops_chunks_and_checks_channel_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = FakeSoundDeviceModule()
    monkeypatch.setattr(wasapi_mod, "_import_sounddevice", lambda: fake_sd)

    # Dispositivo tem apenas 2 canais; exigir canal 3 falha fechado no start()
    bad_cfg = WasapiCaptureConfig(channels=(3,))
    with pytest.raises(AudioCaptureError, match="apenas 2 canais"):
        WasapiAudioCapture(bad_cfg).start()

    # Fila pequena (max 2 blocos) contabiliza drops sem levantar excecao no callback
    small_q_cfg = WasapiCaptureConfig(queue_max_chunks=2)
    capture = WasapiAudioCapture(small_q_cfg, clock=lambda: 50.0)
    capture.start()
    assert fake_sd.active_stream is not None

    dummy = np.zeros((512, 1), dtype=np.float32)
    for _ in range(5):
        fake_sd.active_stream.emit_pcm(dummy, status="input overflow")

    snap = capture.health_snapshot()
    assert snap.is_healthy(now=51.0) is True
    assert snap.dropped_chunks == 3
    assert snap.last_status_warning == "input overflow"
    capture.stop()


def test_vad_segmenter_preroll_hysteresis_tail_trim_and_short_noise_rejection() -> None:
    # 10 quadros silenciosos -> 10 quadros de fala (com queda p/ 0.40 na histerese) -> 14 silencios
    probs = (
        [0.05] * 10
        + [0.85, 0.80, 0.40, 0.42, 0.75, 0.80, 0.39, 0.70, 0.82, 0.78]
        + [0.04] * 14
        # Seguido de ruido curto (3 quadros < min_speech_frames=8) + 14 silencios
        + [0.92] * 3
        + [0.03] * 14
    )
    scorer = ScriptedVadScorer(probs)
    cfg = VadConfig(
        threshold=0.5,
        min_speech_ms=250,  # 8 frames
        min_silence_ms=450,  # 14 frames
        pre_speech_pad_ms=192,  # 6 frames
        post_speech_pad_ms=160,  # 5 frames
        partial_emit_interval_seconds=None,
    )
    vad = VadSpeechSegmenter(cfg, scorer=scorer)

    with pytest.raises(ValueError, match="512"):
        vad.process_frame(np.zeros(256, dtype=np.float32), timestamp=1.0)

    emitted: list[SpeechChunk] = []
    for idx in range(len(probs)):
        # Marca os 6 frames de pre-roll (indices 4..9) com valor 0.25 para inspecao
        amp = 0.25 if 4 <= idx <= 9 else (0.75 if 10 <= idx <= 19 else 0.0)
        frame = np.full(512, amp, dtype=np.float32)
        emitted.extend(vad.process_frame(frame, timestamp=(idx + 1) * 0.032))

    # Apenas a primeira fala real e emitida; o transiente curto de 3 quadros e descartado
    assert len(emitted) == 1
    chunk = emitted[0]
    assert chunk.is_final is True
    # 6 pre-roll + 10 fala + 5 post-pad = 21 frames (10.752 amostras)
    assert chunk.audio.size == 21 * 512
    assert float(chunk.audio[0]) == pytest.approx(0.25)
    assert scorer.reset_count == 2


def test_vad_segmenter_partials_max_duration_split_and_flush() -> None:
    cfg = VadConfig(
        threshold=0.5,
        min_speech_ms=96,  # 3 frames
        min_silence_ms=128,  # 4 frames
        pre_speech_pad_ms=64,  # 2 frames
        post_speech_pad_ms=64,  # 2 frames
        max_segment_seconds=1.024,  # 32 frames
        partial_emit_interval_seconds=0.16,  # 5 frames
    )
    scorer = ScriptedVadScorer([0.90] * 40)
    vad = VadSpeechSegmenter(cfg, scorer=scorer)

    chunks: list[SpeechChunk] = []
    frame = np.ones(512, dtype=np.float32) * 0.5
    for idx in range(36):
        chunks.extend(vad.process_frame(frame, timestamp=(idx + 1) * 0.032))

    tail = vad.flush()
    if tail is not None:
        chunks.append(tail)

    partials = [c for c in chunks if not c.is_final]
    finals = [c for c in chunks if c.is_final]

    assert len(partials) >= 1
    assert len(finals) == 2  # 1 corte por max_segment_seconds (32 frames) + 1 flush final
    # Parciais da primeira fala compartilham exatamente o mesmo utterance_id do primeiro final
    assert partials[0].utterance_id == finals[0].utterance_id
    assert finals[0].utterance_id != finals[1].utterance_id


def test_coalescing_speech_queue_overwrites_partials_and_preserves_finals() -> None:
    q = _CoalescingSpeechQueue(max_final_backlog=4)
    dummy_pcm = np.zeros(512, dtype=np.float32)

    q.put(SpeechChunk("utt-1", dummy_pcm, 1.0, 1.5, is_final=False, mean_speech_prob=0.8))
    q.put(SpeechChunk("utt-1", dummy_pcm, 1.0, 2.0, is_final=False, mean_speech_prob=0.85))

    # Apenas a parcial mais recente permanece pendente
    popped_partial = q.get()
    assert popped_partial is not None
    assert popped_partial.is_final is False
    assert popped_partial.end_timestamp == 2.0

    # Parcial seguida de final antes do consumo descarta a parcial obsoleta do mesmo ID
    q.put(SpeechChunk("utt-2", dummy_pcm, 3.0, 3.4, is_final=False, mean_speech_prob=0.8))
    q.put(SpeechChunk("utt-2", dummy_pcm, 3.0, 3.9, is_final=True, mean_speech_prob=0.9))
    q.put(SpeechChunk("utt-3", dummy_pcm, 4.0, 4.8, is_final=True, mean_speech_prob=0.9))
    # Parcial atrasada de utterance ja finalizada e ignorada
    q.put(SpeechChunk("utt-2", dummy_pcm, 3.0, 3.5, is_final=False, mean_speech_prob=0.7))

    first_final = q.get()
    second_final = q.get()
    q.close()
    end_sentinel = q.get()

    assert first_final is not None and (first_final.utterance_id, first_final.is_final) == (
        "utt-2",
        True,
    )
    assert second_final is not None and (second_final.utterance_id, second_final.is_final) == (
        "utt-3",
        True,
    )
    assert end_sentinel is None


async def test_faster_whisper_transcript_source_end_to_end_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = FakeSoundDeviceModule()
    monkeypatch.setattr(wasapi_mod, "_import_sounddevice", lambda: fake_sd)

    # Duas falas completas (10 frames voz + 14 silencio cada):
    # 1a fala -> descartada pelo filtro anti-alucinacao (no_speech_prob=0.88 > 0.65)
    # 2a fala -> emitida com sucesso ("João capítulo três versículo dezesseis")
    probs = ([0.88] * 10 + [0.02] * 14) + ([0.92] * 10 + [0.02] * 14)
    scorer = ScriptedVadScorer(probs)
    vad = VadSpeechSegmenter(
        VadConfig(min_speech_ms=250, min_silence_ms=450, partial_emit_interval_seconds=None),
        scorer=scorer,
    )

    fake_engine = ScriptedWhisperEngine(
        responses=[
            [
                DecodedSpan(
                    text="Legendas pela comunidade Amara.org",
                    avg_logprob=-0.4,
                    no_speech_prob=0.88,
                    compression_ratio=1.3,
                )
            ],
            [
                DecodedSpan(
                    text="  João capítulo três versículo dezesseis ",
                    avg_logprob=-0.10,
                    no_speech_prob=0.03,
                    compression_ratio=1.25,
                )
            ],
        ]
    )

    clock_val = 500.0
    capture = WasapiAudioCapture(
        WasapiCaptureConfig(input_sample_rate=48000, channels=(1,)),
        clock=lambda: clock_val,
    )
    stt_cfg = FasterWhisperConfig(emit_partials=False, no_speech_threshold=0.65)
    source = FasterWhisperTranscriptSource(
        capture=capture,
        vad=vad,
        stt_config=stt_cfg,
        engine=fake_engine,
    )

    stream_iter = aiter(source.stream())

    async def _feed_two_utterances() -> None:
        nonlocal clock_val
        while fake_sd.active_stream is None or not fake_sd.active_stream.started:
            await asyncio.sleep(0.005)

        block_48k = np.ones((1536, 1), dtype=np.float32) * 0.2
        for step in range(48):
            clock_val = 500.0 + ((step + 1) * 0.032)
            fake_sd.active_stream.emit_pcm(block_48k)

    feeder_task = asyncio.create_task(_feed_two_utterances())
    segment = await asyncio.wait_for(anext(stream_iter), timeout=3.0)
    await feeder_task

    assert segment.text == "João capítulo três versículo dezesseis"
    assert segment.is_final is True
    assert 0.80 <= segment.confidence <= 1.0
    assert len(fake_engine.received_audio_lengths) == 2

    health = source.health_snapshot()
    assert health.model_loaded is True
    assert health.active_device == "cpu"
    assert health.stt_status == "ready"
    assert health.last_error is None

    await source.close()


def test_wasapi_samplerate_fallback_non_wasapi_and_device_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = FakeSoundDeviceModule()
    rejected_rates: list[float] = []
    orig_input_stream = fake_sd.InputStream

    def _reject_48k_input_stream(**kwargs: Any) -> FakeInputStream:
        if float(kwargs["samplerate"]) == 48000.0:
            rejected_rates.append(float(kwargs["samplerate"]))
            raise RuntimeError("Invalid sample rate")
        return orig_input_stream(**kwargs)

    fake_sd.InputStream = _reject_48k_input_stream  # type: ignore[method-assign]
    monkeypatch.setattr(wasapi_mod, "_import_sounddevice", lambda: fake_sd)

    # Seleciona explicitamente indice 0 (MME, default_samplerate=44100.0):
    # - nao passa WasapiSettings porque hostapi e MME
    # - cai de 48000 para 44100 e calcula RMS/peak nos quadros 16k
    cfg = WasapiCaptureConfig(device_index=0, input_sample_rate=48000, channels=(1,))
    capture = WasapiAudioCapture(cfg, clock=lambda: 10.0)
    capture.start()

    assert rejected_rates == [48000.0]
    assert fake_sd.active_stream is not None
    assert fake_sd.active_stream.samplerate == 44100.0
    assert fake_sd.active_stream.extra_settings is None

    # Injeta 1 bloco de 44.1 kHz suficiente para >= 512 amostras em 16 kHz (ex.: 2205 amostras)
    sine = (0.5 * np.ones((2205, 1), dtype=np.float32)).astype(np.float32)
    capture.push_raw_chunk_for_test(sine, captured_at=10.05)
    frame = next(capture.iter_frames_16k())
    assert frame.samples.shape == (512,)

    snap = capture.health_snapshot()
    assert snap.input_sample_rate == 44100
    assert snap.rms_level > 0.2
    assert snap.peak_level > 0.2

    capture.stop()

    with pytest.raises(AudioCaptureError, match="fora do intervalo"):
        resolve_wasapi_input_device(fake_sd, None, preferred_index=99)

    with pytest.raises(AudioCaptureError, match="nao possui canais de entrada"):
        resolve_wasapi_input_device(fake_sd, None, preferred_index=2)


def test_import_sounddevice_missing_portaudio_raises_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def _raise_oserror(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _raise_oserror)
    with pytest.raises(AudioCaptureError, match="PortAudio"):
        wasapi_mod._import_sounddevice()


def test_faster_whisper_cuda_warmup_failure_falls_back_to_cpu() -> None:
    attempts: list[tuple[str, str]] = []

    class _FakeModel:
        def __init__(self, _size: str, *, device: str, compute_type: str, **_kw: Any) -> None:
            attempts.append((device, compute_type))
            self._device = device

        def transcribe(self, _audio: NDArray[np.float32], **_kw: Any) -> tuple[list[Any], None]:
            if self._device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found")
            return [], None

    model, dev, ctype = FasterWhisperEngine._init_model_with_fallback(
        _FakeModel,
        FasterWhisperConfig(device="auto", compute_type="int8_float16"),
    )
    assert model is not None
    assert attempts == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert (dev, ctype) == ("cpu", "int8")


async def test_stt_worker_survives_single_chunk_error_and_reports_vad_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = FakeSoundDeviceModule()
    monkeypatch.setattr(wasapi_mod, "_import_sounddevice", lambda: fake_sd)

    probs = ([0.90] * 10 + [0.02] * 14) * 2
    scorer = ScriptedVadScorer(probs)
    vad = VadSpeechSegmenter(
        VadConfig(min_speech_ms=250, min_silence_ms=450, partial_emit_interval_seconds=None),
        scorer=scorer,
    )

    class _FlakyOnceEngine(WhisperEngineProtocol):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def active_device(self) -> str:
            return "cpu"

        @property
        def active_compute_type(self) -> str:
            return "int8"

        def transcribe_pcm16k(self, audio: NDArray[np.float32]) -> list[DecodedSpan]:
            del audio
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient decode glitch")
            return [
                DecodedSpan(
                    text="Romanos oito vinte e oito",
                    avg_logprob=-0.1,
                    no_speech_prob=0.02,
                    compression_ratio=1.2,
                )
            ]

    clock_val = 700.0
    capture = WasapiAudioCapture(
        WasapiCaptureConfig(input_sample_rate=48000, channels=(1,)),
        clock=lambda: clock_val,
    )
    source = FasterWhisperTranscriptSource(
        capture=capture,
        vad=vad,
        stt_config=FasterWhisperConfig(emit_partials=False),
        engine=_FlakyOnceEngine(),
    )
    assert source.health_snapshot().stt_status == "ready"

    stream_iter = aiter(source.stream())

    async def _feed() -> None:
        nonlocal clock_val
        while fake_sd.active_stream is None or not fake_sd.active_stream.started:
            await asyncio.sleep(0.005)
        block = np.ones((1536, 1), dtype=np.float32) * 0.2
        for step in range(48):
            clock_val = 700.0 + ((step + 1) * 0.032)
            fake_sd.active_stream.emit_pcm(block)

    feeder = asyncio.create_task(_feed())
    seg = await asyncio.wait_for(anext(stream_iter), timeout=3.0)
    await feeder
    assert seg.text == "Romanos oito vinte e oito"
    assert vad.last_speech_prob >= 0.0
    await source.close()
