# src/infrastructure/audio/wasapi_capture.py
from __future__ import annotations

import inspect
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)


class AudioCaptureError(RuntimeError):
    """Erro tipado de inicializacao ou leitura de captura WASAPI no Windows."""


@dataclass(frozen=True, slots=True)
class WasapiCaptureConfig:
    device_name: str | None = None
    device_index: int | None = None
    input_sample_rate: int = 48000
    target_sample_rate: int = 16000
    channels: tuple[int, ...] = (1,)  # Canais 1-based vindos do auxiliar da mesa de som
    frame_samples_16k: int = 512  # 32 ms a 16 kHz (exigido pelo Silero VAD)
    block_duration_ms: int = 32
    queue_max_chunks: int = 150  # ~4.8 s de buffer antes de descartar blocos
    exclusive_mode: bool = False
    auto_convert: bool = True

    def __post_init__(self) -> None:
        if not self.channels or any(ch < 1 for ch in self.channels):
            raise ValueError("channels deve conter indices 1-based positivos (ex.: (1,)).")
        if self.device_index is not None and self.device_index < 0:
            raise ValueError("device_index nao pode ser negativo.")
        if self.input_sample_rate <= 0 or self.target_sample_rate <= 0:
            raise ValueError("Sample rates devem ser inteiros positivos.")
        if self.frame_samples_16k <= 0:
            raise ValueError("frame_samples_16k deve ser positivo.")


@dataclass(frozen=True, slots=True)
class RawAudioChunk:
    samples: NDArray[np.float32]
    captured_at: float


@dataclass(frozen=True, slots=True)
class AudioFrame16k:
    samples: NDArray[np.float32]  # shape: (frame_samples_16k,), mono float32
    timestamp: float


@dataclass(frozen=True, slots=True)
class AudioHealthSnapshot:
    is_running: bool
    device_index: int | None
    device_name: str
    hostapi_name: str
    input_sample_rate: int
    dropped_chunks: int
    last_chunk_timestamp: float | None
    last_status_warning: str | None
    rms_level: float = 0.0
    peak_level: float = 0.0

    def is_healthy(self, now: float, max_gap_seconds: float = 3.0) -> bool:
        if not self.is_running or self.last_chunk_timestamp is None:
            return False
        return (now - self.last_chunk_timestamp) <= max_gap_seconds


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioCaptureError(
            "Biblioteca de audio 'sounddevice'/PortAudio indisponivel. "
            f"Execute pip install '.[windows-stt]' no Windows ({exc})."
        ) from exc
    return sd


def _build_wasapi_extra_settings(sd: Any, exclusive: bool, auto_convert: bool) -> Any:
    wasapi_cls = getattr(sd, "WasapiSettings", None)
    if wasapi_cls is None:
        return None
    sig = inspect.signature(wasapi_cls)
    kwargs: dict[str, Any] = {"exclusive": exclusive}
    if "auto_convert" in sig.parameters and not exclusive:
        kwargs["auto_convert"] = auto_convert
    return wasapi_cls(**kwargs)


def _device_default_samplerate(sd: Any, device_idx: int) -> int:
    devices: list[dict[str, Any]] = list(sd.query_devices())
    if 0 <= device_idx < len(devices):
        return int(float(devices[device_idx].get("default_samplerate", 0) or 0))
    return 0


def resolve_wasapi_input_device(
    sd: Any,
    preferred_name: str | None,
    preferred_index: int | None = None,
) -> tuple[int, str, str, int]:
    """Localiza o dispositivo de entrada priorizando o host API Windows WASAPI."""
    hostapis: list[dict[str, Any]] = list(sd.query_hostapis())
    devices: list[dict[str, Any]] = list(sd.query_devices())

    if preferred_index is not None:
        if preferred_index < 0 or preferred_index >= len(devices):
            raise AudioCaptureError(
                f"Indice de dispositivo de audio {preferred_index} fora do intervalo "
                f"(0..{max(0, len(devices) - 1)})."
            )
        dev = devices[preferred_index]
        max_ch = int(dev.get("max_input_channels", 0))
        if max_ch <= 0:
            raise AudioCaptureError(
                f"Dispositivo [{preferred_index}] '{dev.get('name', '')}' "
                "nao possui canais de entrada."
            )
        api_idx = int(dev.get("hostapi", 0))
        api_name = (
            str(hostapis[api_idx].get("name", "Unknown"))
            if 0 <= api_idx < len(hostapis)
            else "Unknown"
        )
        return preferred_index, str(dev.get("name", "")), api_name, max_ch

    wasapi_idx: int | None = None
    for idx, api in enumerate(hostapis):
        if "wasapi" in str(api.get("name", "")).lower():
            wasapi_idx = idx
            break

    candidate_indices: list[int] = [
        i
        for i, dev in enumerate(devices)
        if int(dev.get("max_input_channels", 0)) > 0
        and (wasapi_idx is None or int(dev.get("hostapi", -1)) == wasapi_idx)
    ]

    if not candidate_indices:
        raise AudioCaptureError("Nenhum dispositivo de entrada WASAPI ativo encontrado no Windows.")

    if preferred_name:
        needle = preferred_name.strip().lower()
        for idx in candidate_indices:
            dev_name = str(devices[idx].get("name", ""))
            if needle in dev_name.lower():
                api_name = str(hostapis[int(devices[idx]["hostapi"])]["name"])
                max_ch = int(devices[idx]["max_input_channels"])
                return idx, dev_name, api_name, max_ch

        available = ", ".join(str(devices[i].get("name", "")) for i in candidate_indices)
        raise AudioCaptureError(
            f"Dispositivo WASAPI '{preferred_name}' nao encontrado. Disponiveis: [{available}]"
        )

    if wasapi_idx is not None:
        default_in = int(hostapis[wasapi_idx].get("default_input_device", -1))
        if default_in in candidate_indices:
            dev = devices[default_in]
            return (
                default_in,
                str(dev["name"]),
                str(hostapis[wasapi_idx]["name"]),
                int(dev["max_input_channels"]),
            )

    first_idx = candidate_indices[0]
    first_dev = devices[first_idx]
    first_api = str(hostapis[int(first_dev["hostapi"])]["name"])
    return first_idx, str(first_dev["name"]), first_api, int(first_dev["max_input_channels"])


class WasapiAudioCapture:
    """Captura de baixa latencia no Windows com isolamento da thread de tempo real."""

    def __init__(
        self,
        config: WasapiCaptureConfig,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._clock = clock
        self._raw_queue: queue.Queue[RawAudioChunk | None] = queue.Queue(
            maxsize=config.queue_max_chunks
        )
        self._channel_indices: tuple[int, ...] = tuple(ch - 1 for ch in config.channels)
        self._required_stream_channels: int = max(config.channels)

        self._active_sample_rate: int = config.input_sample_rate
        self._resample_up: int = 1
        self._resample_down: int = 1
        self._update_resampler(config.input_sample_rate)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._stream: Any = None
        self._is_running: bool = False

        self._device_index: int | None = None
        self._device_name: str = "uninitialized"
        self._hostapi_name: str = "uninitialized"
        self._dropped_chunks: int = 0
        self._last_chunk_ts: float | None = None
        self._last_status_warning: str | None = None
        self._rms_level: float = 0.0
        self._peak_level: float = 0.0

    def _update_resampler(self, input_sample_rate: int) -> None:
        gcd = math.gcd(self._config.target_sample_rate, input_sample_rate)
        self._active_sample_rate = input_sample_rate
        self._resample_up = self._config.target_sample_rate // gcd
        self._resample_down = input_sample_rate // gcd

    def _open_stream(
        self,
        sd: Any,
        dev_idx: int,
        sample_rate: int,
        extra_settings: Any,
    ) -> Any:
        blocksize = max(
            1,
            int(round(sample_rate * (self._config.block_duration_ms / 1000.0))),
        )
        stream = sd.InputStream(
            device=dev_idx,
            samplerate=float(sample_rate),
            channels=self._required_stream_channels,
            dtype="float32",
            blocksize=blocksize,
            extra_settings=extra_settings,
            callback=self._audio_callback,
        )
        stream.start()
        return stream

    def start(self) -> None:
        with self._lock:
            if self._is_running:
                return

            sd = _import_sounddevice()
            dev_idx, dev_name, api_name, max_ch = resolve_wasapi_input_device(
                sd,
                self._config.device_name,
                preferred_index=self._config.device_index,
            )
            if self._required_stream_channels > max_ch:
                raise AudioCaptureError(
                    f"Dispositivo '{dev_name}' possui apenas {max_ch} canais de entrada; "
                    f"configurado channels={self._config.channels}."
                )

            extra_settings = (
                _build_wasapi_extra_settings(
                    sd,
                    exclusive=self._config.exclusive_mode,
                    auto_convert=self._config.auto_convert,
                )
                if "wasapi" in api_name.lower()
                else None
            )

            self._stop_event.clear()
            self._last_chunk_ts = None
            self._last_status_warning = None
            self._rms_level = 0.0
            self._peak_level = 0.0
            self._update_resampler(self._config.input_sample_rate)

            try:
                stream = self._open_stream(
                    sd, dev_idx, self._config.input_sample_rate, extra_settings
                )
            except Exception as first_exc:
                default_sr = _device_default_samplerate(sd, dev_idx)
                if default_sr > 0 and default_sr != self._config.input_sample_rate:
                    logger.warning(
                        "Taxa %d Hz recusada por '%s' (%s); tentando taxa nativa %d Hz.",
                        self._config.input_sample_rate,
                        dev_name,
                        first_exc,
                        default_sr,
                    )
                    try:
                        self._update_resampler(default_sr)
                        stream = self._open_stream(sd, dev_idx, default_sr, extra_settings)
                    except Exception as retry_exc:
                        raise AudioCaptureError(
                            f"Falha ao abrir InputStream em '{dev_name}' "
                            f"({self._config.input_sample_rate} Hz / {default_sr} Hz): {retry_exc}"
                        ) from retry_exc
                else:
                    raise AudioCaptureError(
                        f"Falha ao abrir InputStream em '{dev_name}' "
                        f"({self._config.input_sample_rate} Hz): {first_exc}"
                    ) from first_exc

            self._stream = stream
            self._device_index = dev_idx
            self._device_name = dev_name
            self._hostapi_name = api_name
            self._is_running = True
            logger.info(
                "Captura iniciada: device='%s' (%s) sr=%dHz canais=%s",
                dev_name,
                api_name,
                self._active_sample_rate,
                self._config.channels,
            )

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            stream = self._stream
            self._stream = None
            self._is_running = False
            self._rms_level = 0.0
            self._peak_level = 0.0

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                logger.exception("Erro ao fechar InputStream WASAPI.")

        # Envia sentinela para desbloquear consumidor aguardando em iter_frames_16k()
        try:
            self._raw_queue.put_nowait(None)
        except queue.Full:
            try:
                self._raw_queue.get_nowait()
                self._raw_queue.put_nowait(None)
            except queue.Empty:
                pass

    def health_snapshot(self) -> AudioHealthSnapshot:
        return AudioHealthSnapshot(
            is_running=self._is_running,
            device_index=self._device_index,
            device_name=self._device_name,
            hostapi_name=self._hostapi_name,
            input_sample_rate=self._active_sample_rate,
            dropped_chunks=self._dropped_chunks,
            last_chunk_timestamp=self._last_chunk_ts,
            last_status_warning=self._last_status_warning,
            rms_level=self._rms_level,
            peak_level=self._peak_level,
        )

    def push_raw_chunk_for_test(self, samples: NDArray[np.float32], captured_at: float) -> None:
        """Permite injecao direta de audio sintetico em testes sem hardware de som."""
        self._last_chunk_ts = captured_at
        self._raw_queue.put(RawAudioChunk(samples=samples, captured_at=captured_at))

    def iter_frames_16k(self) -> Iterator[AudioFrame16k]:
        """Consome chunks brutos fora da thread de audio, faz downmix mono e reamostra p/ 16 kHz."""
        frame_len = self._config.frame_samples_16k
        frame_duration_s = frame_len / float(self._config.target_sample_rate)
        remainder = np.empty(0, dtype=np.float32)
        buffer_start_ts: float | None = None

        while not self._stop_event.is_set():
            try:
                chunk = self._raw_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if chunk is None:
                break

            mono = self._extract_mono(chunk.samples)
            resampled = self._resample_to_target(mono)
            if resampled.size == 0:
                continue

            chunk_duration_s = resampled.size / float(self._config.target_sample_rate)
            chunk_start_ts = chunk.captured_at - chunk_duration_s

            if remainder.size == 0:
                buffer = resampled
                buffer_start_ts = chunk_start_ts
            else:
                buffer = np.concatenate((remainder, resampled))
                if buffer_start_ts is None:
                    buffer_start_ts = chunk_start_ts

            offset = 0
            assert buffer_start_ts is not None
            while (buffer.size - offset) >= frame_len:
                frame = np.ascontiguousarray(buffer[offset : offset + frame_len], dtype=np.float32)
                self._rms_level = min(1.0, float(np.sqrt(np.mean(frame * frame))))
                self._peak_level = min(1.0, float(np.max(np.abs(frame))))
                frame_end_ts = buffer_start_ts + frame_duration_s
                yield AudioFrame16k(samples=frame, timestamp=frame_end_ts)
                offset += frame_len
                buffer_start_ts = frame_end_ts

            remainder = buffer[offset:]

    def _audio_callback(
        self,
        indata: NDArray[np.float32],
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        del frames, time_info
        now = self._clock()
        self._last_chunk_ts = now
        if status:
            self._last_status_warning = str(status)

        # Copia imediata: PortAudio reutiliza o buffer indata no ciclo seguinte
        copied = np.array(indata, dtype=np.float32, copy=True)
        try:
            self._raw_queue.put_nowait(RawAudioChunk(samples=copied, captured_at=now))
        except queue.Full:
            self._dropped_chunks += 1

    def _extract_mono(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        if samples.ndim == 1:
            return samples
        selected = samples[:, self._channel_indices]
        if selected.shape[1] == 1:
            return np.asarray(selected[:, 0], dtype=np.float32)
        return np.asarray(np.mean(selected, axis=1, dtype=np.float32), dtype=np.float32)

    def _resample_to_target(self, mono: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._resample_up == self._resample_down:
            return mono
        out = resample_poly(mono, up=self._resample_up, down=self._resample_down)
        return np.asarray(out, dtype=np.float32)
