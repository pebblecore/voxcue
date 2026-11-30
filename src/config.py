# src/config.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.infrastructure.audio.vad import VadConfig
from src.infrastructure.audio.wasapi_capture import WasapiCaptureConfig
from src.infrastructure.stt.faster_whisper_source import (
    DEFAULT_INITIAL_PROMPT,
    FasterWhisperConfig,
)


class ConfigError(RuntimeError):
    """Erro de leitura, sintaxe YAML ou validacao semantica de config.yaml."""


class AudioSectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["wasapi", "idle"] = "wasapi"
    device_name: str | None = None
    input_sample_rate: int = Field(default=48000, ge=8000, le=192000)
    channels: list[int] = Field(default_factory=lambda: [1], min_length=1)
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    min_speech_ms: int = Field(default=250, ge=64, le=5000)
    min_silence_ms: int = Field(default=450, ge=100, le=5000)
    max_segment_seconds: float = Field(default=12.0, gt=1.5, le=30.0)
    exclusive_mode: bool = False
    auto_convert: bool = True

    @field_validator("channels")
    @classmethod
    def _validate_positive_channels(cls, value: list[int]) -> list[int]:
        if any(ch < 1 for ch in value):
            raise ValueError("audio.channels deve conter apenas indices 1-based positivos.")
        return value


class SttSectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["faster_whisper"] = "faster_whisper"
    model_size: str = Field(default="small", min_length=1)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = Field(default="int8_float16", min_length=1)
    language: str = Field(default="pt", min_length=2)
    beam_size: int = Field(default=3, ge=1, le=10)
    initial_prompt: str = DEFAULT_INITIAL_PROMPT
    emit_partials: bool = True
    no_speech_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    compression_ratio_threshold: float = Field(default=2.4, gt=1.0, le=10.0)
    cpu_threads: int = Field(default=4, ge=1, le=64)
    download_root: str | None = None


class SessionSectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cooldown_seconds: float = Field(default=45.0, ge=0.0, le=3600.0)
    require_operator_confirm_for_commands: bool = True
    ignore_commands_when_idle: bool = True


class HolyricsSectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "[IP_ADDRESS]"
    port: int = Field(default=8091, ge=1, le=65535)
    token: str = ""
    timeout_seconds: float = Field(default=2.0, gt=0.1, le=30.0)
    max_verses_per_request: int = Field(default=100, ge=1, le=100)


class ProjectionSectionConfig(BaseModel):
    """Permite sub-blocos extras para futuros adapters (obs, freeshow, local_web)."""

    model_config = ConfigDict(extra="allow")

    active_adapter: str = Field(default="holyrics", min_length=1)
    holyrics: HolyricsSectionConfig = Field(default_factory=HolyricsSectionConfig)


class WebSectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "[IP_ADDRESS]"
    port: int = Field(default=8765, ge=1, le=65535)
    health_poll_seconds: float = Field(default=5.0, ge=0.0, le=120.0)
    open_browser: bool = False


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio: AudioSectionConfig = Field(default_factory=AudioSectionConfig)
    stt: SttSectionConfig = Field(default_factory=SttSectionConfig)
    session: SessionSectionConfig = Field(default_factory=SessionSectionConfig)
    projection: ProjectionSectionConfig = Field(default_factory=ProjectionSectionConfig)
    web: WebSectionConfig = Field(default_factory=WebSectionConfig)

    def to_wasapi_config(self) -> WasapiCaptureConfig:
        return WasapiCaptureConfig(
            device_name=self.audio.device_name,
            input_sample_rate=self.audio.input_sample_rate,
            channels=tuple(self.audio.channels),
            exclusive_mode=self.audio.exclusive_mode,
            auto_convert=self.audio.auto_convert,
        )

    def to_vad_config(self) -> VadConfig:
        return VadConfig(
            threshold=self.audio.vad_threshold,
            min_speech_ms=self.audio.min_speech_ms,
            min_silence_ms=self.audio.min_silence_ms,
            max_segment_seconds=self.audio.max_segment_seconds,
            partial_emit_interval_seconds=1.2 if self.stt.emit_partials else None,
        )

    def to_faster_whisper_config(self) -> FasterWhisperConfig:
        return FasterWhisperConfig(
            model_size=self.stt.model_size,
            device=self.stt.device,
            compute_type=self.stt.compute_type,
            language=self.stt.language,
            beam_size=self.stt.beam_size,
            initial_prompt=self.stt.initial_prompt,
            emit_partials=self.stt.emit_partials,
            no_speech_threshold=self.stt.no_speech_threshold,
            compression_ratio_threshold=self.stt.compression_ratio_threshold,
            cpu_threads=self.stt.cpu_threads,
            download_root=self.stt.download_root,
        )

    def projection_section_dict(self) -> dict[str, Any]:
        data = self.projection.model_dump(mode="python")
        env_token = os.getenv("HOLYRICS_TOKEN", "").strip()
        if env_token and isinstance(data.get("holyrics"), dict):
            data["holyrics"]["token"] = env_token
        return data


def load_app_config(path: Path) -> AppConfig:
    if not path.exists():
        raise ConfigError(
            f"Arquivo de configuracao '{path}' nao encontrado. "
            "Copie 'config.example.yaml' para 'config.yaml' e preencha o token do Holyrics."
        )

    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Erro de sintaxe YAML em '{path}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Falha ao ler '{path}': {exc}") from exc

    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ConfigError(f"Conteudo raiz de '{path}' deve ser um mapeamento chave-valor.")

    try:
        return AppConfig.model_validate(parsed)
    except ValidationError as exc:
        raise ConfigError(f"Configuracao invalida em '{path}':\n{exc}") from exc
