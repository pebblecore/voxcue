# src/main.py
from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import sys
import threading
import webbrowser
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from src.config import AppConfig, ConfigError, load_app_config
from src.domain.bible.catalog import BibleCatalog
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.audio.wasapi_capture import (
    AudioCaptureError,
    resolve_wasapi_input_device,
)
from src.infrastructure.projection.holyrics_adapter import install_holyrics_log_redaction_filter
from src.infrastructure.projection.registry import (
    ProjectionRegistryError,
    create_default_projection_registry,
)
from src.interface.web.server import create_app, run_local_server
from src.runtime_paths import get_catalog_path, is_frozen_exe
from src.usecase.ports.projection import ProjectionPort
from src.usecase.ports.transcript_source import TranscriptSegment, TranscriptSource
from src.usecase.session.queue_manager import SessionOrchestrator

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_CATALOG_PATH = get_catalog_path()


class IdleTranscriptSource(TranscriptSource):
    """Fonte silenciosa usada em modo --no-audio ou backend 'idle' para inspecao de UI."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TranscriptSegment | None] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    async def stream(self) -> AsyncIterator[TranscriptSegment]:
        self._loop = asyncio.get_running_loop()
        if self._closed:
            return
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-pilot",
        description="Deteccao deterministica de referencias biblicas em tempo real para Holyrics.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Caminho para config.yaml (padrao: ./config.yaml).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="Caminho para catalog.json dos 66 livros.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Lista dispositivos de entrada de audio WASAPI disponiveis no Windows e encerra.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Executa verificacao rapida de prontidao (config, catalogo, Holyrics, audio e STT).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Sobrescreve audio.device_name do config.yaml.",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="Seleciona dispositivo de entrada pelo indice exibido em --list-devices.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Usa NullProjectionAdapter (nao exige Holyrics aberto nem token configurado).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Inicia com IdleTranscriptSource sem abrir placa de som nem carregar Whisper.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Sobrescreve web.host do config.yaml.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Sobrescreve web.port do config.yaml.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Abre automaticamente a interface do operador no navegador padrao.",
    )
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="Inicia no modo desktop plug-and-play com bandeja do sistema e configuracao pela UI.",
    )
    return parser


def print_wasapi_input_devices() -> int:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        sys.stderr.write(
            f"Biblioteca de audio 'sounddevice'/PortAudio indisponivel ({exc}). "
            'Instale no Windows com: pip install -e ".[windows-stt]"\n'
        )
        return 1

    hostapis: list[dict[str, Any]] = list(sd.query_hostapis())
    devices: list[dict[str, Any]] = list(sd.query_devices())

    sys.stdout.write("Dispositivos de entrada detectados (priorize Windows WASAPI):\n")
    found = False
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        api_idx = int(dev.get("hostapi", 0))
        api_name = "?"
        if api_idx < len(hostapis):
            api_name = str(hostapis[api_idx].get("name", "Unknown"))
        default_sr = int(float(dev.get("default_samplerate", 0)))
        name = str(dev.get("name", ""))
        sys.stdout.write(
            f"  [{idx:02d}] {name} | API: {api_name} | Canais: {max_in} "
            f"| SR padrao: {default_sr} Hz\n"
        )
        found = True

    if not found:
        sys.stdout.write("  Nenhum dispositivo de entrada encontrado.\n")
        return 1
    return 0


def build_transcript_source(
    cfg: AppConfig,
    *,
    force_no_audio: bool,
    device_index: int | None = None,
) -> TranscriptSource:
    if force_no_audio or cfg.audio.backend == "idle":
        logger.info("Modo sem captura de audio ativo (IdleTranscriptSource).")
        return IdleTranscriptSource()

    from src.infrastructure.stt.faster_whisper_source import FasterWhisperTranscriptSource

    return FasterWhisperTranscriptSource.from_configs(
        audio_cfg=cfg.to_wasapi_config(device_index=device_index),
        vad_cfg=cfg.to_vad_config(),
        stt_cfg=cfg.to_faster_whisper_config(),
    )


async def _probe_projection_health(projection: ProjectionPort) -> bool:
    try:
        return await projection.health_check()
    finally:
        aclose = getattr(projection, "aclose", None)
        if callable(aclose):
            res = aclose()
            if inspect.isawaitable(res):
                await res


def run_preflight_check(
    cfg: AppConfig,
    *,
    catalog_path: Path,
    dry_run: bool,
    no_audio: bool,
    device_index: int | None,
) -> int:
    """Valida catalogo, conexao Holyrics, captura de audio e dependencias STT antes do culto."""
    failed = False

    if not catalog_path.exists():
        sys.stdout.write(f"[ERRO] Catalogo biblico nao encontrado em '{catalog_path}'.\n")
        return 1

    catalog = BibleCatalog.from_json_file(catalog_path)
    sys.stdout.write(f"[OK] Catalogo carregado: {len(catalog.books)} livros.\n")

    registry = create_default_projection_registry()
    proj_dict = cfg.projection_section_dict()
    if dry_run:
        proj_dict["active_adapter"] = "null"

    try:
        adapter_name, projection = registry.create_from_projection_section(proj_dict)
    except ProjectionRegistryError as exc:
        sys.stdout.write(f"[ERRO] Configuracao de projecao invalida: {exc}\n")
        return 1

    online = asyncio.run(_probe_projection_health(projection))
    if online:
        sys.stdout.write(f"[OK] Projecao '{adapter_name}' acessivel.\n")
    else:
        sys.stdout.write(
            f"[ERRO] Projecao '{adapter_name}' inacessivel ou token recusado "
            "(verifique Holyrics API Server, host/porta e token).\n"
        )
        failed = True

    if no_audio or cfg.audio.backend == "idle":
        sys.stdout.write("[OK] Modo sem audio (--no-audio / backend=idle).\n")
        return 1 if failed else 0

    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        sys.stdout.write(f"[ERRO] sounddevice/PortAudio indisponivel: {exc}\n")
        failed = True
    else:
        try:
            idx, dev_name, api_name, max_ch = resolve_wasapi_input_device(
                sd,
                cfg.audio.device_name,
                preferred_index=device_index,
            )
            req_ch = max(cfg.audio.channels)
            if req_ch > max_ch:
                sys.stdout.write(
                    f"[ERRO] Dispositivo [{idx:02d}] '{dev_name}' tem {max_ch} canais, "
                    f"mas config exige canal {req_ch}.\n"
                )
                failed = True
            else:
                sys.stdout.write(
                    f"[OK] Audio [{idx:02d}] '{dev_name}' ({api_name}, {max_ch} canais).\n"
                )
        except AudioCaptureError as exc:
            sys.stdout.write(f"[ERRO] Audio: {exc}\n")
            failed = True

    for pkg in ("silero_vad", "faster_whisper"):
        try:
            __import__(pkg)
            sys.stdout.write(f"[OK] Modulo STT/VAD disponivel: {pkg}.\n")
        except ImportError as exc:
            sys.stdout.write(f"[ERRO] Modulo '{pkg}' ausente: {exc}\n")
            failed = True

    try:
        import torch

        cuda_info = "CUDA disponivel" if torch.cuda.is_available() else "CPU (CUDA indisponivel)"
        sys.stdout.write(f"[OK] PyTorch carregado ({cuda_info}).\n")
    except ImportError as exc:
        sys.stdout.write(f"[ERRO] Modulo 'torch' ausente: {exc}\n")
        failed = True

    return 1 if failed else 0


def cli_main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    install_holyrics_log_redaction_filter()
    args = build_arg_parser().parse_args(argv)

    if args.list_devices:
        return print_wasapi_input_devices()

    if args.desktop or (is_frozen_exe() and not args.check and not args.dry_run):
        from src.desktop_tray import desktop_main

        desktop_argv: list[str] = []
        if args.config != DEFAULT_CONFIG_PATH:
            desktop_argv.extend(["--config", str(args.config)])
        if args.catalog != DEFAULT_CATALOG_PATH:
            desktop_argv.extend(["--catalog", str(args.catalog)])
        if args.host is not None:
            desktop_argv.extend(["--host", args.host])
        if args.port is not None:
            desktop_argv.extend(["--port", str(args.port)])
        if args.dry_run:
            desktop_argv.append("--dry-run")
        if args.no_audio:
            desktop_argv.append("--no-audio")
        return desktop_main(desktop_argv)

    if args.dry_run and not args.config.exists():
        cfg = AppConfig()
        logger.info("Usando configuracao padrao em memoria (--dry-run sem config.yaml).")
    else:
        try:
            cfg = load_app_config(args.config)
        except ConfigError as exc:
            logger.error("%s", exc)
            return 2

    if args.device is not None:
        cfg.audio.device_name = args.device

    if args.check:
        return run_preflight_check(
            cfg,
            catalog_path=args.catalog,
            dry_run=args.dry_run,
            no_audio=args.no_audio,
            device_index=args.device_index,
        )

    if not args.catalog.exists():
        logger.error("Catalogo biblico nao encontrado em '%s'.", args.catalog)
        return 2

    catalog = BibleCatalog.from_json_file(args.catalog)
    parser = TranscriptParser(catalog)

    registry = create_default_projection_registry()
    proj_dict = cfg.projection_section_dict()
    if args.dry_run:
        proj_dict["active_adapter"] = "null"

    try:
        adapter_name, projection = registry.create_from_projection_section(proj_dict)
    except ProjectionRegistryError as exc:
        logger.error("Falha ao configurar camada de projecao: %s", exc)
        return 2

    def _source_factory(current_cfg: AppConfig) -> TranscriptSource:
        return build_transcript_source(
            current_cfg,
            force_no_audio=args.no_audio,
            device_index=args.device_index,
        )

    transcript_source = _source_factory(cfg)
    orchestrator = SessionOrchestrator(
        catalog=catalog,
        parser=parser,
        projection=projection,
        cooldown_seconds=cfg.session.cooldown_seconds,
        ignore_commands_when_idle=cfg.session.ignore_commands_when_idle,
        require_operator_confirm_for_commands=cfg.session.require_operator_confirm_for_commands,
    )

    host = args.host or cfg.web.host
    port = args.port or cfg.web.port
    app = create_app(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=transcript_source,
        projection=projection,
        adapter_name=adapter_name,
        health_poll_seconds=cfg.web.health_poll_seconds,
        app_config=cfg,
        config_path=args.config if args.config.exists() else None,
        transcript_source_factory=_source_factory,
    )

    url = f"http://{host}:{port}"
    logger.info("Interface do operador disponivel em %s (adapter=%s)", url, adapter_name)

    if args.open_browser or cfg.web.open_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()

    run_local_server(app, host=host, port=port)
    return 0


def run() -> None:
    raise SystemExit(cli_main())


if __name__ == "__main__":
    run()
