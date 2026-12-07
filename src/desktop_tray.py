# src/desktop_tray.py
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from collections.abc import Sequence
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn

from src.config import (
    AppConfig,
    ConfigError,
    load_or_create_plug_and_play_config,
)
from src.domain.bible.catalog import BibleCatalog
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.projection.holyrics_adapter import install_holyrics_log_redaction_filter
from src.infrastructure.projection.registry import (
    ProjectionRegistryError,
    UnconfiguredProjectionAdapter,
    create_default_projection_registry,
)
from src.interface.web.server import create_app
from src.main import IdleTranscriptSource, build_transcript_source
from src.runtime_paths import (
    get_catalog_path,
    get_default_log_path,
    get_default_user_config_path,
    get_static_dir,
    get_user_data_dir,
)
from src.usecase.ports.transcript_source import TranscriptSource
from src.usecase.session.queue_manager import SessionOrchestrator

logger = logging.getLogger(__name__)


def configure_desktop_logging(log_path: Path | None = None) -> None:
    """Configura log em arquivo rotativo seguro para execucao sem console (.exe)."""
    target_log = log_path or get_default_log_path()
    target_log.parent.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            target_log,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    install_holyrics_log_redaction_filter()


def is_voxcue_already_running(host: str, port: int, timeout: float = 0.6) -> bool:
    """Detecta se ja existe uma instancia local ativa do Voxcue nessa porta."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    try:
        resp = httpx.get(f"http://{probe_host}:{port}/api/health", timeout=timeout)
        return resp.status_code == 200
    except (httpx.HTTPError, OSError):
        return False


def find_app_mode_browser() -> str | None:
    """Localiza Edge ou Chrome para abrir o painel como janela nativa dedicada (--app)."""
    if os.name == "nt":
        program_files = [
            os.getenv("PROGRAMFILES", r"C:\Program Files"),
            os.getenv("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.getenv("LOCALAPPDATA", ""),
        ]
        relative_candidates = (
            r"Microsoft\Edge\Application\msedge.exe",
            r"Google\Chrome\Application\chrome.exe",
        )
        for root in program_files:
            if not root:
                continue
            for rel in relative_candidates:
                candidate = Path(root) / rel
                if candidate.exists():
                    return str(candidate)

    for binary in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(binary)
        if resolved:
            return resolved
    return None


def build_app_window_command(url: str, browser_path: str | None = None) -> list[str] | None:
    browser = browser_path if browser_path is not None else find_app_mode_browser()
    if not browser:
        return None
    return [browser, f"--app={url}"]


def open_operator_window(url: str) -> None:
    """Abre o painel do operador em janela estilo aplicativo (ou navegador padrao)."""
    cmd = build_app_window_command(url)
    if cmd is not None:
        try:
            subprocess.Popen(cmd)
            return
        except OSError:
            logger.warning("Falha ao abrir modo --app; usando navegador padrao.", exc_info=True)
    webbrowser.open(url)


def open_data_folder(folder: Path | None = None) -> None:
    target = folder or get_user_data_dir()
    target.mkdir(parents=True, exist_ok=True)
    startfile = getattr(os, "startfile", None)
    if callable(startfile):
        startfile(str(target))
    else:
        webbrowser.open(target.as_uri())


def create_tray_icon_image(size: int = 64) -> Any:
    """Gera o icone do Voxcue para a bandeja do Windows e para o build .ico."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = max(2, size // 16)
    draw.ellipse(
        (pad, pad, size - pad, size - pad),
        fill=(19, 26, 38, 255),
        outline=(59, 130, 246, 255),
        width=max(2, size // 16),
    )
    # Capsula central do microfone em verde esmeralda
    cx = size // 2
    mic_w = max(8, size // 4)
    mic_h = max(14, size // 3)
    top = size // 4
    draw.rounded_rectangle(
        (cx - mic_w // 2, top, cx + mic_w // 2, top + mic_h),
        radius=mic_w // 2,
        fill=(16, 185, 129, 255),
    )
    # Base do microfone
    base_y = top + mic_h + max(3, size // 12)
    draw.line(
        (cx, top + mic_h, cx, base_y),
        fill=(238, 242, 248, 255),
        width=max(2, size // 20),
    )
    draw.line(
        (cx - mic_w // 2, base_y, cx + mic_w // 2, base_y),
        fill=(238, 242, 248, 255),
        width=max(2, size // 20),
    )
    return img


def resolve_desktop_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    local_cwd = Path("config.yaml")
    if local_cwd.exists():
        return local_cwd
    return get_default_user_config_path()


def build_desktop_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxcue-desktop",
        description="Inicia o Voxcue no modo desktop plug-and-play com bandeja do sistema.",
    )
    parser.add_argument("-c", "--config", type=Path, default=None)
    parser.add_argument("--catalog", type=Path, default=get_catalog_path())
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-test-out", type=Path, default=None)
    return parser


async def _probe_bundled_web_app(catalog: BibleCatalog) -> None:
    projection = UnconfiguredProjectionAdapter()
    source = IdleTranscriptSource()
    orchestrator = SessionOrchestrator(catalog, TranscriptParser(catalog), projection)
    app = create_app(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=source,
        projection=projection,
        health_poll_seconds=0.0,
        static_dir=get_static_dir(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1",
        ) as client,
    ):
        for route in ("/", "/api/state", "/api/settings", "/api/audio/devices"):
            resp = await client.get(route)
            if resp.status_code != 200:
                raise RuntimeError(f"Rota {route} retornou HTTP {resp.status_code}")


def run_exe_smoke_test(
    out_path: Path | None = None,
    *,
    check_native_stt: bool = True,
) -> int:
    """Valida empacotamento congelado (.exe): catalogo, UI, API, STT e Silero VAD."""
    try:
        catalog_path = get_catalog_path()
        catalog = BibleCatalog.from_json_file(catalog_path)
        if len(catalog.books) != 66:
            raise RuntimeError(f"Esperados 66 livros no catalogo, obtidos {len(catalog.books)}")

        index_html = get_static_dir() / "index.html"
        if not index_html.exists():
            raise RuntimeError(f"static/index.html ausente em '{index_html}'")

        asyncio.run(_probe_bundled_web_app(catalog))

        if check_native_stt:
            for mod in ("faster_whisper", "ctranslate2", "tokenizers", "huggingface_hub"):
                __import__(mod)
            if os.name == "nt":
                __import__("sounddevice")
                from src.infrastructure.audio.vad import SileroVadScorer

                scorer = SileroVadScorer(prefer_onnx=True)
                prob = scorer.score_frame(np.zeros(512, dtype=np.float32), 16000)
                if not (0.0 <= prob <= 1.0):
                    raise RuntimeError(f"Probabilidade VAD invalida: {prob}")

        msg = "SMOKE_TEST_OK\n"
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(msg, encoding="utf-8")
        if sys.stdout is not None:
            sys.stdout.write(msg)
        return 0
    except Exception:
        err_trace = traceback.format_exc()
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(err_trace, encoding="utf-8")
        if sys.stderr is not None:
            sys.stderr.write(err_trace)
        return 1


def desktop_main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    args = build_desktop_arg_parser().parse_args(argv)
    if args.smoke_test:
        return run_exe_smoke_test(args.smoke_test_out)

    configure_desktop_logging()

    config_path = resolve_desktop_config_path(args.config)
    try:
        cfg = load_or_create_plug_and_play_config(config_path)
    except ConfigError as exc:
        logger.error("Erro na configuracao '%s': %s", config_path, exc)
        return 2

    host = args.host or cfg.web.host
    port = args.port or cfg.web.port
    url = f"http://{host}:{port}"

    if is_voxcue_already_running(host, port):
        logger.info("Voxcue ja esta ativo em %s; abrindo janela do operador.", url)
        if not args.no_browser:
            open_operator_window(url)
        return 0

    catalog = BibleCatalog.from_json_file(args.catalog)
    parser = TranscriptParser(catalog)

    registry = create_default_projection_registry()
    proj_dict = cfg.projection_section_dict()
    if args.dry_run:
        proj_dict["active_adapter"] = "null"

    try:
        adapter_name, projection = registry.create_from_projection_section(
            proj_dict,
            allow_unconfigured_holyrics=True,
        )
    except ProjectionRegistryError as exc:
        logger.error("Falha ao inicializar camada de projecao: %s", exc)
        return 2

    def _source_factory(current_cfg: AppConfig) -> TranscriptSource:
        return build_transcript_source(current_cfg, force_no_audio=args.no_audio)

    transcript_source = _source_factory(cfg)
    orchestrator = SessionOrchestrator(
        catalog=catalog,
        parser=parser,
        projection=projection,
        cooldown_seconds=cfg.session.cooldown_seconds,
        ignore_commands_when_idle=cfg.session.ignore_commands_when_idle,
        require_operator_confirm_for_commands=cfg.session.require_operator_confirm_for_commands,
    )
    app = create_app(
        catalog=catalog,
        orchestrator=orchestrator,
        transcript_source=transcript_source,
        projection=projection,
        adapter_name=adapter_name,
        health_poll_seconds=cfg.web.health_poll_seconds,
        app_config=cfg,
        config_path=config_path,
        transcript_source_factory=_source_factory,
    )

    uv_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        log_config=None,
    )
    server = uvicorn.Server(uv_config)

    server_thread = threading.Thread(
        target=server.run,
        name="voxcue-uvicorn-server",
        daemon=True,
    )
    server_thread.start()

    deadline = time.monotonic() + 8.0
    while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not server_thread.is_alive():
        logger.error("Servidor local Voxcue encerrou inesperadamente na inicializacao.")
        return 1

    logger.info("Voxcue Desktop ativo em %s (config=%s)", url, config_path)
    if not args.no_browser:
        open_operator_window(url)

    try:
        import pystray
    except ImportError:
        logger.info("Pacote 'pystray' ausente; mantendo servidor ativo em primeiro plano.")
        try:
            while server_thread.is_alive():
                server_thread.join(timeout=0.5)
        except KeyboardInterrupt:
            server.should_exit = True
            server_thread.join(timeout=5.0)
        return 0

    def _on_open(icon: Any, item: Any) -> None:
        del icon, item
        open_operator_window(url)

    def _on_open_folder(icon: Any, item: Any) -> None:
        del icon, item
        open_data_folder(config_path.parent)

    def _on_quit(icon: Any, item: Any) -> None:
        del item
        logger.info("Encerrando Voxcue via bandeja do sistema...")
        server.should_exit = True
        icon.stop()

    tray_icon = pystray.Icon(
        "voxcue",
        create_tray_icon_image(64),
        "Voxcue · Projeção Bíblica",
        menu=pystray.Menu(
            pystray.MenuItem("Abrir Painel Voxcue", _on_open, default=True),
            pystray.MenuItem("Abrir Pasta de Configuração e Logs", _on_open_folder),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Encerrar Voxcue", _on_quit),
        ),
    )
    try:
        tray_icon.run()
    finally:
        server.should_exit = True
        server_thread.join(timeout=5.0)

    return 0


def run_desktop() -> None:
    raise SystemExit(desktop_main())


if __name__ == "__main__":
    run_desktop()
