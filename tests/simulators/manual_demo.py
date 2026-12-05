# tests/simulators/manual_demo.py
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
import webbrowser
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from src.domain.bible.catalog import BibleCatalog
from src.domain.parser.state_machine import TranscriptParser
from src.infrastructure.projection.holyrics_adapter import (
    HolyricsAdapter,
    install_holyrics_log_redaction_filter,
)
from src.interface.web.server import create_app, run_local_server
from src.usecase.session.queue_manager import SessionOrchestrator
from tests.simulators.fake_transcript_source import (
    FakeTranscriptSource,
    SermonFixtureEntry,
    load_sermon_fixture,
)
from tests.simulators.holyrics_mock_server import HolyricsMockServer

logger = logging.getLogger(__name__)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEMO_HOLYRICS_TOKEN = "voxcue-local-demo-token"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = REPO_ROOT / "src" / "domain" / "bible" / "catalog.json"
DEFAULT_FIXTURE_PATH = REPO_ROOT / "tests" / "e2e" / "fixtures" / "sermon_transcripts.json"


def validate_loopback_host(host: str) -> str:
    cleaned = host.strip()
    if cleaned not in LOOPBACK_HOSTS:
        allowed = ", ".join(sorted(LOOPBACK_HOSTS))
        raise ValueError(f"Host '{host}' recusado: o modo demo aceita apenas loopback ({allowed}).")
    return cleaned


@dataclass(slots=True)
class DemoContext:
    entries: list[SermonFixtureEntry]
    fake_source: FakeTranscriptSource
    mock_server: HolyricsMockServer
    adapter: HolyricsAdapter
    orchestrator: SessionOrchestrator
    cursor: int = 0
    advance_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def close(self) -> None:
        self.mock_server.stop()


def _build_demo_page_html(total_segments: int) -> str:
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="icon" href="data:," />
  <title>Voxcue · Demonstração Local Controlada</title>
  <style>
    :root {{
      --bg: #080c14;
      --panel: #101724;
      --panel-alt: #162033;
      --border: #27344d;
      --text: #eef2f8;
      --muted: #93a3bf;
      --accent: #3b82f6;
      --ok: #10b981;
      --font-sans: "Segoe UI", system-ui, -apple-system, sans-serif;
      --font-mono: "Cascadia Code", "Consolas", monospace;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .demo-bar {{
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 10px 16px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex-shrink: 0;
    }}
    .demo-top {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .demo-title {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 0.96rem;
    }}
    .demo-badge {{
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.14);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.4);
    }}
    .demo-controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .demo-counter {{
      font-family: var(--font-mono);
      font-size: 0.84rem;
      color: var(--muted);
      padding: 4px 9px;
      border-radius: 6px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
    }}
    button {{
      font-family: inherit;
      font-size: 0.84rem;
      color: var(--text);
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 12px;
      cursor: pointer;
    }}
    button:hover:not(:disabled) {{ background: #22304a; border-color: #3d5278; }}
    button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    .btn-next {{
      background: var(--accent);
      border-color: #2563eb;
      color: #fff;
      font-weight: 600;
    }}
    .btn-next:hover:not(:disabled) {{ background: #2563eb; }}
    .demo-meta {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 8px;
      font-size: 0.82rem;
      color: var(--muted);
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 10px;
    }}
    .demo-phase {{
      font-family: var(--font-mono);
      color: #93c5fd;
      font-weight: 600;
    }}
    .demo-text {{ color: var(--text); font-weight: 500; }}
    .mock-drawer {{
      display: none;
      background: #0b111d;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 10px;
      font-family: var(--font-mono);
      font-size: 0.76rem;
      max-height: 150px;
      overflow: auto;
      white-space: pre-wrap;
      color: #cbd5e1;
    }}
    .mock-drawer.open {{ display: block; }}
    #operator-frame {{
      flex: 1;
      width: 100%;
      border: none;
      background: #0b0f17;
      min-height: 0;
    }}
    @media (max-width: 720px) {{
      body {{ height: auto; min-height: 100vh; overflow: auto; }}
      #operator-frame {{ min-height: 78vh; }}
    }}
  </style>
</head>
<body>
  <section class="demo-bar" aria-label="Controles da Demonstração Local">
    <div class="demo-top">
      <div class="demo-title">
        <span>Voxcue · Ensaio Local Controlado</span>
        <span class="demo-badge">Loopback · HolyricsMock</span>
      </div>
      <div class="demo-controls">
        <span id="demo-counter" class="demo-counter">0 / {total_segments}</span>
        <button type="button" id="btn-demo-next" class="btn-next">Próximo Segmento</button>
        <button type="button" id="btn-demo-mock">Mock Holyrics</button>
      </div>
    </div>
    <div class="demo-meta">
      <span id="demo-phase" class="demo-phase">aguardando</span>
      <span id="demo-text" class="demo-text">
        Clique em "Próximo Segmento" para injetar a primeira fala.
      </span>
      <span id="demo-note"></span>
    </div>
    <pre id="mock-drawer" class="mock-drawer" aria-live="polite"></pre>
  </section>

  <iframe id="operator-frame" src="/" title="Interface do Operador Voice Pilot"></iframe>

  <script>
    (() => {{
      const counterEl = document.getElementById("demo-counter");
      const phaseEl = document.getElementById("demo-phase");
      const textEl = document.getElementById("demo-text");
      const noteEl = document.getElementById("demo-note");
      const nextBtn = document.getElementById("btn-demo-next");
      const mockBtn = document.getElementById("btn-demo-mock");
      const mockDrawer = document.getElementById("mock-drawer");

      async function refreshStatus() {{
        const resp = await fetch("/demo/status");
        if (!resp.ok) return;
        const st = await resp.json();
        counterEl.textContent = `${{st.index}} / ${{st.total}}`;
        if (st.done) {{
          nextBtn.disabled = true;
          nextBtn.textContent = "Sequência Concluída";
        }}
      }}

      async function refreshMock() {{
        const resp = await fetch("/demo/mock");
        if (!resp.ok) return;
        const data = await resp.json();
        mockDrawer.textContent = JSON.stringify(data, null, 2);
      }}

      nextBtn.addEventListener("click", async () => {{
        nextBtn.disabled = true;
        try {{
          const resp = await fetch("/demo/next", {{ method: "POST" }});
          const data = await resp.json();
          counterEl.textContent = `${{data.index}} / ${{data.total}}`;
          if (data.done) {{
            phaseEl.textContent = "concluido";
            textEl.textContent = "Todos os segmentos foram enviados.";
            noteEl.textContent = data.note || "";
            nextBtn.textContent = "Sequência Concluída";
            return;
          }}
          phaseEl.textContent = `[${{data.segment_id}}] ${{data.phase}}`;
          textEl.textContent = data.text;
          noteEl.textContent = data.note ? `— ${{data.note}}` : "";
          nextBtn.disabled = data.remaining <= 0;
          if (data.remaining <= 0) {{
            nextBtn.textContent = "Sequência Concluída";
          }}
          if (mockDrawer.classList.contains("open")) {{
            await refreshMock();
          }}
        }} finally {{
          if (nextBtn.textContent !== "Sequência Concluída") {{
            nextBtn.disabled = false;
          }}
        }}
      }});

      mockBtn.addEventListener("click", async () => {{
        mockDrawer.classList.toggle("open");
        if (mockDrawer.classList.contains("open")) {{
          await refreshMock();
        }}
      }});

      refreshStatus();
    }})();
  </script>
</body>
</html>
"""


def create_demo_app(
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    health_poll_seconds: float = 5.0,
) -> tuple[FastAPI, DemoContext]:
    """Cria a aplicacao FastAPI real acoplada a FakeTranscriptSource e HolyricsMockServer."""
    install_holyrics_log_redaction_filter(DEMO_HOLYRICS_TOKEN)
    catalog = BibleCatalog.from_json_file(catalog_path)
    parser = TranscriptParser(catalog)
    entries = load_sermon_fixture(fixture_path)
    fake_source = FakeTranscriptSource()

    mock_server = HolyricsMockServer(
        expected_token=DEMO_HOLYRICS_TOKEN,
        host="127.0.0.1",
        port=0,
    )
    mock_server.start()

    try:
        adapter = HolyricsAdapter(
            host=mock_server.host,
            port=mock_server.port,
            token=DEMO_HOLYRICS_TOKEN,
            timeout_seconds=2.0,
        )
        orchestrator = SessionOrchestrator(
            catalog=catalog,
            parser=parser,
            projection=adapter,
            cooldown_seconds=45.0,
            ignore_commands_when_idle=True,
            require_operator_confirm_for_commands=True,
        )
        app = create_app(
            catalog=catalog,
            orchestrator=orchestrator,
            transcript_source=fake_source,
            projection=adapter,
            adapter_name="holyrics",
            health_poll_seconds=health_poll_seconds,
        )
    except Exception:
        mock_server.stop()
        raise

    ctx = DemoContext(
        entries=entries,
        fake_source=fake_source,
        mock_server=mock_server,
        adapter=adapter,
        orchestrator=orchestrator,
    )

    inner_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def demo_lifespan(target_app: FastAPI) -> AsyncIterator[None]:
        try:
            async with inner_lifespan(target_app):
                yield
        finally:
            mock_server.stop()

    app.router.lifespan_context = demo_lifespan

    demo_html = _build_demo_page_html(len(entries))

    @app.get("/demo", include_in_schema=False)
    async def serve_demo_shell() -> HTMLResponse:
        return HTMLResponse(content=demo_html)

    @app.get("/demo/status", include_in_schema=False)
    async def get_demo_status() -> dict[str, Any]:
        total = len(ctx.entries)
        return {
            "index": ctx.cursor,
            "total": total,
            "remaining": max(0, total - ctx.cursor),
            "done": ctx.cursor >= total,
            "mock_host": ctx.mock_server.host,
            "mock_port": ctx.mock_server.port,
            "fixture_segments": total,
        }

    @app.post("/demo/next", include_in_schema=False)
    async def push_next_demo_segment() -> dict[str, Any]:
        async with ctx.advance_lock:
            total = len(ctx.entries)
            if ctx.cursor >= total:
                return {
                    "done": True,
                    "index": total,
                    "total": total,
                    "remaining": 0,
                    "segment_id": None,
                    "text": None,
                    "phase": None,
                    "note": "Sequencia concluida. Reinicie o servidor para recomecar.",
                    "is_final": None,
                    "confidence": None,
                    "timestamp": None,
                }

            entry = ctx.entries[ctx.cursor]
            await ctx.fake_source.push_and_wait(entry.segment)
            ctx.cursor += 1
            return {
                "done": False,
                "index": ctx.cursor,
                "total": total,
                "remaining": total - ctx.cursor,
                "segment_id": entry.segment.segment_id,
                "text": entry.segment.text,
                "phase": entry.phase,
                "note": entry.note,
                "is_final": entry.segment.is_final,
                "confidence": entry.segment.confidence,
                "timestamp": entry.segment.timestamp,
            }

    @app.get("/demo/mock", include_in_schema=False)
    async def inspect_demo_mock() -> dict[str, Any]:
        calls = ctx.mock_server.get_calls()
        return {
            "is_displaying": ctx.mock_server.is_displaying,
            "displayed_verse_ids": ctx.mock_server.displayed_verse_ids,
            "current_slide_index": ctx.mock_server.current_slide_index,
            "call_count": len(calls),
            "calls": [
                {
                    "action": c.action,
                    "status_code": c.status_code,
                    "payload": c.payload,
                    "received_at": c.received_at,
                }
                for c in calls
            ],
        }

    return app, ctx


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manual-demo",
        description="Demonstracao local controlada do Voxcue em loopback com HolyricsMockServer.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host loopback (127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Porta HTTP local (padrao: 8765).")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--open-browser", action="store_true")
    return parser


def cli_main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    try:
        host = validate_loopback_host(args.host)
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    app, ctx = create_demo_app(
        catalog_path=args.catalog,
        fixture_path=args.fixture,
    )
    demo_url = f"http://{host}:{args.port}/demo"
    logger.info(
        "Demo local Voxcue disponivel em %s (HolyricsMockServer em %s:%d)",
        demo_url,
        ctx.mock_server.host,
        ctx.mock_server.port,
    )
    if args.open_browser:
        threading.Timer(0.8, webbrowser.open, args=(demo_url,)).start()

    try:
        run_local_server(app, host=host, port=args.port)
    finally:
        ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
