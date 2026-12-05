# -*- mode: python ; coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

REPO_ROOT = Path(SPECPATH).resolve().parents[1]
ICON_PATH = Path(SPECPATH).resolve() / "voxcue.ico"

datas = [
    (str(REPO_ROOT / "src" / "domain" / "bible" / "catalog.json"), "src/domain/bible"),
    (str(REPO_ROOT / "src" / "interface" / "web" / "static"), "src/interface/web/static"),
]
binaries = []

for pkg in ("silero_vad", "faster_whisper", "_sounddevice_data"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for pkg in ("ctranslate2", "onnxruntime", "_sounddevice_data", "torch"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

hiddenimports = [
    "pystray._win32",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "sounddevice",
    "silero_vad",
    "faster_whisper",
    "ctranslate2",
]
try:
    hiddenimports += collect_submodules("uvicorn.protocols")
except Exception:
    pass

a = Analysis(
    [str(REPO_ROOT / "src" / "desktop_tray.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "mypy", "ruff"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Voxcue",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Voxcue",
)
