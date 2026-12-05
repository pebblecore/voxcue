# src/runtime_paths.py
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen_exe() -> bool:
    """Retorna True quando executado como executavel congelado (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Diretorio raiz dos recursos empacotados (MEIPASS no .exe ou raiz do repositorio)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen_exe() and isinstance(meipass, str) and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def get_catalog_path() -> Path:
    bundled = get_bundle_root() / "src" / "domain" / "bible" / "catalog.json"
    if bundled.exists():
        return bundled
    return Path(__file__).resolve().parent / "domain" / "bible" / "catalog.json"


def get_static_dir() -> Path:
    bundled = get_bundle_root() / "src" / "interface" / "web" / "static"
    if bundled.exists():
        return bundled
    return Path(__file__).resolve().parent / "interface" / "web" / "static"


def get_user_data_dir() -> Path:
    """Diretorio gravavel de dados do usuario (%LOCALAPPDATA%\\voxcue no Windows)."""
    override = os.getenv("VOXCUE_DATA_DIR", "").strip()
    if override:
        return Path(override)

    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if os.name == "nt" or local_app_data:
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / "voxcue"

    return Path.home() / ".local" / "share" / "voxcue"


def get_default_models_dir() -> Path:
    """Cache externo de modelos Whisper (%LOCALAPPDATA%\\voxcue\\models no Windows)."""
    return get_user_data_dir() / "models"


def get_default_user_config_path() -> Path:
    return get_user_data_dir() / "config.yaml"


def get_default_log_path() -> Path:
    return get_user_data_dir() / "logs" / "voxcue.log"
