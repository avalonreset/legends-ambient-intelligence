"""Configuration and environment defaults for Legends Ambient Intelligence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final, Optional

SUPPORTED_AUDIO_EXTENSIONS: Final[tuple[str, ...]] = (
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
    ".aac",
)


def get_default_archive_root() -> Path:
    """Return the default archive directory, honoring environment variables."""
    env_root = os.environ.get("LEGENDS_AMBIENT_ARCHIVE")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (Path.home() / ".legends-ambient" / "archive").resolve()


def get_default_models_root() -> Path:
    """Return the default local ASR models root directory (un-resolved for symlink checks)."""
    return Path.home() / ".legends-ambient" / "models"


def get_default_whisper_model_dir() -> Optional[Path]:
    """Return the configured whisper.cpp GGML model directory if set."""
    for env_key in ("LEGENDS_AMBIENT_WHISPER_MODEL_DIR", "WHISPER_CPP_MODEL_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def get_default_whisper_cli_model() -> Optional[Path]:
    """Return the configured whisper-cli GGML model file path if set."""
    raw = os.environ.get("LEGENDS_AMBIENT_WHISPER_CLI_MODEL", "").strip()
    if raw:
        return Path(raw).expanduser()
    return None


def get_default_parakeet_onnx_dir() -> Optional[Path]:
    """Return the configured local Parakeet ONNX model directory if set."""
    for env_key in ("LEGENDS_AMBIENT_PARAKEET_ONNX_DIR", "LEGENDS_AMBIENT_MODEL_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser()
    return None


def get_default_device_label() -> str:
    """Return the default USB hardware volume label to probe."""
    return os.environ.get("LEGENDS_AMBIENT_DEVICE_LABEL", "KT5000")


def get_default_model_name() -> str:
    """Return the default ASR model name or identifier."""
    return os.environ.get("LEGENDS_AMBIENT_MODEL", "base")
