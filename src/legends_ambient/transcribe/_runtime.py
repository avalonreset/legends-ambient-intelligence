"""Shared runtime detection, bounded subprocess, and model-file validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess
import sys
import threading
from typing import Final, Optional, Sequence

from ..ingest.sources import is_symlink_or_reparse

MAX_CLI_STDIO_BYTES: Final[int] = 256 * 1024
MAX_CLI_JSON_BYTES: Final[int] = 25 * 1024 * 1024
MIN_BINARY_MODEL_BYTES: Final[int] = 64

_HTML_ERROR_PREFIXES: Final[tuple[bytes, ...]] = (
    b"<!doctype",
    b"<html",
    b"entry not found",
)


@dataclass(frozen=True)
class BoundedCommandResult:
    """Result of a bounded, non-shell subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def module_available(module_name: str) -> bool:
    """Return True if a Python module can be imported without triggering heavy imports.

    Respects sys.modules entries (including explicit None sentinels used in tests).
    """
    parts = module_name.split(".")
    for idx in range(1, len(parts) + 1):
        prefix = ".".join(parts[:idx])
        if prefix in sys.modules:
            if sys.modules[prefix] is None:
                return False
            if idx == len(parts):
                return True
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def get_distribution_version(dist_name: str) -> Optional[str]:
    """Return the installed package version for dist_name, or None if unavailable."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def validate_safe_arg(value: str, label: str, *, allow_leading_dash: bool = False) -> str:
    """Validate a CLI argument value against empty strings, control chars, and option injection."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {label}: must be a non-empty string.")
    if "\x00" in value or "\r" in value or "\n" in value:
        raise ValueError(f"Unsafe control character in {label}: {value!r}")
    if not allow_leading_dash and value.startswith("-"):
        raise ValueError(f"Invalid {label} starting with '-': {value!r}")
    return value


def validate_model_file(
    path: Path,
    *,
    min_bytes: int = MIN_BINARY_MODEL_BYTES,
    label: str = "model file",
    root_dir: Optional[Path] = None,
) -> Path:
    """Validate a local model file: refuse symlinks, escapes, tiny stubs, and HTML error pages."""
    if is_symlink_or_reparse(path):
        raise ValueError(f"Refusing symlinked {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Local {label} not found: {path}")
    resolved = path.resolve()
    if is_symlink_or_reparse(resolved):
        raise ValueError(f"Refusing symlinked {label}: {resolved}")
    if root_dir is not None:
        resolved_root = root_dir.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Refusing {label} escaping model directory: {path}")
    size = resolved.stat().st_size
    if size < min_bytes:
        raise ValueError(
            f"Invalid {label} (size {size} bytes < minimum {min_bytes} bytes): {resolved.name}"
        )
    with resolved.open("rb") as handle:
        prefix = handle.read(64).lstrip().lower()
    for bad in _HTML_ERROR_PREFIXES:
        if prefix.startswith(bad):
            raise ValueError(f"Invalid {label} (looks like an HTML/error download): {resolved.name}")
    return resolved


def _drain_stream_bounded(stream, max_bytes: int, sink: list[object]) -> None:
    """Read stream to EOF while keeping at most max_bytes in memory."""
    buf = bytearray()
    truncated = False
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            remaining = max_bytes - len(buf)
            if remaining > 0:
                buf.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
            else:
                truncated = True
    finally:
        try:
            stream.close()
        except Exception:
            pass
    sink.append(bytes(buf))
    sink.append(truncated)


def run_bounded_subprocess(
    cmd: Sequence[str],
    *,
    timeout: float,
    max_output_bytes: int = MAX_CLI_STDIO_BYTES,
    env: Optional[dict[str, str]] = None,
) -> BoundedCommandResult:
    """Execute a subprocess with shell=False, strict argv checks, timeout, and bounded stdio."""
    if not cmd:
        raise ValueError("Subprocess command must not be empty.")
    if timeout <= 0:
        raise ValueError(f"Subprocess timeout must be positive, got {timeout!r}.")
    if max_output_bytes <= 0:
        raise ValueError(f"max_output_bytes must be positive, got {max_output_bytes!r}.")

    argv: list[str] = []
    for idx, token in enumerate(cmd):
        argv.append(validate_safe_arg(token, f"argv[{idx}]", allow_leading_dash=True))

    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        env=env,
    )
    stdout_sink: list[object] = []
    stderr_sink: list[object] = []
    t_out = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stdout, max_output_bytes, stdout_sink),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stderr, max_output_bytes, stderr_sink),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        raise

    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)

    out_bytes = stdout_sink[0] if len(stdout_sink) >= 1 and isinstance(stdout_sink[0], bytes) else b""
    out_trunc = bool(stdout_sink[1]) if len(stdout_sink) >= 2 else False
    err_bytes = stderr_sink[0] if len(stderr_sink) >= 1 and isinstance(stderr_sink[0], bytes) else b""
    err_trunc = bool(stderr_sink[1]) if len(stderr_sink) >= 2 else False

    return BoundedCommandResult(
        returncode=returncode,
        stdout=out_bytes.decode("utf-8", errors="replace"),
        stderr=err_bytes.decode("utf-8", errors="replace"),
        stdout_truncated=out_trunc,
        stderr_truncated=err_trunc,
    )
