"""Data structures and discovery helpers for audio sources."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import os
from pathlib import Path
import re
import stat
from typing import Final, Optional

from ..config import SUPPORTED_AUDIO_EXTENSIONS

_WIN_NONEXISTENT_ERRORS: Final[frozenset[int]] = frozenset({2, 3, 21, 53, 67, 123})
_REPARSE_TAG_NAME_SURROGATE: Final[int] = 0x20000000
_FILE_ATTRIBUTE_REPARSE_POINT: Final[int] = 0x400


def is_symlink_or_reparse(path: Path) -> bool:
    """Return True if path is a symbolic link or Windows name-surrogate reparse point.

    Inspects os.lstat(path) directly so NTFS directory junctions (0xA0000003) and
    symlinks (0xA000000C) are detected consistently across Python 3.11-3.14 while
    non-surrogate reparse points (such as OneDrive 0x9000001A, NTFS Dedup
    0x80000013, and WOF 0x80000017) are permitted.
    """
    try:
        st = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return False
        if getattr(exc, "winerror", None) in _WIN_NONEXISTENT_ERRORS:
            return False
        return True

    if stat.S_ISLNK(st.st_mode):
        return True

    reparse_tag = getattr(st, "st_reparse_tag", 0) or 0
    if reparse_tag:
        return bool(reparse_tag & _REPARSE_TAG_NAME_SURROGATE)

    file_attrs = getattr(st, "st_file_attributes", 0) or 0
    if file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        return True

    return False


def _has_symlink_between(base: Path, target: Path) -> bool:
    current = target
    while True:
        if is_symlink_or_reparse(current):
            return True
        if current == base or current.parent == current:
            break
        current = current.parent
    return False


@dataclass(frozen=True)
class AudioFile:
    """Represents a discovered audio recording."""

    path: Path
    filename: str
    size_bytes: int
    last_modified_iso: str
    sha256: str
    recording_start_iso: Optional[str] = None

    @classmethod
    def from_path(cls, path: Path) -> AudioFile:
        """Inspect a file path on disk and compute its hash and metadata."""
        if is_symlink_or_reparse(path):
            raise ValueError(f"Refusing symlink or junction audio file: {path}")
        resolved = path.resolve()
        if resolved.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio file extension: {resolved.suffix}")
        stat = resolved.stat()
        sha256 = compute_file_sha256(resolved)
        mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        rec_start = parse_recording_timestamp(resolved.name)
        # Hardware recorder filenames encode local wall-clock time without a timezone offset.
        rec_start_iso = rec_start.isoformat() if rec_start else None

        return cls(
            path=resolved,
            filename=resolved.name,
            size_bytes=stat.st_size,
            last_modified_iso=mtime,
            sha256=sha256,
            recording_start_iso=rec_start_iso,
        )


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hash of a file in 64KB chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def parse_recording_timestamp(filename: str) -> Optional[datetime]:
    """Parse start timestamp from common hardware recording formats.

    Supports:
    - KT5000 / Olympus style: VRyy_mm_dd-hh_mm_ss.WAV or Ryy_mm_dd-hh_mm_ss.WAV
    - Dash/underscore style: 2026-09-24_10-15-30.wav or 20260924_101530.wav
    """
    # Hardware style: VRmm_dd_yy-hh_mm_ss.WAV, Vmm_dd_yy-hh_mm_ss.WAV, Rmm_dd_yy-hh_mm_ss.WAV
    m = re.match(
        r"^(?:VR|[VR])(\d{2})_(\d{2})_(\d{2})-(\d{2})_(\d{2})_(\d{2})\.[a-zA-Z0-9]+$",
        filename,
    )
    if m:
        p1, p2, p3, hour, minute, second = (int(x) for x in m.groups())
        # If p1 > 12, it must be YY_MM_DD; otherwise default to KT5000 standard MM_DD_YY
        if p1 > 12:
            year, month, day = 2000 + p1, p2, p3
        else:
            month, day, year = p1, p2, 2000 + p3
        try:
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            return None

    # Full year style: 20260924_101530 or 2026-09-24_10-15-30
    m2 = re.match(
        r"^(\d{4})[-_]?(\d{2})[-_]?(\d{2})[-_T](\d{2})[-_]?(\d{2})[-_]?(\d{2})",
        filename,
    )
    if m2:
        year, month, day, hour, minute, second = (int(x) for x in m2.groups())
        try:
            return datetime(year, month, day, hour, minute, second)
        except ValueError:
            return None

    return None


def scan_audio_directory(
    directory: Path,
    recursive: bool = False,
) -> list[Path]:
    """Scan a directory for supported audio recordings, refusing symlinks and escapes."""
    if is_symlink_or_reparse(directory) or not directory.is_dir():
        return []

    base_resolved = directory.resolve()
    results: list[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames if not is_symlink_or_reparse(current_dir / d)
            )
            for fname in sorted(filenames):
                item = current_dir / fname
                if _has_symlink_between(directory, item):
                    continue
                try:
                    if not item.is_file() or item.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                        continue
                    resolved = item.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(base_resolved):
                    continue
                if resolved.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                    continue
                results.append(resolved)
    else:
        for item in sorted(directory.iterdir(), key=lambda p: p.name):
            if is_symlink_or_reparse(item):
                continue
            try:
                if not item.is_file() or item.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                    continue
                resolved = item.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(base_resolved):
                continue
            if resolved.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                continue
            results.append(resolved)

    return sorted(results, key=lambda p: (p.name, str(p)))
