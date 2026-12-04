"""Content-addressable deduplication and archive packaging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Optional, Sequence

from .ingest.sources import (
    AudioFile,
    _has_symlink_between,
    compute_file_sha256,
    is_symlink_or_reparse,
)
from .transcribe._runtime import check_json_depth

DEFAULT_MAX_FILES = 150
DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024
MAX_MANIFEST_BYTES = 1_048_576


@dataclass
class IngestReceipt:
    """Receipt summarizing an archive ingestion pass."""

    status: str
    archive_root: str
    ingest_dir: Optional[str]
    total_scanned: int
    already_archived: int
    new_archived: int
    new_bytes: int
    manifest_path: Optional[str]
    device_ejected: bool = False
    source_mutated: bool = False


class Archiver:
    """Manages content-addressable audio archiving and deduplication."""

    def __init__(self, archive_root: Path) -> None:
        if is_symlink_or_reparse(archive_root):
            raise ValueError(f"Refusing symlinked archive_root: {archive_root}")
        self.archive_root = archive_root.resolve()

    def get_known_hashes(self) -> set[str]:
        """Collect all existing SHA-256 hashes from previously archived manifests."""
        known: set[str] = set()
        if is_symlink_or_reparse(self.archive_root) or not self.archive_root.is_dir():
            return known

        for dirpath, dirnames, filenames in os.walk(self.archive_root, followlinks=False):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames if not is_symlink_or_reparse(current_dir / d)
            )
            if "manifest.json" not in filenames:
                continue
            manifest_path = current_dir / "manifest.json"
            try:
                if _has_symlink_between(self.archive_root, manifest_path):
                    continue
                resolved = manifest_path.resolve()
                if not resolved.is_relative_to(self.archive_root):
                    continue
                if resolved.stat().st_size > MAX_MANIFEST_BYTES:
                    continue
                raw_text = resolved.read_text(encoding="utf-8")
                check_json_depth(raw_text)
                data = json.loads(raw_text)
                if not isinstance(data, dict):
                    continue
                for rec in data.get("recordings", []) or []:
                    if not isinstance(rec, dict):
                        continue
                    sha = rec.get("sha256")
                    if isinstance(sha, str) and sha:
                        known.add(sha.upper())
            except Exception:
                continue

        return known

    def archive(
        self,
        files: Sequence[AudioFile],
        slug: str = "creative-sketchpad",
        what_if: bool = False,
        *,
        max_files: int = DEFAULT_MAX_FILES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> IngestReceipt:
        """Deduplicate and archive a collection of audio files."""
        if max_files <= 0 or max_bytes <= 0:
            raise ValueError("max_files and max_bytes must be positive")
        known = self.get_known_hashes()
        new_files = [f for f in files if f.sha256.upper() not in known]

        if not new_files:
            return IngestReceipt(
                status="no-new-recordings",
                archive_root=str(self.archive_root),
                ingest_dir=None,
                total_scanned=len(files),
                already_archived=len(files),
                new_archived=0,
                new_bytes=0,
                manifest_path=None,
            )

        if len(new_files) > max_files:
            raise ValueError(
                f"Batch file count ({len(new_files)}) exceeds --max-files limit ({max_files})"
            )
        planned_bytes = sum(f.size_bytes for f in new_files)
        if planned_bytes > max_bytes:
            raise ValueError(
                f"Batch byte size ({planned_bytes}) exceeds --max-bytes limit ({max_bytes})"
            )

        now = datetime.now(timezone.utc)
        safe_slug = "".join(c if c.isalnum() else "-" for c in slug.lower()).strip("-") or "ingest"
        date_dir = self.archive_root / now.strftime("%Y") / now.strftime("%m") / now.strftime("%d")
        if _has_symlink_between(self.archive_root, date_dir):
            raise ValueError(f"Refusing symlink or junction in archive date path: {date_dir}")

        ingest_dir = date_dir / safe_slug

        counter = 1
        while ingest_dir.exists() or is_symlink_or_reparse(ingest_dir):
            counter += 1
            ingest_dir = date_dir / f"{safe_slug}-{counter:02d}"

        if what_if:
            return IngestReceipt(
                status="dry-run",
                archive_root=str(self.archive_root),
                ingest_dir=str(ingest_dir),
                total_scanned=len(files),
                already_archived=len(files) - len(new_files),
                new_archived=len(new_files),
                new_bytes=planned_bytes,
                manifest_path=None,
            )

        raw_dir = ingest_dir / "raw"
        if _has_symlink_between(self.archive_root, raw_dir):
            raise ValueError(f"Refusing symlink or junction in archive destination path: {raw_dir}")

        raw_dir.mkdir(parents=True, exist_ok=True)

        if _has_symlink_between(self.archive_root, raw_dir):
            raise ValueError(f"Refusing symlink or junction created in archive path: {raw_dir}")
        resolved_raw_dir = raw_dir.resolve()
        resolved_ingest_dir = ingest_dir.resolve()
        if not resolved_raw_dir.is_relative_to(self.archive_root) or not resolved_ingest_dir.is_relative_to(
            self.archive_root
        ):
            raise ValueError(f"Refusing archive destination escaping archive_root: {raw_dir}")

        manifest_recordings: list[dict] = []
        checksum_lines: list[str] = []
        total_bytes = 0
        used_names: set[str] = set()
        manifest_path = ingest_dir / "manifest.json"
        sums_path = ingest_dir / "SHA256SUMS.txt"

        try:
            for audio in new_files:
                if is_symlink_or_reparse(audio.path):
                    raise ValueError(f"Refusing symlinked source audio: {audio.path}")
                safe_base_name = Path(audio.filename).name
                if not safe_base_name or safe_base_name in {".", ".."} or "/" in safe_base_name or "\\" in safe_base_name or ":" in safe_base_name:
                    raise ValueError(f"Unsafe audio filename: {audio.filename!r}")
                dest_name = safe_base_name
                if dest_name in used_names:
                    stem = Path(safe_base_name).stem
                    suffix = Path(safe_base_name).suffix
                    short_hash = audio.sha256[:8].lower()
                    dest_name = f"{stem}-{short_hash}{suffix}"
                    dup_counter = 1
                    while dest_name in used_names:
                        dup_counter += 1
                        dest_name = f"{stem}-{short_hash}-{dup_counter}{suffix}"
                used_names.add(dest_name)

                dest_file = raw_dir / dest_name
                if (
                    _has_symlink_between(self.archive_root, dest_file)
                    or not dest_file.resolve().is_relative_to(self.archive_root)
                    or not dest_file.resolve().is_relative_to(resolved_raw_dir)
                ):
                    raise ValueError(f"Refusing unsafe destination path: {dest_file}")
                shutil.copy2(audio.path, dest_file)
                verified_hash = compute_file_sha256(dest_file)
                if verified_hash != audio.sha256:
                    raise ValueError(
                        f"Integrity check failed copying {audio.filename}: expected {audio.sha256}, got {verified_hash}"
                    )

                total_bytes += audio.size_bytes
                manifest_recordings.append({
                    "filename": audio.filename,
                    "sha256": audio.sha256,
                    "size_bytes": audio.size_bytes,
                    "last_modified": audio.last_modified_iso,
                    "recording_start": audio.recording_start_iso,
                    "relative_path": f"raw/{dest_name}",
                })
                checksum_lines.append(f"{audio.sha256}  raw/{dest_name}")

            manifest = {
                "version": "1.0.0",
                "created_at": now.isoformat(),
                "slug": slug,
                "recordings_count": len(manifest_recordings),
                "total_bytes": total_bytes,
                "recordings": manifest_recordings,
            }

            for out_path in (manifest_path, sums_path):
                if (
                    _has_symlink_between(self.archive_root, out_path)
                    or not out_path.resolve().is_relative_to(self.archive_root)
                ):
                    raise ValueError(f"Refusing unsafe archive metadata path: {out_path}")

            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        except Exception:
            try:
                if (
                    not _has_symlink_between(self.archive_root, ingest_dir)
                    and ingest_dir.resolve().is_relative_to(self.archive_root)
                    and ingest_dir.resolve() != self.archive_root
                ):
                    shutil.rmtree(ingest_dir, ignore_errors=True)
            except OSError:
                pass
            raise

        return IngestReceipt(
            status="archived",
            archive_root=str(self.archive_root),
            ingest_dir=str(ingest_dir),
            total_scanned=len(files),
            already_archived=len(files) - len(new_files),
            new_archived=len(new_files),
            new_bytes=total_bytes,
            manifest_path=str(manifest_path),
            source_mutated=False,
        )
