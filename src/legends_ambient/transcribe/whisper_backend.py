"""Portable local Whisper ASR backend (faster-whisper, whisper-cli, and legacy CLI)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Final, Optional

from ..config import (
    get_default_models_root,
    get_default_whisper_cli_model,
    get_default_whisper_model_dir,
)
from ..ingest.sources import is_symlink_or_reparse
from ._runtime import (
    MAX_CLI_JSON_BYTES,
    MAX_CLI_STDIO_BYTES,
    check_json_depth,
    get_distribution_version,
    module_available,
    resolve_trusted_executable,
    run_bounded_subprocess,
    validate_model_file,
    validate_safe_arg,
)
from .engine import Transcriber, TranscriptionResult, TranscriptSegment, WordTiming

ALLOWED_WHISPER_MODELS: Final[frozenset[str]] = frozenset(
    {
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "turbo",
        "distil-large-v2",
        "distil-large-v3",
        "distil-medium.en",
        "distil-small.en",
    }
)

_GGML_QUANT_SUFFIXES: Final[tuple[str, ...]] = ("", "-q8_0", "-q5_1", "-q5_0")

ALLOWED_WHISPER_GGML_FILENAMES: Final[frozenset[str]] = frozenset(
    f"ggml-{model}{suffix}.bin"
    for model in ALLOWED_WHISPER_MODELS
    for suffix in _GGML_QUANT_SUFFIXES
)

ALLOWED_WHISPER_RUNTIMES: Final[tuple[str, ...]] = (
    "auto",
    "faster_whisper",
    "whisper_cli",
    "whisper_legacy_cli",
)

_WHISPER_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})[,.](\d{3})$")


@dataclass(frozen=True)
class WhisperRuntimeStatus:
    """Detected local Whisper runtimes and readiness details."""

    faster_whisper_installed: bool
    faster_whisper_version: Optional[str]
    whisper_cli_bin: Optional[str]
    whisper_cli_model: Optional[Path]
    whisper_cli_model_error: Optional[str]
    whisper_legacy_bin: Optional[str]

    @property
    def detected_runtimes(self) -> list[str]:
        found: list[str] = []
        if self.faster_whisper_installed:
            found.append("faster_whisper")
        if self.whisper_cli_bin:
            found.append("whisper_cli")
        if self.whisper_legacy_bin:
            found.append("whisper_legacy_cli")
        return found

    @property
    def active_runtime(self) -> Optional[str]:
        found = self.detected_runtimes
        return found[0] if found else None


def _parse_whisper_timestamp(raw: str) -> float:
    """Parse HH:MM:SS,mmm or HH:MM:SS.mmm into seconds."""
    m = _WHISPER_TS_RE.match(raw.strip())
    if not m:
        return 0.0
    hours, minutes, seconds, millis = (int(part) for part in m.groups())
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def resolve_whisper_cli_model(
    model_name: str = "base",
    *,
    model_dir: Optional[Path] = None,
    model_path: Optional[Path] = None,
    allow_custom_model: bool = False,
    any_allowlisted: bool = False,
) -> Optional[Path]:
    """Resolve and validate a local whisper.cpp GGML .bin model file.

    Returns the resolved Path if found, or None if no local model file is configured.
    Raises ValueError on symlinked or untrusted model paths.
    """
    explicit_file: Optional[Path] = model_path
    if explicit_file is None and model_dir is None:
        explicit_file = get_default_whisper_cli_model()
    if explicit_file is not None:
        if is_symlink_or_reparse(explicit_file):
            raise ValueError(f"Refusing symlinked whisper-cli model file: {explicit_file}")
        if explicit_file.suffix.lower() != ".bin":
            raise ValueError(f"whisper-cli model must be a .bin GGML file: {explicit_file}")
        if not allow_custom_model and explicit_file.name not in ALLOWED_WHISPER_GGML_FILENAMES:
            raise ValueError(
                f"Untrusted whisper-cli GGML model filename {explicit_file.name!r}; "
                "pass --allow-custom-model to override."
            )
        return validate_model_file(explicit_file, label="whisper-cli GGML model")

    candidate_names: list[str] = []
    if model_name in ALLOWED_WHISPER_MODELS:
        candidate_names.extend(f"ggml-{model_name}{suffix}.bin" for suffix in _GGML_QUANT_SUFFIXES)
        if any_allowlisted:
            seen = set(candidate_names)
            for fallback_model in sorted(ALLOWED_WHISPER_MODELS):
                for suffix in _GGML_QUANT_SUFFIXES:
                    name = f"ggml-{fallback_model}{suffix}.bin"
                    if name not in seen:
                        candidate_names.append(name)
                        seen.add(name)
    elif allow_custom_model:
        candidate_path = Path(model_name)
        if candidate_path.suffix.lower() == ".bin" and candidate_path.exists():
            return validate_model_file(candidate_path, label="whisper-cli GGML model")
        if (
            candidate_path.name == model_name
            and ".." not in model_name
            and "/" not in model_name
            and "\\" not in model_name
        ):
            if model_name.endswith(".bin"):
                candidate_names.append(model_name)
            else:
                candidate_names.append(f"ggml-{model_name}.bin")

    search_dirs: list[tuple[Path, bool]] = []
    if model_dir is not None:
        search_dirs.append((model_dir, True))
    env_dir = get_default_whisper_model_dir()
    if env_dir is not None:
        search_dirs.append((env_dir, True))
    search_dirs.append((get_default_models_root() / "whisper", False))

    for directory, is_explicit in search_dirs:
        if is_symlink_or_reparse(directory):
            raise ValueError(f"Refusing symlinked whisper-cli model directory: {directory}")
        if not directory.exists():
            if is_explicit and model_dir is not None and directory == model_dir:
                raise FileNotFoundError(f"Configured whisper-cli model directory not found: {directory}")
            continue
        if not directory.is_dir():
            if is_explicit:
                raise ValueError(f"Configured whisper-cli model directory is not a directory: {directory}")
            continue

        resolved_dir = directory.resolve()
        for filename in candidate_names:
            candidate = directory / filename
            if is_symlink_or_reparse(candidate):
                raise ValueError(f"Refusing symlinked whisper-cli model file: {candidate}")
            if candidate.exists():
                return validate_model_file(
                    candidate,
                    label="whisper-cli GGML model",
                    root_dir=resolved_dir,
                )

        if any_allowlisted and allow_custom_model:
            for candidate in sorted(directory.glob("*.bin")):
                if is_symlink_or_reparse(candidate):
                    raise ValueError(f"Refusing symlinked whisper-cli model file: {candidate}")
                if candidate.is_file():
                    return validate_model_file(
                        candidate,
                        label="whisper-cli GGML model",
                        root_dir=resolved_dir,
                    )

    return None


def _find_legacy_whisper_cache_file(model_name: str) -> Optional[Path]:
    """Locate a cached legacy openai-whisper .pt checkpoint under XDG_CACHE_HOME/whisper."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    cache_dir = cache_base / "whisper"
    if is_symlink_or_reparse(cache_dir) or not cache_dir.is_dir():
        return None
    names = [f"{model_name}.pt"]
    if model_name == "large":
        names.append("large-v3.pt")
    elif model_name == "turbo":
        names.append("large-v3-turbo.pt")
    for fname in names:
        cand = cache_dir / fname
        if is_symlink_or_reparse(cand):
            raise ValueError(f"Refusing symlinked legacy whisper cache file: {cand}")
        if cand.is_file():
            return cand
    return None


def detect_whisper_runtimes(
    model_name: str = "base",
    *,
    model_dir: Optional[Path] = None,
    model_path: Optional[Path] = None,
    allow_custom_model: bool = False,
) -> WhisperRuntimeStatus:
    """Probe available local Whisper runtimes without spawning binaries or network calls."""
    fw_installed = module_available("faster_whisper")
    fw_version = get_distribution_version("faster-whisper") if fw_installed else None
    cli_bin = resolve_trusted_executable("whisper-cli", which_fn=shutil.which)
    legacy_bin = resolve_trusted_executable("whisper", which_fn=shutil.which)

    cli_model: Optional[Path] = None
    cli_model_error: Optional[str] = None
    if (
        cli_bin is not None
        or model_dir is not None
        or model_path is not None
        or get_default_whisper_model_dir() is not None
        or get_default_whisper_cli_model() is not None
    ):
        try:
            cli_model = resolve_whisper_cli_model(
                model_name=model_name,
                model_dir=model_dir,
                model_path=model_path,
                allow_custom_model=allow_custom_model,
                any_allowlisted=True,
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            cli_model_error = str(exc)

    return WhisperRuntimeStatus(
        faster_whisper_installed=fw_installed,
        faster_whisper_version=fw_version,
        whisper_cli_bin=cli_bin,
        whisper_cli_model=cli_model,
        whisper_cli_model_error=cli_model_error,
        whisper_legacy_bin=legacy_bin,
    )


class WhisperTranscriber(Transcriber):
    """ASR backend using faster-whisper, whisper-cli (whisper.cpp), or legacy whisper CLI."""

    def __init__(
        self,
        model_name: str = "base",
        device: str = "auto",
        compute_type: str = "default",
        *,
        offline: bool = False,
        allow_custom_model: bool = False,
        timeout: float = 600.0,
        runtime: str = "auto",
        model_dir: Optional[Path] = None,
        model_path: Optional[Path] = None,
        max_output_bytes: int = MAX_CLI_STDIO_BYTES,
    ) -> None:
        validate_safe_arg(model_name, "Whisper model name")
        if runtime not in ALLOWED_WHISPER_RUNTIMES:
            raise ValueError(
                f"Unsupported Whisper runtime {runtime!r}; expected one of {ALLOWED_WHISPER_RUNTIMES}."
            )
        if timeout <= 0:
            raise ValueError(f"Timeout must be positive, got {timeout!r}")
        if not allow_custom_model:
            if ".." in model_name or "/" in model_name or "\\" in model_name:
                raise ValueError(
                    f"Untrusted Whisper model path {model_name!r}; pass --allow-custom-model to override."
                )
            if model_name not in ALLOWED_WHISPER_MODELS:
                raise ValueError(
                    f"Untrusted Whisper model {model_name!r}; pass --allow-custom-model to override."
                )
        if model_dir is not None and is_symlink_or_reparse(model_dir):
            raise ValueError(f"Refusing symlinked whisper-cli model directory: {model_dir}")
        if model_path is not None and is_symlink_or_reparse(model_path):
            raise ValueError(f"Refusing symlinked whisper-cli model file: {model_path}")

        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.offline = offline
        self.allow_custom_model = allow_custom_model
        self.timeout = timeout
        self.runtime = runtime
        self.model_dir = model_dir
        self.model_path = model_path
        self.max_output_bytes = max_output_bytes
        self._model = None

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore

            kwargs = {
                "device": self.device,
                "compute_type": self.compute_type,
            }
            if self.offline:
                kwargs["local_files_only"] = True
            self._model = WhisperModel(self.model_name, **kwargs)
            return self._model
        except ImportError:
            return None

    def detected_runtime(self) -> Optional[str]:
        """Return the highest-priority available Whisper runtime for this configuration."""
        if self.runtime == "faster_whisper":
            return "faster_whisper" if module_available("faster_whisper") else None
        if self.runtime == "whisper_cli":
            return (
                "whisper_cli"
                if resolve_trusted_executable("whisper-cli", which_fn=shutil.which) is not None
                else None
            )
        if self.runtime == "whisper_legacy_cli":
            return (
                "whisper_legacy_cli"
                if resolve_trusted_executable("whisper", which_fn=shutil.which) is not None
                else None
            )

        if module_available("faster_whisper"):
            return "faster_whisper"
        if resolve_trusted_executable("whisper-cli", which_fn=shutil.which) is not None:
            return "whisper_cli"
        if resolve_trusted_executable("whisper", which_fn=shutil.which) is not None:
            return "whisper_legacy_cli"
        return None

    def is_available(self) -> bool:
        """Check if the selected (or any supported) Whisper runtime is installed."""
        return self.detected_runtime() is not None

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        if is_symlink_or_reparse(audio_path):
            raise ValueError(f"Refusing symlinked audio input: {audio_path}")

        if self.runtime in ("auto", "faster_whisper"):
            model = self._get_model()
            if model is not None:
                return self._transcribe_faster_whisper(model, audio_path)
            if self.runtime == "faster_whisper":
                raise RuntimeError(
                    'Whisper faster_whisper runtime requires faster-whisper (pip install ".[whisper]").'
                )

        if self.runtime in ("auto", "whisper_cli"):
            whisper_cli_bin = resolve_trusted_executable("whisper-cli", which_fn=shutil.which)
            if whisper_cli_bin is not None:
                if self.runtime == "whisper_cli":
                    return self._transcribe_whisper_cli(whisper_cli_bin, audio_path)
                # In auto mode, use whisper-cli if a valid local GGML model resolves
                # or if legacy whisper CLI is not available as a fallback.
                resolved_model = resolve_whisper_cli_model(
                    model_name=self.model_name,
                    model_dir=self.model_dir,
                    model_path=self.model_path,
                    allow_custom_model=self.allow_custom_model,
                )
                if (
                    resolved_model is not None
                    or resolve_trusted_executable("whisper", which_fn=shutil.which) is None
                ):
                    return self._transcribe_whisper_cli(
                        whisper_cli_bin,
                        audio_path,
                        resolved_model=resolved_model,
                    )
            elif self.runtime == "whisper_cli":
                raise RuntimeError(
                    "Whisper whisper_cli runtime requires 'whisper-cli' (whisper.cpp) on PATH."
                )

        if self.runtime in ("auto", "whisper_legacy_cli"):
            whisper_bin = resolve_trusted_executable("whisper", which_fn=shutil.which)
            if whisper_bin is not None:
                return self._transcribe_legacy_cli(whisper_bin, audio_path)
            if self.runtime == "whisper_legacy_cli":
                raise RuntimeError(
                    "Whisper whisper_legacy_cli runtime requires legacy 'whisper' CLI on PATH."
                )

        raise RuntimeError(
            'Whisper backend requires faster-whisper (pip install ".[whisper]"), '
            "whisper-cli (whisper.cpp), or the legacy whisper CLI on PATH."
        )

    def _transcribe_faster_whisper(self, model, audio_path: Path) -> TranscriptionResult:
        segments_raw, info = model.transcribe(
            str(audio_path.resolve()),
            word_timestamps=True,
            vad_filter=True,
        )

        segments: list[TranscriptSegment] = []
        full_text_parts: list[str] = []

        for idx, s in enumerate(segments_raw):
            full_text_parts.append(s.text.strip())
            words = [
                WordTiming(
                    word=w.word.strip(),
                    start=w.start,
                    end=w.end,
                    confidence=getattr(w, "probability", 1.0),
                )
                for w in (s.words or [])
            ]
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=s.start,
                    end=s.end,
                    text=s.text.strip(),
                    words=words,
                )
            )

        return TranscriptionResult(
            audio_path=str(audio_path.resolve()),
            filename=audio_path.name,
            duration_seconds=getattr(info, "duration", 0.0),
            language=getattr(info, "language", "en"),
            text=" ".join(full_text_parts),
            segments=segments,
            model=f"faster-whisper-{self.model_name}",
        )

    def _read_bounded_json(self, json_path: Path, label: str) -> dict:
        if is_symlink_or_reparse(json_path):
            raise ValueError(f"Refusing symlinked {label} output: {json_path}")
        if not json_path.is_file():
            raise RuntimeError(f"{label} output not found: {json_path}")
        size = json_path.stat().st_size
        if size > MAX_CLI_JSON_BYTES:
            raise RuntimeError(
                f"{label} output exceeds {MAX_CLI_JSON_BYTES} byte limit ({size} bytes): {json_path}"
            )
        try:
            raw_text = json_path.read_text(encoding="utf-8-sig")
            check_json_depth(raw_text)
            data = json.loads(raw_text)
        except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError, OSError) as exc:
            raise RuntimeError(f"Cannot parse {label} JSON output {json_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"{label} JSON output must be an object: {json_path}")
        return data

    def _transcribe_whisper_cli(
        self,
        whisper_cli_bin: str,
        audio_path: Path,
        *,
        resolved_model: Optional[Path] = None,
    ) -> TranscriptionResult:
        """Invoke modern whisper.cpp whisper-cli with strict argv validation and bounded capture."""
        validate_safe_arg(whisper_cli_bin, "whisper-cli binary path")
        if is_symlink_or_reparse(audio_path):
            raise ValueError(f"Refusing symlinked audio input: {audio_path}")
        resolved_audio = audio_path.resolve()
        if not resolved_audio.is_file():
            raise FileNotFoundError(f"Audio file not found: {resolved_audio}")
        validate_safe_arg(str(resolved_audio), "audio input path")

        if resolved_model is None:
            resolved_model = resolve_whisper_cli_model(
                model_name=self.model_name,
                model_dir=self.model_dir,
                model_path=self.model_path,
                allow_custom_model=self.allow_custom_model,
            )
        if resolved_model is None:
            raise RuntimeError(
                f"whisper-cli model file 'ggml-{self.model_name}.bin' not found. "
                "Set LEGENDS_AMBIENT_WHISPER_MODEL_DIR, LEGENDS_AMBIENT_WHISPER_CLI_MODEL, "
                "or pass --model-dir pointing to a local GGML model directory."
            )
        validate_safe_arg(str(resolved_model), "whisper-cli model path")

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_prefix = Path(tmp_dir) / "transcript"
            validate_safe_arg(str(output_prefix), "whisper-cli output prefix")
            cmd = [
                whisper_cli_bin,
                "-m",
                str(resolved_model),
                "-f",
                str(resolved_audio),
                "-ojf",
                "-of",
                str(output_prefix),
            ]
            try:
                res = run_bounded_subprocess(
                    cmd,
                    timeout=self.timeout,
                    max_output_bytes=self.max_output_bytes,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"whisper-cli timed out after {self.timeout}s for {audio_path.name}"
                ) from exc

            if res.returncode != 0:
                detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
                raise RuntimeError(f"whisper-cli execution failed: {detail}")

            json_out = Path(f"{output_prefix}.json")
            data = self._read_bounded_json(json_out, "whisper-cli")

            result_meta = data.get("result") if isinstance(data.get("result"), dict) else {}
            params_meta = data.get("params") if isinstance(data.get("params"), dict) else {}
            language = str(result_meta.get("language") or params_meta.get("language") or "en")

            segments: list[TranscriptSegment] = []
            text_parts: list[str] = []
            max_end = 0.0

            raw_entries = data.get("transcription", [])
            if not isinstance(raw_entries, list):
                raw_entries = []

            for idx, entry in enumerate(raw_entries):
                if not isinstance(entry, dict):
                    continue
                offsets = entry.get("offsets") if isinstance(entry.get("offsets"), dict) else {}
                timestamps = (
                    entry.get("timestamps") if isinstance(entry.get("timestamps"), dict) else {}
                )
                if "from" in offsets and "to" in offsets:
                    start = max(0.0, float(offsets["from"]) / 1000.0)
                    end = max(start, float(offsets["to"]) / 1000.0)
                else:
                    start = _parse_whisper_timestamp(str(timestamps.get("from", "")))
                    end = max(start, _parse_whisper_timestamp(str(timestamps.get("to", ""))))

                max_end = max(max_end, end)
                seg_text = str(entry.get("text", "")).strip()
                if seg_text:
                    text_parts.append(seg_text)

                words: list[WordTiming] = []
                raw_tokens = entry.get("tokens")
                if isinstance(raw_tokens, list):
                    cur_pieces: list[str] = []
                    cur_start: Optional[float] = None
                    cur_end: float = 0.0
                    cur_probs: list[float] = []

                    def _flush_word() -> None:
                        nonlocal cur_pieces, cur_start, cur_end, cur_probs
                        if cur_pieces and cur_start is not None:
                            avg_conf = (
                                sum(cur_probs) / len(cur_probs) if cur_probs else 1.0
                            )
                            words.append(
                                WordTiming(
                                    word="".join(cur_pieces),
                                    start=cur_start,
                                    end=max(cur_start, cur_end),
                                    confidence=avg_conf,
                                )
                            )
                        cur_pieces = []
                        cur_start = None
                        cur_end = 0.0
                        cur_probs = []

                    for tok in raw_tokens:
                        if not isinstance(tok, dict):
                            continue
                        raw_tok = str(tok.get("text", ""))
                        tok_text = raw_tok.strip()
                        if not tok_text:
                            if raw_tok:
                                _flush_word()
                            continue
                        if tok_text.startswith("[") and tok_text.endswith("]"):
                            _flush_word()
                            continue
                        starts_word = raw_tok[0].isspace() or raw_tok.startswith("\u2581")
                        piece = tok_text.lstrip("\u2581")
                        if not piece:
                            if starts_word:
                                _flush_word()
                            continue

                        tok_offsets = (
                            tok.get("offsets") if isinstance(tok.get("offsets"), dict) else {}
                        )
                        tok_ts = (
                            tok.get("timestamps")
                            if isinstance(tok.get("timestamps"), dict)
                            else {}
                        )
                        if "from" in tok_offsets and "to" in tok_offsets:
                            t_start = max(0.0, float(tok_offsets["from"]) / 1000.0)
                            t_end = max(t_start, float(tok_offsets["to"]) / 1000.0)
                        else:
                            t_start = _parse_whisper_timestamp(str(tok_ts.get("from", "")))
                            t_end = max(t_start, _parse_whisper_timestamp(str(tok_ts.get("to", ""))))
                        t_prob = float(tok.get("p", 1.0))

                        if starts_word and cur_pieces:
                            _flush_word()
                        if cur_start is None:
                            cur_start = t_start
                        cur_pieces.append(piece)
                        cur_end = max(cur_end, t_end)
                        cur_probs.append(t_prob)

                    _flush_word()

                segments.append(
                    TranscriptSegment(
                        id=idx,
                        start=start,
                        end=end,
                        text=seg_text,
                        words=words,
                    )
                )

            return TranscriptionResult(
                audio_path=str(resolved_audio),
                filename=audio_path.name,
                duration_seconds=max_end,
                language=language,
                text=" ".join(text_parts),
                segments=segments,
                model=f"whisper-cli-{resolved_model.stem}",
            )

    def _transcribe_legacy_cli(self, whisper_bin: str, audio_path: Path) -> TranscriptionResult:
        """Invoke legacy OpenAI whisper CLI with bounded output capture."""
        validate_safe_arg(whisper_bin, "whisper binary path")
        resolved_audio = audio_path.resolve()
        if not resolved_audio.is_file():
            raise FileNotFoundError(f"Audio file not found: {resolved_audio}")
        validate_safe_arg(str(resolved_audio), "audio input path")

        if self.offline and not self.allow_custom_model:
            cached_pt = _find_legacy_whisper_cache_file(self.model_name)
            if cached_pt is None:
                xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
                cache_dir = (Path(xdg).expanduser() if xdg else (Path.home() / ".cache")) / "whisper"
                raise RuntimeError(
                    f"Offline legacy whisper CLI requires cached model '{self.model_name}.pt' "
                    f"in {cache_dir} (refusing network download under --offline)."
                )

        env = None
        if self.offline:
            env = dict(os.environ)
            env["HF_HUB_OFFLINE"] = "1"

        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd = [
                whisper_bin,
                "--model",
                self.model_name,
                "--output_dir",
                tmp_dir,
                "--output_format",
                "json",
                "--",
                str(resolved_audio),
            ]
            try:
                res = run_bounded_subprocess(
                    cmd,
                    timeout=self.timeout,
                    max_output_bytes=self.max_output_bytes,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"whisper CLI timed out after {self.timeout}s for {audio_path.name}"
                ) from exc
            if res.returncode != 0:
                detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
                raise RuntimeError(f"whisper CLI execution failed: {detail}")

            json_out = Path(tmp_dir) / f"{audio_path.stem}.json"
            data = self._read_bounded_json(json_out, "whisper CLI")

            segments: list[TranscriptSegment] = []
            for s in data.get("segments", []):
                words = [
                    WordTiming(word=w["word"].strip(), start=w["start"], end=w["end"])
                    for w in s.get("words", [])
                ]
                segments.append(
                    TranscriptSegment(
                        id=s.get("id", len(segments)),
                        start=s.get("start", 0.0),
                        end=s.get("end", 0.0),
                        text=s.get("text", "").strip(),
                        words=words,
                    )
                )

            return TranscriptionResult(
                audio_path=str(resolved_audio),
                filename=audio_path.name,
                duration_seconds=float(data.get("duration", 0.0)),
                language=data.get("language", "en"),
                text=data.get("text", "").strip(),
                segments=segments,
                model=f"whisper-legacy-{self.model_name}",
            )
