"""Parakeet ASR backend supporting NVIDIA NeMo (CUDA) and sherpa-onnx (CPU ONNX)."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Final, Optional
import wave

from ..config import get_default_models_root, get_default_parakeet_onnx_dir
from ..ingest.sources import is_symlink_or_reparse
from ._runtime import (
    MAX_CLI_STDIO_BYTES,
    get_distribution_version,
    module_available,
    resolve_trusted_executable,
    run_bounded_subprocess,
    validate_model_file,
    validate_safe_arg,
)
from .engine import Transcriber, TranscriptionResult, TranscriptSegment, WordTiming

ALLOWED_NEMO_PARAKEET_MODELS: Final[frozenset[str]] = frozenset(
    {
        "nvidia/parakeet-tdt-0.6b-v2",
        "nvidia/parakeet-tdt-0.6b-v3",
        "nvidia/parakeet-tdt-1.1b",
        "nvidia/parakeet-ctc-0.6b",
        "nvidia/parakeet-ctc-1.1b",
        "nvidia/parakeet-rnnt-0.6b",
        "nvidia/parakeet-rnnt-1.1b",
    }
)

# Shared ONNX model IDs aligned with legends-hyperyap, k2-fsa/sherpa-onnx,
# and canonical split ONNX cache basenames.
ALLOWED_ONNX_PARAKEET_MODELS: Final[frozenset[str]] = frozenset(
    {
        "parakeet-tdt-0.6b-v2",
        "parakeet-tdt-0.6b-v2-smcleod-int8",
        "parakeet-tdt-0.6b-v2-int8",
        "parakeet-tdt-0.6b-v3",
        "parakeet-tdt-0.6b-v3-int8",
        "parakeet-unified-en-0.6b-smoothquant-pilot-int8",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    }
)

HYPERYAP_PARAKEET_PARITY_MAP: Final[dict[str, str]] = {
    "parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v2-smcleod-int8": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v2-int8": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "parakeet-tdt-0.6b-v3-int8": "nvidia/parakeet-tdt-0.6b-v3",
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8": "nvidia/parakeet-tdt-0.6b-v2",
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8": "nvidia/parakeet-tdt-0.6b-v3",
}

ALLOWED_PARAKEET_MODELS: Final[frozenset[str]] = (
    ALLOWED_NEMO_PARAKEET_MODELS | ALLOWED_ONNX_PARAKEET_MODELS
)

ALLOWED_PARAKEET_RUNTIMES: Final[tuple[str, ...]] = (
    "auto",
    "nemo_cuda",
    "sherpa_onnx",
)

_NEMO_TO_ONNX_CANDIDATES: Final[dict[str, tuple[str, ...]]] = {
    "nvidia/parakeet-tdt-0.6b-v3": (
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "parakeet-tdt-0.6b-v3-int8",
        "parakeet-tdt-0.6b-v3",
    ),
    "nvidia/parakeet-tdt-0.6b-v2": (
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "parakeet-tdt-0.6b-v2-int8",
        "parakeet-tdt-0.6b-v2",
        "parakeet-tdt-0.6b-v2-smcleod-int8",
    ),
}

_ENCODER_CANDIDATES: Final[tuple[str, ...]] = (
    "encoder.int8.onnx",
    "encoder.onnx",
    "encoder.fp16.onnx",
)
_DECODER_CANDIDATES: Final[tuple[str, ...]] = (
    "decoder.int8.onnx",
    "decoder.onnx",
    "decoder.fp16.onnx",
)
_JOINER_CANDIDATES: Final[tuple[str, ...]] = (
    "joiner.int8.onnx",
    "joiner.onnx",
    "joiner.fp16.onnx",
)
_TOKENS_FILENAME: Final[str] = "tokens.txt"
_MAX_TOKENS_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_WAV_BYTES: Final[int] = 128 * 1024 * 1024
_MAX_WAV_FRAMES: Final[int] = 16000 * 3600


class AudioLimitExceededError(ValueError):
    """Raised when an audio input exceeds bounded decoding limits."""


@dataclass(frozen=True)
class SherpaOnnxModelFiles:
    """Validated local ONNX Parakeet model bundle for sherpa-onnx."""

    model_id: str
    model_dir: Path
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path


@dataclass(frozen=True)
class ParakeetRuntimeStatus:
    """Detected Parakeet runtimes (NVIDIA NeMo CUDA and CPU sherpa-onnx)."""

    nemo_installed: bool
    torch_installed: bool
    cuda_available: bool
    sherpa_onnx_installed: bool
    sherpa_onnx_version: Optional[str]
    sherpa_onnx_model: Optional[SherpaOnnxModelFiles]
    sherpa_onnx_model_error: Optional[str]

    @property
    def nemo_cuda_ready(self) -> bool:
        return self.nemo_installed and self.torch_installed and self.cuda_available

    @property
    def sherpa_onnx_ready(self) -> bool:
        return self.sherpa_onnx_installed and self.sherpa_onnx_model is not None


def _select_onnx_component(
    model_dir: Path,
    resolved_dir: Path,
    candidates: tuple[str, ...],
    component_label: str,
) -> Optional[Path]:
    """Validate candidate component filenames inside model_dir, refusing any symlinks."""
    selected: Optional[Path] = None
    for name in candidates:
        cand = model_dir / name
        if is_symlink_or_reparse(cand):
            raise ValueError(f"Refusing symlinked Parakeet ONNX {component_label}: {cand}")
        if cand.exists() and selected is None:
            selected = validate_model_file(
                cand,
                label=f"Parakeet ONNX {component_label}",
                root_dir=resolved_dir,
            )
    return selected


def validate_sherpa_parakeet_model_dir(
    model_dir: Path,
    *,
    allow_custom_model: bool = False,
) -> SherpaOnnxModelFiles:
    """Validate a local sherpa-onnx Parakeet transducer model directory fail-closed."""
    if is_symlink_or_reparse(model_dir):
        raise ValueError(f"Refusing symlinked Parakeet ONNX model directory: {model_dir}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Parakeet ONNX model directory not found: {model_dir}")
    if not model_dir.is_dir():
        raise ValueError(f"Parakeet ONNX model path is not a directory: {model_dir}")

    model_id = model_dir.name
    if not allow_custom_model and model_id not in ALLOWED_ONNX_PARAKEET_MODELS:
        raise ValueError(
            f"Untrusted Parakeet ONNX model directory {model_id!r}; "
            "use an allowlisted ONNX model ID or pass --allow-custom-model to override."
        )

    resolved_dir = model_dir.resolve()
    if is_symlink_or_reparse(resolved_dir):
        raise ValueError(f"Refusing symlinked Parakeet ONNX model directory: {resolved_dir}")

    encoder = _select_onnx_component(model_dir, resolved_dir, _ENCODER_CANDIDATES, "encoder")
    decoder = _select_onnx_component(model_dir, resolved_dir, _DECODER_CANDIDATES, "decoder")
    joiner = _select_onnx_component(model_dir, resolved_dir, _JOINER_CANDIDATES, "joiner")

    tokens_cand = model_dir / _TOKENS_FILENAME
    if is_symlink_or_reparse(tokens_cand):
        raise ValueError(f"Refusing symlinked Parakeet ONNX tokens file: {tokens_cand}")
    tokens: Optional[Path] = None
    if tokens_cand.exists():
        tokens = validate_model_file(
            tokens_cand,
            min_bytes=1,
            max_bytes=_MAX_TOKENS_BYTES,
            label="Parakeet ONNX tokens file",
            root_dir=resolved_dir,
        )

    fused_hyperyap = model_dir / "decoder_joint-model.int8.onnx"
    if (decoder is None or joiner is None) and fused_hyperyap.exists():
        raise ValueError(
            f"Model directory {model_dir.name!r} uses fused HyperYap ONNX layout "
            "(decoder_joint-model.int8.onnx); sherpa-onnx requires split "
            "encoder/decoder/joiner ONNX files and tokens.txt."
        )

    missing: list[str] = []
    if encoder is None:
        missing.append("encoder(.int8).onnx")
    if decoder is None:
        missing.append("decoder(.int8).onnx")
    if joiner is None:
        missing.append("joiner(.int8).onnx")
    if tokens is None:
        missing.append("tokens.txt")
    if missing:
        raise FileNotFoundError(
            f"Incomplete Parakeet ONNX model directory {resolved_dir}: missing {', '.join(missing)}"
        )

    assert encoder is not None and decoder is not None and joiner is not None and tokens is not None
    return SherpaOnnxModelFiles(
        model_id=model_id,
        model_dir=resolved_dir,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        tokens=tokens,
    )


def _looks_like_direct_onnx_dir(directory: Path) -> bool:
    markers = (
        _TOKENS_FILENAME,
        *_ENCODER_CANDIDATES,
        *_DECODER_CANDIDATES,
        *_JOINER_CANDIDATES,
        "decoder_joint-model.int8.onnx",
    )
    for name in markers:
        cand = directory / name
        if is_symlink_or_reparse(cand) or cand.exists():
            return True
    return False


def resolve_sherpa_parakeet_model_dir(
    model_name: str = "nvidia/parakeet-tdt-0.6b-v3",
    *,
    onnx_model_dir: Optional[Path] = None,
    allow_custom_model: bool = False,
    any_allowlisted: bool = False,
) -> Optional[SherpaOnnxModelFiles]:
    """Resolve and validate a local ONNX Parakeet model directory for sherpa-onnx.

    Returns None when no local model directory is configured/present.
    Raises ValueError on symlinked or untrusted model directories/files.
    """
    normalized = "nvidia/parakeet-tdt-0.6b-v3" if model_name == "base" else model_name

    if any_allowlisted:
        candidate_ids: tuple[str, ...] = (
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            "parakeet-tdt-0.6b-v3-int8",
            "parakeet-tdt-0.6b-v3",
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            "parakeet-tdt-0.6b-v2-int8",
            "parakeet-tdt-0.6b-v2",
            "parakeet-tdt-0.6b-v2-smcleod-int8",
            "parakeet-unified-en-0.6b-smoothquant-pilot-int8",
        )
    elif normalized in ALLOWED_ONNX_PARAKEET_MODELS:
        candidate_ids = (normalized,)
    elif normalized in _NEMO_TO_ONNX_CANDIDATES:
        candidate_ids = _NEMO_TO_ONNX_CANDIDATES[normalized]
    elif allow_custom_model:
        candidate_path = Path(normalized)
        if candidate_path.is_dir() or is_symlink_or_reparse(candidate_path):
            return validate_sherpa_parakeet_model_dir(candidate_path, allow_custom_model=True)
        if (
            candidate_path.name == normalized
            and ".." not in normalized
            and "/" not in normalized
            and "\\" not in normalized
        ):
            candidate_ids = (normalized,)
        else:
            candidate_ids = ()
    else:
        candidate_ids = ()

    search_roots: list[tuple[Path, bool]] = []
    if onnx_model_dir is not None:
        search_roots.append((onnx_model_dir, True))
    env_dir = get_default_parakeet_onnx_dir()
    if env_dir is not None:
        search_roots.append((env_dir, True))
    search_roots.append((get_default_models_root() / "parakeet", False))

    for root, is_explicit in search_roots:
        if is_symlink_or_reparse(root):
            raise ValueError(f"Refusing symlinked Parakeet ONNX model directory: {root}")
        if not root.exists():
            if is_explicit and onnx_model_dir is not None and root == onnx_model_dir:
                raise FileNotFoundError(f"Configured Parakeet ONNX model directory not found: {root}")
            continue
        if not root.is_dir():
            if is_explicit:
                raise ValueError(f"Configured Parakeet ONNX model path is not a directory: {root}")
            continue

        if _looks_like_direct_onnx_dir(root):
            return validate_sherpa_parakeet_model_dir(root, allow_custom_model=allow_custom_model)

        resolved_root = root.resolve()
        for cand_id in candidate_ids:
            subdir = root / cand_id
            if is_symlink_or_reparse(subdir):
                raise ValueError(f"Refusing symlinked Parakeet ONNX model directory: {subdir}")
            if subdir.exists():
                resolved_sub = subdir.resolve()
                if not resolved_sub.is_relative_to(resolved_root):
                    raise ValueError(f"Refusing Parakeet ONNX directory escaping model root: {subdir}")
                return validate_sherpa_parakeet_model_dir(
                    subdir, allow_custom_model=allow_custom_model
                )

    return None


def detect_parakeet_runtimes(
    *,
    onnx_model_dir: Optional[Path] = None,
    allow_custom_model: bool = False,
) -> ParakeetRuntimeStatus:
    """Detect NVIDIA NeMo CUDA and CPU sherpa-onnx Parakeet readiness offline."""
    nemo_installed = module_available("nemo") and module_available("nemo.collections.asr")
    torch_installed = module_available("torch")
    cuda_available = False
    if nemo_installed and torch_installed:
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    sherpa_installed = module_available("sherpa_onnx")
    sherpa_version = get_distribution_version("sherpa-onnx") if sherpa_installed else None
    sherpa_model: Optional[SherpaOnnxModelFiles] = None
    sherpa_error: Optional[str] = None
    if sherpa_installed or onnx_model_dir is not None or get_default_parakeet_onnx_dir() is not None:
        try:
            sherpa_model = resolve_sherpa_parakeet_model_dir(
                onnx_model_dir=onnx_model_dir,
                allow_custom_model=allow_custom_model,
                any_allowlisted=True,
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            sherpa_error = str(exc)

    return ParakeetRuntimeStatus(
        nemo_installed=nemo_installed,
        torch_installed=torch_installed,
        cuda_available=cuda_available,
        sherpa_onnx_installed=sherpa_installed,
        sherpa_onnx_version=sherpa_version,
        sherpa_onnx_model=sherpa_model,
        sherpa_onnx_model_error=sherpa_error,
    )


def _decode_pcm_wav(wav_path: Path) -> tuple[int, array, float]:
    """Decode uncompressed PCM WAV into (sample_rate, mono_float32_array, duration_seconds)."""
    size = wav_path.stat().st_size
    if size > _MAX_WAV_BYTES:
        raise AudioLimitExceededError(
            f"WAV file exceeds {_MAX_WAV_BYTES} byte limit ({size} bytes): {wav_path}"
        )

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        nframes = wf.getnframes()
        comptype = wf.getcomptype()
        if comptype != "NONE":
            raise ValueError(f"Unsupported compressed WAV codec {comptype!r} in {wav_path.name}")
        if channels < 1 or sample_rate <= 0:
            raise ValueError(f"Invalid WAV header in {wav_path.name}")
        if sampwidth not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported WAV sample width {sampwidth} bytes in {wav_path.name}")
        if nframes > _MAX_WAV_FRAMES:
            raise AudioLimitExceededError(
                f"WAV frame count ({nframes}) exceeds {_MAX_WAV_FRAMES} frame limit: {wav_path.name}"
            )
        max_possible_frames = size // (channels * sampwidth)
        raw = wf.readframes(min(nframes, max_possible_frames))

    if not raw:
        return sample_rate, array("f"), 0.0

    if sampwidth == 2:
        pcm = array("h")
        pcm.frombytes(raw)
        del raw
        if sys.byteorder != "little":
            pcm.byteswap()
        mono = _downmix_scaled(pcm, channels, 32768.0)
        del pcm
    elif sampwidth == 1:
        mono = _downmix_uint8(raw, channels)
        del raw
    elif sampwidth == 3:
        usable = len(raw) - (len(raw) % 3)
        pcm24 = array(
            "i",
            (
                int.from_bytes(raw[i : i + 3], byteorder="little", signed=True)
                for i in range(0, usable, 3)
            ),
        )
        del raw
        mono = _downmix_scaled(pcm24, channels, 8388608.0)
        del pcm24
    else:
        pcm32 = array("i")
        pcm32.frombytes(raw)
        del raw
        if sys.byteorder != "little":
            pcm32.byteswap()
        mono = _downmix_scaled(pcm32, channels, 2147483648.0)
        del pcm32

    if len(mono) > _MAX_WAV_FRAMES:
        raise AudioLimitExceededError(
            f"Decoded WAV frame count ({len(mono)}) exceeds {_MAX_WAV_FRAMES} frame limit: {wav_path.name}"
        )

    duration = len(mono) / float(sample_rate) if sample_rate > 0 else 0.0
    return sample_rate, mono, duration


def _downmix_scaled(samples, channels: int, scale: float) -> array:
    if channels == 1:
        inv = 1.0 / scale
        return array("f", (s * inv for s in samples))
    total = len(samples) - (len(samples) % channels)
    inv = 1.0 / (scale * channels)
    return array(
        "f",
        (sum(samples[i : i + channels]) * inv for i in range(0, total, channels)),
    )


def _downmix_uint8(raw: bytes, channels: int) -> array:
    if channels == 1:
        return array("f", ((b - 128) / 128.0 for b in raw))
    total = len(raw) - (len(raw) % channels)
    inv = 1.0 / (128.0 * channels)
    return array(
        "f",
        (sum(raw[i + c] - 128 for c in range(channels)) * inv for i in range(0, total, channels)),
    )


def _load_audio_for_sherpa(
    audio_path: Path,
    *,
    timeout: float = 120.0,
) -> tuple[int, array, float]:
    """Load WAV directly via stdlib wave, or normalize non-WAV audio via ffmpeg."""
    if is_symlink_or_reparse(audio_path):
        raise ValueError(f"Refusing symlinked audio input: {audio_path}")
    resolved = audio_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    if resolved.suffix.lower() == ".wav":
        try:
            return _decode_pcm_wav(resolved)
        except AudioLimitExceededError:
            raise
        except (wave.Error, ValueError):
            pass

    ffmpeg_bin = resolve_trusted_executable("ffmpeg", which_fn=shutil.which)
    if ffmpeg_bin is None:
        raise RuntimeError(
            f"Audio file {audio_path.name!r} requires 16-bit PCM WAV input or ffmpeg on PATH "
            "for sherpa-onnx decoding."
        )
    validate_safe_arg(ffmpeg_bin, "ffmpeg binary path")
    validate_safe_arg(str(resolved), "audio input path")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_wav = Path(tmp_dir) / "normalized.wav"
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-y",
            "-i",
            str(resolved),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            "-fs",
            str(_MAX_WAV_BYTES),
            "-f",
            "wav",
            str(tmp_wav),
        ]
        try:
            res = run_bounded_subprocess(
                cmd,
                timeout=timeout,
                max_output_bytes=MAX_CLI_STDIO_BYTES,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ffmpeg conversion timed out for {audio_path.name}") from exc
        if res.returncode != 0:
            detail = res.stderr.strip() or f"exit code {res.returncode}"
            raise RuntimeError(f"ffmpeg audio conversion failed: {detail}")
        if is_symlink_or_reparse(tmp_wav) or not tmp_wav.is_file():
            raise RuntimeError("ffmpeg did not produce a valid temporary WAV file.")
        out_size = tmp_wav.stat().st_size
        if out_size >= _MAX_WAV_BYTES:
            raise AudioLimitExceededError(
                f"Normalized WAV output hit {_MAX_WAV_BYTES} byte limit ({out_size} bytes): {audio_path.name}"
            )
        return _decode_pcm_wav(tmp_wav)


def _extract_sherpa_words(result: object) -> list[WordTiming]:
    """Build WordTiming entries from sherpa-onnx token/timestamp arrays when present."""
    tokens = getattr(result, "tokens", None)
    timestamps = getattr(result, "timestamps", None)
    durations = getattr(result, "durations", None)
    if not tokens or not timestamps:
        return []

    words: list[WordTiming] = []
    cur_chars: list[str] = []
    cur_start: Optional[float] = None
    cur_end: float = 0.0

    for idx, (tok, ts) in enumerate(zip(tokens, timestamps)):
        tok_str = str(tok)
        start_val = max(0.0, float(ts))
        dur_val = 0.0
        if durations is not None and idx < len(durations):
            try:
                dur_val = max(0.0, float(durations[idx]))
            except (TypeError, ValueError):
                dur_val = 0.0
        end_val = start_val + dur_val

        starts_word = tok_str.startswith("\u2581") or tok_str.startswith(" ")
        piece = tok_str.lstrip("\u2581 ").strip()
        if not piece:
            continue

        if starts_word and cur_chars and cur_start is not None:
            words.append(
                WordTiming(
                    word="".join(cur_chars),
                    start=cur_start,
                    end=max(cur_start, cur_end),
                )
            )
            cur_chars = [piece]
            cur_start = start_val
            cur_end = end_val
        else:
            if cur_start is None:
                cur_start = start_val
            cur_chars.append(piece)
            cur_end = max(cur_end, end_val)

    if cur_chars and cur_start is not None:
        words.append(
            WordTiming(
                word="".join(cur_chars),
                start=cur_start,
                end=max(cur_start, cur_end),
            )
        )
    return words


class ParakeetTranscriber(Transcriber):
    """ASR backend targeting NVIDIA NeMo Parakeet (CUDA) with optional CPU sherpa-onnx fallback."""

    def __init__(
        self,
        model_name: str = "nvidia/parakeet-tdt-0.6b-v3",
        runner_cmd: Optional[list[str]] = None,
        *,
        offline: bool = False,
        allow_custom_model: bool = False,
        runtime: str = "auto",
        onnx_model_dir: Optional[Path] = None,
        num_threads: int = 2,
        timeout: float = 600.0,
    ) -> None:
        validate_safe_arg(model_name, "Parakeet model name")
        if runtime not in ALLOWED_PARAKEET_RUNTIMES:
            raise ValueError(
                f"Unsupported Parakeet runtime {runtime!r}; expected one of {ALLOWED_PARAKEET_RUNTIMES}."
            )
        if num_threads < 1 or num_threads > 64:
            raise ValueError(f"num_threads must be between 1 and 64, got {num_threads!r}")
        if timeout <= 0:
            raise ValueError(f"Timeout must be positive, got {timeout!r}")
        if onnx_model_dir is not None and is_symlink_or_reparse(onnx_model_dir):
            raise ValueError(f"Refusing symlinked Parakeet ONNX model directory: {onnx_model_dir}")

        normalized = (
            "nvidia/parakeet-tdt-0.6b-v3"
            if model_name == "base"
            else model_name
        )
        if not allow_custom_model:
            if ".." in normalized or "\\" in normalized:
                raise ValueError(
                    f"Untrusted Parakeet model {normalized!r}; pass --allow-custom-model to override."
                )
            if normalized not in ALLOWED_PARAKEET_MODELS:
                raise ValueError(
                    f"Untrusted Parakeet model {normalized!r}; pass --allow-custom-model to override."
                )

        self.model_name = normalized
        # Reserved for backwards compatibility with older callers.
        self.runner_cmd = runner_cmd
        self.offline = offline
        self.allow_custom_model = allow_custom_model
        self.runtime = runtime
        self.onnx_model_dir = onnx_model_dir
        self.num_threads = num_threads
        self.timeout = timeout
        self._sherpa_recognizer = None
        self._sherpa_model_files: Optional[SherpaOnnxModelFiles] = None
        self._last_availability_error: Optional[str] = None

    @property
    def availability_error(self) -> Optional[str]:
        """Return the last local ONNX model validation error captured during availability probing."""
        return self._last_availability_error

    def is_nemo_cuda_available(self) -> bool:
        """Check if NVIDIA NeMo with CUDA is available."""
        if not (module_available("nemo") and module_available("nemo.collections.asr") and module_available("torch")):
            return False
        try:
            import nemo.collections.asr as nemo_asr  # noqa: F401
            import torch  # noqa: F401

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def is_sherpa_onnx_available(self) -> bool:
        """Check if sherpa-onnx is installed and a valid local ONNX Parakeet model directory resolves."""
        self._last_availability_error = None
        if not module_available("sherpa_onnx"):
            return False
        try:
            model_files = resolve_sherpa_parakeet_model_dir(
                model_name=self.model_name,
                onnx_model_dir=self.onnx_model_dir,
                allow_custom_model=self.allow_custom_model,
            )
            return model_files is not None
        except (ValueError, FileNotFoundError, OSError) as exc:
            self._last_availability_error = str(exc)
            return False

    def is_available(self) -> bool:
        """Check if NVIDIA NeMo + CUDA or CPU sherpa-onnx Parakeet is ready."""
        if self.runtime == "nemo_cuda":
            return self.is_nemo_cuda_available()
        if self.runtime == "sherpa_onnx":
            return self.is_sherpa_onnx_available()
        if self.model_name in ALLOWED_ONNX_PARAKEET_MODELS:
            return self.is_sherpa_onnx_available()
        return self.is_nemo_cuda_available() or self.is_sherpa_onnx_available()

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        if is_symlink_or_reparse(audio_path):
            raise ValueError(f"Refusing symlinked audio input: {audio_path}")

        if self.runtime == "sherpa_onnx":
            return self._transcribe_sherpa_onnx(audio_path)

        if self.runtime == "nemo_cuda":
            if not self.is_nemo_cuda_available():
                raise RuntimeError(
                    "Parakeet nemo_cuda runtime requires NVIDIA NeMo and a CUDA-capable GPU."
                )
            return self._transcribe_nemo(audio_path)

        # Auto selection: prefer sherpa-onnx for ONNX model IDs, or fallback from NeMo CUDA on CPU.
        if self.model_name in ALLOWED_ONNX_PARAKEET_MODELS:
            return self._transcribe_sherpa_onnx(audio_path)

        if not self.is_available():
            if self.onnx_model_dir is not None and module_available("sherpa_onnx"):
                # Surface symlink or untrusted model directory errors directly.
                resolve_sherpa_parakeet_model_dir(
                    model_name=self.model_name,
                    onnx_model_dir=self.onnx_model_dir,
                    allow_custom_model=self.allow_custom_model,
                )
            raise RuntimeError(
                "Parakeet ASR requires NVIDIA NeMo with a CUDA-capable GPU, "
                'or CPU ONNX sherpa-onnx (pip install ".[parakeet-onnx]") with a local '
                "Parakeet ONNX model directory."
            )

        if self.is_nemo_cuda_available():
            return self._transcribe_nemo(audio_path)
        if self.is_sherpa_onnx_available():
            return self._transcribe_sherpa_onnx(audio_path)

        # Compatibility fallback when is_available() is patched in offline unit tests.
        return self._transcribe_nemo(audio_path)

    def _transcribe_nemo(self, audio_path: Path) -> TranscriptionResult:
        try:
            import nemo.collections.asr as nemo_asr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Parakeet ASR requires NVIDIA NeMo and a CUDA-capable GPU."
            ) from exc

        resolved_audio = audio_path.resolve()
        candidate_model_path = Path(self.model_name)
        prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            if candidate_model_path.suffix.lower() == ".nemo" or candidate_model_path.exists():
                if is_symlink_or_reparse(candidate_model_path):
                    raise ValueError(f"Refusing symlinked NeMo model path: {candidate_model_path}")
                if not candidate_model_path.is_file():
                    raise FileNotFoundError(f"Local NeMo model file not found: {candidate_model_path}")
                model = nemo_asr.models.ASRModel.restore_from(
                    restore_path=str(candidate_model_path.resolve())
                )
            else:
                model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_name)
        finally:
            if self.offline:
                if prev_hf_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_hf_offline

        transcriptions = model.transcribe([str(resolved_audio)])
        text = transcriptions[0] if transcriptions else ""

        seg = TranscriptSegment(
            id=0,
            start=0.0,
            end=0.0,
            text=text,
        )

        return TranscriptionResult(
            audio_path=str(resolved_audio),
            filename=audio_path.name,
            duration_seconds=0.0,
            language="en",
            text=text,
            segments=[seg],
            model=f"nemo-{self.model_name}",
        )

    def _get_sherpa_recognizer(self):
        if self._sherpa_recognizer is not None and self._sherpa_model_files is not None:
            return self._sherpa_recognizer, self._sherpa_model_files

        model_files = resolve_sherpa_parakeet_model_dir(
            model_name=self.model_name,
            onnx_model_dir=self.onnx_model_dir,
            allow_custom_model=self.allow_custom_model,
        )
        if model_files is None:
            raise RuntimeError(
                f"No local Parakeet ONNX model directory found for {self.model_name!r}. "
                "Set LEGENDS_AMBIENT_PARAKEET_ONNX_DIR or pass --model-dir with "
                "encoder/decoder/joiner ONNX files and tokens.txt."
            )

        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                'CPU ONNX Parakeet requires sherpa-onnx (pip install ".[parakeet-onnx]").'
            ) from exc

        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_files.encoder),
            decoder=str(model_files.decoder),
            joiner=str(model_files.joiner),
            tokens=str(model_files.tokens),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=128,
            decoding_method="greedy_search",
            model_type="nemo_transducer",
            provider="cpu",
        )
        self._sherpa_recognizer = recognizer
        self._sherpa_model_files = model_files
        return recognizer, model_files

    def _transcribe_sherpa_onnx(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe locally on CPU using sherpa-onnx NeMo Parakeet transducer models."""
        recognizer, model_files = self._get_sherpa_recognizer()
        sample_rate, samples, duration = _load_audio_for_sherpa(
            audio_path,
            timeout=self.timeout,
        )

        stream = recognizer.create_stream()
        try:
            stream.accept_waveform(sample_rate, samples)
        except TypeError:
            stream.accept_waveform(sample_rate, samples.tolist())
        recognizer.decode_stream(stream)
        result = stream.result

        text = str(getattr(result, "text", "") or "").strip()
        words = _extract_sherpa_words(result)
        seg = TranscriptSegment(
            id=0,
            start=0.0,
            end=duration,
            text=text,
            words=words,
        )
        language = "auto" if "v3" in model_files.model_id else "en"

        return TranscriptionResult(
            audio_path=str(audio_path.resolve()),
            filename=audio_path.name,
            duration_seconds=duration,
            language=language,
            text=text,
            segments=[seg],
            model=f"sherpa-onnx-{model_files.model_id}",
        )


class SherpaOnnxParakeetTranscriber(ParakeetTranscriber):
    """Explicit CPU ONNX Parakeet backend powered by sherpa-onnx."""

    def __init__(
        self,
        model_name: str = "parakeet-tdt-0.6b-v3-int8",
        *,
        onnx_model_dir: Optional[Path] = None,
        offline: bool = True,
        allow_custom_model: bool = False,
        num_threads: int = 2,
        timeout: float = 600.0,
    ) -> None:
        super().__init__(
            model_name=model_name,
            offline=offline,
            allow_custom_model=allow_custom_model,
            runtime="sherpa_onnx",
            onnx_model_dir=onnx_model_dir,
            num_threads=num_threads,
            timeout=timeout,
        )
