"""Environment and diagnostic health checks for Legends Ambient Intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
from typing import Optional

from .config import get_default_archive_root, get_default_device_label
from .ingest.device_source import find_mounted_device
from .ingest.sources import is_symlink_or_reparse
from .transcribe._runtime import resolve_trusted_executable
from .transcribe.parakeet_backend import detect_parakeet_runtimes
from .transcribe.whisper_backend import detect_whisper_runtimes


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


class Doctor:
    """Performs offline system and environment readiness checks."""

    def __init__(
        self,
        archive_root: Optional[Path] = None,
        device_label: Optional[str] = None,
        offline: bool = False,
        model_dir: Optional[Path] = None,
        allow_custom_model: bool = False,
    ) -> None:
        self.archive_root = archive_root or get_default_archive_root()
        self.device_label = device_label or get_default_device_label()
        self.offline = offline
        self.model_dir = model_dir
        self.allow_custom_model = allow_custom_model

    def run_all(self) -> list[CheckResult]:
        results: list[CheckResult] = []

        # 1. Python version
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        if sys.version_info >= (3, 11):
            results.append(CheckResult("python", "OK", f"Python {py_ver} (supported)"))
        else:
            results.append(CheckResult("python", "FAIL", f"Python {py_ver} (requires 3.11+)"))

        # 2. Archive root directory
        try:
            if is_symlink_or_reparse(self.archive_root):
                raise ValueError(f"Refusing symlinked archive root: {self.archive_root}")
            self.archive_root.mkdir(parents=True, exist_ok=True)
            results.append(CheckResult("archive_dir", "OK", f"Writable: {self.archive_root}"))
        except Exception as e:
            results.append(CheckResult("archive_dir", "FAIL", f"Cannot write to {self.archive_root}: {e}"))

        # 3. Audio tools: ffmpeg and ffprobe
        ffmpeg_bin = resolve_trusted_executable("ffmpeg", which_fn=shutil.which)
        ffprobe_bin = resolve_trusted_executable("ffprobe", which_fn=shutil.which)
        if ffmpeg_bin and ffprobe_bin:
            results.append(CheckResult("audio_tools", "OK", f"Found ffmpeg and ffprobe ({ffmpeg_bin})"))
        else:
            missing = []
            if not ffmpeg_bin:
                missing.append("ffmpeg")
            if not ffprobe_bin:
                missing.append("ffprobe")
            results.append(CheckResult("audio_tools", "WARN", f"Missing {', '.join(missing)} on PATH"))

        # 4. Whisper ASR runtimes (faster_whisper, whisper_cli, legacy whisper)
        w_status = detect_whisper_runtimes(
            model_dir=self.model_dir,
            allow_custom_model=self.allow_custom_model,
        )
        if w_status.faster_whisper_installed:
            ver_suffix = f" ({w_status.faster_whisper_version})" if w_status.faster_whisper_version else ""
            results.append(CheckResult("faster_whisper", "OK", f"faster-whisper installed{ver_suffix}"))
        else:
            results.append(
                CheckResult(
                    "faster_whisper",
                    "INFO",
                    'Not installed (optional: pip install ".[whisper]")',
                )
            )

        if w_status.whisper_cli_bin:
            if w_status.whisper_cli_model_error:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "WARN",
                        f"whisper-cli found ({w_status.whisper_cli_bin}), "
                        f"but model check failed: {w_status.whisper_cli_model_error}",
                    )
                )
            elif w_status.whisper_cli_model is not None:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "OK",
                        f"whisper-cli found ({w_status.whisper_cli_bin}); "
                        f"local GGML model ready: {w_status.whisper_cli_model}",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "WARN",
                        f"whisper-cli found ({w_status.whisper_cli_bin}), "
                        "but no local ggml-*.bin model found "
                        "(set LEGENDS_AMBIENT_WHISPER_MODEL_DIR or pass --model-dir)",
                    )
                )
        elif w_status.whisper_legacy_bin:
            if w_status.whisper_cli_model_error:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "WARN",
                        f"Legacy whisper CLI found ({w_status.whisper_legacy_bin}); "
                        "whisper-cli not found on PATH and configured GGML model path failed validation: "
                        f"{w_status.whisper_cli_model_error}",
                    )
                )
            elif w_status.whisper_cli_model is not None:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "OK",
                        f"Legacy whisper CLI found ({w_status.whisper_legacy_bin}); "
                        "whisper-cli (whisper.cpp) not found on PATH, though local GGML model was found "
                        f"({w_status.whisper_cli_model})",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "whisper_cli",
                        "OK",
                        f"Legacy whisper CLI found ({w_status.whisper_legacy_bin}); "
                        "whisper-cli (whisper.cpp) not found on PATH",
                    )
                )
        elif w_status.whisper_cli_model_error:
            results.append(
                CheckResult(
                    "whisper_cli",
                    "WARN",
                    "whisper-cli not found on PATH and configured GGML model path failed validation: "
                    f"{w_status.whisper_cli_model_error}",
                )
            )
        elif w_status.whisper_cli_model is not None:
            results.append(
                CheckResult(
                    "whisper_cli",
                    "INFO",
                    "whisper-cli (whisper.cpp) not found on PATH, though local GGML model was found "
                    f"({w_status.whisper_cli_model}); install whisper-cli to enable it",
                )
            )
        else:
            results.append(
                CheckResult(
                    "whisper_cli",
                    "INFO",
                    "Neither whisper-cli (whisper.cpp) nor legacy whisper CLI found on PATH",
                )
            )

        # Summary Whisper check naming the active runtime cleanly
        if w_status.faster_whisper_installed:
            detected_csv = ", ".join(w_status.detected_runtimes)
            results.append(
                CheckResult(
                    "whisper_asr",
                    "OK",
                    f"Active Whisper runtime: faster_whisper (detected: {detected_csv})",
                )
            )
        elif w_status.whisper_cli_bin:
            detected_csv = ", ".join(w_status.detected_runtimes)
            cli_ready = w_status.whisper_cli_model is not None and not w_status.whisper_cli_model_error
            results.append(
                CheckResult(
                    "whisper_asr",
                    "OK" if cli_ready else "WARN",
                    f"Active Whisper runtime: whisper_cli (detected: {detected_csv}; "
                    f"local GGML model ready: {cli_ready})",
                )
            )
        elif w_status.whisper_legacy_bin:
            results.append(
                CheckResult(
                    "whisper_asr",
                    "OK",
                    f"Active Whisper runtime: whisper_legacy_cli ({w_status.whisper_legacy_bin})",
                )
            )
        elif w_status.whisper_cli_model_error:
            results.append(
                CheckResult(
                    "whisper_asr",
                    "WARN",
                    "Whisper CLI model path failed validation (see whisper_cli)",
                )
            )
        else:
            results.append(
                CheckResult(
                    "whisper_asr",
                    "INFO",
                    'No Whisper runtime detected (optional: pip install ".[whisper]" or install whisper-cli)',
                )
            )

        # 5. Parakeet ASR runtimes (parakeet_nemo_cuda and parakeet_sherpa_onnx)
        p_status = detect_parakeet_runtimes(
            onnx_model_dir=self.model_dir,
            allow_custom_model=self.allow_custom_model,
        )
        if p_status.nemo_cuda_ready:
            results.append(
                CheckResult(
                    "parakeet_nemo_cuda",
                    "OK",
                    "NVIDIA NeMo installed with CUDA GPU acceleration",
                )
            )
        elif p_status.nemo_installed:
            results.append(
                CheckResult(
                    "parakeet_nemo_cuda",
                    "WARN",
                    f"NVIDIA NeMo installed, but CUDA unavailable "
                    f"(torch installed: {p_status.torch_installed}, CUDA available: {p_status.cuda_available})",
                )
            )
        else:
            results.append(
                CheckResult(
                    "parakeet_nemo_cuda",
                    "INFO",
                    "NVIDIA NeMo not installed (optional: CUDA GPU Parakeet backend)",
                )
            )

        sherpa_ver = f" ({p_status.sherpa_onnx_version})" if p_status.sherpa_onnx_version else ""
        if p_status.sherpa_onnx_ready and p_status.sherpa_onnx_model is not None:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "OK",
                    f"sherpa-onnx installed{sherpa_ver}; CPU ONNX model ready: "
                    f"{p_status.sherpa_onnx_model.model_id} ({p_status.sherpa_onnx_model.model_dir})",
                )
            )
        elif p_status.sherpa_onnx_installed and p_status.sherpa_onnx_model_error:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "WARN",
                    f"sherpa-onnx installed{sherpa_ver}, "
                    f"but ONNX model validation failed: {p_status.sherpa_onnx_model_error}",
                )
            )
        elif p_status.sherpa_onnx_installed:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "WARN",
                    f"sherpa-onnx installed{sherpa_ver} (CPU ONNX), "
                    "but no local Parakeet ONNX model directory found "
                    "(set LEGENDS_AMBIENT_PARAKEET_ONNX_DIR or pass --model-dir)",
                )
            )
        elif p_status.sherpa_onnx_model_error:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "WARN",
                    f"sherpa-onnx not installed and configured ONNX model path failed validation: "
                    f"{p_status.sherpa_onnx_model_error}",
                )
            )
        elif p_status.sherpa_onnx_model is not None:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "INFO",
                    f"sherpa-onnx not installed, though local ONNX model was found "
                    f"({p_status.sherpa_onnx_model.model_id}); "
                    'install with pip install ".[parakeet-onnx]"',
                )
            )
        else:
            results.append(
                CheckResult(
                    "parakeet_sherpa_onnx",
                    "INFO",
                    'sherpa-onnx not installed (optional CPU ONNX Parakeet: pip install ".[parakeet-onnx]")',
                )
            )

        # Summary Parakeet check
        if p_status.nemo_cuda_ready and p_status.sherpa_onnx_ready:
            results.append(
                CheckResult(
                    "parakeet_asr",
                    "OK",
                    "Ready via parakeet_nemo_cuda and parakeet_sherpa_onnx",
                )
            )
        elif p_status.nemo_cuda_ready:
            results.append(
                CheckResult(
                    "parakeet_asr",
                    "OK",
                    "Ready via parakeet_nemo_cuda (NVIDIA NeMo + CUDA)",
                )
            )
        elif p_status.sherpa_onnx_ready and p_status.sherpa_onnx_model is not None:
            results.append(
                CheckResult(
                    "parakeet_asr",
                    "OK",
                    f"Ready via parakeet_sherpa_onnx (CPU ONNX: {p_status.sherpa_onnx_model.model_id})",
                )
            )
        elif p_status.nemo_installed or p_status.sherpa_onnx_installed or p_status.sherpa_onnx_model_error:
            results.append(
                CheckResult(
                    "parakeet_asr",
                    "WARN",
                    "Parakeet runtime partially configured (see parakeet_nemo_cuda and parakeet_sherpa_onnx)",
                )
            )
        else:
            results.append(
                CheckResult(
                    "parakeet_asr",
                    "INFO",
                    'No Parakeet runtime ready (optional: pip install ".[parakeet-onnx]" for CPU ONNX '
                    "or install NVIDIA NeMo + CUDA)",
                )
            )

        # 6. Removable hardware device check
        device_mount = find_mounted_device(self.device_label)
        if device_mount:
            results.append(CheckResult("hardware_device", "OK", f"Volume '{self.device_label}' mounted at {device_mount}"))
        else:
            results.append(CheckResult("hardware_device", "INFO", f"Volume '{self.device_label}' not currently mounted (normal if using mic/local folder)"))

        return results
