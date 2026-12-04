"""Transcription backends, engine protocols, and artifact writers."""

from .engine import Transcriber, TranscriptionResult, TranscriptSegment, WordTiming
from .mock_backend import MockTranscriber
from .parakeet_backend import (
    ALLOWED_NEMO_PARAKEET_MODELS,
    ALLOWED_ONNX_PARAKEET_MODELS,
    ALLOWED_PARAKEET_MODELS,
    HYPERYAP_PARAKEET_PARITY_MAP,
    ParakeetRuntimeStatus,
    ParakeetTranscriber,
    SherpaOnnxModelFiles,
    SherpaOnnxParakeetTranscriber,
    detect_parakeet_runtimes,
    resolve_sherpa_parakeet_model_dir,
    validate_sherpa_parakeet_model_dir,
)
from .whisper_backend import (
    ALLOWED_WHISPER_GGML_FILENAMES,
    ALLOWED_WHISPER_MODELS,
    WhisperRuntimeStatus,
    WhisperTranscriber,
    detect_whisper_runtimes,
    resolve_whisper_cli_model,
)
from .writers import write_transcript_artifacts, write_transcript_index

__all__ = [
    "ALLOWED_NEMO_PARAKEET_MODELS",
    "ALLOWED_ONNX_PARAKEET_MODELS",
    "ALLOWED_PARAKEET_MODELS",
    "ALLOWED_WHISPER_GGML_FILENAMES",
    "ALLOWED_WHISPER_MODELS",
    "HYPERYAP_PARAKEET_PARITY_MAP",
    "Transcriber",
    "TranscriptionResult",
    "TranscriptSegment",
    "WordTiming",
    "MockTranscriber",
    "WhisperRuntimeStatus",
    "WhisperTranscriber",
    "detect_whisper_runtimes",
    "resolve_whisper_cli_model",
    "ParakeetRuntimeStatus",
    "ParakeetTranscriber",
    "SherpaOnnxModelFiles",
    "SherpaOnnxParakeetTranscriber",
    "detect_parakeet_runtimes",
    "resolve_sherpa_parakeet_model_dir",
    "validate_sherpa_parakeet_model_dir",
    "write_transcript_artifacts",
    "write_transcript_index",
]
