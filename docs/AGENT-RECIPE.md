# Legends Ambient Intelligence Agent Recipe

Deterministic operator procedure for `legends-ambient-intelligence` (`v0.2.0`). Loaded by `cto-legends handoff legends-ambient-intelligence`. Do not register a separate per-module skill.

## 1. Readiness & Diagnostics

Verify package and environment readiness offline before running ingestion, transcription, or distillation:

```bash
legends-ambient doctor --offline --json
```

- `legends-ambient doctor` (or `lai doctor`) executes 100% offline (`$0` local execution), checking Python 3.11+, archive root writability, optional `ffmpeg`/`ffprobe` binaries, all four pluggable ASR runtimes (`faster_whisper`, `whisper_cli`, `parakeet_nemo_cuda`, `parakeet_sherpa_onnx`) plus summary checks (`whisper_asr`, `parakeet_asr`), and mounted USB voice recorder volumes.
- Pass `--model-dir <path>` to verify a local `whisper.cpp` GGML model directory or a local `sherpa-onnx` Parakeet ONNX model directory during diagnostics (add `--allow-custom-model` to validate non-allowlisted custom model directories).
- Check known SHA-256 archive state and mounted hardware volumes with:

```bash
legends-ambient status
```

## 2. Optional ASR Extras & Zero-Dependency Core

Core package installation (`pip install .`) keeps `dependencies = []` (Python 3.11+ standard library only). Add optional ASR extras as needed:

| Extra / Runtime | Install Command or Binary | Notes |
| --- | --- | --- |
| Core archive, recover, distill, mock | `python -m pip install .` | Zero third-party runtime dependencies (`dependencies = []`) |
| `faster-whisper` (portable Whisper) | `python -m pip install ".[whisper]"` | Bounded safely to `faster-whisper>=1.0.0,<2` to prevent silent major breaks across `ctranslate2` upgrades |
| `whisper-cli` (`whisper.cpp v1.9.6`) | `whisper-cli` on `PATH` + local `ggml-<model>.bin` | Modern `ggml-org/whisper.cpp` CLI (v1.7+..v1.9.6), invoked with explicit argv (`shell=False`), allowlisted model names, and bounded stdio/JSON capture |
| CPU ONNX Parakeet (`sherpa-onnx`) | `python -m pip install ".[parakeet-onnx]"` | Bounded to `sherpa-onnx>=2.0.0,<3`; runs Parakeet TDT ONNX INT8 models on CPU-only machines without NVIDIA NeMo or CUDA |
| GPU Parakeet (`NVIDIA NeMo` + CUDA) | External `nemo_toolkit[asr]` + CUDA PyTorch | High-throughput CUDA GPU path (`--backend parakeet`) with automatic CPU fallback to `sherpa-onnx` when local ONNX weights are configured |

## 3. Complete CLI Command Surface

| Command | Purpose | Mutates Local State / Network |
| --- | --- | --- |
| `legends-ambient [--archive-root <dir>] doctor [--offline] [--device-label <label>] [--model-dir <dir>] [--allow-custom-model] [--json \| --text]` | Run offline readiness checks across Python, archive storage, audio tools, `faster_whisper`, `whisper_cli`, `parakeet_nemo_cuda`, `parakeet_sherpa_onnx`, and USB hardware (`--archive-root` is accepted before or after any subcommand) | Read-only (ensures archive root dir exists) |
| `legends-ambient [--archive-root <dir>] status [--device-label <label>]` | Show archive root, count of deduplicated SHA-256 hashes, and USB volume mount state | Read-only |
| `legends-ambient [--archive-root <dir>] ingest (--source <dir> \| --device) [--device-label <label>] [--slug <slug>] [--what-if] [--eject] [--max-files 150] [--max-bytes 2147483648]` | Non-destructively discover audio files, deduplicate by SHA-256 against archive manifests, copy new files into a dated package (`manifest.json`, `SHA256SUMS.txt`), and optionally dismount USB media | Writes archive package (`--what-if` is read-only) |
| `legends-ambient [--archive-root <dir>] transcribe <target_dir_or_file> [--backend whisper\|whisper-cli\|parakeet\|parakeet-onnx\|mock] [--model <name>] [--model-dir <dir>] [--offline] [--allow-custom-model] [--overwrite]` | Transcribe an archived session package or single audio file into `transcripts/` (`TXT`, `JSON`, `SRT`, `VTT`, `words.json`, and `index.md`) | Writes transcript sidecars (`$0` local inference) |
| `legends-ambient [--archive-root <dir>] recover (--source <dir> \| --device) [--device-label <label>] [--transcript <file>] [--latest-tail 15] [--predecessor-tail 5]` | Analyze split-file rollover boundaries and mid-thought continuation words (`and`, `but`, `because`, `then`) to produce a prompt-recovery plan | Read-only (emits JSON plan) |
| `legends-ambient [--archive-root <dir>] distill <transcript.json_or_txt> [--vault <obsidian_dir>] [--slug <note_slug>] [--overwrite]` | Extract action items, decisions, and recurring themes from a transcript and format or write a Markdown note with audio provenance | Writes `.md` note if `--vault` is given, else stdout |

## 4. Shared Parakeet ASR Allowlist Parity with `legends-hyperyap`

Both `legends-ambient-intelligence` (passive batch/USB audio ingestion) and `legends-hyperyap` (live push-to-talk dictation) enforce an explicit ASR model allowlist and fail-closed symlink/path validation so untrusted model paths cannot be loaded silently:

| `legends-ambient-intelligence` NeMo ID | Shared ONNX INT8 IDs (`legends-hyperyap` & `sherpa-onnx`) | Language Scope | Runtime Notes |
| --- | --- | --- | --- |
| `nvidia/parakeet-tdt-0.6b-v3` (default) | `parakeet-tdt-0.6b-v3`, `parakeet-tdt-0.6b-v3-int8`, `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | Multilingual | Auto-falls back to local v3 ONNX weights via `sherpa-onnx` when CUDA/NeMo is absent |
| `nvidia/parakeet-tdt-0.6b-v2` | `parakeet-tdt-0.6b-v2`, `parakeet-tdt-0.6b-v2-smcleod-int8`, `parakeet-tdt-0.6b-v2-int8`, `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` | English-focused | Aligned with HyperYap's pinned v2 INT8 model ID and standard split ONNX cache names |
| None (HyperYap ONNX pilot) | `parakeet-unified-en-0.6b-smoothquant-pilot-int8` | English-focused | Allowlisted for ONNX parity |

- **ONNX layout note**: `sherpa-onnx` requires split transducer ONNX weights (`encoder(.int8).onnx`, `decoder(.int8).onnx`, `joiner(.int8).onnx`, and `tokens.txt`), whereas `legends-hyperyap` uses fused `decoder_joint-model.int8.onnx` + `vocab.txt`. If pointed at a fused HyperYap directory, `legends-ambient` reports the layout mismatch clearly instead of crashing with an opaque ONNX error.
- **Symlink & untrusted path refusal**: Model directories, nested model files, and audio inputs reject symlinks, NTFS junctions/reparse points, path traversal (`..`), tiny stubs (`< 64` bytes), and HTML error pages fail-closed. Non-allowlisted model identifiers or directory names require explicit `--allow-custom-model`.

## 5. Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `LEGENDS_AMBIENT_ARCHIVE` | Root directory for deduplicated audio archives | `~/.legends-ambient/archive` |
| `LEGENDS_AMBIENT_DEVICE_LABEL` | USB hardware recorder volume label | `KT5000` |
| `LEGENDS_AMBIENT_MODEL` | Default ASR model name | `base` |
| `LEGENDS_AMBIENT_WHISPER_MODEL_DIR` / `WHISPER_CPP_MODEL_DIR` | Local directory containing allowlisted `ggml-<model>.bin` files for `whisper-cli` | `~/.legends-ambient/models/whisper` |
| `LEGENDS_AMBIENT_WHISPER_CLI_MODEL` | Explicit path to a validated `ggml-<model>.bin` file for `whisper-cli` | None |
| `LEGENDS_AMBIENT_PARAKEET_ONNX_DIR` / `LEGENDS_AMBIENT_MODEL_DIR` | Local directory containing validated `sherpa-onnx` Parakeet ONNX weights | `~/.legends-ambient/models/parakeet` |

## 6. Standard Operating Procedure

1. **Readiness check**: Run `legends-ambient doctor --offline --json` (add `--model-dir <dir>` if using local `whisper-cli` or `sherpa-onnx` model files).
2. **Non-destructive ingestion**:
   - Preview first with `legends-ambient ingest --source <dir> --what-if` (or `--device --what-if`).
   - Archive new recordings with `legends-ambient ingest --source <dir> --slug <session-slug>` (add `--device --eject` when ingesting from a USB voice recorder so the volume is cleanly locked, dismounted, and ejected before unplugging).
3. **Offline transcription**:
   - Portable Whisper (`faster-whisper`, `whisper-cli`, or legacy `whisper`): `legends-ambient transcribe <package_dir> --backend whisper --offline` (or `--backend whisper-cli --model-dir <ggml_dir>`).
   - Parakeet (NeMo CUDA or automatic CPU ONNX fallback via `sherpa-onnx`): `legends-ambient transcribe <package_dir> --backend parakeet --model-dir <onnx_dir> --offline` (or `--backend parakeet-onnx` to force CPU ONNX).
   - Deterministic offline test run: `legends-ambient transcribe <package_dir> --backend mock`.
4. **Rollover recovery & vault distillation**:
   - If a thought spans 15-minute recorder split files, run `legends-ambient recover --source <dir> --transcript <latest.txt>`.
   - Export structured notes to your Markdown vault with `legends-ambient distill <transcript.json> --vault <vault_dir> --slug <note-slug>`.

## 7. EDR and Security Guardrails

- **No hidden consoles or PowerShell/WMI subprocesses**: Never spawn `powershell.exe`, `wmic.exe`, `cmd.exe`, hidden console windows, or execution-policy bypass shell wrappers. On Windows, USB volume discovery and safe ejection use direct Win32 `kernel32` volume APIs (`GetLogicalDrives`, `GetVolumeInformationW`, `DeviceIoControl`) in `src/legends_ambient/ingest/device_source.py`.
- **Explicit argv & bounded capture**: Every CLI subprocess (`whisper-cli`, legacy `whisper`, optional `ffmpeg` normalization) executes with `shell=False`, validated argument arrays, execution timeouts, and bounded stdout/stderr/JSON reads.
- **Non-destructive media doctrine**: Never delete, truncate, or modify original recordings on USB hardware recorders or source folders.
- **No credential or browser harvesting**: Never access browser profile databases, DPAPI stores, or third-party credential stores. All transcription and distillation run locally offline.
