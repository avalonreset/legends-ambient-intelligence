# Changelog

All notable changes to `legends-ambient-intelligence` will be documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [0.2.0] - 2026-12-03

### Added
- Added modern `whisper-cli` (`ggml-org/whisper.cpp v1.9.6`) detection and safe non-shell invocation (`--backend whisper-cli` and automatic fallback under `--backend whisper`) with strict argument validation, allowlisted GGML model resolution (`--model-dir`, `LEGENDS_AMBIENT_WHISPER_MODEL_DIR`, `LEGENDS_AMBIENT_WHISPER_CLI_MODEL`), and bounded stdout/stderr/JSON capture.
- Added optional CPU/ONNX Parakeet backend via `sherpa-onnx` (`[parakeet-onnx]` extra pinned to `sherpa-onnx>=2.0.0,<3`) with automatic fallback from NVIDIA NeMo CUDA on CPU-only machines and explicit `--backend parakeet-onnx` / `SherpaOnnxParakeetTranscriber` support.
- Added shared Parakeet ASR allowlist parity with `legends-hyperyap` (`nvidia/parakeet-tdt-0.6b-v3`, `nvidia/parakeet-tdt-0.6b-v2`, `parakeet-tdt-0.6b-v2`, `parakeet-tdt-0.6b-v3`, `parakeet-tdt-0.6b-v2-smcleod-int8`, `parakeet-tdt-0.6b-v2-int8`, `parakeet-tdt-0.6b-v3-int8`, `parakeet-unified-en-0.6b-smoothquant-pilot-int8`, and `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2/v3-int8`) with fail-closed symlink, reparse-point, stub, and HTML error-page refusal.
- Upgraded `legends-ambient doctor` to report honest readiness across all four pluggable ASR runtimes (`faster_whisper`, `whisper_cli`, `parakeet_nemo_cuda`, `parakeet_sherpa_onnx`) alongside summary checks (`whisper_asr`, `parakeet_asr`), optional `--model-dir` verification, and `--allow-custom-model`.

### Changed
- Bounded the optional `[whisper]` extra in `pyproject.toml` to `faster-whisper>=1.0.0,<2` to prevent silent major-version breakage across upstream `ctranslate2` releases while preserving zero mandatory core runtime dependencies (`dependencies = []`).
- Accepted `--archive-root` both before and after CLI subcommands without clobbering a top-level value when omitted on the subcommand.
- Enforced LF normalization via `* text=auto eol=lf` in `.gitattributes`.
- Updated `docs/AGENT-RECIPE.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `AGENTS.md`, and `CITATION.cff` with multi-backend ASR setup, `whisper-cli`, CPU ONNX Parakeet, and `legends-hyperyap` ASR parity documentation.

### Fixed
- Fixed `recover` split-rollover boundary calculation on non-UTC hosts by interpreting naive hardware-filename timestamps in the host's local timezone before converting to UTC while leaving timezone-aware ISO timestamps untouched.
- Fixed `doctor --model-dir` silently hiding `whisper_cli` GGML model discovery (`INFO`) and symlink/HTML validation errors (`WARN`) when `whisper-cli` is absent from `PATH`.
- Fixed `transcribe --backend parakeet-onnx` masking specific `--model-dir` validation errors (untrusted directory, fused HyperYap layout, symlink/junction, HTML stub) behind a generic unavailable message when `sherpa-onnx` is installed.
- Surfaced explicit symlink/junction refusal errors on `ingest --source` and `recover --source`.

## [0.1.7] - 2026-12-02

- Ship canonical `cto-legends.com` homepage/documentation URLs, sync vendored `cto-legends` router skill pin (`ff90a8bd2348`), and standardize release artifact checksums.

## [0.1.6] - 2026-11-22

- Sync vendored `cto-legends` router skill pin (`69ddc4f68faa`), enforce LF line endings via `.gitattributes`, and standardize release artifact checksums.

## [0.1.5] - 2026-11-21

### Added
- Added `scripts/render_cards.py` and the 7-card outlined Legends Font `r1` SVG suite under `assets/cards/r1/` (`slot-1-agent-handoff.svg`, `slot-2-three-pillars.svg`, `slot-3-plain-english-chains.svg`, `slot-4-ambient-architecture.svg`, `slot-5-adhoc-vs-ambient.svg`, `slot-7-message-avalon-reset.svg`, and `slot-collection-star-shrine.svg`).
- Expanded `scripts/check_release.py` and `MANIFEST.in` to validate and package the `assets/cards/r1/*.svg` card suite.

### Changed
- Rewrote `README.md` to the evergreen CTO Legends visual specification with single-command `--apply` agent handoff, plain english operator prompt chains, two-chamber SHA-256 intake and offline ASR distillation architecture, cloud voice-memo comparison matrix, and collapsible `<details>` reference drawers.
- Removed duplicate `assets/collection-star-shrine.svg` in favor of `assets/cards/r1/slot-collection-star-shrine.svg`.

## [0.1.4] - 2026-11-10

### Added
- Added `MANIFEST.in` and `license-files` in `pyproject.toml` so sdist and wheel distributions bundle `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `docs/`, and `skills/cto-legends/SKILL.md`.
- Added `--max-files` (default `150`) and `--max-bytes` (default `2 GiB`) batch caps to `legends-ambient ingest`, plus `1 MiB` manifest read bounds and `25 MiB` transcript read bounds.
- Added `--offline`, `--allow-custom-model`, and `--overwrite` flags to `legends-ambient transcribe`, and `--overwrite` to `legends-ambient distill`.

### Security
- Refused symlinked and NTFS reparse-point files and directories across audio discovery, archiving, transcription, recovery, and Obsidian note export (`CWE-59`, `CWE-61`).
- Enforced strict path-component validation (`validate_device_label`, `_safe_file_slug`) and Windows reserved device name guards to prevent path traversal or drive-relative escapes (`CWE-22`).
- Restricted Whisper and Parakeet model identifiers to vetted allowlists by default (unless `--allow-custom-model` is passed), added `--` option terminators and execution timeouts to subprocess invocations (`CWE-88`, `CWE-400`), and enforced `GetDriveTypeW == DRIVE_REMOVABLE` checks and explicit `ctypes` signatures before Windows USB volume discovery or ejection (`CWE-252`, `CWE-704`).

## [0.1.3] - 2026-11-05

### Added
- Added `docs/AGENT-RECIPE.md` with complete CLI reference and Windows Defender / EDR security guardrails, and expanded security guardrails in `AGENTS.md`.
- Added `--offline` and `--text` flags to `legends-ambient doctor`.
- Added `THIRD_PARTY_NOTICES.md`, `assets/manifest.json`, and `scripts/check_release.py`.

### Removed
- Removed legacy `bin/lai.ps1` wrapper and `LEGENDS.md` shim in favor of the standard `legends-ambient` / `lai` entrypoints and `docs/AGENT-RECIPE.md`.

## [0.1.2] - 2026-11-04

### Changed
- Replace Windows `powershell` / WMI `Win32_Volume` subprocess calls in `find_mounted_device()` and `eject_volume()` with direct Win32 `kernel32` APIs (`GetLogicalDrives`, `GetVolumeInformationW`, and `DeviceIoControl` `FSCTL_LOCK_VOLUME` / `FSCTL_DISMOUNT_VOLUME` / `IOCTL_STORAGE_EJECT_MEDIA`) via `ctypes`, eliminating PowerShell/WMI process spawning and fixing volume dismount exit-status checking.

## [0.1.1] - 2026-10-29

### Changed
- Raise minimum supported Python runtime to Python 3.11 (`requires-python = ">=3.11"`) across package metadata, offline `doctor` checks, and CI.
- Harden GitHub Actions workflows with 40-character commit SHA action pins, explicit `contents: read` permissions, and `pip>=26.2.2` before package installation.

## [0.1.0] - 2026-09-25 - Router-native reset

### Changed
- Reset to the router-native generation: `cto-legends` is the only registered skill, this repo vendors a pinned copy at `skills/cto-legends/SKILL.md` (router commit `6975dcbf073e5eec7a30ce6a04a6975238c61158`).
- Removed the per-module skill surface: `skills/legends-ambient-intelligence/` and its `src/` and `build/` mirrors, plus `bin/setup-multi-agent.ps1`.
- Added the contract agent block to `README.md`, `.legends-module`, and contract CI.

## [0.1.0] - 2026-09-24

### Added
- Initial public modular release of `legends-ambient-intelligence`.
- Dual-input ingestion supporting local directories (computer mic captures, voice memo drops) and removable hardware voice recorders (KT5000 / USB mass storage).
- Content-addressable SHA-256 deduplication and dated package archiving (`manifest.json`, `SHA256SUMS.txt`).
- Non-destructive ingestion doctrine ensuring source recording media are never deleted.
- Automatic USB volume detection and safe dismount/ejection.
- Pluggable ASR engine supporting local Whisper (`faster-whisper` and CLI), NVIDIA NeMo Parakeet, and deterministic offline mock.
- Full sidecar transcript generation: TXT, JSON, SRT, VTT, and word-level timestamps (`words.json`).
- Lost prompt recovery algorithm detecting split rollover boundaries and mid-thought continuation cues (`and`, `but`, `because`, `then`).
- Knowledge distillation engine extracting candidate action items, decisions, and top themes.
- Direct Obsidian markdown vault export linking audio evidence, duration, and provenance.
- Offline `doctor` command checking Python environment, audio binaries (ffmpeg/ffprobe), and ASR availability.
- Sanitized, portable agent skill for Grok, Codex, Gemini, Claude, and Cursor.
