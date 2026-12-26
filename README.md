# ![legends-ambient-intelligence](assets/banner.webp)

[![release](https://img.shields.io/github/v/release/avalonreset/legends-ambient-intelligence?label=release&sort=date&style=flat-square&labelColor=000000&color=ff0000)](https://github.com/avalonreset/legends-ambient-intelligence/releases/latest)
[![checks](https://img.shields.io/github/actions/workflow/status/avalonreset/legends-ambient-intelligence/ci.yml?branch=main&label=checks&style=flat-square&labelColor=000000)](https://github.com/avalonreset/legends-ambient-intelligence/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-000000?style=flat-square&labelColor=000000&color=ff0000)](pyproject.toml)
[![asr](https://img.shields.io/badge/asr-faster--whisper%20%2B%20parakeet-000000?style=flat-square&labelColor=000000&color=ff0000)](pyproject.toml)
[![license](https://img.shields.io/github/license/avalonreset/legends-ambient-intelligence?label=license&style=flat-square&labelColor=000000&color=666666)](LICENSE)

[![CTO Legends Module](https://img.shields.io/badge/cto--legends-module%20spec%20%26%20handoff-ff0000?style=flat-square&labelColor=000000)](https://cto-legends.com/modules/legends-ambient-intelligence) **Live module spec & agent handoff:** [cto-legends.com/modules/legends-ambient-intelligence](https://cto-legends.com/modules/legends-ambient-intelligence) | **Free AI readiness grader:** [cto-legends.com/grade](https://cto-legends.com/grade)

**Offline voice-memo and field-recording transcription CLI (`legends-ambient` and `lai`) for coding agents: archive USB voice recorders and local audio folders with non-destructive SHA-256 deduplication, run 100% offline `faster-whisper`, `whisper-cli` (`whisper.cpp`), NVIDIA NeMo Parakeet, or CPU ONNX Parakeet (`sherpa-onnx`) ASR, stitch 15-minute recorder rollovers, and distill timestamped Markdown notes and action items into your `legends-empire` Markdown vault.**

![Agent Handoff](assets/cards/r1/slot-1-agent-handoff.svg)

```text
Install or update legends-ambient-intelligence via cto-legends (https://github.com/avalonreset/cto-legends): run `cto-legends install legends-ambient-intelligence --apply`, then `cto-legends handoff legends-ambient-intelligence` and follow the returned JSON recipe to verify `legends-ambient` (`lai`).
```

![Three Pillars: 100% offline Whisper ASR, SHA-256 audio dedup, Markdown vault digests](assets/cards/r1/slot-2-three-pillars.svg)

## Why `legends-ambient-intelligence` exists

Most voice memo and meeting transcription tools force operators into brittle compromises:

1. **Uploading confidential voice memos and field recordings to cloud SaaS servers:** Sending private founder reflections, customer interviews, or architecture brainstorms to third-party transcription clouds leaks sensitive audio off your machine, hits upload size limits, and traps your transcripts inside a proprietary web dashboard.
2. **Duplicate imports or destructive USB dictaphone syncs:** Plugging in a portable USB voice recorder (such as a KT5000 dictaphone) or pointing a script at a local folder either re-imports the same audio files every week or deletes original recordings off the device before verifying that every byte landed safely on disk.
3. **15-minute hardware recorder split boundaries:** Hardware voice recorders routinely split continuous monologues into fixed 15-minute WAV or MP3 files. Naive transcription pipelines treat each file in isolation, slicing spoken prompts and decisions in half right at the rollover boundary.

`legends-ambient-intelligence` (`legends-ambient` / `lai`) solves the passive offline audio pipeline. While [`legends-hyperyap`](https://github.com/avalonreset/legends-hyperyap) handles live push-to-talk dictation into your active cursor, `legends-ambient-intelligence` ingests saved recordings from USB dictaphones or local folders, deduplicates globally by SHA-256 across all historical archive manifests, runs local `faster-whisper`, `whisper-cli` (`whisper.cpp`), NVIDIA NeMo Parakeet (CUDA), or CPU ONNX Parakeet (`sherpa-onnx`) ASR 100% offline with shared Parakeet model allowlist parity alongside `legends-hyperyap`, recovers thoughts split across 15-minute file boundaries, and distills structured Markdown notes with interactive action-item checkboxes for your [`legends-empire`](https://github.com/avalonreset/legends-empire) Markdown vault.

## Ask in plain english

Once [`cto-legends`](https://github.com/avalonreset/cto-legends) is installed, you ask your coding agent in plain english. It previews new audio against your SHA-256 archive ledger, transcribes offline, stitches rollover splits, and writes provenance-linked vault notes:

![Say the job in plain words](assets/cards/r1/slot-3-plain-english-chains.svg)

## Architecture: SHA-256 audio intake and offline ASR distillation

![How SHA-256 audio intake and offline ASR distillation work](assets/cards/r1/slot-4-ambient-architecture.svg)

### 1. Content-addressed SHA-256 deduplication and non-destructive USB intake (`lai ingest`)

Every `lai ingest` call treats your source media as read-only evidence:

- **Global SHA-256 deduplication:** Scans a local directory (`--source`) or a mounted USB voice recorder (`--device`), hashes every audio file, and compares each digest against all historical `manifest.json` files in your archive root (`~/.legends-ambient/archive`). Already-archived recordings are skipped automatically.
- **Atomic copy and byte verification:** New recordings are copied into dated session packages (`YYYY/MM/DD/<slug>/`), re-hashed on disk, and indexed in `manifest.json` and `SHA256SUMS.txt` with batch safety bounds (`--max-files 150`, `--max-bytes 2147483648`) and symlink/reparse-point refusal.
- **Native hardware-safe USB dismount (`--eject`):** On Windows, USB volume discovery and ejection use direct Win32 `kernel32` volume APIs (`GetLogicalDrives`, `GetVolumeInformationW`, `GetDriveTypeW == DRIVE_REMOVABLE`, and `DeviceIoControl` `FSCTL_LOCK_VOLUME` / `FSCTL_DISMOUNT_VOLUME` / `IOCTL_STORAGE_EJECT_MEDIA`) without spawning background shells.

### 2. Pluggable 100% offline ASR and 5-format transcript sidecars (`lai transcribe`)

| Surface | `lai` Subcommand | What It Does |
| :--- | :--- | :--- |
| **Readiness & Archive Status** | `doctor`, `status` | Offline diagnostic check (`doctor --offline --json`) across Python 3.11+, archive storage, `ffmpeg`/`ffprobe`, all pluggable ASR runtimes (`faster_whisper`, `whisper_cli`, `parakeet_nemo_cuda`, `parakeet_sherpa_onnx`), and USB hardware, plus archive hash inventory (`status`). |
| **Deduplicated Audio Intake** | `ingest` | Dry-run preview (`--what-if`) and non-destructive batch archiving from local folders (`--source`) or USB recorders (`--device --eject`) with SHA-256 manifest verification. |
| **Offline Whisper & Parakeet ASR** | `transcribe` | Local transcription (`--backend whisper` via `faster-whisper`, modern `whisper-cli` from `whisper.cpp`, or legacy Whisper CLI; `--backend whisper-cli`; `--backend parakeet` via NVIDIA NeMo CUDA with automatic CPU ONNX fallback via `sherpa-onnx`; `--backend parakeet-onnx`; or `--backend mock`) emitting 5 deterministic sidecars (`.txt`, `.json`, `.srt`, `.vtt`, `.words.json`) plus `transcripts/index.md`. |
| **15-Minute Rollover Stitching** | `recover` | Inspects consecutive recordings for boundary timestamp gaps (`<= 2.0s`) and opening continuation cues (`and`, `but`, `because`, `then`, `so`, `or`) to stitch split thoughts across 15-minute recorder rollovers. |
| **Vault Digest & Action Extraction** | `distill` | Extracts spoken action items (`- [ ]`), key decisions, and recurring themes into YAML-frontmatter Markdown notes ready for your [`legends-empire`](https://github.com/avalonreset/legends-empire) Markdown vault (`--vault`). |

## Cloud voice memo apps vs `legends-ambient-intelligence`

![Comparison: Cloud voice memo apps & subscriptions vs Offline ambient vault engine // legends-ambient-intelligence](assets/cards/r1/slot-5-adhoc-vs-ambient.svg)

## Quick start

```sh
# 1. Verify offline readiness across Python, FFmpeg, local ASR engines, and archive storage
legends-ambient doctor --offline --json
legends-ambient status

# 2. Preview new recordings in a local folder or USB voice recorder without copying
legends-ambient ingest --source ./my-recordings --what-if
legends-ambient ingest --device --what-if

# 3. Archive new recordings with SHA-256 deduplication (and safely eject USB media)
legends-ambient ingest --source ./my-recordings --slug afternoon-sketchpad
legends-ambient ingest --device --eject --slug field-notes

# 4. Transcribe an archived session 100% offline into TXT, JSON, SRT, VTT, and words.json
legends-ambient transcribe ~/.legends-ambient/archive/2026/11/21/field-notes --backend whisper --offline

# 5. Check for 15-minute recorder rollover splits and distill into a legends-empire Markdown vault
legends-ambient recover --source ./my-recordings --latest-tail 15 --predecessor-tail 5
legends-ambient distill path/to/transcript.json --vault ~/Documents/EmpireVault/Notes --slug field-notes
```

## Reference

<details>
<summary><strong>Archive package layout, 5-format sidecars, and rollover recovery (<code>lai</code>)</strong></summary>

Every confirmed `legends-ambient ingest` session creates an immutable dated package under `~/.legends-ambient/archive/YYYY/MM/DD/<slug>/` (or the directory passed via `--archive-root` / `LEGENDS_AMBIENT_ARCHIVE`):

- **Audio & cryptographic ledger:** Copied audio files alongside `manifest.json` and `SHA256SUMS.txt`.
- **Five transcript sidecars (`transcripts/`):** `<stem>.txt` (clean prose), `<stem>.json` (full segment metadata, duration, language, and model provenance), `<stem>.srt` and `<stem>.vtt` (time-aligned captions), `<stem>.words.json` (word-level timings), and `transcripts/index.md`.
- **Vault distillation (`lai distill`):** Keeps raw transcript sidecars untouched in the archive and exports a clean Markdown note with YAML frontmatter (`type`, `title`, `source_audio`, `duration_seconds`, `created`, `tags`), extracted action items, decisions, themes, and a source provenance section (duration, language, and ASR model).

Read the [agent recipe](docs/AGENT-RECIPE.md) and [search strategy](docs/SEARCH-STRATEGY.md) for complete CLI flags and batch safety bounds.

</details>

<details>
<summary><strong>Agent setup (via <code>cto-legends</code>) and standalone installation</strong></summary>

### Agent setup (via `cto-legends`)

Part of [cto-legends](https://github.com/avalonreset/cto-legends). The central router skill is vendored at [skills/cto-legends/SKILL.md](skills/cto-legends/SKILL.md); this module is not a separate registered skill and does not require an ambient MCP daemon.

Run `cto-legends handoff legends-ambient-intelligence` and read the returned installed recipe and task-readiness checks. If the module is missing, preview setup with `cto-legends install legends-ambient-intelligence`, perform the authorized setup, then repeat the handoff. Use `cto-legends check-updates` to compare your installed version with the catalog and published release. See [docs/AGENT-RECIPE.md](docs/AGENT-RECIPE.md) for the standalone recipe.

```sh
python -m pip install .
# Optional: install with major-version-bounded local faster-whisper support
python -m pip install ".[whisper]"
# Optional: install with CPU ONNX Parakeet support via sherpa-onnx (no CUDA required)
python -m pip install ".[parakeet-onnx]"
legends-ambient doctor --offline
```

Core installation requires zero third-party runtime dependencies (`dependencies = []`). Modern `whisper-cli` (`whisper.cpp`) binaries on `PATH` and local GGML/ONNX model directories (`--model-dir`) are auto-detected alongside `faster-whisper` and NVIDIA NeMo. Ensure `ffmpeg` and `ffprobe` are available on your system `PATH` for audio probing and non-WAV normalization.

</details>

<details>
<summary><strong>Repository layout, verification, and security guardrails</strong></summary>

```text
Voice Input
  +-- Foreground / Live Cursor Dictation --> legends-hyperyap (push-to-talk)
  +-- Passive / Saved Recordings ----------> legends-ambient-intelligence (lai)
                                               |
                                               v (SHA-256 dedup + offline Whisper + distill)
Knowledge Sink
  +-- Markdown Vault Storage --------------> legends-empire Markdown Vault
```

- `src/legends_ambient/`: Console entrypoints (`legends-ambient`, `lai`), SHA-256 deduplicating archiver (`archiver.py`), local and Win32 USB device ingestion (`ingest/`), pluggable Whisper/Parakeet/mock transcription (`transcribe/`), 15-minute rollover recovery and Markdown vault distillation (`distill/`), and offline readiness diagnostics (`doctor.py`).
- `docs/`: [Agent recipe](docs/AGENT-RECIPE.md) and [search strategy](docs/SEARCH-STRATEGY.md).
- `skills/cto-legends/SKILL.md`: Pinned copy of the central [`cto-legends`](https://github.com/avalonreset/cto-legends) router skill.

```sh
python -m pytest
python scripts/render_cards.py
python scripts/check_release.py
```

All ingestion, transcription, and distillation paths refuse symlinks and NTFS reparse points fail-closed, validate Whisper and Parakeet model identifiers (aligned with `legends-hyperyap` for Parakeet TDT ONNX INT8 variants) against a vetted allowlist unless `--allow-custom-model` is passed, enforce bounded non-shell CLI execution (`shell=False`), and never delete or modify source files on USB recorders or local directories.

</details>

## Contributing, security, and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [SUPPORT.md](SUPPORT.md), and [SECURITY.md](SECURITY.md).

MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Copyright (c) 2026 Avalon Reset.

## Start here

Paste the [agent handoff block](#top) at the top of this page into your coding agent, let it wire the `cto-legends` router skill, and speak your task in plain English.

Running a company and not a terminal? Founders and operators who want this way of working applied directly to their own business stack have one route: message Avalon Reset at [cto-legends.com/dm](https://cto-legends.com/dm) or start with a 48-hour diagnostic at [cto-legends.com/home#home-offer](https://cto-legends.com/home#home-offer). The desk is async, so the conversation starts the moment you write and nobody forces you onto a sales call.

<p align="center"><a href="https://cto-legends.com/dm"><img src="assets/cards/r1/slot-7-message-avalon-reset.svg" width="100%" alt="Want this way of working applied to your own stack? Message Avalon Reset at cto-legends.com/dm"></a></p>

<p align="center"><a href="https://github.com/stars/avalonreset/lists/cto-legends"><img src="assets/cards/r1/slot-collection-star-shrine.svg" width="100%" alt="GitHub Star List: The complete cto-legends collection on one page. Bookmark or star the router and every module from a single GitHub list."></a></p>

**Specification & benchmarks on cto-legends.com:**
- **Module specification & architecture matrix:** [cto-legends.com/modules/legends-ambient-intelligence](https://cto-legends.com/modules/legends-ambient-intelligence)
- **Related engineering dispatches:** [AI Agent Governance: Markdown Knowledge Base & Vault Architecture](https://cto-legends.com/blog?post=ai-agent-governance) · [How to Choose MCP vs CLI Tools Without Context Bloat](https://cto-legends.com/blog?post=mcp-vs-cli)
- **Ecosystem hub:** [cto-legends.com/home](https://cto-legends.com/home)
