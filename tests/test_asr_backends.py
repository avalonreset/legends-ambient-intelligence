"""Hermetic unit tests for whisper-cli, sherpa-onnx Parakeet, allowlists, and bounded subprocesses."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from unittest import mock
import wave

from legends_ambient.transcribe._runtime import BoundedCommandResult, run_bounded_subprocess
from legends_ambient.transcribe.engine import Transcriber
from legends_ambient.transcribe.parakeet_backend import (
    ALLOWED_NEMO_PARAKEET_MODELS,
    ALLOWED_ONNX_PARAKEET_MODELS,
    ALLOWED_PARAKEET_MODELS,
    HYPERYAP_PARAKEET_PARITY_MAP,
    ParakeetTranscriber,
    SherpaOnnxParakeetTranscriber,
    detect_parakeet_runtimes,
    validate_sherpa_parakeet_model_dir,
)
from legends_ambient.transcribe.whisper_backend import (
    ALLOWED_WHISPER_GGML_FILENAMES,
    ALLOWED_WHISPER_MODELS,
    WhisperTranscriber,
    detect_whisper_runtimes,
    resolve_whisper_cli_model,
)


def _write_pcm16_wav(path: Path, *, sample_rate: int = 16000, channels: int = 1, frames: int = 1600) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [int(1000 * ((i % 16) - 8) / 8) for i in range(frames * channels)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _create_valid_sherpa_onnx_dir(parent: Path, model_id: str = "parakeet-tdt-0.6b-v3-int8") -> Path:
    model_dir = parent / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (model_dir / name).write_bytes(b"ONNX_BINARY_WEIGHTS_" + (b"\x01\x02\x03\x04" * 32))
    (model_dir / "tokens.txt").write_text("<blk> 0\n\u2581hello 1\n\u2581world 2\n", encoding="utf-8")
    return model_dir


class TestPackagingBounds(unittest.TestCase):
    def test_pyproject_keeps_zero_core_deps_and_bounded_optional_extras(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = data["project"]
        self.assertEqual(project["dependencies"], [])
        extras = project["optional-dependencies"]
        self.assertEqual(extras["whisper"], ["faster-whisper>=1.0.0,<2"])
        self.assertEqual(extras["parakeet-onnx"], ["sherpa-onnx>=2.0.0,<3"])


class TestBoundedSubprocess(unittest.TestCase):
    def test_run_bounded_subprocess_caps_output_and_avoids_shell(self):
        res = run_bounded_subprocess(
            [sys.executable, "-c", "import sys; sys.stdout.write('A' * 4096); sys.stderr.write('B' * 4096)"],
            timeout=10.0,
            max_output_bytes=128,
        )
        self.assertEqual(res.returncode, 0)
        self.assertEqual(len(res.stdout), 128)
        self.assertEqual(len(res.stderr), 128)
        self.assertTrue(res.stdout_truncated)
        self.assertTrue(res.stderr_truncated)

    def test_run_bounded_subprocess_rejects_control_chars_and_enforces_timeout(self):
        with self.assertRaises(ValueError):
            run_bounded_subprocess([sys.executable, "-c", "print(1)\nprint(2)"], timeout=5.0)
        with self.assertRaises(ValueError):
            run_bounded_subprocess([], timeout=5.0)
        with self.assertRaises(subprocess.TimeoutExpired):
            run_bounded_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                timeout=0.15,
            )


class TestWhisperCliBackend(unittest.TestCase):
    def test_detect_whisper_runtimes_prefers_whisper_cli_over_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "models"
            model_dir.mkdir()
            ggml = model_dir / "ggml-base.bin"
            ggml.write_bytes(b"GGML" + (b"\x00" * 128))

            def fake_which(name: str):
                if name == "whisper-cli":
                    return "/usr/local/bin/whisper-cli"
                if name == "whisper":
                    return "/usr/local/bin/whisper"
                return None

            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", side_effect=fake_which
            ):
                status = detect_whisper_runtimes(model_name="base", model_dir=model_dir)
                self.assertFalse(status.faster_whisper_installed)
                self.assertEqual(status.whisper_cli_bin, "/usr/local/bin/whisper-cli")
                self.assertEqual(status.whisper_cli_model, ggml.resolve())
                self.assertIsNone(status.whisper_cli_model_error)
                self.assertEqual(status.active_runtime, "whisper_cli")
                self.assertEqual(status.detected_runtimes, ["whisper_cli", "whisper_legacy_cli"])

    def test_whisper_cli_invocation_and_json_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audio = tmp_path / "memo.wav"
            _write_pcm16_wav(audio)
            model_dir = tmp_path / "ggml"
            model_dir.mkdir()
            ggml = model_dir / "ggml-small.en-q8_0.bin"
            ggml.write_bytes(b"GGML_SMALL_EN_" + (b"\x11" * 128))

            captured_cmd: list[str] = []

            def fake_run(cmd, *, timeout, max_output_bytes, env=None):
                captured_cmd.extend(cmd)
                of_idx = cmd.index("-of")
                out_json = Path(f"{cmd[of_idx + 1]}.json")
                payload = {
                    "result": {"language": "en"},
                    "transcription": [
                        {
                            "timestamps": {"from": "00:00:00,000", "to": "00:00:02,500"},
                            "offsets": {"from": 0, "to": 2500},
                            "text": " Ship the offline ASR upgrade.",
                            "tokens": [
                                {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}, "p": 0.99},
                                {"text": " Ship", "offsets": {"from": 100, "to": 400}, "p": 0.95},
                                {"text": " offline", "offsets": {"from": 500, "to": 1200}, "p": 0.91},
                            ],
                        },
                        {
                            "timestamps": {"from": "00:00:02,500", "to": "00:00:04,250"},
                            "text": " Second segment from timestamps.",
                        },
                    ],
                }
                out_json.write_text(json.dumps(payload), encoding="utf-8")
                return BoundedCommandResult(returncode=0, stdout="ok", stderr="")

            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/opt/bin/whisper-cli" if name == "whisper-cli" else None,
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                side_effect=fake_run,
            ):
                transcriber = WhisperTranscriber(
                    model_name="small.en",
                    runtime="auto",
                    model_dir=model_dir,
                    offline=True,
                )
                self.assertTrue(transcriber.is_available())
                self.assertEqual(transcriber.detected_runtime(), "whisper_cli")
                res = transcriber.transcribe(audio)

            self.assertEqual(captured_cmd[0], "/opt/bin/whisper-cli")
            self.assertEqual(captured_cmd[1:3], ["-m", str(ggml.resolve())])
            self.assertEqual(captured_cmd[3:5], ["-f", str(audio.resolve())])
            self.assertIn("-oj", captured_cmd)
            self.assertEqual(res.model, "whisper-cli-small.en")
            self.assertEqual(res.language, "en")
            self.assertAlmostEqual(res.duration_seconds, 4.25, places=2)
            self.assertEqual(res.text, "Ship the offline ASR upgrade. Second segment from timestamps.")
            self.assertEqual(len(res.segments), 2)
            self.assertEqual([w.word for w in res.segments[0].words], ["Ship", "offline"])
            self.assertAlmostEqual(res.segments[1].start, 2.5, places=2)

    def test_whisper_cli_refuses_untrusted_model_html_stub_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rogue_bin = tmp_path / "rogue-model.bin"
            rogue_bin.write_bytes(b"GGML" + (b"\x01" * 128))
            with self.assertRaises(ValueError):
                resolve_whisper_cli_model(model_name="base", model_path=rogue_bin, allow_custom_model=False)
            # Custom opt-in permits explicit valid .bin
            self.assertEqual(
                resolve_whisper_cli_model(model_name="base", model_path=rogue_bin, allow_custom_model=True),
                rogue_bin.resolve(),
            )

            html_bin = tmp_path / "ggml-base.bin"
            html_bin.write_bytes(b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>" + (b" " * 64))
            with self.assertRaises(ValueError):
                resolve_whisper_cli_model(model_name="base", model_dir=tmp_path)

            tiny_bin = tmp_path / "ggml-tiny.bin"
            tiny_bin.write_bytes(b"short")
            with self.assertRaises(ValueError):
                resolve_whisper_cli_model(model_name="tiny", model_dir=tmp_path)

            # Symlink refusal on model_dir and model_path (portable via is_symlink_or_reparse patch)
            with mock.patch(
                "legends_ambient.transcribe.whisper_backend.is_symlink_or_reparse", return_value=True
            ):
                with self.assertRaises(ValueError):
                    WhisperTranscriber(model_name="base", model_dir=tmp_path)
                with self.assertRaises(ValueError):
                    WhisperTranscriber(model_name="base", model_path=rogue_bin)
                with self.assertRaises(ValueError):
                    resolve_whisper_cli_model(model_name="base", model_dir=tmp_path)

            # Strict argument validation
            for bad_name in ("", "--evil", "base\n--flag", "../base", "dir/base"):
                with self.assertRaises(ValueError):
                    WhisperTranscriber(model_name=bad_name)
            with self.assertRaises(ValueError):
                WhisperTranscriber(model_name="base", runtime="invalid_runtime")
            self.assertIn("ggml-base.bin", ALLOWED_WHISPER_GGML_FILENAMES)
            self.assertIn("large-v3-turbo", ALLOWED_WHISPER_MODELS)

    def test_whisper_cli_missing_model_and_nonzero_exit_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audio = tmp_path / "memo.wav"
            _write_pcm16_wav(audio)
            empty_models = tmp_path / "empty_models"
            empty_models.mkdir()

            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/opt/bin/whisper-cli" if name == "whisper-cli" else None,
            ), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LEGENDS_AMBIENT_WHISPER_MODEL_DIR", None)
                os.environ.pop("WHISPER_CPP_MODEL_DIR", None)
                os.environ.pop("LEGENDS_AMBIENT_WHISPER_CLI_MODEL", None)
                transcriber = WhisperTranscriber(
                    model_name="base",
                    runtime="whisper_cli",
                    model_dir=empty_models,
                )
                with self.assertRaises(RuntimeError) as ctx:
                    transcriber.transcribe(audio)
                self.assertIn("ggml-base.bin", str(ctx.exception))

            (empty_models / "ggml-base.bin").write_bytes(b"GGML" + (b"\x02" * 128))
            with mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/opt/bin/whisper-cli" if name == "whisper-cli" else None,
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                return_value=BoundedCommandResult(returncode=2, stdout="", stderr="failed to decode"),
            ):
                transcriber = WhisperTranscriber(
                    model_name="base",
                    runtime="whisper_cli",
                    model_dir=empty_models,
                )
                with self.assertRaises(RuntimeError) as ctx:
                    transcriber.transcribe(audio)
                self.assertIn("failed to decode", str(ctx.exception))

    def test_whisper_cli_timeout_and_legacy_whisper_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audio = tmp_path / "memo.wav"
            _write_pcm16_wav(audio)
            models = tmp_path / "models"
            models.mkdir()
            (models / "ggml-base.bin").write_bytes(b"GGML" + (b"\x03" * 128))

            with mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/opt/bin/whisper-cli" if name == "whisper-cli" else None,
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                side_effect=subprocess.TimeoutExpired(cmd=["whisper-cli"], timeout=1.0),
            ):
                transcriber = WhisperTranscriber(
                    model_name="base",
                    runtime="whisper_cli",
                    model_dir=models,
                    timeout=1.0,
                )
                with self.assertRaises(RuntimeError) as ctx:
                    transcriber.transcribe(audio)
                self.assertIn("timed out", str(ctx.exception))

            # Legacy whisper CLI fallback with offline=True sets HF_HUB_OFFLINE=1
            captured_env: list[dict | None] = []
            captured_cmd: list[str] = []

            def fake_legacy(cmd, *, timeout, max_output_bytes, env=None):
                captured_cmd.extend(cmd)
                captured_env.append(env)
                out_dir = Path(cmd[cmd.index("--output_dir") + 1])
                (out_dir / f"{audio.stem}.json").write_text(
                    json.dumps(
                        {
                            "duration": 1.5,
                            "language": "en",
                            "text": "Legacy whisper transcript.",
                            "segments": [
                                {"id": 0, "start": 0.0, "end": 1.5, "text": "Legacy whisper transcript."}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return BoundedCommandResult(returncode=0, stdout="", stderr="")

            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/whisper" if name == "whisper" else None,
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                side_effect=fake_legacy,
            ):
                legacy = WhisperTranscriber(model_name="base", offline=True)
                self.assertEqual(legacy.detected_runtime(), "whisper_legacy_cli")
                res = legacy.transcribe(audio)

            self.assertIn("--", captured_cmd)
            self.assertIsNotNone(captured_env[0])
            assert captured_env[0] is not None
            self.assertEqual(captured_env[0].get("HF_HUB_OFFLINE"), "1")
            self.assertEqual(res.model, "whisper-legacy-base")
            self.assertEqual(res.text, "Legacy whisper transcript.")


class TestSherpaOnnxParakeetBackend(unittest.TestCase):
    def test_allowlist_parity_with_hyperyap(self):
        self.assertIn("nvidia/parakeet-tdt-0.6b-v3", ALLOWED_NEMO_PARAKEET_MODELS)
        self.assertIn("nvidia/parakeet-tdt-0.6b-v2", ALLOWED_NEMO_PARAKEET_MODELS)
        for hyperyap_id in (
            "parakeet-tdt-0.6b-v2",
            "parakeet-tdt-0.6b-v2-smcleod-int8",
            "parakeet-tdt-0.6b-v2-int8",
            "parakeet-tdt-0.6b-v3",
            "parakeet-tdt-0.6b-v3-int8",
            "parakeet-unified-en-0.6b-smoothquant-pilot-int8",
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        ):
            self.assertIn(hyperyap_id, ALLOWED_ONNX_PARAKEET_MODELS)
            self.assertIn(hyperyap_id, ALLOWED_PARAKEET_MODELS)
        self.assertEqual(
            HYPERYAP_PARAKEET_PARITY_MAP["parakeet-tdt-0.6b-v2"],
            "nvidia/parakeet-tdt-0.6b-v2",
        )
        self.assertEqual(
            HYPERYAP_PARAKEET_PARITY_MAP["parakeet-tdt-0.6b-v3"],
            "nvidia/parakeet-tdt-0.6b-v3",
        )
        self.assertEqual(
            HYPERYAP_PARAKEET_PARITY_MAP["parakeet-tdt-0.6b-v2-smcleod-int8"],
            "nvidia/parakeet-tdt-0.6b-v2",
        )
        self.assertEqual(
            HYPERYAP_PARAKEET_PARITY_MAP["parakeet-tdt-0.6b-v3-int8"],
            "nvidia/parakeet-tdt-0.6b-v3",
        )
        self.assertIn(Transcriber, SherpaOnnxParakeetTranscriber.__mro__)

    def test_sherpa_onnx_auto_fallback_and_transcription(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_root = tmp_path / "models"
            model_dir = _create_valid_sherpa_onnx_dir(
                models_root, model_id="sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
            )
            audio = tmp_path / "stereo_field.wav"
            _write_pcm16_wav(audio, sample_rate=16000, channels=2, frames=3200)

            captured_kwargs: dict[str, object] = {}
            captured_wave: list[tuple[int, int]] = []

            class FakeStream:
                def __init__(self) -> None:
                    self.result = types.SimpleNamespace(
                        text=" Hello offline Parakeet CPU ",
                        tokens=["\u2581Hello", "\u2581off", "line", "\u2581Parakeet"],
                        timestamps=[0.0, 0.05, 0.08, 0.12],
                        durations=[0.04, 0.03, 0.03, 0.06],
                    )

                def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
                    captured_wave.append((sample_rate, len(samples)))

            class FakeRecognizer:
                def create_stream(self):
                    return FakeStream()

                def decode_stream(self, stream):
                    return None

            class FakeOfflineRecognizer:
                @staticmethod
                def from_transducer(**kwargs):
                    captured_kwargs.update(kwargs)
                    return FakeRecognizer()

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_sherpa.OfflineRecognizer = FakeOfflineRecognizer

            with mock.patch.dict(
                sys.modules,
                {"nemo": None, "torch": None, "sherpa_onnx": fake_sherpa},
            ):
                # Default NeMo v3 model automatically falls back to local v3 ONNX weights on CPU.
                transcriber = ParakeetTranscriber(
                    model_name="nvidia/parakeet-tdt-0.6b-v3",
                    onnx_model_dir=models_root,
                )
                self.assertFalse(transcriber.is_nemo_cuda_available())
                self.assertTrue(transcriber.is_sherpa_onnx_available())
                self.assertTrue(transcriber.is_available())

                res = transcriber.transcribe(audio)

            self.assertEqual(captured_kwargs["model_type"], "nemo_transducer")
            self.assertEqual(captured_kwargs["feature_dim"], 128)
            self.assertEqual(captured_kwargs["provider"], "cpu")
            self.assertEqual(captured_kwargs["encoder"], str((model_dir / "encoder.int8.onnx").resolve()))
            self.assertEqual(captured_wave, [(16000, 3200)])
            self.assertEqual(res.text, "Hello offline Parakeet CPU")
            self.assertEqual(res.model, "sherpa-onnx-sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
            self.assertAlmostEqual(res.duration_seconds, 0.2, places=3)
            self.assertEqual([w.word for w in res.segments[0].words], ["Hello", "offline", "Parakeet"])

    def test_sherpa_onnx_refuses_untrusted_dir_symlinks_html_and_fused_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Untrusted directory basename refused without allow_custom_model
            untrusted = _create_valid_sherpa_onnx_dir(tmp_path, model_id="attacker-untrusted-model")
            with self.assertRaises(ValueError):
                validate_sherpa_parakeet_model_dir(untrusted, allow_custom_model=False)
            # Allowed when allow_custom_model=True
            validated = validate_sherpa_parakeet_model_dir(untrusted, allow_custom_model=True)
            self.assertEqual(validated.model_id, "attacker-untrusted-model")

            # 2. HTML error page disguised as encoder.int8.onnx
            bad_html = _create_valid_sherpa_onnx_dir(tmp_path, model_id="parakeet-tdt-0.6b-v2-int8")
            (bad_html / "encoder.int8.onnx").write_bytes(
                b"<!DOCTYPE html><html><body>Entry not found</body></html>" + (b" " * 64)
            )
            with self.assertRaises(ValueError):
                validate_sherpa_parakeet_model_dir(bad_html)

            # 3. Fused HyperYap layout gives actionable error
            fused = tmp_path / "parakeet-tdt-0.6b-v2-smcleod-int8"
            fused.mkdir()
            (fused / "encoder-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused / "decoder_joint-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                validate_sherpa_parakeet_model_dir(fused)
            self.assertIn("decoder_joint-model.int8.onnx", str(ctx.exception))

            # 4. Symlink refusal on model directory and inner model file
            valid_dir = _create_valid_sherpa_onnx_dir(tmp_path, model_id="parakeet-tdt-0.6b-v3-int8")
            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == valid_dir,
            ):
                with self.assertRaises(ValueError):
                    validate_sherpa_parakeet_model_dir(valid_dir)
                with self.assertRaises(ValueError):
                    SherpaOnnxParakeetTranscriber(onnx_model_dir=valid_dir)

            target_encoder = valid_dir / "encoder.int8.onnx"
            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == target_encoder,
            ):
                with self.assertRaises(ValueError) as ctx:
                    validate_sherpa_parakeet_model_dir(valid_dir)
                self.assertIn("symlinked", str(ctx.exception).lower())

            # 5. Traversal / untrusted model names rejected at construction
            for bad_model in ("../parakeet-tdt-0.6b-v3-int8", "evil/model", "--inject"):
                with self.assertRaises(ValueError):
                    SherpaOnnxParakeetTranscriber(model_name=bad_model)

    def test_detect_parakeet_runtimes_reports_honest_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "models"
            _create_valid_sherpa_onnx_dir(models_root, model_id="parakeet-tdt-0.6b-v3-int8")
            fake_sherpa = types.ModuleType("sherpa_onnx")

            with mock.patch.dict(
                sys.modules, {"nemo": None, "torch": None, "sherpa_onnx": fake_sherpa}
            ):
                status = detect_parakeet_runtimes(onnx_model_dir=models_root)
                self.assertFalse(status.nemo_cuda_ready)
                self.assertTrue(status.sherpa_onnx_installed)
                self.assertTrue(status.sherpa_onnx_ready)
                self.assertIsNotNone(status.sherpa_onnx_model)
                assert status.sherpa_onnx_model is not None
                self.assertEqual(status.sherpa_onnx_model.model_id, "parakeet-tdt-0.6b-v3-int8")

    def test_sherpa_onnx_non_wav_ffmpeg_fallback_and_untrusted_dir_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_root = tmp_path / "models"
            _create_valid_sherpa_onnx_dir(models_root, model_id="parakeet-tdt-0.6b-v2-int8")
            mp3_file = tmp_path / "clip.mp3"
            mp3_file.write_bytes(b"ID3_FAKE_MP3_BYTES")

            class FakeStream:
                def __init__(self) -> None:
                    self.result = types.SimpleNamespace(text="Converted mp3 text", tokens=[], timestamps=[])

                def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
                    self.sr = sample_rate
                    self.n = len(samples)

            class FakeRecognizer:
                def create_stream(self):
                    return FakeStream()

                def decode_stream(self, stream):
                    return None

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_sherpa.OfflineRecognizer = types.SimpleNamespace(
                from_transducer=staticmethod(lambda **kwargs: FakeRecognizer())
            )

            # Without ffmpeg, non-WAV raises actionable RuntimeError
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.shutil.which", return_value=None
            ):
                t = SherpaOnnxParakeetTranscriber(
                    model_name="parakeet-tdt-0.6b-v2-int8",
                    onnx_model_dir=models_root,
                )
                with self.assertRaises(RuntimeError) as ctx:
                    t.transcribe(mp3_file)
                self.assertIn("ffmpeg", str(ctx.exception))

            # With ffmpeg mocked, converts into temp WAV and transcribes
            def fake_ffmpeg(cmd, *, timeout, max_output_bytes, env=None):
                out_wav = Path(cmd[-1])
                _write_pcm16_wav(out_wav, sample_rate=16000, channels=1, frames=800)
                return BoundedCommandResult(returncode=0, stdout="", stderr="")

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
            ), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.run_bounded_subprocess",
                side_effect=fake_ffmpeg,
            ):
                t = SherpaOnnxParakeetTranscriber(
                    model_name="parakeet-tdt-0.6b-v2-int8",
                    onnx_model_dir=models_root,
                )
                res = t.transcribe(mp3_file)
                self.assertEqual(res.text, "Converted mp3 text")
                self.assertEqual(res.language, "en")
                self.assertAlmostEqual(res.duration_seconds, 0.05, places=3)

            # Auto runtime surfaces ValueError when explicit onnx_model_dir is untrusted
            rogue_dir = _create_valid_sherpa_onnx_dir(tmp_path, model_id="rogue-untrusted")
            wav_file = tmp_path / "sample.wav"
            _write_pcm16_wav(wav_file)
            with mock.patch.dict(
                sys.modules, {"nemo": None, "torch": None, "sherpa_onnx": fake_sherpa}
            ):
                auto_t = ParakeetTranscriber(
                    model_name="nvidia/parakeet-tdt-0.6b-v3",
                    onnx_model_dir=rogue_dir,
                )
                with self.assertRaises(ValueError):
                    auto_t.transcribe(wav_file)

    def test_canonical_split_onnx_basenames_and_availability_error_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_root = tmp_path / "parakeet-models"
            v3_dir = _create_valid_sherpa_onnx_dir(models_root, model_id="parakeet-tdt-0.6b-v3")
            v2_dir = _create_valid_sherpa_onnx_dir(models_root, model_id="parakeet-tdt-0.6b-v2")

            validated_v3 = validate_sherpa_parakeet_model_dir(v3_dir, allow_custom_model=False)
            self.assertEqual(validated_v3.model_id, "parakeet-tdt-0.6b-v3")
            validated_v2 = validate_sherpa_parakeet_model_dir(v2_dir, allow_custom_model=False)
            self.assertEqual(validated_v2.model_id, "parakeet-tdt-0.6b-v2")

            fake_sherpa = types.ModuleType("sherpa_onnx")
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                # Default model_name="base" with sherpa_onnx runtime resolves canonical v3 folder under parent dir.
                t_ok = ParakeetTranscriber(
                    model_name="base",
                    runtime="sherpa_onnx",
                    onnx_model_dir=models_root,
                )
                self.assertTrue(t_ok.is_available())
                self.assertIsNone(t_ok.availability_error)

                # Fused HyperYap inside canonical basename still fails closed and records exact error.
                fused_v3 = tmp_path / "fused_parent" / "parakeet-tdt-0.6b-v3"
                fused_v3.mkdir(parents=True)
                (fused_v3 / "encoder-model.int8.onnx").write_bytes(b"ONNX" * 32)
                (fused_v3 / "decoder_joint-model.int8.onnx").write_bytes(b"ONNX" * 32)
                (fused_v3 / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")

                t_fused = ParakeetTranscriber(
                    model_name="base",
                    runtime="sherpa_onnx",
                    onnx_model_dir=fused_v3,
                )
                self.assertFalse(t_fused.is_available())
                self.assertIsNotNone(t_fused.availability_error)
                assert t_fused.availability_error is not None
                self.assertIn("fused HyperYap ONNX layout", t_fused.availability_error)


if __name__ == "__main__":
    unittest.main()
