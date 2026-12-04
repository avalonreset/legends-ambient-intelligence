"""Unit tests for CLI commands using offline temp dirs and the mock backend."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from legends_ambient.cli import build_parser, main


def _run(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestCliIngest(unittest.TestCase):
    def test_ingest_missing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = _run([
                "--archive-root", tmp, "ingest",
                "--source", str(Path(tmp) / "missing"),
            ])
            self.assertEqual(code, 1)
            self.assertIn("does not exist", err)

    def test_ingest_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            archive = Path(tmp) / "archive"
            code, out, _ = _run([
                "--archive-root", str(archive), "ingest",
                "--source", str(src), "--slug", "empty",
            ])
            self.assertEqual(code, 0)
            receipt = json.loads(out)
            self.assertEqual(receipt["status"], "no-new-recordings")

    def test_ingest_what_if_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "a.wav").write_bytes(b"RIFF")
            archive = Path(tmp) / "archive"
            code, out, _ = _run([
                "--archive-root", str(archive), "ingest",
                "--source", str(src), "--slug", "preview", "--what-if",
            ])
            self.assertEqual(code, 0)
            receipt = json.loads(out)
            self.assertEqual(receipt["status"], "dry-run")
            self.assertEqual(list(archive.glob("**/manifest.json")), [])

    def test_ingest_archives_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "a.wav").write_bytes(b"RIFF")
            archive = Path(tmp) / "archive"
            code, out, _ = _run([
                "--archive-root", str(archive), "ingest",
                "--source", str(src), "--slug", "first",
            ])
            self.assertEqual(code, 0)
            receipt = json.loads(out)
            self.assertEqual(receipt["status"], "archived")
            self.assertEqual(receipt["new_archived"], 1)
            self.assertTrue((src / "a.wav").is_file())

    def test_ingest_missing_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = _run([
                "--archive-root", tmp, "ingest",
                "--device", "--device-label", "NO_SUCH_VOLUME_XYZ_123",
            ])
            self.assertEqual(code, 1)
            self.assertIn("No mounted USB device", err)


class TestCliTranscribe(unittest.TestCase):
    def _ingest_one(self, tmp):
        src = Path(tmp) / "src"
        src.mkdir(exist_ok=True)
        (src / "a.wav").write_bytes(b"RIFF")
        archive = Path(tmp) / "archive"
        code, _, _ = _run([
            "--archive-root", str(archive), "ingest",
            "--source", str(src), "--slug", "pkg",
        ])
        self.assertEqual(code, 0)
        manifests = list(archive.glob("**/manifest.json"))
        self.assertEqual(len(manifests), 1)
        return manifests[0].parent

    def test_transcribe_missing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = _run([
                "--archive-root", tmp, "transcribe", str(Path(tmp) / "missing"),
            ])
            self.assertEqual(code, 1)
            self.assertIn("does not exist", err)

    def test_transcribe_no_audio_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            code, out, _ = _run([
                "--archive-root", tmp, "transcribe", str(empty), "--backend", "mock",
            ])
            self.assertEqual(code, 0)
            self.assertIn("No audio files found", out)

    def test_transcribe_package_with_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = self._ingest_one(tmp)
            code, _, _ = _run([
                "--archive-root", str(Path(tmp) / "archive"), "transcribe",
                str(pkg), "--backend", "mock",
            ])
            self.assertEqual(code, 0)
            transcripts = pkg / "transcripts"
            for name in ("a.txt", "a.json", "a.srt", "a.vtt", "a.words.json", "index.md"):
                self.assertTrue((transcripts / name).is_file(), name)

    def test_transcribe_single_file_with_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "solo.wav"
            target.write_bytes(b"RIFF")
            code, _, _ = _run([
                "--archive-root", tmp, "transcribe", str(target), "--backend", "mock",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((Path(tmp) / "transcripts" / "solo.txt").is_file())

    def test_transcribe_unavailable_backend_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = self._ingest_one(tmp)
            with mock.patch(
                "legends_ambient.cli.ParakeetTranscriber.is_available", return_value=False
            ):
                code, _, err = _run([
                    "--archive-root", str(Path(tmp) / "archive"), "transcribe",
                    str(pkg), "--backend", "parakeet",
                ])
            self.assertEqual(code, 1)
            self.assertIn("not available", err)

    def test_transcribe_backend_error_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = self._ingest_one(tmp)
            with mock.patch(
                "legends_ambient.cli.MockTranscriber.transcribe",
                side_effect=RuntimeError("boom"),
            ):
                code, _, err = _run([
                    "--archive-root", str(Path(tmp) / "archive"), "transcribe",
                    str(pkg), "--backend", "mock",
                ])
            self.assertEqual(code, 1)
            self.assertIn("Transcription failed", err)


class TestCliRecover(unittest.TestCase):
    def test_recover_empty_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            code, out, _ = _run([
                "--archive-root", tmp, "recover", "--source", str(src),
            ])
            self.assertEqual(code, 1)
            self.assertIn("No audio recordings found", out)

    def test_recover_missing_source_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = _run([
                "--archive-root", tmp, "recover",
                "--source", str(Path(tmp) / "missing"),
            ])
            self.assertEqual(code, 1)
            self.assertIn("No audio recordings found", out)

    def test_recover_with_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "a.wav").write_bytes(b"RIFF1")
            (src / "b.wav").write_bytes(b"RIFF2")
            transcript = Path(tmp) / "latest.txt"
            transcript.write_text("and then we kept talking.", encoding="utf-8")
            code, out, _ = _run([
                "--archive-root", tmp, "recover",
                "--source", str(src), "--transcript", str(transcript),
            ])
            self.assertEqual(code, 0)
            plan = json.loads(out)
            self.assertEqual(plan["status"], "include-predecessor-tail")
            self.assertTrue(plan["starts_mid_thought"])

    def test_recover_missing_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = _run([
                "--archive-root", tmp, "recover",
                "--device", "--device-label", "NO_SUCH_VOLUME_XYZ_123",
            ])
            self.assertEqual(code, 1)
            self.assertIn("not found", err)

    def test_recover_missing_transcript_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src"
            src.mkdir()
            (src / "a.wav").write_bytes(b"RIFF1")
            missing_tx = tmp_path / "missing_transcript.txt"
            code, _, err = _run([
                "--archive-root", tmp, "recover",
                "--source", str(src), "--transcript", str(missing_tx),
            ])
            self.assertEqual(code, 1)
            self.assertIn("Transcript file not found", err)

            # Passing a directory as --transcript also exits 1 cleanly
            code_dir, _, err_dir = _run([
                "--archive-root", tmp, "recover",
                "--source", str(src), "--transcript", str(src),
            ])
            self.assertEqual(code_dir, 1)
            self.assertIn("Transcript file not found", err_dir)

    def test_recover_utf8_bom_transcript_triggers_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src"
            src.mkdir()
            (src / "a.wav").write_bytes(b"RIFF1")
            (src / "b.wav").write_bytes(b"RIFF2")
            bom_tx = tmp_path / "bom.txt"
            bom_tx.write_bytes(b"\xef\xbb\xbfand then we continued speaking.")
            code, out, err = _run([
                "--archive-root", tmp, "recover",
                "--source", str(src), "--transcript", str(bom_tx),
            ])
            self.assertEqual(code, 0, err)
            plan = json.loads(out)
            self.assertTrue(plan["starts_mid_thought"])
            self.assertEqual(plan["status"], "include-predecessor-tail")


class TestCliDistill(unittest.TestCase):
    def test_distill_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = _run([
                "--archive-root", tmp, "distill", str(Path(tmp) / "missing.txt"),
            ])
            self.assertEqual(code, 1)
            self.assertIn("not found", err)

    def test_distill_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            code, _, err = _run(["--archive-root", tmp, "distill", str(bad)])
            self.assertEqual(code, 1)
            self.assertIn("Cannot parse", err)

    def test_distill_json_must_be_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "list.json"
            target.write_text("[1, 2]", encoding="utf-8")
            code, _, err = _run(["--archive-root", tmp, "distill", str(target)])
            self.assertEqual(code, 1)
            self.assertIn("must be an object", err)

    def test_distill_bad_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "t.json"
            target.write_text(json.dumps({"text": "hi", "duration_seconds": "abc"}), encoding="utf-8")
            code, _, err = _run(["--archive-root", tmp, "distill", str(target)])
            self.assertEqual(code, 1)
            self.assertIn("Invalid duration_seconds", err)

    def test_distill_text_to_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "note.txt"
            target.write_text("We decided to ship today. You should update the docs.", encoding="utf-8")
            code, out, _ = _run(["--archive-root", tmp, "distill", str(target)])
            self.assertEqual(code, 0)
            self.assertIn("Ambient Note", out)

    def test_distill_json_to_vault(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "t.json"
            target.write_text(
                json.dumps({
                    "text": "We decided to ship today quickly.",
                    "duration_seconds": 5.0,
                    "model": "mock-v1",
                    "language": "en",
                }),
                encoding="utf-8",
            )
            vault = Path(tmp) / "vault"
            code, out, _ = _run([
                "--archive-root", tmp, "distill", str(target),
                "--vault", str(vault), "--slug", "note1",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((vault / "note1.md").is_file())
            self.assertIn("Exported", out)

    def test_distill_vault_is_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "note.txt"
            target.write_text("hello world today", encoding="utf-8")
            blocker = Path(tmp) / "blocker.txt"
            blocker.write_text("x", encoding="utf-8")
            code, _, err = _run([
                "--archive-root", tmp, "distill", str(target), "--vault", str(blocker),
            ])
            self.assertEqual(code, 1)
            self.assertIn("Cannot write", err)

    def test_distill_handles_utf8_bom_and_deeply_nested_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bom_json = tmp_path / "bom.json"
            bom_json.write_bytes(
                b'\xef\xbb\xbf{"text": "We decided to ship.", "duration_seconds": 1.0}'
            )
            code, out, err = _run(["--archive-root", tmp, "distill", str(bom_json)])
            self.assertEqual(code, 0, err)
            self.assertIn("We decided to ship.", out)
            self.assertNotIn("\ufeff", out)

            bom_txt = tmp_path / "bom.txt"
            bom_txt.write_bytes(b"\xef\xbb\xbfWe decided to release today.")
            code_txt, out_txt, err_txt = _run(["--archive-root", tmp, "distill", str(bom_txt)])
            self.assertEqual(code_txt, 0, err_txt)
            self.assertNotIn("\ufeff", out_txt)

            nested_json = tmp_path / "nested.json"
            nested_json.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
            code_nest, _, err_nest = _run(["--archive-root", tmp, "distill", str(nested_json)])
            self.assertEqual(code_nest, 1)
            self.assertIn("Cannot parse", err_nest)

            nested_obj = tmp_path / "nested_obj.json"
            nested_obj.write_text('{"a":' * 100 + "1" + "}" * 100, encoding="utf-8")
            code_obj, _, err_obj = _run(["--archive-root", tmp, "distill", str(nested_obj)])
            self.assertEqual(code_obj, 1)
            self.assertIn("Cannot parse", err_obj)

    def test_cli_catches_oserror_cleanly_across_subcommands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch("legends_ambient.cli.Archiver", side_effect=PermissionError("denied")):
                code_s, _, err_s = _run(["--archive-root", tmp, "status"])
                code_i, _, err_i = _run(["--archive-root", tmp, "ingest", "--source", tmp])
            self.assertEqual(code_s, 1)
            self.assertIn("Error:", err_s)
            self.assertEqual(code_i, 1)
            self.assertIn("Error:", err_i)

            with mock.patch(
                "legends_ambient.cli.LocalDirectorySource.discover",
                side_effect=PermissionError("denied"),
            ):
                code_r, _, err_r = _run(["--archive-root", tmp, "recover", "--source", tmp])
            self.assertEqual(code_r, 1)
            self.assertIn("Error:", err_r)

            if sys.platform == "win32":
                bad_path = str(tmp_path / "bad*name")
                for argv in (
                    ["--archive-root", tmp, "transcribe", bad_path, "--backend", "mock"],
                    ["--archive-root", tmp, "distill", bad_path],
                    ["--archive-root", tmp, "ingest", "--source", bad_path],
                    ["--archive-root", tmp, "recover", "--source", bad_path],
                ):
                    code_b, out_b, err_b = _run(argv)
                    self.assertEqual(code_b, 1, argv)
                    self.assertTrue(
                        err_b.startswith("Error:") or "No audio" in out_b,
                        (argv, out_b, err_b),
                    )


class TestCliDoctorStatus(unittest.TestCase):
    def test_doctor_runs_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = _run(["--archive-root", tmp, "doctor"])
            self.assertEqual(code, 0)
            self.assertIn("Doctor", out)

    def test_doctor_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = _run(["--archive-root", tmp, "doctor", "--json"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            names = [r["name"] for r in payload]
            for expected in (
                "python",
                "archive_dir",
                "audio_tools",
                "faster_whisper",
                "whisper_cli",
                "whisper_asr",
                "parakeet_nemo_cuda",
                "parakeet_sherpa_onnx",
                "parakeet_asr",
                "hardware_device",
            ):
                self.assertIn(expected, names)

    def test_transcribe_cli_accepts_whisper_cli_and_parakeet_onnx_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "solo.wav"
            target.write_bytes(b"RIFF")
            with mock.patch(
                "legends_ambient.cli.WhisperTranscriber.is_available", return_value=False
            ):
                code, _, err = _run([
                    "--archive-root", tmp, "transcribe", str(target),
                    "--backend", "whisper-cli", "--model", "base", "--model-dir", tmp,
                ])
            self.assertEqual(code, 1)
            self.assertIn("whisper-cli", err)

            with mock.patch(
                "legends_ambient.cli.ParakeetTranscriber.is_available", return_value=False
            ):
                code, _, err = _run([
                    "--archive-root", tmp, "transcribe", str(target),
                    "--backend", "parakeet-onnx", "--model", "parakeet-tdt-0.6b-v3-int8",
                    "--model-dir", tmp,
                ])
            self.assertEqual(code, 1)
            self.assertIn("sherpa-onnx", err)

    def test_transcribe_cli_end_to_end_parakeet_onnx_writes_sidecars(self):
        import struct
        import sys
        import types
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = tmp_path / "memo.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack("<1600h", *([0] * 1600)))

            models_root = tmp_path / "models"
            onnx_dir = models_root / "parakeet-tdt-0.6b-v3-int8"
            onnx_dir.mkdir(parents=True)
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (onnx_dir / fname).write_bytes(b"ONNX" + (b"\x05" * 128))
            (onnx_dir / "tokens.txt").write_text("<blk> 0\n\u2581ship 1\n", encoding="utf-8")

            class FakeStream:
                def __init__(self) -> None:
                    self.result = types.SimpleNamespace(
                        text="CPU ONNX CLI sidecar check",
                        tokens=["\u2581CPU", "\u2581ONNX"],
                        timestamps=[0.0, 0.04],
                        durations=[0.03, 0.04],
                    )

                def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
                    return None

            class FakeRecognizer:
                def create_stream(self):
                    return FakeStream()

                def decode_stream(self, stream):
                    return None

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_sherpa.OfflineRecognizer = types.SimpleNamespace(
                from_transducer=staticmethod(lambda **kwargs: FakeRecognizer())
            )

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                code, out, err = _run([
                    "--archive-root", str(tmp_path / "archive"),
                    "transcribe", str(wav_path),
                    "--backend", "parakeet-onnx",
                    "--model", "parakeet-tdt-0.6b-v3-int8",
                    "--model-dir", str(models_root),
                    "--offline",
                ])

            self.assertEqual(code, 0, err)
            self.assertIn("Done.", out)
            transcripts = tmp_path / "transcripts"
            for name in ("memo.txt", "memo.json", "memo.srt", "memo.vtt", "memo.words.json", "index.md"):
                self.assertTrue((transcripts / name).is_file(), name)
            self.assertEqual(
                (transcripts / "memo.txt").read_text(encoding="utf-8").strip(),
                "CPU ONNX CLI sidecar check",
            )

    def test_status_runs_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = _run(["--archive-root", tmp, "status"])
            self.assertEqual(code, 0)
            self.assertIn("Status", out)

    def test_doctor_mutually_exclusive_json_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                _run(["--archive-root", tmp, "doctor", "--json", "--text"])

    def test_archive_root_accepted_before_and_after_subcommands(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            top_arch = tmp_path / "top_arch"
            sub_arch = tmp_path / "sub_arch"
            src = tmp_path / "src"
            src.mkdir()
            (src / "clip.wav").write_bytes(b"RIFF_CLIP")

            # Verify parser preserves top-level --archive-root when omitted on subparser,
            # and accepts --archive-root after every subcommand.
            subcommand_invocations = [
                ["doctor", "--offline"],
                ["status"],
                ["ingest", "--source", str(src), "--slug", "demo"],
                ["transcribe", str(src), "--backend", "mock"],
                ["recover", "--source", str(src)],
                ["distill", str(tmp_path / "t.txt")],
            ]
            for sub_args in subcommand_invocations:
                parsed_before = parser.parse_args(["--archive-root", str(top_arch), *sub_args])
                self.assertEqual(parsed_before.archive_root, top_arch)

                parsed_after = parser.parse_args([*sub_args, "--archive-root", str(sub_arch)])
                self.assertEqual(parsed_after.archive_root, sub_arch)

                parsed_both = parser.parse_args(
                    ["--archive-root", str(top_arch), *sub_args, "--archive-root", str(sub_arch)]
                )
                self.assertEqual(parsed_both.archive_root, sub_arch)

            # Live end-to-end CLI execution with --archive-root after `ingest` and `status`
            code, out, err = _run([
                "ingest", "--source", str(src), "--slug", "after-sub", "--archive-root", str(sub_arch)
            ])
            self.assertEqual(code, 0, err)
            receipt = json.loads(out)
            self.assertEqual(receipt["status"], "archived")
            self.assertEqual(len(list(sub_arch.glob("**/manifest.json"))), 1)

            code_s, out_s, err_s = _run(["status", "--archive-root", str(sub_arch)])
            self.assertEqual(code_s, 0, err_s)
            self.assertIn(str(sub_arch), out_s)
            self.assertIn("Archived hashes:    1", out_s)

    def test_doctor_cli_allow_custom_model_flag(self):
        import sys
        import types

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            custom_dir = tmp_path / "my-custom-onnx-model"
            custom_dir.mkdir()
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (custom_dir / fname).write_bytes(b"ONNX" + (b"\x07" * 128))
            (custom_dir / "tokens.txt").write_text("<blk> 0\nhello 1\n", encoding="utf-8")

            fake_sherpa = types.ModuleType("sherpa_onnx")
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                code1, out1, _ = _run([
                    "doctor", "--offline", "--json",
                    "--archive-root", str(tmp_path / "arch"),
                    "--model-dir", str(custom_dir),
                ])
                self.assertEqual(code1, 0)
                checks1 = {c["name"]: c for c in json.loads(out1)}
                self.assertEqual(checks1["parakeet_sherpa_onnx"]["status"], "WARN")
                self.assertIn("Untrusted", checks1["parakeet_sherpa_onnx"]["detail"])

                code2, out2, _ = _run([
                    "doctor", "--offline", "--json",
                    "--archive-root", str(tmp_path / "arch"),
                    "--model-dir", str(custom_dir),
                    "--allow-custom-model",
                ])
                self.assertEqual(code2, 0)
                checks2 = {c["name"]: c for c in json.loads(out2)}
                self.assertEqual(checks2["parakeet_sherpa_onnx"]["status"], "OK")
                self.assertIn("my-custom-onnx-model", checks2["parakeet_sherpa_onnx"]["detail"])

    def test_transcribe_parakeet_onnx_surfaces_exact_model_dir_validation_errors(self):
        import sys
        import types

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = tmp_path / "clip.wav"
            wav_path.write_bytes(b"RIFF_DUMMY")
            fake_sherpa = types.ModuleType("sherpa_onnx")

            # 1. Untrusted directory basename
            untrusted = tmp_path / "rogue-untrusted-parakeet"
            untrusted.mkdir()
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (untrusted / fname).write_bytes(b"ONNX" + (b"\x04" * 128))
            (untrusted / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                code, _, err = _run([
                    "transcribe", str(wav_path),
                    "--backend", "parakeet-onnx",
                    "--model-dir", str(untrusted),
                ])
            self.assertEqual(code, 1)
            self.assertIn("Untrusted Parakeet ONNX model directory", err)
            self.assertNotIn("not available in this environment", err)

            # 2. Fused HyperYap layout
            fused = tmp_path / "parakeet-tdt-0.6b-v3-int8"
            fused.mkdir()
            (fused / "encoder-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused / "decoder_joint-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                code, _, err = _run([
                    "transcribe", str(wav_path),
                    "--backend", "parakeet-onnx",
                    "--model-dir", str(fused),
                ])
            self.assertEqual(code, 1)
            self.assertIn("fused HyperYap ONNX layout", err)
            self.assertIn("decoder_joint-model.int8.onnx", err)
            self.assertNotIn("not available in this environment", err)

            # 3. HTML stub disguised as ONNX component
            html_dir = tmp_path / "parakeet-tdt-0.6b-v3"
            html_dir.mkdir()
            (html_dir / "encoder.int8.onnx").write_bytes(
                b"<!DOCTYPE html><html><body>404 Not Found</body></html>" + (b" " * 64)
            )
            (html_dir / "decoder.int8.onnx").write_bytes(b"ONNX" + (b"\x04" * 128))
            (html_dir / "joiner.int8.onnx").write_bytes(b"ONNX" + (b"\x04" * 128))
            (html_dir / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                code, _, err = _run([
                    "transcribe", str(wav_path),
                    "--backend", "parakeet-onnx",
                    "--model-dir", str(html_dir),
                ])
            self.assertEqual(code, 1)
            self.assertIn("HTML", err)
            self.assertNotIn("not available in this environment", err)

            # 4. Symlinked inner model component inside --model-dir
            sym_dir = tmp_path / "parakeet-tdt-0.6b-v2"
            sym_dir.mkdir()
            enc = sym_dir / "encoder.int8.onnx"
            enc.write_bytes(b"ONNX" + (b"\x04" * 128))
            (sym_dir / "decoder.int8.onnx").write_bytes(b"ONNX" + (b"\x04" * 128))
            (sym_dir / "joiner.int8.onnx").write_bytes(b"ONNX" + (b"\x04" * 128))
            (sym_dir / "tokens.txt").write_text("<blk> 0\n", encoding="utf-8")

            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == enc,
            ):
                code, _, err = _run([
                    "transcribe", str(wav_path),
                    "--backend", "parakeet-onnx",
                    "--model-dir", str(sym_dir),
                ])
            self.assertEqual(code, 1)
            self.assertIn("Refusing symlinked Parakeet ONNX", err)
            self.assertNotIn("not available in this environment", err)

    def test_ingest_and_recover_refuse_symlinked_source_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "junc_src"
            src.mkdir()
            with mock.patch(
                "legends_ambient.cli.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == src,
            ):
                code_i, _, err_i = _run([
                    "ingest", "--source", str(src), "--archive-root", str(tmp_path / "arch")
                ])
                code_r, _, err_r = _run([
                    "recover", "--source", str(src), "--archive-root", str(tmp_path / "arch")
                ])
            self.assertEqual(code_i, 1)
            self.assertIn("Refusing symlinked source directory", err_i)
            self.assertEqual(code_r, 1)
            self.assertIn("Refusing symlinked source directory", err_r)

    @unittest.skipUnless(sys.platform == "win32", "Windows NTFS junction CLI regression test")
    def test_cli_transcribe_refuses_real_ntfs_junction_raw_and_transcripts(self):
        import _winapi

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            victim_audio = tmp_path / "victim_audio"
            victim_audio.mkdir()
            (victim_audio / "private.wav").write_bytes(b"RIFF_PRIVATE")

            victim_out = tmp_path / "victim_out"
            victim_out.mkdir()

            pkg = tmp_path / "pkg"
            pkg.mkdir()
            raw_junc = pkg / "raw"
            _winapi.CreateJunction(str(victim_audio), str(raw_junc))
            try:
                code, _, err = _run(["transcribe", str(pkg), "--backend", "mock"])
                self.assertEqual(code, 1)
                self.assertIn("Refusing symlinked raw directory", err)
            finally:
                os.rmdir(raw_junc)

            real_raw = pkg / "raw"
            real_raw.mkdir()
            (real_raw / "clip.wav").write_bytes(b"RIFF_CLIP")
            tx_junc = pkg / "transcripts"
            _winapi.CreateJunction(str(victim_out), str(tx_junc))
            try:
                code2, _, err2 = _run(["transcribe", str(pkg), "--backend", "mock", "--overwrite"])
                self.assertEqual(code2, 1)
                self.assertIn("Refusing symlinked transcript output directory", err2)
                self.assertEqual(list(victim_out.iterdir()), [])
            finally:
                os.rmdir(tx_junc)

    def test_release_hygiene_security_md_and_line_endings(self):
        repo_root = Path(__file__).resolve().parents[1]
        security_text = (repo_root / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("| 0.2.x | Yes |", security_text)
        gitattributes = (repo_root / ".gitattributes").read_text(encoding="utf-8")
        self.assertNotIn("*.ps1", gitattributes)
        for fname in ("MANIFEST.in", "NOTICE"):
            self.assertNotIn(b"\r", (repo_root / fname).read_bytes(), fname)


if __name__ == "__main__":
    unittest.main()
