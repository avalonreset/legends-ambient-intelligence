"""Unit tests for offline doctor health checks and multi-backend ASR reporting."""

import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from legends_ambient.doctor import Doctor


class TestDoctor(unittest.TestCase):
    def test_run_all_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Doctor(archive_root=Path(tmp)).run_all()
            names = [r.name for r in results]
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
            for r in results:
                self.assertIn(r.status, ("OK", "WARN", "INFO", "FAIL"))

    def test_python_check_matches_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Doctor(archive_root=Path(tmp)).run_all()
            py = next(r for r in results if r.name == "python")
            if sys.version_info >= (3, 11):
                self.assertEqual(py.status, "OK")
            else:
                self.assertEqual(py.status, "FAIL")

    def test_archive_failure_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file.txt"
            blocker.write_text("x", encoding="utf-8")
            results = Doctor(archive_root=blocker).run_all()
            entry = next(r for r in results if r.name == "archive_dir")
            self.assertEqual(entry.status, "FAIL")

    def test_missing_device_is_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Doctor(
                archive_root=Path(tmp), device_label="NO_SUCH_VOLUME_XYZ_123"
            ).run_all()
            entry = next(r for r in results if r.name == "hardware_device")
            self.assertEqual(entry.status, "INFO")

    def test_doctor_reports_no_optional_asr_honestly_as_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                results = {r.name: r for r in Doctor(archive_root=Path(tmp), offline=True).run_all()}
            self.assertEqual(results["faster_whisper"].status, "INFO")
            self.assertEqual(results["whisper_cli"].status, "INFO")
            self.assertEqual(results["whisper_asr"].status, "INFO")
            self.assertEqual(results["parakeet_nemo_cuda"].status, "INFO")
            self.assertEqual(results["parakeet_sherpa_onnx"].status, "INFO")
            self.assertEqual(results["parakeet_asr"].status, "INFO")

    def test_doctor_reports_whisper_cli_with_and_without_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models = tmp_path / "models"
            models.mkdir()

            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/whisper-cli" if name == "whisper-cli" else None,
            ):
                without_model = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=models).run_all()
                }
                self.assertEqual(without_model["whisper_cli"].status, "WARN")
                self.assertEqual(without_model["whisper_asr"].status, "WARN")
                self.assertIn("whisper_cli", without_model["whisper_asr"].detail)

                (models / "ggml-base.bin").write_bytes(b"GGML" + (b"\x01" * 128))
                with_model = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=models).run_all()
                }
                self.assertEqual(with_model["whisper_cli"].status, "OK")
                self.assertEqual(with_model["whisper_asr"].status, "OK")
                self.assertIn("whisper_cli", with_model["whisper_asr"].detail)

    def test_doctor_reports_sherpa_onnx_and_nemo_cuda_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models = tmp_path / "models"
            onnx_dir = models / "parakeet-tdt-0.6b-v3-int8"
            onnx_dir.mkdir(parents=True)
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (onnx_dir / fname).write_bytes(b"ONNX" + (b"\x07" * 128))
            (onnx_dir / "tokens.txt").write_text("<blk> 0\nhello 1\n", encoding="utf-8")

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_nemo = types.ModuleType("nemo")
            fake_collections = types.ModuleType("nemo.collections")
            fake_asr = types.ModuleType("nemo.collections.asr")
            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

            with mock.patch.dict(
                sys.modules,
                {
                    "faster_whisper": None,
                    "sherpa_onnx": fake_sherpa,
                    "nemo": fake_nemo,
                    "nemo.collections": fake_collections,
                    "nemo.collections.asr": fake_asr,
                    "torch": fake_torch,
                },
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                results = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=models).run_all()
                }

            self.assertEqual(results["parakeet_nemo_cuda"].status, "WARN")
            self.assertEqual(results["parakeet_sherpa_onnx"].status, "OK")
            self.assertIn("parakeet-tdt-0.6b-v3-int8", results["parakeet_sherpa_onnx"].detail)
            self.assertEqual(results["parakeet_asr"].status, "OK")
            self.assertIn("parakeet_sherpa_onnx", results["parakeet_asr"].detail)

    def test_doctor_reports_nemo_cuda_ok_and_sherpa_missing_model_warn(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_models = tmp_path / "empty_models"
            empty_models.mkdir()

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_nemo = types.ModuleType("nemo")
            fake_collections = types.ModuleType("nemo.collections")
            fake_asr = types.ModuleType("nemo.collections.asr")
            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)

            with mock.patch.dict(
                sys.modules,
                {
                    "faster_whisper": None,
                    "sherpa_onnx": fake_sherpa,
                    "nemo": fake_nemo,
                    "nemo.collections": fake_collections,
                    "nemo.collections.asr": fake_asr,
                    "torch": fake_torch,
                },
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                results = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=empty_models).run_all()
                }

            self.assertEqual(results["parakeet_nemo_cuda"].status, "OK")
            self.assertEqual(results["parakeet_sherpa_onnx"].status, "WARN")
            self.assertEqual(results["parakeet_asr"].status, "OK")
            self.assertIn("parakeet_nemo_cuda", results["parakeet_asr"].detail)


if __name__ == "__main__":
    unittest.main()
