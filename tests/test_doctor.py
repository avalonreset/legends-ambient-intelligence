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

    def test_doctor_surfaces_whisper_cli_model_and_errors_without_binary_on_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Valid ggml-base.bin surfaced in INFO detail even without whisper-cli on PATH
            base_dir = tmp_path / "whisper_base"
            base_dir.mkdir()
            (base_dir / "ggml-base.bin").write_bytes(b"GGML" + (b"\x01" * 128))

            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                found = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=base_dir).run_all()
                }
            self.assertEqual(found["whisper_cli"].status, "INFO")
            self.assertIn("ggml-base.bin", found["whisper_cli"].detail)

            # 2. Other allowlisted GGML files (e.g. ggml-tiny.bin) are also discovered in INFO detail
            tiny_dir = tmp_path / "whisper_tiny"
            tiny_dir.mkdir()
            (tiny_dir / "ggml-tiny.bin").write_bytes(b"GGML" + (b"\x02" * 128))
            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                found_tiny = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=tiny_dir).run_all()
                }
            self.assertEqual(found_tiny["whisper_cli"].status, "INFO")
            self.assertIn("ggml-tiny.bin", found_tiny["whisper_cli"].detail)

            # 3. HTML stub disguised as ggml-base.bin surfaces as WARN even without whisper-cli
            html_dir = tmp_path / "whisper_html"
            html_dir.mkdir()
            (html_dir / "ggml-base.bin").write_bytes(
                b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>" + (b" " * 64)
            )
            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                bad_html = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=html_dir).run_all()
                }
            self.assertEqual(bad_html["whisper_cli"].status, "WARN")
            self.assertIn("HTML", bad_html["whisper_cli"].detail)
            self.assertEqual(bad_html["whisper_asr"].status, "WARN")

            # 4. Symlink/junction model_dir surfaces as WARN on both whisper_cli and parakeet_sherpa_onnx
            junc_dir = tmp_path / "junction_models"
            junc_dir.mkdir()
            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == junc_dir,
            ), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.is_symlink_or_reparse",
                side_effect=lambda p: Path(p) == junc_dir,
            ):
                bad_junc = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=junc_dir).run_all()
                }
            self.assertEqual(bad_junc["whisper_cli"].status, "WARN")
            self.assertIn("symlinked", bad_junc["whisper_cli"].detail.lower())
            self.assertEqual(bad_junc["whisper_asr"].status, "WARN")
            self.assertEqual(bad_junc["parakeet_sherpa_onnx"].status, "WARN")

    def test_doctor_canonical_parakeet_basenames_and_allow_custom_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_sherpa = types.ModuleType("sherpa_onnx")

            # Canonical split ONNX cache basenames (parakeet-tdt-0.6b-v3 and -v2) pass without custom flag
            for canonical_name in ("parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v2"):
                cdir = tmp_path / canonical_name
                cdir.mkdir()
                for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                    (cdir / fname).write_bytes(b"ONNX" + (b"\x07" * 128))
                (cdir / "tokens.txt").write_text("<blk> 0\nhello 1\n", encoding="utf-8")

                with mock.patch.dict(
                    sys.modules,
                    {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": fake_sherpa},
                ), mock.patch(
                    "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
                ):
                    res = {
                        r.name: r
                        for r in Doctor(archive_root=tmp_path / "archive", model_dir=cdir).run_all()
                    }
                self.assertEqual(res["parakeet_sherpa_onnx"].status, "OK")
                self.assertIn(canonical_name, res["parakeet_sherpa_onnx"].detail)

            # Arbitrary custom directory name stays WARN unless allow_custom_model=True
            custom_dir = tmp_path / "my-custom-parakeet"
            custom_dir.mkdir()
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (custom_dir / fname).write_bytes(b"ONNX" + (b"\x07" * 128))
            (custom_dir / "tokens.txt").write_text("<blk> 0\nhello 1\n", encoding="utf-8")

            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": fake_sherpa},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                blocked = {
                    r.name: r
                    for r in Doctor(archive_root=tmp_path / "archive", model_dir=custom_dir).run_all()
                }
                allowed = {
                    r.name: r
                    for r in Doctor(
                        archive_root=tmp_path / "archive",
                        model_dir=custom_dir,
                        allow_custom_model=True,
                    ).run_all()
                }
            self.assertEqual(blocked["parakeet_sherpa_onnx"].status, "WARN")
            self.assertIn("Untrusted", blocked["parakeet_sherpa_onnx"].detail)
            self.assertEqual(allowed["parakeet_sherpa_onnx"].status, "OK")
            self.assertIn("my-custom-parakeet", allowed["parakeet_sherpa_onnx"].detail)

            # Fused HyperYap layout stays WARN even with allow_custom_model=True
            fused_dir = tmp_path / "my-fused-hyperyap"
            fused_dir.mkdir()
            (fused_dir / "encoder-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused_dir / "decoder_joint-model.int8.onnx").write_bytes(b"ONNX" * 32)
            (fused_dir / "vocab.txt").write_text("<blk> 0\n", encoding="utf-8")
            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": fake_sherpa},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which", return_value=None
            ):
                fused_res = {
                    r.name: r
                    for r in Doctor(
                        archive_root=tmp_path / "archive",
                        model_dir=fused_dir,
                        allow_custom_model=True,
                    ).run_all()
                }
            self.assertEqual(fused_res["parakeet_sherpa_onnx"].status, "WARN")
            self.assertIn("fused HyperYap", fused_res["parakeet_sherpa_onnx"].detail)

    def test_doctor_allow_custom_model_discovers_custom_whisper_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            custom_ggml = tmp_path / "custom_ggml"
            custom_ggml.mkdir()
            (custom_ggml / "my-custom.bin").write_bytes(b"GGML_CUSTOM_" + (b"\x09" * 128))

            with mock.patch.dict(
                sys.modules,
                {"faster_whisper": None, "nemo": None, "torch": None, "sherpa_onnx": None},
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/whisper-cli" if name == "whisper-cli" else None,
            ):
                without_flag = {
                    r.name: r
                    for r in Doctor(
                        archive_root=tmp_path / "archive",
                        model_dir=custom_ggml,
                        allow_custom_model=False,
                    ).run_all()
                }
                with_flag = {
                    r.name: r
                    for r in Doctor(
                        archive_root=tmp_path / "archive",
                        model_dir=custom_ggml,
                        allow_custom_model=True,
                    ).run_all()
                }

            self.assertEqual(without_flag["whisper_cli"].status, "WARN")
            self.assertEqual(with_flag["whisper_cli"].status, "OK")
            self.assertIn("my-custom.bin", with_flag["whisper_cli"].detail)
            self.assertEqual(with_flag["whisper_asr"].status, "OK")


if __name__ == "__main__":
    unittest.main()
