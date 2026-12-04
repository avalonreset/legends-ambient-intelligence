"""Hermetic unit tests for whisper-cli, sherpa-onnx Parakeet, allowlists, and bounded subprocesses."""

from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import types
import unittest
from unittest import mock
import wave

from legends_ambient.transcribe._runtime import (
    MAX_JSON_DEPTH,
    BoundedCommandResult,
    check_json_depth,
    resolve_trusted_executable,
    run_bounded_subprocess,
    validate_model_file,
)
from legends_ambient.transcribe.engine import Transcriber
from legends_ambient.transcribe.parakeet_backend import (
    ALLOWED_NEMO_PARAKEET_MODELS,
    ALLOWED_ONNX_PARAKEET_MODELS,
    ALLOWED_PARAKEET_MODELS,
    HYPERYAP_PARAKEET_PARITY_MAP,
    AudioLimitExceededError,
    ParakeetTranscriber,
    SherpaOnnxParakeetTranscriber,
    _decode_pcm_wav,
    _load_audio_for_sherpa,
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

    def test_run_bounded_subprocess_rejects_windows_script_wrappers_and_closes_stdin(self):
        with mock.patch("legends_ambient.transcribe._runtime.sys.platform", "win32"):
            for ext in (".bat", ".cmd", ".ps1", ".vbs", ".ahk", ".js", ".wsf", ".CMD", ".bat."):
                with self.assertRaises(ValueError):
                    run_bounded_subprocess([f"C:\\tools\\wrapper{ext}", "--version"], timeout=5.0)

        # Child reading stdin must immediately observe EOF (subprocess.DEVNULL)
        res = run_bounded_subprocess(
            [sys.executable, "-c", "import sys; data = sys.stdin.read(); sys.stdout.write(f'len={len(data)}')"],
            timeout=10.0,
        )
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "len=0")

    def test_resolve_trusted_executable_filters_scripts_and_prevents_cwd_hijack(self):
        # Custom/mocked which_fn still rejects Windows script wrappers
        for ext in (".bat", ".cmd", ".ps1", ".vbs", ".ahk", ".js", ".wsf", ".CMD"):
            self.assertIsNone(
                resolve_trusted_executable("ffmpeg", which_fn=lambda _n, e=ext: f"C:\\bin\\ffmpeg{e}")
            )
        self.assertEqual(
            resolve_trusted_executable("ffmpeg", which_fn=lambda _n: "/usr/bin/ffmpeg"),
            "/usr/bin/ffmpeg",
        )

        # Real PATH scan:
        # (a) untrusted CWD, relative entries, drive-relative, NUL, and script wrappers are never hijacked
        # (b) explicit symlink/NTFS-junction PATH directory resolves cleanly
        # (c) CWD explicitly listed on PATH (e.g. C:\Windows\System32) resolves cleanly
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cwd_dir = tmp_path / "untrusted_cwd"
            cwd_dir.mkdir()
            trusted_dir = tmp_path / "trusted_bin"
            trusted_dir.mkdir()
            script_only_dir = tmp_path / "script_only"
            script_only_dir.mkdir()
            junc_target = tmp_path / "junc_target"
            junc_target.mkdir()
            junc_dir = tmp_path / "junc_bin"

            prev_cwd = os.getcwd()
            if sys.platform == "win32":
                (cwd_dir / "ffmpeg.cmd").write_text("@echo evil\n", encoding="utf-8")
                (cwd_dir / "ffmpeg.bat").write_text("@echo evil\n", encoding="utf-8")
                (cwd_dir / "ffmpeg.exe").write_bytes(b"MZ_FAKE_CWD_EXE")
                (script_only_dir / "ffmpeg.cmd").write_text("@echo evil\n", encoding="utf-8")
                (script_only_dir / "whisper-cli.cmd").write_text("@echo evil\n", encoding="utf-8")
                (script_only_dir / "whisper-cli.bat").write_text("@echo evil\n", encoding="utf-8")
                trusted_exe = trusted_dir / "ffmpeg.exe"
                trusted_exe.write_bytes(b"MZ_TRUSTED_EXE")
                (junc_target / "ffmpeg.exe").write_bytes(b"MZ_JUNC_EXE")
                (junc_target / "whisper-cli.cmd").write_text("@echo evil\n", encoding="utf-8")

                import _winapi

                _winapi.CreateJunction(str(junc_target), str(junc_dir))
                try:
                    # (a) Untrusted CWD is never hijacked even with empty/relative/drive-rel PATH entries
                    os.chdir(cwd_dir)
                    fake_path = os.pathsep.join(
                        [
                            "",
                            ".",
                            "..",
                            "relative_bin",
                            "C:drive_rel_bin",
                            str(script_only_dir),
                            str(trusted_dir),
                        ]
                    )
                    with mock.patch.dict(os.environ, {"PATH": fake_path}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_exe))
                        self.assertIsNone(resolve_trusted_executable("whisper-cli"))

                    # NUL-containing PATH entries are skipped cleanly (mocked dict bypasses os.putenv)
                    nul_path = os.pathsep.join(["C:\\bad\x00dir", str(trusted_dir)])
                    with mock.patch("legends_ambient.transcribe._runtime.os.environ", {"PATH": nul_path}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_exe))

                    # (b) Explicit NTFS junction PATH directory (Scoop/fnm/nvm-windows) resolves cleanly
                    junc_path = os.pathsep.join([str(junc_dir), str(trusted_dir)])
                    with mock.patch.dict(os.environ, {"PATH": junc_path}):
                        self.assertEqual(
                            resolve_trusted_executable("ffmpeg"),
                            str(junc_dir / "ffmpeg.exe"),
                        )
                        self.assertIsNone(resolve_trusted_executable("whisper-cli"))

                    # (c) CWD that is explicitly on PATH (e.g. elevated shell in System32) resolves cleanly
                    os.chdir(trusted_dir)
                    with mock.patch.dict(os.environ, {"PATH": str(trusted_dir)}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_exe))
                finally:
                    os.chdir(prev_cwd)
                    os.rmdir(junc_dir)
            else:
                (cwd_dir / "ffmpeg").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                os.chmod(cwd_dir / "ffmpeg", 0o755)
                trusted_bin = trusted_dir / "ffmpeg"
                trusted_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                os.chmod(trusted_bin, 0o755)
                (script_only_dir / "whisper-cli.cmd").write_text("echo evil\n", encoding="utf-8")
                os.chmod(script_only_dir / "whisper-cli.cmd", 0o755)
                junc_bin = junc_target / "ffmpeg"
                junc_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                os.chmod(junc_bin, 0o755)
                os.symlink(junc_target, junc_dir)
                try:
                    # (a) Untrusted CWD is never hijacked
                    os.chdir(cwd_dir)
                    fake_path = os.pathsep.join(
                        [
                            "",
                            ".",
                            "..",
                            "relative_bin",
                            str(script_only_dir),
                            str(trusted_dir),
                        ]
                    )
                    with mock.patch.dict(os.environ, {"PATH": fake_path}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_bin))
                        self.assertIsNone(resolve_trusted_executable("whisper-cli"))

                    # NUL-containing PATH entries are skipped cleanly
                    nul_path = os.pathsep.join(["/bad\x00dir", str(trusted_dir)])
                    with mock.patch("legends_ambient.transcribe._runtime.os.environ", {"PATH": nul_path}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_bin))

                    # (b) Explicit symlink PATH directory (Linux usr-merge /bin, Nix profiles) resolves cleanly
                    link_path = os.pathsep.join([str(junc_dir), str(trusted_dir)])
                    with mock.patch.dict(os.environ, {"PATH": link_path}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(junc_dir / "ffmpeg"))

                    # (c) CWD explicitly listed on PATH resolves cleanly
                    os.chdir(trusted_dir)
                    with mock.patch.dict(os.environ, {"PATH": str(trusted_dir)}):
                        self.assertEqual(resolve_trusted_executable("ffmpeg"), str(trusted_bin))
                finally:
                    os.chdir(prev_cwd)

    def test_check_json_depth_enforces_deterministic_limit(self):
        check_json_depth("[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH)
        with self.assertRaises(ValueError):
            check_json_depth("[" * (MAX_JSON_DEPTH + 1) + "]" * (MAX_JSON_DEPTH + 1))
        with self.assertRaises(ValueError):
            check_json_depth('{"a":' * (MAX_JSON_DEPTH + 1) + "1" + "}" * (MAX_JSON_DEPTH + 1))

        # Brackets inside quoted strings (including escaped quotes/backslashes) do not count as depth
        quoted_brackets = '{"text": "' + "[" * 200 + '\\"\\\\' + "{" * 200 + '"}'
        check_json_depth(quoted_brackets)

        # Unterminated escaped-quote payload scans in linear O(N) time (< 1.0s)
        t0 = time.monotonic()
        check_json_depth('{"x": "' + (r'\"' * 50_000))
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)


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
                                {"text": " off", "offsets": {"from": 500, "to": 700}, "p": 0.92},
                                {"text": "line", "offsets": {"from": 700, "to": 1200}, "p": 0.90},
                                {"text": " ASR", "offsets": {"from": 1200, "to": 1500}, "p": 0.96},
                                {"text": ".", "offsets": {"from": 1500, "to": 1550}, "p": 0.98},
                                {"text": "[_TT_250]", "offsets": {"from": 2500, "to": 2500}, "p": 0.99},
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
            self.assertIn("-ojf", captured_cmd)
            self.assertNotIn("-oj", captured_cmd)
            self.assertEqual(res.model, "whisper-cli-ggml-small.en-q8_0")
            self.assertEqual(res.language, "en")
            self.assertAlmostEqual(res.duration_seconds, 4.25, places=2)
            self.assertEqual(res.text, "Ship the offline ASR upgrade. Second segment from timestamps.")
            self.assertEqual(len(res.segments), 2)
            self.assertEqual([w.word for w in res.segments[0].words], ["Ship", "offline", "ASR."])
            self.assertAlmostEqual(res.segments[0].words[1].start, 0.5, places=2)
            self.assertAlmostEqual(res.segments[0].words[1].end, 1.2, places=2)
            self.assertAlmostEqual(res.segments[0].words[1].confidence, 0.91, places=2)
            self.assertAlmostEqual(res.segments[1].start, 2.5, places=2)

    def test_whisper_cli_env_model_precedence_and_deep_json_recursion_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_dir = tmp_path / "env_models"
            env_dir.mkdir()
            env_tiny = env_dir / "ggml-tiny.bin"
            env_tiny.write_bytes(b"GGML_TINY_" + (b"\x01" * 128))

            explicit_dir = tmp_path / "explicit_models"
            explicit_dir.mkdir()
            explicit_large = explicit_dir / "ggml-large-v3.bin"
            explicit_large.write_bytes(b"GGML_LARGE_" + (b"\x02" * 128))

            with mock.patch.dict(
                os.environ, {"LEGENDS_AMBIENT_WHISPER_CLI_MODEL": str(env_tiny)}
            ):
                # Explicit --model-dir takes precedence over LEGENDS_AMBIENT_WHISPER_CLI_MODEL
                chosen_dir = resolve_whisper_cli_model(
                    model_name="large-v3", model_dir=explicit_dir
                )
                self.assertEqual(chosen_dir, explicit_large.resolve())

                # When model_path and model_dir are both None, env model is used
                chosen_env = resolve_whisper_cli_model(model_name="base")
                self.assertEqual(chosen_env, env_tiny.resolve())

                # Provenance stamps actual resolved_model.stem (ggml-tiny) when env model is used
                audio = tmp_path / "env_memo.wav"
                _write_pcm16_wav(audio)

                def fake_run_env(cmd, *, timeout, max_output_bytes, env=None):
                    of_idx = cmd.index("-of")
                    Path(f"{cmd[of_idx + 1]}.json").write_text(
                        json.dumps({"result": {"language": "en"}, "transcription": []}),
                        encoding="utf-8",
                    )
                    return BoundedCommandResult(returncode=0, stdout="", stderr="")

                with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch(
                    "legends_ambient.transcribe.whisper_backend.shutil.which",
                    side_effect=lambda name: "/opt/bin/whisper-cli" if name == "whisper-cli" else None,
                ), mock.patch(
                    "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                    side_effect=fake_run_env,
                ):
                    t_env = WhisperTranscriber(model_name="large-v3", runtime="whisper_cli")
                    res_env = t_env.transcribe(audio)
                self.assertEqual(res_env.model, "whisper-cli-ggml-tiny")

            # Deeply nested JSON (arrays and objects) fails cleanly as RuntimeError
            nested_json = tmp_path / "nested.json"
            nested_json.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
            transcriber = WhisperTranscriber(model_name="base", runtime="whisper_cli")
            with self.assertRaises(RuntimeError) as ctx:
                transcriber._read_bounded_json(nested_json, "whisper-cli")
            self.assertIn("Cannot parse whisper-cli JSON", str(ctx.exception))

            nested_obj = tmp_path / "nested_obj.json"
            nested_obj.write_text('{"a":' * 100 + "1" + "}" * 100, encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx_obj:
                transcriber._read_bounded_json(nested_obj, "whisper-cli")
            self.assertIn("Cannot parse whisper-cli JSON", str(ctx_obj.exception))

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

            # Legacy whisper CLI with offline=True refuses missing cached .pt before spawning
            empty_cache = tmp_path / "empty_xdg_cache"
            empty_cache.mkdir()
            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch.dict(
                os.environ, {"XDG_CACHE_HOME": str(empty_cache)}
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/whisper" if name == "whisper" else None,
            ), mock.patch(
                "legends_ambient.transcribe.whisper_backend.run_bounded_subprocess",
                side_effect=AssertionError("subprocess should not run when cached .pt is missing"),
            ):
                legacy_uncached = WhisperTranscriber(model_name="base", offline=True)
                with self.assertRaises(RuntimeError) as ctx:
                    legacy_uncached.transcribe(audio)
                self.assertIn("base.pt", str(ctx.exception))

            # Legacy whisper CLI fallback with offline=True succeeds when cached .pt exists
            whisper_cache_dir = empty_cache / "whisper"
            whisper_cache_dir.mkdir()
            (whisper_cache_dir / "base.pt").write_bytes(b"PT_MODEL_BYTES")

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

            with mock.patch.dict(sys.modules, {"faster_whisper": None}), mock.patch.dict(
                os.environ, {"XDG_CACHE_HOME": str(empty_cache)}
            ), mock.patch(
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

    def test_sherpa_audio_limits_compact_array_ffmpeg_fs_and_tokens_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_file = tmp_path / "sample.wav"
            _write_pcm16_wav(wav_file, sample_rate=16000, channels=1, frames=400)

            # 1. _decode_pcm_wav returns compact float32 array("f")
            sr, samples, duration = _decode_pcm_wav(wav_file)
            self.assertEqual(sr, 16000)
            self.assertIsInstance(samples, array)
            self.assertEqual(samples.typecode, "f")
            self.assertEqual(len(samples), 400)
            self.assertAlmostEqual(duration, 0.025, places=4)

            # 2. Oversized WAV fails immediately with AudioLimitExceededError without calling ffmpeg
            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend._MAX_WAV_BYTES", 512
            ), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.shutil.which",
                side_effect=AssertionError("ffmpeg should not be looked up for oversized WAV"),
            ):
                with self.assertRaises(AudioLimitExceededError):
                    _load_audio_for_sherpa(wav_file)

            # 3. Frame cap raises AudioLimitExceededError
            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend._MAX_WAV_FRAMES", 100
            ):
                with self.assertRaises(AudioLimitExceededError):
                    _load_audio_for_sherpa(wav_file)

            # 4. ffmpeg conversion passes -fs <cap> and fails closed if output hits the cap
            mp3_file = tmp_path / "long.mp3"
            mp3_file.write_bytes(b"ID3_FAKE")
            captured_cmds: list[list[str]] = []

            def fake_ffmpeg_at_cap(cmd, *, timeout, max_output_bytes, env=None):
                captured_cmds.append(list(cmd))
                out_wav = Path(cmd[-1])
                out_wav.write_bytes(b"\x00" * 2048)
                return BoundedCommandResult(returncode=0, stdout="", stderr="")

            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend._MAX_WAV_BYTES", 2048
            ), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.shutil.which",
                side_effect=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
            ), mock.patch(
                "legends_ambient.transcribe.parakeet_backend.run_bounded_subprocess",
                side_effect=fake_ffmpeg_at_cap,
            ):
                with self.assertRaises(AudioLimitExceededError):
                    _load_audio_for_sherpa(mp3_file)

            self.assertEqual(len(captured_cmds), 1)
            fs_idx = captured_cmds[0].index("-fs")
            self.assertEqual(captured_cmds[0][fs_idx + 1], "2048")

            # 5. validate_model_file max_bytes enforces tokens.txt upper bound
            big_tokens_dir = _create_valid_sherpa_onnx_dir(
                tmp_path, model_id="parakeet-tdt-0.6b-v3-int8"
            )
            (big_tokens_dir / "tokens.txt").write_text("a 0\n" * 64, encoding="utf-8")
            with mock.patch(
                "legends_ambient.transcribe.parakeet_backend._MAX_TOKENS_BYTES", 32
            ):
                with self.assertRaises(ValueError) as ctx:
                    validate_sherpa_parakeet_model_dir(big_tokens_dir)
                self.assertIn("maximum", str(ctx.exception))

            with self.assertRaises(ValueError):
                validate_model_file(
                    big_tokens_dir / "tokens.txt", min_bytes=1, max_bytes=16, label="tokens"
                )

            # 6. _transcribe_sherpa_onnx falls back to .tolist() if accept_waveform rejects array("f")
            received_types: list[type] = []

            class ListOnlyStream:
                def __init__(self) -> None:
                    self.result = types.SimpleNamespace(text="List fallback ok", tokens=[], timestamps=[])

                def accept_waveform(self, sample_rate: int, samples) -> None:
                    if not isinstance(samples, list):
                        raise TypeError("expected list")
                    received_types.append(type(samples))

            class ListOnlyRecognizer:
                def create_stream(self):
                    return ListOnlyStream()

                def decode_stream(self, stream):
                    return None

            fake_sherpa = types.ModuleType("sherpa_onnx")
            fake_sherpa.OfflineRecognizer = types.SimpleNamespace(
                from_transducer=staticmethod(lambda **kwargs: ListOnlyRecognizer())
            )
            valid_dir = _create_valid_sherpa_onnx_dir(
                tmp_path / "list_fallback", model_id="parakeet-tdt-0.6b-v3-int8"
            )
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                t_list = SherpaOnnxParakeetTranscriber(
                    model_name="parakeet-tdt-0.6b-v3-int8",
                    onnx_model_dir=valid_dir,
                )
                res_list = t_list.transcribe(wav_file)
            self.assertEqual(res_list.text, "List fallback ok")
            self.assertEqual(received_types, [list])


if __name__ == "__main__":
    unittest.main()
