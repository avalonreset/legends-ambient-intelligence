"""Unit tests for audio source scanning and timestamp parsing."""

from datetime import datetime
import errno
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest import mock

from legends_ambient.ingest.device_source import (
    DeviceSource,
    _win32_eject_volume,
    _win32_find_mounted_device,
    find_mounted_device,
    validate_device_label,
)
from legends_ambient.ingest.local_source import LocalDirectorySource
from legends_ambient.ingest.sources import (
    AudioFile,
    compute_file_sha256,
    is_symlink_or_reparse,
    parse_recording_timestamp,
    scan_audio_directory,
)


class TestSources(unittest.TestCase):
    def test_parse_recording_timestamp_kt5000(self):
        # Format: VRmm_dd_yy-hh_mm_ss.WAV (standard hardware recorder format)
        parsed_us = parse_recording_timestamp("VR09_24_26-10_15_30.WAV")
        self.assertIsNotNone(parsed_us)
        self.assertEqual(parsed_us, datetime(2026, 9, 24, 10, 15, 30))

        # Format: VRyy_mm_dd-hh_mm_ss.WAV (ISO variant)
        parsed_iso = parse_recording_timestamp("VR26_09_24-10_15_30.WAV")
        self.assertIsNotNone(parsed_iso)
        self.assertEqual(parsed_iso, datetime(2026, 9, 24, 10, 15, 30))

        parsed_r = parse_recording_timestamp("R07_17_26-00_48_10.WAV")
        self.assertIsNotNone(parsed_r)
        self.assertEqual(parsed_r, datetime(2026, 7, 17, 0, 48, 10))

    def test_parse_recording_timestamp_iso(self):
        parsed = parse_recording_timestamp("2026-09-24_10-15-30.wav")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed, datetime(2026, 9, 24, 10, 15, 30))

        parsed_compact = parse_recording_timestamp("20260924_101530.mp3")
        self.assertIsNotNone(parsed_compact)
        self.assertEqual(parsed_compact, datetime(2026, 9, 24, 10, 15, 30))

    def test_parse_recording_timestamp_invalid(self):
        self.assertIsNone(parse_recording_timestamp("not_a_recording.wav"))
        self.assertIsNone(parse_recording_timestamp("test.txt"))

    def test_scan_audio_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "rec1.wav").write_bytes(b"RIFFdummywav1")
            (tmp_path / "rec2.mp3").write_bytes(b"ID3dummymp3")
            (tmp_path / "notes.txt").write_text("not audio", encoding="utf-8")

            scanned = scan_audio_directory(tmp_path)
            self.assertEqual(len(scanned), 2)
            names = [p.name for p in scanned]
            self.assertIn("rec1.wav", names)
            self.assertIn("rec2.mp3", names)
            self.assertNotIn("notes.txt", names)

    def test_compute_file_sha256_and_audio_file(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"SAMPLE_AUDIO_DATA_FOR_HASHING")
            temp_path = Path(f.name)

        try:
            expected_hash = "2CF66ACB13C2FBF53E6EDF2F82DD44222A9F0851F9E9DB619FC13258B87F8D74"
            actual_hash = compute_file_sha256(temp_path)
            self.assertEqual(actual_hash, expected_hash)

            audio_file = AudioFile.from_path(temp_path)
            self.assertEqual(audio_file.filename, temp_path.name)
            self.assertEqual(audio_file.size_bytes, 29)
            self.assertEqual(audio_file.sha256, expected_hash)
        finally:
            temp_path.unlink(missing_ok=True)


class TestSourcesEdge(unittest.TestCase):
    def test_scan_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.assertEqual(scan_audio_directory(Path(tmp_dir)), [])

    def test_scan_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "nope"
            self.assertEqual(scan_audio_directory(missing), [])

    def test_scan_file_path_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "file.wav"
            target.write_bytes(b"RIFF")
            self.assertEqual(scan_audio_directory(target), [])

    def test_scan_non_audio_only(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
            (tmp_path / "image.png").write_bytes(b"PNG")
            self.assertEqual(scan_audio_directory(tmp_path), [])

    def test_scan_uppercase_extension(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "REC.WAV").write_bytes(b"RIFF")
            scanned = scan_audio_directory(tmp_path)
            self.assertEqual([p.name for p in scanned], ["REC.WAV"])

    def test_scan_recursive(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "top.wav").write_bytes(b"RIFF")
            sub = tmp_path / "sub"
            sub.mkdir()
            (sub / "nested.mp3").write_bytes(b"ID3")

            flat = scan_audio_directory(tmp_path, recursive=False)
            self.assertEqual([p.name for p in flat], ["top.wav"])

            deep = scan_audio_directory(tmp_path, recursive=True)
            self.assertEqual(sorted(p.name for p in deep), ["nested.mp3", "top.wav"])

    def test_parse_invalid_calendar_dates(self):
        self.assertIsNone(parse_recording_timestamp("VR13_45_99-99_99_99.WAV"))
        self.assertIsNone(parse_recording_timestamp("2026-13-45_10-00-00.wav"))
        self.assertIsNone(parse_recording_timestamp("2026-09-24_25-00-00.wav"))

    def test_audiofile_missing_path_raises(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "gone.wav"
            with self.assertRaises(OSError):
                AudioFile.from_path(missing)

    def test_compute_hash_empty_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "empty.wav"
            target.write_bytes(b"")
            self.assertEqual(
                compute_file_sha256(target),
                "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
            )

    def test_local_source_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            src = LocalDirectorySource(Path(tmp_dir) / "missing")
            self.assertFalse(src.exists())
            self.assertEqual(src.discover(), [])

    def test_local_source_discovers_audio(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "a.wav").write_bytes(b"RIFF")
            (tmp_path / "b.txt").write_text("x", encoding="utf-8")
            src = LocalDirectorySource(tmp_path)
            self.assertTrue(src.exists())
            found = src.discover()
            self.assertEqual([a.filename for a in found], ["a.wav"])

    def test_device_source_prefers_recorded_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "root.wav").write_bytes(b"RIFF")
            rec = root / "RECORDED"
            rec.mkdir()
            (rec / "field.wav").write_bytes(b"RIFF")

            dev = DeviceSource(root)
            preferred = dev.discover()
            self.assertEqual([a.filename for a in preferred], ["field.wav"])

            all_files = dev.discover(subfolder=None)
            self.assertEqual(sorted(a.filename for a in all_files), ["field.wav", "root.wav"])

    def test_device_source_missing_root(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dev = DeviceSource(Path(tmp_dir) / "missing")
            self.assertEqual(dev.discover(), [])

    def test_find_mounted_device_empty_label(self):
        self.assertIsNone(find_mounted_device(""))
        self.assertIsNone(find_mounted_device("   "))

    def test_find_mounted_device_unlikely_label(self):
        self.assertIsNone(find_mounted_device("NO_SUCH_VOLUME_XYZ_123"))

    def test_win32_find_mounted_device_mocked_kernel32(self):
        from unittest import mock

        fake_kernel32 = mock.MagicMock()
        # Drives C (bit 2) and E (bit 4)
        fake_kernel32.GetLogicalDrives.return_value = (1 << 2) | (1 << 4)

        def fake_get_drive_type(root_ptr):
            root = root_ptr.value
            if root == "C:\\":
                return 3  # DRIVE_FIXED
            if root == "E:\\":
                return 2  # DRIVE_REMOVABLE
            return 0

        def fake_get_vol_info(root_ptr, vol_buf, buf_len, *args):
            root = root_ptr.value
            if root == "C:\\":
                vol_buf.value = "KT5000"  # Fixed drive masquerading as KT5000 must be ignored
                return 1
            if root == "E:\\":
                vol_buf.value = "KT5000"
                return 1
            return 0

        fake_kernel32.GetDriveTypeW.side_effect = fake_get_drive_type
        fake_kernel32.GetVolumeInformationW.side_effect = fake_get_vol_info
        fake_windll = mock.MagicMock(kernel32=fake_kernel32)

        with mock.patch("legends_ambient.ingest.device_source.ctypes.windll", fake_windll, create=True):
            self.assertEqual(_win32_find_mounted_device("kt5000"), Path("E:\\"))
            self.assertIsNone(_win32_find_mounted_device("MISSING_VOL"))

    def test_win32_eject_volume_mocked_kernel32(self):
        from unittest import mock

        self.assertFalse(_win32_eject_volume(Path("not-a-drive")))

        fake_kernel32 = mock.MagicMock()
        fake_kernel32.GetDriveTypeW.return_value = 2  # DRIVE_REMOVABLE
        fake_kernel32.CreateFileW.return_value = 42
        fake_kernel32.DeviceIoControl.return_value = 1
        fake_windll = mock.MagicMock(kernel32=fake_kernel32)

        with mock.patch("legends_ambient.ingest.device_source.ctypes.windll", fake_windll, create=True):
            self.assertTrue(_win32_eject_volume(Path("E:\\")))
            self.assertEqual(fake_kernel32.DeviceIoControl.call_count, 4)
            fake_kernel32.CloseHandle.assert_called_once()

        # Refuse to eject fixed drives (DRIVE_FIXED = 3)
        fake_kernel32.reset_mock()
        fake_kernel32.GetDriveTypeW.return_value = 3
        with mock.patch("legends_ambient.ingest.device_source.ctypes.windll", fake_windll, create=True):
            self.assertFalse(_win32_eject_volume(Path("C:\\")))
            fake_kernel32.CreateFileW.assert_not_called()

    def test_validate_device_label_rejects_traversal(self):
        self.assertEqual(validate_device_label("KT5000"), "KT5000")
        for bad in ("../etc", "a/b", "a\\b", "C:drive", ""):
            with self.assertRaises(ValueError):
                validate_device_label(bad)

    @unittest.skipUnless(sys.platform == "win32", "Windows NTFS junction regression test")
    def test_windows_real_ntfs_junction_detected_and_blocked(self):
        import _winapi

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            external = tmp_path / "external_audio"
            external.mkdir()
            (external / "secret.wav").write_bytes(b"RIFF_SECRET")

            root = tmp_path / "root"
            root.mkdir()
            junc = root / "linked_raw"
            _winapi.CreateJunction(str(external), str(junc))
            try:
                self.assertTrue(is_symlink_or_reparse(junc))
                self.assertEqual(scan_audio_directory(junc), [])
                self.assertEqual(scan_audio_directory(root, recursive=True), [])
                src = LocalDirectorySource(junc)
                self.assertFalse(src.exists())
                self.assertEqual(src.discover(), [])
            finally:
                os.rmdir(junc)

    @unittest.skipUnless(sys.platform == "win32", "Windows NTFS junction cycle regression test")
    def test_windows_nested_junction_cycle_does_not_crash_scan(self):
        import _winapi

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "root"
            root.mkdir()
            (root / "good.wav").write_bytes(b"RIFF_GOOD")
            sub = root / "sub"
            sub.mkdir()
            (sub / "nested.mp3").write_bytes(b"ID3_NESTED")

            loop_top = root / "loop"
            loop_sub = sub / "back"
            _winapi.CreateJunction(str(root), str(loop_top))
            _winapi.CreateJunction(str(root), str(loop_sub))
            try:
                found_deep = scan_audio_directory(root, recursive=True)
                self.assertEqual([p.name for p in found_deep], ["good.wav", "nested.mp3"])
                found_flat = scan_audio_directory(root, recursive=False)
                self.assertEqual([p.name for p in found_flat], ["good.wav"])
            finally:
                os.rmdir(loop_sub)
                os.rmdir(loop_top)

    @unittest.skipIf(sys.platform == "win32", "POSIX symlink cycle regression test")
    def test_posix_nested_symlink_cycle_does_not_crash_scan(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "root"
            root.mkdir()
            (root / "good.wav").write_bytes(b"RIFF_GOOD")
            sub = root / "sub"
            sub.mkdir()
            (sub / "nested.mp3").write_bytes(b"ID3_NESTED")
            os.symlink(root, root / "loop")
            os.symlink(root, sub / "back")

            found_deep = scan_audio_directory(root, recursive=True)
            self.assertEqual([p.name for p in found_deep], ["good.wav", "nested.mp3"])
            found_flat = scan_audio_directory(root, recursive=False)
            self.assertEqual([p.name for p in found_flat], ["good.wav"])

    def test_reparse_tag_classification_spares_onedrive_and_blocks_surrogates(self):
        target = Path("dummy_path")

        # OneDrive cloud placeholder (0x9000001A), NTFS dedup (0x80000013), WOF (0x80000017) -> allowed
        for benign_tag in (0x9000001A, 0x80000013, 0x80000017):
            fake_st = types.SimpleNamespace(
                st_mode=stat.S_IFREG | 0o644,
                st_reparse_tag=benign_tag,
                st_file_attributes=0x420,
            )
            with mock.patch("legends_ambient.ingest.sources.os.lstat", return_value=fake_st):
                self.assertFalse(is_symlink_or_reparse(target), hex(benign_tag))

        # NTFS junction / mount point (0xA0000003) and symlink (0xA000000C) -> refused
        for surrogate_tag in (0xA0000003, 0xA000000C):
            fake_st = types.SimpleNamespace(
                st_mode=stat.S_IFDIR | 0o755,
                st_reparse_tag=surrogate_tag,
                st_file_attributes=0x410,
            )
            with mock.patch("legends_ambient.ingest.sources.os.lstat", return_value=fake_st):
                self.assertTrue(is_symlink_or_reparse(target), hex(surrogate_tag))

        # Fallback: st_reparse_tag == 0 with FILE_ATTRIBUTE_REPARSE_POINT (0x400) -> refused
        fallback_st = types.SimpleNamespace(
            st_mode=stat.S_IFDIR | 0o755,
            st_reparse_tag=0,
            st_file_attributes=0x400,
        )
        with mock.patch("legends_ambient.ingest.sources.os.lstat", return_value=fallback_st):
            self.assertTrue(is_symlink_or_reparse(target))

        # POSIX symlink mode bit -> refused
        symlink_st = types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777)
        with mock.patch("legends_ambient.ingest.sources.os.lstat", return_value=symlink_st):
            self.assertTrue(is_symlink_or_reparse(target))

        # Non-existent / invalid-name OSErrors return False; permission errors fail closed (True)
        for err in (
            FileNotFoundError(errno.ENOENT, "missing"),
            NotADirectoryError(errno.ENOTDIR, "not a dir"),
            OSError(errno.ENOENT, "enoent"),
        ):
            with mock.patch("legends_ambient.ingest.sources.os.lstat", side_effect=err):
                self.assertFalse(is_symlink_or_reparse(target))

        win_invalid = OSError("invalid name")
        win_invalid.winerror = 123
        with mock.patch("legends_ambient.ingest.sources.os.lstat", side_effect=win_invalid):
            self.assertFalse(is_symlink_or_reparse(target))

        with mock.patch(
            "legends_ambient.ingest.sources.os.lstat",
            side_effect=PermissionError(errno.EACCES, "denied"),
        ):
            self.assertTrue(is_symlink_or_reparse(target))


if __name__ == "__main__":
    unittest.main()
