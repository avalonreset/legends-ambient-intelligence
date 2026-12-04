"""Unit tests for prompt recovery, concept extraction, and Obsidian export."""

from datetime import datetime, timedelta, timezone, tzinfo
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from legends_ambient.distill.concepts import extract_distilled_candidates
from legends_ambient.distill.obsidian_export import generate_obsidian_note
from legends_ambient.distill.prompt_recovery import analyze_prompt_recovery
from legends_ambient.ingest.sources import AudioFile
from legends_ambient.transcribe.engine import TranscriptionResult


class TestDistill(unittest.TestCase):
    def test_prompt_recovery_rollover(self):
        # File 1 closed at 10:15:00 local wall-clock time (stored as UTC mtime)
        # File 2 encoded hardware filename timestamp is 10:15:01 local (gap = 1.0s, within 2.0s)
        f1 = AudioFile(
            path=Path("dummy/VR26_09_24-10_00_00.WAV"),
            filename="VR26_09_24-10_00_00.WAV",
            size_bytes=1000,
            last_modified_iso=datetime(2026, 9, 24, 10, 15, 0).astimezone(timezone.utc).isoformat(),
            sha256="HASH1",
            recording_start_iso=datetime(2026, 9, 24, 10, 0, 0).isoformat(),
        )
        f2 = AudioFile(
            path=Path("dummy/VR26_09_24-10_15_01.WAV"),
            filename="VR26_09_24-10_15_01.WAV",
            size_bytes=1000,
            last_modified_iso=datetime(2026, 9, 24, 10, 30, 0).astimezone(timezone.utc).isoformat(),
            sha256="HASH2",
            recording_start_iso=datetime(2026, 9, 24, 10, 15, 1).isoformat(),
        )

        plan = analyze_prompt_recovery([f1, f2], latest_tail_minutes=15, predecessor_tail_minutes=5)
        self.assertEqual(plan.status, "include-predecessor-tail")
        self.assertTrue(plan.rollover_detected)
        self.assertEqual(plan.boundary_gap_seconds, 1.0)
        self.assertEqual(len(plan.clip_plan), 2)
        self.assertEqual(plan.clip_plan[0].role, "predecessor-tail")
        self.assertEqual(plan.clip_plan[1].role, "latest-tail")

    def test_prompt_recovery_continuation_cue(self):
        # Independent timestamps, but newest transcript starts with 'and then'
        f1 = AudioFile(
            path=Path("dummy/rec1.wav"),
            filename="rec1.wav",
            size_bytes=1000,
            last_modified_iso=datetime(2026, 9, 24, 8, 0, 0, tzinfo=timezone.utc).isoformat(),
            sha256="HASH1",
        )
        f2 = AudioFile(
            path=Path("dummy/rec2.wav"),
            filename="rec2.wav",
            size_bytes=1000,
            last_modified_iso=datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc).isoformat(),
            sha256="HASH2",
        )

        plan = analyze_prompt_recovery(
            [f1, f2],
            latest_transcript_text="and because of that we need to publish the module today.",
        )
        self.assertEqual(plan.status, "include-predecessor-tail")
        self.assertTrue(plan.starts_mid_thought)

    def test_extract_concepts_and_obsidian_export(self):
        sample_transcript = (
            "We had a long discussion about audio pipelines. "
            "We decided to release the new ambient intelligence package today. "
            "You need to make sure to update the documentation and publish the release. "
            "The architecture is modular and runs locally."
        )
        candidates = extract_distilled_candidates(sample_transcript)
        self.assertGreater(len(candidates.action_items), 0)
        self.assertTrue(any("make sure to" in a.lower() for a in candidates.action_items))

        with tempfile.TemporaryDirectory() as tmp_vault:
            vault_path = Path(tmp_vault)
            res = TranscriptionResult(
                audio_path="",
                filename="meeting_note_01.wav",
                duration_seconds=124.5,
                language="en",
                text=sample_transcript,
                model="mock-v1",
            )
            content, written = generate_obsidian_note(
                candidate=candidates,
                result=res,
                vault_path=vault_path,
                note_slug="meeting_note_01",
            )

            self.assertIsNotNone(written)
            self.assertTrue(written.is_file())
            note_text = written.read_text(encoding="utf-8")
            self.assertIn("type: ambient-distill", note_text)
            self.assertIn("meeting_note_01.wav", note_text)
            self.assertIn("Action candidates", note_text)


def _make_audio(filename, mtime, sha, recording_start=None):
    return AudioFile(
        path=Path(f"dummy/{filename}"),
        filename=filename,
        size_bytes=1000,
        last_modified_iso=mtime.isoformat(),
        sha256=sha,
        recording_start_iso=recording_start.isoformat() if recording_start else None,
    )


class TestPromptRecoveryEdge(unittest.TestCase):
    def test_empty_files_raises(self):
        with self.assertRaises(ValueError):
            analyze_prompt_recovery([])

    def test_single_file_has_no_predecessor(self):
        only = _make_audio(
            "solo.wav",
            datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc),
            "H1",
        )
        plan = analyze_prompt_recovery([only])
        self.assertEqual(plan.status, "latest-only")
        self.assertEqual(plan.reason, "no-predecessor-found")
        self.assertIsNone(plan.predecessor_file)
        self.assertFalse(plan.rollover_detected)
        self.assertIsNone(plan.boundary_gap_seconds)
        self.assertEqual(len(plan.clip_plan), 1)
        self.assertEqual(plan.clip_plan[0].role, "latest-tail")

    def test_tolerance_boundary_exact_match(self):
        pred = _make_audio(
            "a.wav",
            datetime(2026, 9, 24, 10, 15, 0, tzinfo=timezone.utc),
            "H1",
        )
        latest = _make_audio(
            "b.wav",
            datetime(2026, 9, 24, 10, 30, 0, tzinfo=timezone.utc),
            "H2",
            datetime(2026, 9, 24, 10, 15, 2, tzinfo=timezone.utc),
        )
        plan = analyze_prompt_recovery([pred, latest])
        self.assertEqual(plan.boundary_gap_seconds, 2.0)
        self.assertTrue(plan.rollover_detected)
        self.assertEqual(plan.status, "include-predecessor-tail")

    def test_tolerance_boundary_just_over(self):
        pred = _make_audio(
            "a.wav",
            datetime(2026, 9, 24, 10, 15, 0, tzinfo=timezone.utc),
            "H1",
        )
        latest = _make_audio(
            "b.wav",
            datetime(2026, 9, 24, 10, 30, 0, tzinfo=timezone.utc),
            "H2",
            datetime(2026, 9, 24, 10, 15, 3, tzinfo=timezone.utc),
        )
        plan = analyze_prompt_recovery([pred, latest])
        self.assertEqual(plan.boundary_gap_seconds, 3.0)
        self.assertFalse(plan.rollover_detected)
        self.assertEqual(plan.status, "latest-only")
        self.assertEqual(plan.reason, "no-rollover-or-continuation-evidence")

    def test_naive_local_rollover_on_non_utc_timezones(self):
        # Negative UTC offset (EST, UTC-5): 2026-12-03 22:15:00 local == 2026-12-04 03:15:00 UTC
        est = timezone(timedelta(hours=-5))
        part1 = AudioFile(
            path=Path("dummy/20261203_220000_part1.wav"),
            filename="20261203_220000_part1.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-04T03:15:00+00:00",
            sha256="H1",
            recording_start_iso="2026-12-03T22:00:00",
        )
        part2 = AudioFile(
            path=Path("dummy/20261203_221500_part2.wav"),
            filename="20261203_221500_part2.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-04T03:30:00+00:00",
            sha256="H2",
            recording_start_iso="2026-12-03T22:15:00",
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=est
        ):
            plan = analyze_prompt_recovery([part1, part2])
        self.assertEqual(plan.boundary_gap_seconds, 0.0)
        self.assertTrue(plan.rollover_detected)
        self.assertEqual(plan.status, "include-predecessor-tail")
        self.assertEqual(plan.latest_file, "20261203_221500_part2.wav")
        self.assertEqual(plan.predecessor_file, "20261203_220000_part1.wav")

        # Even when predecessor lacks a filename timestamp and crosses UTC midnight, sorting stays accurate.
        part1_no_ts = AudioFile(
            path=Path("dummy/part1.wav"),
            filename="part1.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-04T03:15:00+00:00",
            sha256="H1",
            recording_start_iso=None,
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=est
        ):
            plan_mixed = analyze_prompt_recovery([part2, part1_no_ts])
        self.assertEqual(plan_mixed.latest_file, "20261203_221500_part2.wav")
        self.assertEqual(plan_mixed.predecessor_file, "part1.wav")
        self.assertEqual(plan_mixed.boundary_gap_seconds, 0.0)
        self.assertTrue(plan_mixed.rollover_detected)

        # Positive UTC offset (JST, UTC+9): 2026-12-04 07:15:00 local == 2026-12-03 22:15:00 UTC
        jst = timezone(timedelta(hours=9))
        jst_p1 = AudioFile(
            path=Path("dummy/20261204_070000_part1.wav"),
            filename="20261204_070000_part1.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-03T22:15:00+00:00",
            sha256="H3",
            recording_start_iso="2026-12-04T07:00:00",
        )
        jst_p2 = AudioFile(
            path=Path("dummy/20261204_071500_part2.wav"),
            filename="20261204_071500_part2.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-03T22:30:00+00:00",
            sha256="H4",
            recording_start_iso="2026-12-04T07:15:00",
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=jst
        ):
            plan_jst = analyze_prompt_recovery([jst_p1, jst_p2])
        self.assertEqual(plan_jst.boundary_gap_seconds, 0.0)
        self.assertTrue(plan_jst.rollover_detected)
        self.assertEqual(plan_jst.status, "include-predecessor-tail")

    def test_timezone_aware_recording_start_is_untouched(self):
        # Host local tz is mocked to UTC+9, but aware -05:00 and +00:00 strings keep their own offsets.
        jst = timezone(timedelta(hours=9))
        pred = AudioFile(
            path=Path("dummy/a.wav"),
            filename="a.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-04T03:15:00+00:00",
            sha256="H1",
        )
        latest_offset = AudioFile(
            path=Path("dummy/b.wav"),
            filename="b.wav",
            size_bytes=1000,
            last_modified_iso="2026-12-04T03:30:00+00:00",
            sha256="H2",
            recording_start_iso="2026-12-03T22:15:00-05:00",
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=jst
        ):
            plan = analyze_prompt_recovery([pred, latest_offset])
        self.assertEqual(plan.boundary_gap_seconds, 0.0)
        self.assertTrue(plan.rollover_detected)
        self.assertEqual(plan.status, "include-predecessor-tail")

    def test_from_path_real_local_mtime_zero_second_rollover(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p1 = tmp_path / "20261203_220000_part1.wav"
            p2 = tmp_path / "20261203_221500_part2.wav"
            p1.write_bytes(b"RIFF_PART1")
            p2.write_bytes(b"RIFF_PART2")

            t_close = datetime(2026, 12, 3, 22, 15, 0).timestamp()
            t_close_2 = datetime(2026, 12, 3, 22, 30, 0).timestamp()
            os.utime(p1, (t_close, t_close))
            os.utime(p2, (t_close_2, t_close_2))

            a1 = AudioFile.from_path(p1)
            a2 = AudioFile.from_path(p2)
            plan = analyze_prompt_recovery([a1, a2])

        self.assertEqual(plan.boundary_gap_seconds, 0.0)
        self.assertTrue(plan.rollover_detected)
        self.assertEqual(plan.status, "include-predecessor-tail")

    def test_missing_recording_start_skips_gap(self):
        pred = _make_audio(
            "a.wav",
            datetime(2026, 9, 24, 9, 0, 0, tzinfo=timezone.utc),
            "H1",
        )
        latest = _make_audio(
            "b.wav",
            datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc),
            "H2",
        )
        plan = analyze_prompt_recovery([pred, latest])
        self.assertIsNone(plan.boundary_gap_seconds)
        self.assertFalse(plan.rollover_detected)
        self.assertEqual(plan.status, "latest-only")

    def test_malformed_timestamps_do_not_crash(self):
        pred = AudioFile(
            path=Path("dummy/a.wav"),
            filename="a.wav",
            size_bytes=10,
            last_modified_iso="a",
            sha256="H1",
        )
        latest = AudioFile(
            path=Path("dummy/b.wav"),
            filename="b.wav",
            size_bytes=10,
            last_modified_iso="b",
            sha256="H2",
            recording_start_iso="z",
        )
        plan = analyze_prompt_recovery([pred, latest])
        self.assertIsNone(plan.boundary_gap_seconds)
        self.assertFalse(plan.rollover_detected)
        self.assertEqual(plan.status, "latest-only")

    def test_transcript_variants(self):
        pred = _make_audio("a.wav", datetime(2026, 9, 24, 8, 0, 0, tzinfo=timezone.utc), "H1")
        latest = _make_audio("b.wav", datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc), "H2")

        for text in (None, "", "   "):
            plan = analyze_prompt_recovery([pred, latest], latest_transcript_text=text)
            self.assertFalse(plan.starts_mid_thought)
            self.assertEqual(plan.status, "latest-only")

        upper = analyze_prompt_recovery([pred, latest], latest_transcript_text="And then we shipped it.")
        self.assertTrue(upper.starts_mid_thought)
        self.assertEqual(upper.status, "include-predecessor-tail")

        padded = analyze_prompt_recovery([pred, latest], latest_transcript_text="  but first we checked.")
        self.assertTrue(padded.starts_mid_thought)

        plain = analyze_prompt_recovery([pred, latest], latest_transcript_text="Hello world today.")
        self.assertFalse(plain.starts_mid_thought)
        self.assertEqual(plain.status, "latest-only")

    def test_negative_tails_clamped_to_zero(self):
        pred = _make_audio("a.wav", datetime(2026, 9, 24, 8, 0, 0, tzinfo=timezone.utc), "H1")
        latest = _make_audio("b.wav", datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc), "H2")
        plan = analyze_prompt_recovery(
            [pred, latest],
            latest_transcript_text="and so we continue.",
            latest_tail_minutes=-5,
            predecessor_tail_minutes=-2,
        )
        self.assertEqual(plan.status, "include-predecessor-tail")
        for clip in plan.clip_plan:
            self.assertGreaterEqual(clip.tail_seconds, 0)
        self.assertEqual(plan.clip_plan[0].tail_seconds, 0)
        self.assertEqual(plan.clip_plan[1].tail_seconds, 0)

    def test_epoch_reset_1970_filenames_do_not_crash_on_windows(self):
        a1 = AudioFile(
            path=Path("dummy/19700101_000000.wav"),
            filename="19700101_000000.wav",
            size_bytes=10,
            last_modified_iso="2026-12-03T10:00:00+00:00",
            sha256="H1",
            recording_start_iso="1970-01-01T00:00:00",
        )
        a2 = AudioFile(
            path=Path("dummy/19700101_001500.wav"),
            filename="19700101_001500.wav",
            size_bytes=10,
            last_modified_iso="2026-12-03T10:15:00+00:00",
            sha256="H2",
            recording_start_iso="1970-01-01T00:15:00",
        )
        plan = analyze_prompt_recovery([a1, a2])
        self.assertEqual(plan.latest_file, "19700101_001500.wav")
        self.assertEqual(plan.predecessor_file, "19700101_000000.wav")
        self.assertFalse(plan.rollover_detected)

    def test_dst_fallback_and_spring_forward_rollovers(self):
        class FakeEasternTz(tzinfo):
            """Deterministic US Eastern tzinfo for 2026 DST transitions (no tzdata needed)."""

            def utcoffset(self, dt):
                if dt is None:
                    return timedelta(hours=-5)
                naive = dt.replace(tzinfo=None)
                spring_start = datetime(2026, 3, 8, 2, 0, 0)
                spring_end = datetime(2026, 3, 8, 3, 0, 0)
                fall_start = datetime(2026, 11, 1, 1, 0, 0)
                fall_end = datetime(2026, 11, 1, 2, 0, 0)
                if spring_start <= naive < spring_end:
                    # Gap hour: fold=0 yields standard (-5), fold=1 yields daylight (-4)
                    return timedelta(hours=-4 if dt.fold == 1 else -5)
                if fall_start <= naive < fall_end:
                    # Ambiguous hour: fold=0 yields daylight (-4), fold=1 yields standard (-5)
                    return timedelta(hours=-5 if dt.fold == 1 else -4)
                if spring_end <= naive < fall_start:
                    return timedelta(hours=-4)
                return timedelta(hours=-5)

            def dst(self, dt):
                return timedelta(hours=1) if self.utcoffset(dt) == timedelta(hours=-4) else timedelta(0)

            def tzname(self, dt):
                return "EDT" if self.utcoffset(dt) == timedelta(hours=-4) else "EST"

        eastern = FakeEasternTz()

        # 1. DST fall-back: Part 1 started 01:45 EDT (05:45 UTC), closed 01:00 EST (06:00 UTC);
        #    Part 2 naive 2026-11-01T01:00:00 (fold=1 EST == 06:00 UTC), closed 06:15 UTC.
        fb1 = AudioFile(
            path=Path("dummy/20261101_014500_part1.wav"),
            filename="20261101_014500_part1.wav",
            size_bytes=1000,
            last_modified_iso="2026-11-01T06:00:00+00:00",
            sha256="FB1",
            recording_start_iso="2026-11-01T01:45:00",
        )
        fb2 = AudioFile(
            path=Path("dummy/20261101_010000_part2.wav"),
            filename="20261101_010000_part2.wav",
            size_bytes=1000,
            last_modified_iso="2026-11-01T06:15:00+00:00",
            sha256="FB2",
            recording_start_iso="2026-11-01T01:00:00",
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=eastern
        ):
            fb_plan = analyze_prompt_recovery([fb1, fb2])
        self.assertEqual(fb_plan.latest_file, "20261101_010000_part2.wav")
        self.assertEqual(fb_plan.predecessor_file, "20261101_014500_part1.wav")
        self.assertEqual(fb_plan.boundary_gap_seconds, 0.0)
        self.assertTrue(fb_plan.rollover_detected)
        self.assertEqual(fb_plan.status, "include-predecessor-tail")

        # 2. DST spring-forward: non-DST hardware RTC writes 2026-03-08T02:15:00 (standard -05:00 == 07:15 UTC)
        #    matching predecessor closed at 03:15 EDT (07:15 UTC).
        sf1 = AudioFile(
            path=Path("dummy/20260308_020000_part1.wav"),
            filename="20260308_020000_part1.wav",
            size_bytes=1000,
            last_modified_iso="2026-03-08T07:15:00+00:00",
            sha256="SF1",
            recording_start_iso="2026-03-08T02:00:00",
        )
        sf2 = AudioFile(
            path=Path("dummy/20260308_021500_part2.wav"),
            filename="20260308_021500_part2.wav",
            size_bytes=1000,
            last_modified_iso="2026-03-08T07:30:00+00:00",
            sha256="SF2",
            recording_start_iso="2026-03-08T02:15:00",
        )
        with mock.patch(
            "legends_ambient.distill.prompt_recovery._resolve_local_tz", return_value=eastern
        ):
            sf_plan = analyze_prompt_recovery([sf1, sf2])
        self.assertEqual(sf_plan.boundary_gap_seconds, 0.0)
        self.assertTrue(sf_plan.rollover_detected)
        self.assertEqual(sf_plan.status, "include-predecessor-tail")

    def test_continuation_handles_utf8_bom_and_so_cue(self):
        pred = _make_audio("a.wav", datetime(2026, 9, 24, 8, 0, 0, tzinfo=timezone.utc), "H1")
        latest = _make_audio("b.wav", datetime(2026, 9, 24, 10, 0, 0, tzinfo=timezone.utc), "H2")

        bom_plan = analyze_prompt_recovery(
            [pred, latest], latest_transcript_text="\ufeffand then we continued."
        )
        self.assertTrue(bom_plan.starts_mid_thought)
        self.assertEqual(bom_plan.status, "include-predecessor-tail")

        so_plan = analyze_prompt_recovery(
            [pred, latest], latest_transcript_text="So we finalized the rollout."
        )
        self.assertTrue(so_plan.starts_mid_thought)
        self.assertEqual(so_plan.status, "include-predecessor-tail")


class TestConceptsEdge(unittest.TestCase):
    def test_empty_text_uses_default_summary(self):
        candidate = extract_distilled_candidates("")
        self.assertEqual(candidate.summary, "Ambient capture recording.")
        self.assertEqual(candidate.action_items, [])
        self.assertEqual(candidate.key_themes, [])

    def test_whitespace_text_uses_default_summary(self):
        candidate = extract_distilled_candidates("   \n  ")
        self.assertEqual(candidate.summary, "Ambient capture recording.")

    def test_plain_text_has_no_actions(self):
        candidate = extract_distilled_candidates(
            "The sky was blue over the quiet harbor this morning."
        )
        self.assertEqual(candidate.action_items, [])
        self.assertGreater(len(candidate.raw_takeaways), 0)

    def test_short_text_does_not_crash(self):
        candidate = extract_distilled_candidates("hi")
        self.assertEqual(candidate.summary, "hi")
        self.assertEqual(candidate.action_items, [])


class TestObsidianEdge(unittest.TestCase):
    def _result(self, filename="note.wav"):
        return TranscriptionResult(
            audio_path="",
            filename=filename,
            duration_seconds=10.0,
            language="en",
            text="We decided to ship. You should update the docs.",
            model="mock-v1",
        )

    def test_no_vault_returns_content_only(self):
        candidate = extract_distilled_candidates("We decided to ship today quickly.")
        content, written = generate_obsidian_note(candidate=candidate, result=self._result())
        self.assertIsNone(written)
        self.assertIn("type: ambient-distill", content)
        self.assertIn("Ambient Note:", content)

    def test_slug_with_separators_stays_in_vault(self):
        with tempfile.TemporaryDirectory() as tmp_vault:
            vault = Path(tmp_vault)
            candidate = extract_distilled_candidates("We decided to ship today quickly.")
            content, written = generate_obsidian_note(
                candidate=candidate,
                result=self._result(),
                vault_path=vault,
                note_slug="../evil",
            )
            self.assertIsNotNone(written)
            self.assertEqual(written.parent.resolve(), vault.resolve())
            self.assertNotIn("/", written.name)
            self.assertTrue(written.is_file())

    def test_multiline_items_stay_on_one_line(self):
        candidate = extract_distilled_candidates("line one")
        candidate.raw_takeaways = ["first\nsecond"]
        candidate.action_items = ["do this\nthen that"]
        content, written = generate_obsidian_note(candidate=candidate, result=self._result())
        self.assertIsNone(written)
        self.assertIn("- first second", content)
        self.assertIn("- [ ] do this then that", content)

    def test_vault_path_must_be_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file.txt"
            blocker.write_text("x", encoding="utf-8")
            candidate = extract_distilled_candidates("We decided to ship today quickly.")
            with self.assertRaises(ValueError):
                generate_obsidian_note(
                    candidate=candidate, result=self._result(), vault_path=blocker
                )

    def test_slug_windows_drive_and_reserved_names_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp_vault:
            vault = Path(tmp_vault)
            candidate = extract_distilled_candidates("We decided to ship today quickly.")
            _, written_drive = generate_obsidian_note(
                candidate=candidate,
                result=self._result(),
                vault_path=vault,
                note_slug="C:escaped",
            )
            self.assertEqual(written_drive.parent.resolve(), vault.resolve())
            self.assertNotIn(":", written_drive.name)

            _, written_con = generate_obsidian_note(
                candidate=candidate,
                result=self._result(),
                vault_path=vault,
                note_slug="CON",
            )
            self.assertEqual(written_con.name, "note-CON.md")

            with self.assertRaises(FileExistsError):
                generate_obsidian_note(
                    candidate=candidate,
                    result=self._result(),
                    vault_path=vault,
                    note_slug="CON",
                    overwrite=False,
                )

    def test_yaml_escapes_backslashes_before_quotes_and_uses_atomic_exclusive_open(self):
        with tempfile.TemporaryDirectory() as tmp_vault:
            vault = Path(tmp_vault)
            candidate = extract_distilled_candidates("We decided to ship.")
            res = self._result(filename='clip\\quoted"name.wav')

            open_modes: list[str] = []
            orig_open = Path.open

            def spy_open(self_path, mode="r", *args, **kwargs):
                if self_path.parent.resolve() == vault.resolve():
                    open_modes.append(mode)
                return orig_open(self_path, mode, *args, **kwargs)

            with mock.patch.object(Path, "open", autospec=True, side_effect=spy_open):
                content, written = generate_obsidian_note(
                    candidate=candidate,
                    result=res,
                    vault_path=vault,
                    note_slug='slug\\with"quote',
                    overwrite=False,
                )

            self.assertIsNotNone(written)
            self.assertEqual(open_modes, ["x"])
            self.assertIn("title: \"Ambient Note: slug\\\\with'quote\"", content)
            self.assertIn("source_audio: \"clip\\\\quoted'name.wav\"", content)


if __name__ == "__main__":
    unittest.main()
