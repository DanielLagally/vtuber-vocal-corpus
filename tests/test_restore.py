"""Restoring clips whose local audio is gone, from the archive.

Roughly a quarter of measured clips no longer have local audio; most of them
are in the raw-audio archive as the original 15-minute fetch. Each record stores
the window offsets that were cut from it, so replaying those offsets
reproduces the exact clip the record was measured from.

That exactness is the point. Re-fetching the stream and hunting a window again
would yield a *different* 90 seconds, and a v1-vs-v2 difference would then
confound a new method with a new sample. Replaying the stored window holds the
sample fixed so the method is the only thing that changed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vvc import restore


@pytest.fixture
def records():
    return [
        {"id": "aaa", "window": {"start_s": 690.0, "end_s": 780.0}},
        {"id": "bbb", "window": {"start_s": 15.0, "end_s": 105.0}},
    ]


class TestPlan:
    def test_skips_clips_that_already_have_local_audio(self, tmp_path, records):
        windows = tmp_path / "windows"
        windows.mkdir()
        (windows / "aaa_raw90.wav").touch()
        plan = restore.plan_restore(records, tmp_path, available={"aaa", "bbb"})
        assert [row["id"] for row in plan] == ["bbb"]

    def test_skips_clips_the_archive_does_not_have(self, tmp_path, records):
        plan = restore.plan_restore(records, tmp_path, available={"aaa"})
        assert [row["id"] for row in plan] == ["aaa"]

    def test_carries_the_stored_window_offsets(self, tmp_path, records):
        plan = restore.plan_restore(records, tmp_path, available={"aaa"})
        assert plan[0]["start_s"] == 690.0
        assert plan[0]["end_s"] == 780.0

    def test_a_record_without_a_window_cannot_be_restored_exactly(self, tmp_path):
        """Guessing a window would silently produce a different clip."""
        plan = restore.plan_restore([{"id": "ccc"}], tmp_path, available={"ccc"})
        assert plan == []


class TestArchiveIds:
    def test_strips_the_extension_to_recover_video_ids(self):
        got = restore.archive_ids(remote="archive:raw-audio", lister=lambda remote: "aaa.wav\nbbb.wav\n\n")
        assert got == {"aaa", "bbb"}

    def test_an_empty_archive_is_not_an_error(self):
        assert restore.archive_ids(remote="archive:raw-audio", lister=lambda remote: "") == set()


class TestRun:
    def _runner(self, calls, *, fail_download=False):
        def run(argv):
            calls.append(argv)
            if argv[0] == "rclone":
                if fail_download:
                    raise RuntimeError("network")
                Path(argv[-1]).mkdir(parents=True, exist_ok=True)
                (Path(argv[-1]) / "aaa.wav").write_bytes(b"RAW")
            else:  # ffmpeg
                Path(argv[-1]).parent.mkdir(parents=True, exist_ok=True)
                Path(argv[-1]).write_bytes(b"CLIP")
        return run

    def test_writes_the_window_slice_and_removes_the_raw_download(self, tmp_path):
        calls: list[list[str]] = []
        summary = restore.run_restore(
            [{"id": "aaa", "start_s": 690.0, "end_s": 780.0}],
            tmp_path,
            runner=self._runner(calls),
            remote="archive:raw-audio",
        )
        assert (tmp_path / "windows" / "aaa_raw90.wav").is_file()
        assert not (tmp_path / "restore_tmp" / "aaa.wav").exists()
        assert summary["restored"] == 1

    def test_passes_the_stored_offsets_to_the_cut(self, tmp_path):
        calls: list[list[str]] = []
        restore.run_restore(
            [{"id": "aaa", "start_s": 690.0, "end_s": 780.0}],
            tmp_path,
            runner=self._runner(calls),
            remote="archive:raw-audio",
        )
        ffmpeg = next(c for c in calls if c[0] == "ffmpeg")
        assert "690.0" in ffmpeg and "780.0" in ffmpeg

    def test_a_failed_download_skips_and_continues(self, tmp_path):
        """One unreachable file must not abort a long restore batch."""
        calls: list[list[str]] = []
        summary = restore.run_restore(
            [{"id": "aaa", "start_s": 0.0, "end_s": 90.0}],
            tmp_path,
            runner=self._runner(calls, fail_download=True),
            remote="archive:raw-audio",
        )
        assert summary["restored"] == 0
        assert summary["failed"] == 1

    def test_never_overwrites_an_existing_window(self, tmp_path):
        """A restored clip must not silently replace audio already on disk."""
        windows = tmp_path / "windows"
        windows.mkdir()
        target = windows / "aaa_raw90.wav"
        target.write_bytes(b"ORIGINAL")
        calls: list[list[str]] = []
        summary = restore.run_restore(
            [{"id": "aaa", "start_s": 0.0, "end_s": 90.0}],
            tmp_path,
            runner=self._runner(calls),
            remote="archive:raw-audio",
        )
        assert target.read_bytes() == b"ORIGINAL"
        assert summary["skipped_existing"] == 1


class TestStreamTime:
    """The archive can be rebuilt from YouTube alone: every clip is a fixed
    stretch of a public stream, and the record says which."""

    def test_an_ordinary_clip_sits_inside_the_15_to_30_minute_fetch(self, tmp_path):
        plan = restore.plan_restore(
            [{"id": "aaa", "window": {"start_s": 690.0, "end_s": 780.0}}],
            tmp_path,
            available={"aaa"},
        )
        assert plan[0]["video_id"] == "aaa"
        assert (plan[0]["stream_start_s"], plan[0]["stream_end_s"]) == (1590.0, 1680.0)

    def test_a_one_off_clip_uses_its_own_section_and_bare_video_id(self, tmp_path):
        record = {
            "id": "vvv@690",
            "section": {"start_s": 600.0, "end_s": 1500.0},
            "window": {"start_s": 90.0, "end_s": 180.0},
        }
        plan = restore.plan_restore([record], tmp_path, available={"vvv@690"})
        assert plan[0]["video_id"] == "vvv"
        assert (plan[0]["stream_start_s"], plan[0]["stream_end_s"]) == (690.0, 780.0)


class TestManifest:
    def test_lists_every_clip_with_a_link_to_its_stretch(self, tmp_path):
        out = tmp_path / "manifest.tsv"
        rows = restore.write_manifest(
            {"luna": [{"id": "aaa", "window": {"start_s": 690.0, "end_s": 780.0},
                       "qc": {"pass": True}}]},
            out,
        )
        header, line = out.read_text().splitlines()
        cells = dict(zip(header.split("\t"), line.split("\t")))
        assert rows == 1
        assert cells["talent"] == "luna"
        assert cells["clip_id"] == "aaa"
        assert cells["clip_start_s"] == "1590" and cells["clip_end_s"] == "1680"
        assert cells["fetch_start_s"] == "900" and cells["fetch_end_s"] == "1800"
        assert cells["url"] == "https://www.youtube.com/watch?v=aaa&t=1590s"
        assert cells["qc_pass"] == "1"


class TestRefetch:
    def _fetch(self, calls, *, fail=False):
        def fetch(video_id, data_dir, *, section):
            calls.append((video_id, section))
            if fail:
                raise RuntimeError("private video")
            dest = Path(data_dir) / "audio" / f"{video_id}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"CLIP")
            return dest
        return fetch

    def test_fetches_exactly_the_stored_stretch_into_the_windows_dir(self, tmp_path):
        calls: list = []
        plan = [{"id": "vvv@690", "video_id": "vvv", "start_s": 90.0, "end_s": 180.0,
                 "stream_start_s": 690.0, "stream_end_s": 780.0}]
        summary = restore.run_refetch(plan, tmp_path, fetch=self._fetch(calls))
        assert calls == [("vvv", (690.0, 780.0))]
        assert (tmp_path / "windows" / "vvv@690_raw90.wav").read_bytes() == b"CLIP"
        assert summary["restored"] == 1

    def test_never_touches_the_raw_audio_dir(self, tmp_path):
        """A full 15-minute fetch already on disk must not be clobbered."""
        raw = tmp_path / "audio" / "aaa.wav"
        raw.parent.mkdir()
        raw.write_bytes(b"RAW15MIN")
        plan = [{"id": "aaa", "video_id": "aaa", "start_s": 0.0, "end_s": 90.0,
                 "stream_start_s": 900.0, "stream_end_s": 990.0}]
        restore.run_refetch(plan, tmp_path, fetch=self._fetch([]))
        assert raw.read_bytes() == b"RAW15MIN"

    def test_an_unavailable_stream_is_a_gap_not_an_abort(self, tmp_path):
        plan = [{"id": "aaa", "video_id": "aaa", "start_s": 0.0, "end_s": 90.0,
                 "stream_start_s": 900.0, "stream_end_s": 990.0}]
        summary = restore.run_refetch(plan, tmp_path, fetch=self._fetch([], fail=True))
        assert summary["failed"] == 1
        assert not (tmp_path / "windows" / "aaa_raw90.wav").exists()

    def test_youtubes_bot_check_stops_the_batch(self, tmp_path):
        """More requests after the bot-check only deepen the block."""
        from vvc.fetch import BotCheckDetected

        calls: list = []

        def fetch(video_id, data_dir, *, section):
            calls.append(video_id)
            raise BotCheckDetected(video_id, "Sign in to confirm you're not a bot")

        plan = [{"id": i, "video_id": i, "start_s": 0.0, "end_s": 90.0,
                 "stream_start_s": 900.0, "stream_end_s": 990.0} for i in ("aaa", "bbb")]
        with pytest.raises(BotCheckDetected):
            restore.run_refetch(plan, tmp_path, fetch=fetch)
        assert calls == ["aaa"]
