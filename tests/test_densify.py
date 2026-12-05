"""Product tests for densify.py (PLAN "how we can improve further" — the
more-data lever: bring every month up to target_n clips using the
already-cached raw catalog, no new Holodex calls).

User-visible rules (synthetic wavs + fake fetch/isolate runners ONLY;
never Cover/hololive audio, never GPU, never real network):

1. ``candidate_ids(records, cached_videos, target_n)`` returns, per
   month whose current record count is below target_n, the next
   highest-scored eligible videos (score desc, newest first) NOT
   already present as a record — capped at exactly what's needed to
   reach target_n. A month already at or above target_n is absent. A
   month with no further eligible video (nothing left to add) is
   absent, never padded.
2. ``run_densify`` fetches, windows, isolates, and Praat-measures each
   candidate, appending ONE new record per success with
   tracker="praat_ac"; existing records are never modified.
3. A pre-densify snapshot is written once, before the first append.
4. dry_run=True computes without writing anything.
5. A per-id fetch failure is skipped (never fabricated) and the batch
   continues with the remaining candidates.
6. ``cpu_workers>1`` overlaps stage execution across clips (e.g. one
   clip's GPU isolate can run while another clip's CPU window-hunt
   runs) — default ``cpu_workers=1`` keeps identical outcomes to the
   fully sequential path. A bot-check still stops all NEW fetches
   immediately regardless of ``cpu_workers``, but clips already fetched
   before it fired are allowed to drain to completion and be recorded.
"""

from __future__ import annotations

import array
import json
import math
import shutil
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from vvc import densify
from vvc import fetch as densify_fetch
from vvc.fetch import audio_path
from vvc.isolate import DEFAULT_MODEL_FILENAME, vocals_path

SR = 8_000
MODEL_CKPT = DEFAULT_MODEL_FILENAME


def _video(video_id: str, month: str, *, score_boost: float = 0.0) -> dict:
    day = "05" if score_boost == 0.0 else "10"
    return {
        "id": video_id,
        "type": "stream",
        "topic_id": "chatting",
        "duration": 3600 + score_boost,  # nudges score_video's tie order via distinct id/day only
        "available_at": f"{month}-{day}T00:00:00.000Z",
        "published_at": f"{month}-{day}T00:00:00.000Z",
        "title": "zatsudan",
    }


def test_candidate_ids_returns_missing_video_for_undersized_month() -> None:
    records = [{"id": "haveid00001", "month": "2024-05"}]
    cached = [_video("haveid00001", "2024-05"), _video("newid000001", "2024-05")]
    buckets = densify.candidate_ids(records, cached, target_n=2)
    assert list(buckets) == ["2024-05"]
    assert [v["id"] for v in buckets["2024-05"]] == ["newid000001"]


def test_candidate_ids_prioritizes_breadth_over_multiple_clips_in_one_month() -> None:
    records: list[dict] = []
    cached = [
        _video("a0000000001", "2024-05"),
        _video("b0000000002", "2024-05"),
        _video("c0000000003", "2024-06"),
        _video("d0000000004", "2024-06"),
    ]
    buckets = densify.candidate_ids(records, cached, target_n=2)
    assert {month: [v["id"] for v in videos] for month, videos in buckets.items()} == {
        "2024-05": ["a0000000001"],
        "2024-06": ["c0000000003"],
    }


def test_candidate_ids_skips_month_already_at_target() -> None:
    records = [
        {"id": "haveid00001", "month": "2024-06"},
        {"id": "haveid00002", "month": "2024-06"},
    ]
    cached = [
        _video("haveid00001", "2024-06"),
        _video("haveid00002", "2024-06"),
        _video("newid000002", "2024-06"),
    ]
    buckets = densify.candidate_ids(records, cached, target_n=2)
    assert buckets == {}


def test_candidate_ids_absent_when_no_further_eligible_video() -> None:
    records = [{"id": "onlyid00001", "month": "2024-07"}]
    cached = [_video("onlyid00001", "2024-07")]
    buckets = densify.candidate_ids(records, cached, target_n=3)
    assert buckets == {}


def test_candidate_ids_excludes_ids_tried_and_failed_this_run() -> None:
    """A fetch failure never becomes a record (candidate_ids' only
    exclusion source before this), so re-scoring the same month with no
    excluded_ids would return the exact same top-scored (and already
    known-failing) video forever. excluded_ids lets a caller (run_densify,
    across cascade rounds) rule out ids it already tried and knows fail,
    so the NEXT-best real candidate in that month gets offered instead —
    this is the actual fix for the 2026-09-06 finding that months with
    10+ real eligible candidates were getting stuck at 0 records because
    only the top target_n scored ones (which happened to be privated)
    were ever considered, never falling through to the rest."""
    records: list[dict] = []
    cached = [
        _video("topscored01", "2024-08"),  # score_boost=0.0 -> lower duration/score tiebreak
        _video("secondbest1", "2024-08", score_boost=1.0),
    ]
    # Without exclusion, the higher-scored video wins regardless of order.
    baseline = densify.candidate_ids(records, cached, target_n=1)
    assert [v["id"] for v in baseline["2024-08"]] == ["secondbest1"]

    buckets = densify.candidate_ids(
        records, cached, target_n=1, excluded_ids={"secondbest1"}
    )
    assert [v["id"] for v in buckets["2024-08"]] == ["topscored01"], (
        "excluding the top candidate must fall through to the next-best "
        "one, not return nothing for the month"
    )


def test_candidate_ids_absent_when_all_eligible_excluded() -> None:
    records: list[dict] = []
    cached = [_video("onlyid00002", "2024-09")]
    buckets = densify.candidate_ids(
        records, cached, target_n=1, excluded_ids={"onlyid00002"}
    )
    assert buckets == {}


# ---------------------------------------------------------------- fixtures


def _samples_to_bytes(samples: list[int]) -> bytes:
    buf = array.array("h", samples)
    if sys.byteorder == "big":
        buf.byteswap()
    return buf.tobytes()


def _sine(freq_hz: float, seconds: float, amp: float = 0.6) -> list[int]:
    peak = amp * 32767.0
    n = int(seconds * SR)
    fade = int(0.005 * SR)
    out = []
    for i in range(n):
        env = min(1.0, i / fade, (n - 1 - i) / fade)
        out.append(int(round(peak * env * math.sin(2.0 * math.pi * freq_hz * i / SR))))
    return out


def _write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(_samples_to_bytes(samples))


@pytest.fixture(scope="module")
def source_wav() -> Path:
    """A 200 s fake 15-min-stand-in: silence [0,20), a clean 220 Hz tone
    island [20,110), silence [110,200) — the only all-voiced 90 s grid
    window is [20,110)."""
    path = Path(__file__).resolve().parent.parent / "fixtures" / "densify_source.wav"
    if not path.is_file():
        _write_wav(path, [0] * (20 * SR) + _sine(220.0, 90.0) + [0] * (90 * SR))
    return path


@pytest.fixture(scope="module")
def silent_wav() -> Path:
    """200 s of pure silence — every grid window has voiced_fraction
    ~0, so this always fails QC regardless of which window is picked."""
    path = Path(__file__).resolve().parent.parent / "fixtures" / "densify_silent.wav"
    if not path.is_file():
        _write_wav(path, [0] * (200 * SR))
    return path


class _FakeFetch:
    """Stand-in for fetch_audio's two runner calls: the ``yt-dlp`` call
    writes ``<id>.full.wav`` (the "full download"), the ``ffmpeg`` call
    copies that to the final ``<id>.wav`` (the "cut"). Records every
    call. One id can be configured to fail ordinarily (simulating a
    yt-dlp non-zero exit), and/or a different id to trigger the
    bot-check signal."""

    def __init__(
        self,
        source: Path,
        fail_for: str | None = None,
        bot_check_for: str | None = None,
    ) -> None:
        self.source = source
        self.fail_for = fail_for
        self.bot_check_for = bot_check_for
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> None:
        self.calls.append(list(argv))
        if argv[0] == "ffmpeg":
            shutil.copyfile(self.source, Path(argv[-1]))
            return
        video_id = argv[-1].rsplit("=", 1)[-1]
        if self.bot_check_for is not None and video_id == self.bot_check_for:
            raise densify_fetch.BotCheckDetected(
                video_id, "Sign in to confirm you’re not a bot."
            )
        if self.fail_for is not None and video_id == self.fail_for:
            import subprocess

            raise subprocess.CalledProcessError(1, argv)
        tmpl = Path(argv[argv.index("-o") + 1])  # <dir>/<id>.full.%(ext)s
        tmpl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            self.source, tmpl.with_name(tmpl.name.replace(".%(ext)s", ".wav"))
        )


class _FakeIsolate:
    """Stand-in for the audio-separator runner: writes the stem file
    isolate's naming produces (a copy of its input, padded past 1 MB)."""

    def __call__(self, argv: list[str]) -> None:
        src = Path(argv[-1])
        out_dir = Path(argv[argv.index("--output_dir") + 1])
        model = argv[argv.index("--model_filename") + 1]
        dest = vocals_path(src, out_dir, model_filename=model)
        with wave.open(str(src), "rb") as w:
            params = w.getparams()
            frames = w.readframes(w.getnframes())
        repeat = max(1, 1_000_001 // max(1, len(frames)) + 1)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(dest), "wb") as w:
            w.setparams(params)
            w.writeframes(frames * repeat)


class _PerIdFetch:
    """Like _FakeFetch, but copies a different source wav per id — used
    to make one candidate QC-pass and another QC-fail in the same run."""

    def __init__(self, sources: dict[str, Path]) -> None:
        self.sources = sources
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> None:
        self.calls.append(list(argv))
        if argv[0] == "ffmpeg":
            dest = Path(argv[-1])
            video_id = dest.stem
            shutil.copyfile(self.sources[video_id], dest)
            return
        video_id = argv[-1].rsplit("=", 1)[-1]
        tmpl = Path(argv[argv.index("-o") + 1])  # <dir>/<id>.full.%(ext)s
        tmpl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            self.sources[video_id], tmpl.with_name(tmpl.name.replace(".%(ext)s", ".wav"))
        )


class _FakeOffloadRunner:
    """Stand-in for the rclone subprocess call: always succeeds,
    records every invocation."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> None:
        self.calls.append(list(argv))


def _tree(tmp_path: Path, records: list[dict], cached_videos: list[dict]) -> dict:
    data_dir = tmp_path / "data"
    (data_dir / "audio").mkdir(parents=True)
    (data_dir / "windows").mkdir(parents=True)
    measurements_dir = data_dir / "measurements"
    measurements_dir.mkdir(parents=True)
    measurements_path = measurements_dir / "luna_monthly.json"
    measurements_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    video_cache_path = tmp_path / "video_cache.json"
    video_cache_path.write_text(json.dumps(cached_videos), encoding="utf-8")
    return {
        "data_dir": data_dir,
        "measurements_path": measurements_path,
        "video_cache_path": video_cache_path,
        "windows_path": data_dir / "windows" / "windows.json",
        "stems_dir": data_dir / "stems_fast",
    }


def test_run_densify_appends_praat_record_for_new_id(
    tmp_path: Path, source_wav: Path
) -> None:
    records = [
        {
            "id": "existid001",
            "month": "2024-08",
            "score": 70.0,
            "window": {"start_s": 20.0, "end_s": 110.0},
            "features": {"median_f0": 300.0, "f0_iqr": 20.0, "voiced_fraction": 0.7},
            "qc": {"pass": True, "reason": None},
            "model": MODEL_CKPT,
            "tracker": "praat_ac",
        }
    ]
    cached = [_video("existid001", "2024-08"), _video("newid000003", "2024-08")]
    tree = _tree(tmp_path, records, cached)
    fetch = _FakeFetch(source_wav)
    isolate = _FakeIsolate()

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch,
        isolate_runner=isolate,
    )

    assert summary["counts"]["added"] == 1
    assert summary["ids"]["newid000003"] == "added"
    out = json.loads(tree["measurements_path"].read_text(encoding="utf-8"))
    assert len(out) == 2
    added = next(r for r in out if r["id"] == "newid000003")
    assert added["month"] == "2024-08"
    assert added["tracker"] == "praat_ac"
    assert math.isfinite(added["features"]["median_f0"])
    assert abs(added["features"]["median_f0"] - 220.0) < 5.0
    # the existing record is byte-identical
    assert out[0] == records[0]
    snapshot = tree["measurements_path"].with_name("luna_monthly_pre_densify.json")
    assert json.loads(snapshot.read_text(encoding="utf-8")) == records


def test_run_densify_dry_run_writes_nothing(tmp_path: Path, source_wav: Path) -> None:
    records = [{"id": "existid002", "month": "2024-09"}]
    cached = [_video("existid002", "2024-09"), _video("newid000004", "2024-09")]
    tree = _tree(tmp_path, records, cached)
    original_bytes = tree["measurements_path"].read_text(encoding="utf-8")

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_FakeIsolate(),
        dry_run=True,
    )

    assert summary["dry_run"] is True
    assert tree["measurements_path"].read_text(encoding="utf-8") == original_bytes
    assert not tree["measurements_path"].with_name(
        "luna_monthly_pre_densify.json"
    ).exists()


def test_run_densify_fetch_failure_is_skipped_batch_continues(
    tmp_path: Path, source_wav: Path
) -> None:
    records: list[dict] = []
    cached = [_video("failid00001", "2024-10"), _video("okid0000001", "2024-11")]
    tree = _tree(tmp_path, records, cached)
    fetch = _FakeFetch(source_wav, fail_for="failid00001")

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch,
        isolate_runner=_FakeIsolate(),
    )

    assert summary["ids"]["failid00001"] == "skipped_fetch_failed"
    assert summary["ids"]["okid0000001"] == "added"
    assert summary["counts"]["added"] == 1


def test_run_densify_cascades_to_next_candidate_after_fetch_failure(
    tmp_path: Path, source_wav: Path
) -> None:
    """The 2026-09-06 finding: a month can have many real eligible
    candidates, but candidate_ids always offered the same top-scored
    one(s) — a genuinely-unavailable top pick permanently stuck that
    month at 0 records, even with 10+ real alternatives sitting in the
    cache, because nothing ever excluded a FAILED id from being
    re-offered. run_densify must fall through to the next-highest-scored
    candidate in the same month, in the same run, when the top one
    fails — not just mark the month as exhausted after one loss."""
    records: list[dict] = []
    cached = [
        _video("failstop001", "2024-08", score_boost=1.0),  # scores highest, will fail
        _video("realone0001", "2024-08"),  # next-best; genuinely fetchable
    ]
    tree = _tree(tmp_path, records, cached)
    fetch = _FakeFetch(source_wav, fail_for="failstop001")

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        target_n=1,
        fetch_runner=fetch,
        isolate_runner=_FakeIsolate(),
    )

    assert summary["ids"]["failstop001"] == "skipped_fetch_failed"
    assert summary["ids"]["realone0001"] == "added", (
        "the next-best real candidate in the same month must be tried "
        "and succeed within the same run, not left for a future "
        "re-invocation that would just re-offer the same failing id"
    )
    assert summary["counts"]["added"] == 1
    out = json.loads(tree["measurements_path"].read_text(encoding="utf-8"))
    assert [r["id"] for r in out] == ["realone0001"]


def test_run_densify_stops_immediately_on_bot_check(
    tmp_path: Path, source_wav: Path
) -> None:
    """A YouTube bot-check is a session/IP-level signal, not a per-video
    gap (PLAN "how we can improve further" / the Lamy 2026-09 incident):
    unlike an ordinary fetch failure, densify must NOT continue to the
    next candidate after one — continuing only sends more suspicious
    traffic. The id that triggered it gets a distinct outcome and
    ``stopped_early`` names it; no later candidate is ever attempted."""
    records: list[dict] = []
    cached = [
        _video("okidbefore1", "2024-10"),
        _video("botcheckid1", "2024-11"),
        _video("nevertried1", "2024-12"),
    ]
    tree = _tree(tmp_path, records, cached)
    fetch_runner = _FakeFetch(source_wav, bot_check_for="botcheckid1")

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch_runner,
        isolate_runner=_FakeIsolate(),
    )

    assert summary["ids"]["okidbefore1"] == "added"
    assert summary["ids"]["botcheckid1"] == "skipped_bot_check"
    assert "nevertried1" not in summary["ids"], (
        "no candidate after the bot-check may ever be attempted"
    )
    assert summary["stopped_early"] == "botcheckid1"
    attempted_ids = {c[-1].rsplit("=", 1)[-1] for c in fetch_runner.calls}
    assert "nevertried1" not in attempted_ids


def test_run_densify_does_not_refetch_when_already_windowed_and_sliced(
    tmp_path: Path, source_wav: Path
) -> None:
    """The raw wav is only needed to PRODUCE the window/slice — once a
    recorded window key AND the raw90 slice already exist (e.g. the raw
    wav was deliberately deleted after processing, or a crash-resume),
    densify must NOT re-fetch it. Isolation still proceeds from the
    existing slice."""
    records: list[dict] = []
    cached = [_video("nofetchid1", "2024-10")]
    tree = _tree(tmp_path, records, cached)

    # Pre-seed the window key + slice, but there is NO raw audio file at all.
    tree["windows_path"].parent.mkdir(parents=True, exist_ok=True)
    tree["windows_path"].write_text(
        json.dumps({"nofetchid1_raw90": {"start_s": 0.0, "end_s": 1.0}}),
        encoding="utf-8",
    )
    slice_path = tree["data_dir"] / "windows" / "nofetchid1_raw90.wav"
    shutil.copyfile(source_wav, slice_path)
    assert not (tree["data_dir"] / "audio" / "nofetchid1.wav").exists()

    fetch_runner = _FakeFetch(source_wav)  # would materialize the raw wav if called
    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch_runner,
        isolate_runner=_FakeIsolate(),
    )

    assert fetch_runner.calls == [], "raw wav must never be fetched when not needed"
    assert summary["ids"]["nofetchid1"] == "added"
    assert not (tree["data_dir"] / "audio" / "nofetchid1.wav").exists()


def test_pipelining_overlaps_stages_across_clips(
    tmp_path: Path, source_wav: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cpu_workers=2 must let GPU-isolate(clip 1) run concurrently with
    CPU-window-hunt(clip 2) — proven by real wall-clock overlap of
    artificially-delayed stand-ins for each stage. Sequential processing
    (cpu_workers=1, and today's pre-pipelining code) can never produce
    this overlap: clip 2's window-hunt cannot start until clip 1 has
    fully finished, including its isolate step."""
    records: list[dict] = []
    cached = [_video("overlapid1", "2024-10"), _video("overlapid2", "2024-11")]
    tree = _tree(tmp_path, records, cached)

    intervals: dict[str, dict[str, tuple[float, float]]] = {}
    lock = threading.Lock()
    isolate_delay = 0.2
    # Asymmetric window-hunt delays by design: both clips' window-hunts
    # start at ~the same instant, so if they shared one delay, whichever
    # finishes first (and thus starts isolate first) would be a coin flip
    # under real thread scheduling — sometimes producing zero overlap
    # margin and a flaky test. Making clip1's window-hunt finish well
    # before clip2's guarantees isolate(clip1) starts while
    # window-hunt(clip2) is still running, with real margin either way.
    window_delay = {"overlapid1": 0.1, "overlapid2": 0.4}

    def _mark(stage: str, video_id: str, start: float) -> None:
        end = time.monotonic()
        with lock:
            intervals.setdefault(video_id, {})[stage] = (start, end)

    real_best_speech_window = densify.best_speech_window

    def slow_window_hunt(raw_wav: Path):
        video_id = raw_wav.stem
        start = time.monotonic()
        time.sleep(window_delay[video_id])
        result = real_best_speech_window(raw_wav)
        _mark("window", video_id, start)
        return result

    monkeypatch.setattr(densify, "best_speech_window", slow_window_hunt)

    class _SlowIsolate(_FakeIsolate):
        def __call__(self, argv: list[str]) -> None:
            video_id = Path(argv[-1]).stem.removesuffix(densify.RAW90_SUFFIX)
            start = time.monotonic()
            time.sleep(isolate_delay)
            super().__call__(argv)
            _mark("isolate", video_id, start)

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_SlowIsolate(),
        cpu_workers=2,
    )

    assert summary["counts"]["added"] == 2
    isolate1 = intervals["overlapid1"]["isolate"]
    window2 = intervals["overlapid2"]["window"]
    overlap = isolate1[0] < window2[1] and window2[0] < isolate1[1]
    assert overlap, (
        f"expected isolate(overlapid1)={isolate1} to overlap "
        f"window-hunt(overlapid2)={window2} under cpu_workers=2"
    )


def test_run_densify_drains_in_flight_clips_after_bot_check(
    tmp_path: Path, source_wav: Path
) -> None:
    """Under pipelining (cpu_workers>1), a bot-check must still stop all
    NEW fetches immediately (matching cpu_workers=1's behavior) — but a
    clip that was already fetched before the bot-check fired is allowed
    to finish processing and be recorded, since finishing it involves no
    further network activity."""
    records: list[dict] = []
    cached = [
        _video("drainok0001", "2024-10"),
        _video("botcheckid2", "2024-11"),
        _video("neverdrain1", "2024-12"),
    ]
    tree = _tree(tmp_path, records, cached)
    fetch_runner = _FakeFetch(source_wav, bot_check_for="botcheckid2")

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch_runner,
        isolate_runner=_FakeIsolate(),
        cpu_workers=2,
    )

    assert summary["ids"]["drainok0001"] == "added"
    assert summary["ids"]["botcheckid2"] == "skipped_bot_check"
    assert "neverdrain1" not in summary["ids"]
    assert summary["stopped_early"] == "botcheckid2"
    attempted_ids = {c[-1].rsplit("=", 1)[-1] for c in fetch_runner.calls}
    assert "neverdrain1" not in attempted_ids


def test_run_densify_many_ids_under_concurrency_no_lost_updates(
    tmp_path: Path, source_wav: Path
) -> None:
    """Stress test: with real ThreadPoolExecutors and cpu_workers=4,
    concurrent record/window writes must never corrupt or drop data — the
    measurements file and windows.json must end up complete and valid
    with exactly one entry per id, and the snapshot taken exactly once."""
    records: list[dict] = []
    n = 16
    cached = [
        _video(f"stress{i:07d}", f"{2024 + i // 12}-{(i % 12) + 1:02d}")
        for i in range(n)
    ]
    tree = _tree(tmp_path, records, cached)

    class _JitterIsolate(_FakeIsolate):
        def __call__(self, argv: list[str]) -> None:
            time.sleep(0.01)
            super().__call__(argv)

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_JitterIsolate(),
        cpu_workers=4,
    )

    assert summary["counts"]["added"] == n
    out = json.loads(tree["measurements_path"].read_text(encoding="utf-8"))
    assert len(out) == n
    assert len({r["id"] for r in out}) == n
    windows_out = json.loads(tree["windows_path"].read_text(encoding="utf-8"))
    assert len(windows_out) == n
    snapshot = tree["measurements_path"].with_name("luna_monthly_pre_densify.json")
    assert json.loads(snapshot.read_text(encoding="utf-8")) == []


def test_run_densify_offloads_only_qc_pass_raw_audio(
    tmp_path: Path, source_wav: Path, silent_wav: Path
) -> None:
    """Once offload_remote is set, a QC-passing id's raw wav must be
    uploaded and removed locally (it's genuinely done being useful) —
    but a QC-failing id's raw wav must stay local, since retry/rescue
    may still need it to hunt a different window."""
    records: list[dict] = []
    cached = [_video("qcpass0001", "2024-10"), _video("qcfail0001", "2024-11")]
    tree = _tree(tmp_path, records, cached)
    fetch_runner = _PerIdFetch({"qcpass0001": source_wav, "qcfail0001": silent_wav})
    offload_runner = _FakeOffloadRunner()

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=fetch_runner,
        isolate_runner=_FakeIsolate(),
        offload_remote="gdrive:test-remote",
        offload_runner=offload_runner,
    )

    assert summary["counts"]["added"] == 2
    out = json.loads(tree["measurements_path"].read_text(encoding="utf-8"))
    pass_rec = next(r for r in out if r["id"] == "qcpass0001")
    fail_rec = next(r for r in out if r["id"] == "qcfail0001")
    assert pass_rec["qc"]["pass"] is True
    assert fail_rec["qc"]["pass"] is False

    assert not (tree["data_dir"] / "audio" / "qcpass0001.wav").exists(), (
        "QC-pass raw audio must be offloaded and removed locally"
    )
    assert (tree["data_dir"] / "audio" / "qcfail0001.wav").exists(), (
        "QC-fail raw audio must stay local (still retry/rescue-eligible)"
    )
    assert len(offload_runner.calls) == 1


def test_run_densify_never_offloads_when_remote_not_configured(
    tmp_path: Path, source_wav: Path
) -> None:
    """offload_remote defaults to None: today's callers (Luna/Lamy/Lui
    top-ups) must see zero behavior change — raw audio always stays
    local unless a remote is explicitly opted into."""
    records: list[dict] = []
    cached = [_video("noremote001", "2024-10")]
    tree = _tree(tmp_path, records, cached)

    summary = densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_FakeIsolate(),
    )

    assert summary["ids"]["noremote001"] == "added"
    assert (tree["data_dir"] / "audio" / "noremote001.wav").exists()


def _titled(video_id: str, month: str, title: str) -> dict:
    return dict(_video(video_id, month), title=title)


def test_candidate_ids_leaves_out_streams_marked_in_another_language() -> None:
    """A Japanese profile must not be sampled from an English-only stream,
    nor from one that mixes both."""
    cached = [
        _titled("enonly00001", "2026-11", "【EN】More FNAF!! | FNAF"),
        _titled("mixed000001", "2026-11", "【EN&JP】Soul Chained 鎖に繋がれて"),
        _titled("plainjp0001", "2026-11", "【雑談】最近の話!!"),
    ]
    buckets = densify.candidate_ids([], cached, target_n=3, language="ja")
    assert [v["id"] for v in buckets["2026-11"]] == ["plainjp0001"]


def test_candidate_ids_for_a_second_language_takes_only_streams_marked_in_it() -> None:
    cached = [
        _titled("enonly00001", "2026-11", "【EN】More FNAF!! | FNAF"),
        _titled("mixed000001", "2026-11", "【EN&JP】Soul Chained"),
        _titled("plainjp0001", "2026-11", "【雑談】最近の話!!"),
    ]
    buckets = densify.candidate_ids(
        [], cached, target_n=3, language="en", marked_only=True
    )
    assert [v["id"] for v in buckets["2026-11"]] == ["enonly00001"]


def test_candidate_ids_since_leaves_earlier_months_alone() -> None:
    cached = [_video("old00000001", "2026-05"), _video("new00000001", "2026-10")]
    buckets = densify.candidate_ids([], cached, target_n=3, since="2026-09")
    assert list(buckets) == ["2026-10"]


def test_run_densify_records_the_language_of_a_second_language_profile(
    tmp_path: Path, source_wav: Path
) -> None:
    """A profile of a talent's second language says what it was spoken in,
    so voice comparisons group it with that language, not the talent's own."""
    cached = [_titled("enonly00001", "2026-11", "【EN】More FNAF!!")]
    tree = _tree(tmp_path, [], cached)

    densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_FakeIsolate(),
        language="en",
        marked_only=True,
    )

    out = json.loads(tree["measurements_path"].read_text(encoding="utf-8"))
    assert [r["language"] for r in out] == ["en"]


def test_run_densify_spaces_out_its_fetches(tmp_path: Path, source_wav: Path) -> None:
    """Back-to-back requests are what trips YouTube's bot check, so each
    fetch after the first waits out a gap since the previous one began."""
    cached = [_video("first000001", "2024-05"), _video("second00002", "2024-06")]
    tree = _tree(tmp_path, [], cached)
    pauses: list[float] = []

    densify.run_densify(
        tree["data_dir"],
        measurements_path=tree["measurements_path"],
        video_cache_path=tree["video_cache_path"],
        windows_path=tree["windows_path"],
        stems_dir=tree["stems_dir"],
        model_filename=MODEL_CKPT,
        fetch_runner=_FakeFetch(source_wav),
        isolate_runner=_FakeIsolate(),
        fetch_gap_s=(100.0, 100.0),
        pause=pauses.append,
    )

    assert len(pauses) == 1
    assert 99.0 < pauses[0] <= 100.0
