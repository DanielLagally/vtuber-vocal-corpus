"""Restoring clips whose local audio is gone, from the archive or from YouTube.

Roughly a quarter of measured clips no longer have local audio, and most of
those are in the Drive archive as the original 15-minute fetch. Every record
stores the window offsets that were cut from that file, so replaying them
reproduces the exact clip the record was measured from.

That exactness is the whole point. Re-fetching the stream and hunting a window
again would produce a *different* 90 seconds, and any v1-vs-v2 difference would
then confound a new measurement method with a new sample. Replaying the stored
window holds the sample fixed so the method is the only thing that varied — and
it sidesteps the YouTube access gate entirely, which is the expensive part of
acquisition (see pipeline.md).

The archive is a copy, not a source: every clip is a fixed stretch of a public
stream, and its record says which. ``write_manifest`` lists those stretches and
``run_refetch`` fetches them straight from YouTube, so the archive can be
dropped and every clip rebuilt as long as its stream stays public.

Restored clips land in the ordinary windows directory, so `build-v2` picks them
up with no special casing.

See reference/pipeline.md.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from .fetch import _SECTION_END_S, _SECTION_START_S, BotCheckDetected
from .metadata import SEGMENT_SEPARATOR

DEFAULT_REMOTE = "Google Drive:vanalysis-raw-audio"


def _default_runner(argv: list[str]) -> None:
    subprocess.run(argv, check=True, capture_output=True, timeout=1800)


def window_path(video_id: str, data_dir: Path) -> Path:
    return Path(data_dir) / "windows" / f"{video_id}_raw90.wav"


def plan_restore(
    records: list[dict], data_dir: Path | str, *, available: set[str]
) -> list[dict]:
    """Which clips can be restored, and with which offsets.

    A record with no stored window is skipped: without offsets the only way to
    produce a clip would be to guess, and a guessed window is a different
    sample wearing the same video id.
    """
    data_dir = Path(data_dir)
    plan: list[dict] = []
    seen: set[str] = set()
    for record in records:
        clip = _clip(record)
        if clip is None or clip["id"] in seen or clip["id"] not in available:
            continue
        if window_path(clip["id"], data_dir).is_file():
            continue
        seen.add(clip["id"])
        plan.append(clip)
    return plan


def _clip(record: dict) -> dict | None:
    """Where a record's clip sits: offsets into the fetched audio
    (``start_s``/``end_s``) and in the stream itself (``stream_*``). Window
    offsets are relative to the fetched section, which for ordinary clips is
    the corpus's 15:00-30:00 fetch."""
    clip_id = str(record.get("id", ""))
    window = record.get("window") or {}
    start, end = window.get("start_s"), window.get("end_s")
    if not clip_id or start is None or end is None:
        return None
    section = record.get("section") or {}
    fetch_start = float(section.get("start_s", _SECTION_START_S))
    return {
        "id": clip_id,
        "start_s": float(start),
        "end_s": float(end),
        "video_id": clip_id.split(SEGMENT_SEPARATOR, 1)[0],
        "fetch_start_s": fetch_start,
        "fetch_end_s": float(section.get("end_s", _SECTION_END_S)),
        "stream_start_s": fetch_start + float(start),
        "stream_end_s": fetch_start + float(end),
    }


MANIFEST_COLUMNS = (
    "talent", "clip_id", "video_id", "url",
    "fetch_start_s", "fetch_end_s", "clip_start_s", "clip_end_s", "qc_pass",
)


def write_manifest(records_by_talent: dict[str, list[dict]], out: Path | str) -> int:
    """Write one TSV row per measured clip: the public stream, the stretch the
    raw archive file holds (``fetch_*``) and the 90 s the clip is (``clip_*``),
    all in stream seconds. Returns the number of rows."""
    lines = ["\t".join(MANIFEST_COLUMNS)]
    for talent in sorted(records_by_talent):
        for record in records_by_talent[talent]:
            clip = _clip(record)
            if clip is None:
                continue
            start = round(clip["stream_start_s"])
            cells = (
                talent, clip["id"], clip["video_id"],
                f"https://www.youtube.com/watch?v={clip['video_id']}&t={start}s",
                round(clip["fetch_start_s"]), round(clip["fetch_end_s"]),
                start, round(clip["stream_end_s"]),
                int(bool((record.get("qc") or {}).get("pass"))),
            )
            lines.append("\t".join(str(cell) for cell in cells))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines) - 1


def run_refetch(
    plan: list[dict],
    data_dir: Path | str,
    *,
    fetch: Callable[..., Path],
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Fetch each planned clip's stretch from YouTube into the windows dir.

    ``fetch(video_id, data_dir, *, section)`` is ``fetch.fetch_audio``. It is
    pointed at a scratch dir, never ``data_dir``, because it writes to
    ``audio/<id>.wav``, where a full 15-minute fetch may already sit. A stream
    that is gone is a gap, counted as failed; the batch goes on. YouTube's
    bot-check is not a gap but a session-wide stop, so it ends the batch.
    """
    data_dir = Path(data_dir)
    tmp_dir = data_dir / "refetch_tmp"
    windows_dir = data_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)

    summary = {"planned": len(plan), "restored": 0, "failed": 0, "skipped_existing": 0}
    for index, row in enumerate(plan, start=1):
        target = window_path(row["id"], data_dir)
        if target.is_file():
            summary["skipped_existing"] += 1
        else:
            try:
                got = Path(
                    fetch(
                        row["video_id"],
                        tmp_dir,
                        section=(row["stream_start_s"], row["stream_end_s"]),
                    )
                )
                got.replace(target)
                summary["restored"] += 1
            except BotCheckDetected:
                raise
            except Exception:
                summary["failed"] += 1
        if progress:
            progress(index, len(plan))
    return summary


def run_restore(
    plan: list[dict],
    data_dir: Path | str,
    *,
    remote: str = DEFAULT_REMOTE,
    runner: Callable[[list[str]], object] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Download each archived raw file, cut its stored window, drop the raw.

    A failure skips and continues, as elsewhere in the pipeline: one unreachable
    file must not abort a long batch. Nothing already on disk is overwritten —
    a restored clip must never silently replace audio that is already there.
    """
    data_dir = Path(data_dir)
    run = runner or _default_runner
    tmp_dir = data_dir / "restore_tmp"
    windows_dir = data_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)

    summary = {"planned": len(plan), "restored": 0, "failed": 0, "skipped_existing": 0}
    for index, row in enumerate(plan, start=1):
        video_id = row["id"]
        target = window_path(video_id, data_dir)
        if target.is_file():
            summary["skipped_existing"] += 1
            continue

        tmp_dir.mkdir(parents=True, exist_ok=True)
        raw = tmp_dir / f"{video_id}.wav"
        try:
            run(["rclone", "copy", f"{remote}/{video_id}.wav", str(tmp_dir)])
            if not raw.is_file():
                raise FileNotFoundError(f"{video_id} not present on {remote}")
            run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-ss", str(row["start_s"]), "-to", str(row["end_s"]),
                    "-i", str(raw), str(target),
                ]
            )
            summary["restored"] += 1
        except Exception:
            summary["failed"] += 1
        finally:
            raw.unlink(missing_ok=True)
        if progress:
            progress(index, len(plan))
    return summary


def _default_lister(remote: str) -> str:
    done = subprocess.run(
        ["rclone", "lsf", remote], capture_output=True, text=True, timeout=1800, check=True
    )
    return done.stdout


def archive_ids(
    *, remote: str = DEFAULT_REMOTE, lister: Callable[[str], str] | None = None
) -> set[str]:
    """Video ids present in the archive.

    ``lister`` takes the remote and returns its raw listing, so a caller can
    substitute a recorded listing without a network round trip.
    """
    listing = (lister or _default_lister)(remote)
    return {
        line.strip().rsplit(".", 1)[0]
        for line in listing.splitlines()
        if line.strip()
    }
