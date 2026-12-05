"""Bring every active talent's measurements up to date, then archive the raw audio.

For each talent with a cached channel listing: densify the months since its
latest measured month (that month included, so a half-filled one is topped
up; every month for a talent with under a year measured), sampling only streams held in the talent's language. Afterwards each
fetched raw wav is compressed to flac, copied to the archive, and deleted
locally once the copy is confirmed.

    python scripts/update_corpus.py --archive host:/path/to/VCC-audio [slug ...]

Run `vvc refresh-catalog` first so the listings include the newest streams.
Every step is logged to data/logs/update-corpus.log.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from vvc.site_data import _ROSTER_NAME_ALIASES

MEASUREMENTS = Path("data/measurements")
CACHE = Path("data/catalog/video_cache")
ROSTER = Path("data/catalog/roster.json")
AUDIO = Path("data/audio")
LOG = Path("data/logs/update-corpus.log")

#: Profiles of a talent's second language: slug -> language.
SECOND_LANGUAGE = {"kyoko_en": "en"}


def log(line: str) -> None:
    stamped = f"{datetime.now():%F %T} {line}"
    print(stamped, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(stamped + "\n")


def language_of(group: str) -> str | None:
    """The language a talent's streams are sampled in. Indonesia members mix
    Indonesian, English and Japanese within streams, so titles do not
    separate their languages and no filter applies."""
    if group.startswith("English"):
        return "en"
    if group.startswith("Indonesia"):
        return None
    return "ja"


def plan() -> list[dict]:
    names = json.loads((MEASUREMENTS / "talents.json").read_text(encoding="utf-8"))
    roster = json.loads(ROSTER.read_text(encoding="utf-8"))["talents"]
    by_name = {t["english_name"]: t for t in roster}
    jobs = []
    for path, display in names.items():
        slug = Path(path).name.removesuffix("_monthly.json")
        second = SECOND_LANGUAGE.get(slug)
        talent = by_name.get(_ROSTER_NAME_ALIASES.get(display, display))
        if talent is None:
            continue  # graduated: no new streams
        records = json.loads((MEASUREMENTS / f"{slug}_monthly.json").read_text(encoding="utf-8"))
        months = sorted(r["month"] for r in records)
        jobs.append(
            {
                "slug": slug,
                "channel": talent["id"],
                "language": second if second else language_of(talent["group"]),
                "marked_only": bool(second),
                # A new talent's few months are all topped up; an established
                # one's history is left as sampled.
                "since": months[-1] if len(set(months)) >= 12 else None,
            }
        )
    return jobs


def densify(job: dict, target_n: int) -> dict | None:
    argv = [
        sys.executable, "-m", "vvc", "densify",
        "--measurements", str(MEASUREMENTS / f"{job['slug']}_monthly.json"),
        "--video-cache", str(CACHE / f"{job['channel']}.json"),
        "--target-n", str(target_n),
        "--cpu-workers", "2",
    ]
    if job["language"]:
        argv += ["--language", job["language"]]
    if job["marked_only"]:
        argv.append("--marked-only")
    if job["since"]:
        argv += ["--since", job["since"]]
    out = Path(f"data/logs/densify-{job['slug']}.log")
    with out.open("w", encoding="utf-8") as handle:
        done = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT)
    # The summary is the last top-level JSON object in the output.
    text = "\n" + out.read_text(encoding="utf-8")
    start = text.rfind("\n{\n")
    summary = json.loads(text[start:]) if start >= 0 and done.returncode == 0 else None
    return summary


def archive(destination: str) -> None:
    """Compress each raw wav to flac, copy it to the archive, delete both
    local files once the copy is confirmed. A failed copy keeps the wav."""
    for wav in sorted(AUDIO.glob("*.wav")):
        flac = wav.with_suffix(".flac")
        if subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), str(flac)]
        ).returncode != 0:
            log(f"archive {wav.stem}: flac encode failed, wav kept")
            continue
        if subprocess.run(["rsync", "-a", "--checksum", str(flac), destination + "/"]).returncode != 0:
            log(f"archive {wav.stem}: copy failed, wav kept")
            flac.unlink(missing_ok=True)
            continue
        flac.unlink()
        wav.unlink()
        log(f"archive {wav.stem}: archived")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("slugs", nargs="*", help="talents to update, in order (default: all)")
    parser.add_argument("--archive", required=True, help="rsync destination of the raw-audio archive")
    parser.add_argument("--target-n", type=int, default=3)
    args = parser.parse_args()

    jobs = {job["slug"]: job for job in plan()}
    order = args.slugs or sorted(jobs)
    for slug in order:
        job = jobs.get(slug)
        if job is None:
            log(f"{slug}: no active channel, skipped")
            continue
        log(f"{slug}: densify since {job['since']} language {job['language']}"
            f"{' (marked only)' if job['marked_only'] else ''}")
        summary = densify(job, args.target_n)
        if summary is None:
            log(f"{slug}: densify failed, see data/logs/densify-{slug}.log")
        else:
            log(f"{slug}: {summary['counts']} stopped_early={summary.get('stopped_early')}")
        archive(args.archive)
        if summary is not None and summary.get("stopped_early"):
            log("stopping: YouTube bot check")
            break


if __name__ == "__main__":
    main()
