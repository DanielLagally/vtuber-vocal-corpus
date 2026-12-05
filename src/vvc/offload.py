"""Offload a video's raw audio to an archive remote once it's genuinely done
being useful locally, so a long run doesn't fill the local disk with
15-minute raw wavs (see run_densify's docstring for what "genuinely
done" means — windowed, and QC-pass or retry/rescue-exhausted).

Uses ``rclone``; the caller names the remote, which must already be
configured with ``rclone config`` — this module never does that setup.
Never deletes the local file without a confirmed-successful upload; the
local file is left untouched on any failure.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from .fetch import audio_path

def _default_runner(argv: list[str]) -> object:
    return subprocess.run(argv, check=True)


def offload_raw_audio(
    video_id: str,
    data_dir: Path | str,
    *,
    remote: str,
    runner: Callable[[list[str]], object] | None = None,
) -> bool:
    """Upload ``video_id``'s raw wav to ``remote`` and delete the local
    copy only after the upload succeeds. Returns False, leaving the
    local file (if any) untouched, when there's nothing to offload or
    the upload fails."""
    raw_wav = audio_path(video_id, Path(data_dir))
    if not raw_wav.is_file():
        return False
    run = runner if runner is not None else _default_runner
    argv = ["rclone", "copy", str(raw_wav), remote]
    try:
        _ = run(argv)
    except (subprocess.CalledProcessError, OSError):
        return False
    raw_wav.unlink()
    return True
