"""Tracked files are public, so they describe the project, not the machines or
accounts it happens to be run from.

User-visible rules:

1. No tracked file holds an absolute home-directory path; scripts find the
   repository relative to themselves.
2. No tracked file names a personal storage account as the place raw audio
   goes; the archive is whatever remote the caller passes.
3. The archive commands carry no default remote, so nothing works silently
   against one person's storage.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# docs/v1 is the frozen v1 site; data/ holds generated measurement files.
_SKIP = ("docs/v1/", "data/", "docs/data.js", "flake.lock")

_HOME_PATH = re.compile(r"(?<![\w.])/(?:Users|home)/[A-Za-z0-9_.-]+")
_PERSONAL_REMOTE = re.compile("Google " + "Drive", re.IGNORECASE)


def _tracked_text_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    files = []
    for name in out:
        if name.startswith(_SKIP):
            continue
        path = ROOT / name
        try:
            files.append((name, path.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
    return files


@pytest.mark.parametrize("pattern", [_HOME_PATH, _PERSONAL_REMOTE], ids=["home-path", "storage-account"])
def test_no_tracked_file_describes_the_build_environment(pattern):
    hits = [
        f"{name}:{n}: {line.strip()[:80]}"
        for name, text in _tracked_text_files()
        for n, line in enumerate(text.splitlines(), 1)
        if pattern.search(line)
    ]
    assert not hits, "\n".join(hits)


def test_offload_needs_a_remote(tmp_path):
    from vvc import offload

    with pytest.raises(TypeError):
        offload.offload_raw_audio("abcdefghijk", tmp_path, runner=lambda argv: None)


def test_archive_listing_needs_a_remote():
    from vvc import restore

    with pytest.raises(TypeError):
        restore.archive_ids(lister=lambda remote: "")


def test_restore_from_the_archive_needs_a_remote(tmp_path):
    from vvc.__main__ import main

    with pytest.raises(SystemExit) as exc:
        main(["restore", "--measurements-dir", str(tmp_path), "--data-dir", str(tmp_path)])
    assert exc.value.code != 0
