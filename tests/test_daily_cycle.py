"""Tests for how ``daily_cycle.py`` finds the run that training just wrote.

``train.py --tag <tag>`` writes to ``reports/<tag>-<timestamp>``, not to
``reports/<tag>``. The cycle used to look for the bare tag, so on its first real
run (2026-12-15) it claimed ten rows, trained for half an hour, and then
reported "no checkpoint" and stopped before calibration, evaluation and
registration. These tests pin the lookup to the folder name ``run_dir`` writes.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from daily_cycle import _find_run_dir  # noqa: E402
from onnm.utils import run_dir  # noqa: E402


def test_finds_the_folder_run_dir_actually_writes(tmp_path: Path) -> None:
    tag = "community-20261215-232713"
    written = run_dir(tmp_path, tag)
    assert written.name != tag  # the timestamp suffix that caused the bug
    assert _find_run_dir(tmp_path, tag) == written


def test_newest_of_several_wins(tmp_path: Path) -> None:
    tag = "community-20261215-232713"
    (tmp_path / f"{tag}-20261215-232804").mkdir()
    (tmp_path / f"{tag}-20261215-235901").mkdir()
    assert _find_run_dir(tmp_path, tag).name == f"{tag}-20261215-235901"


def test_ignores_other_cycles_and_files(tmp_path: Path) -> None:
    tag = "community-20261215-232713"
    (tmp_path / "community-20261214-030000-20261214-030101").mkdir()
    (tmp_path / f"{tag}-notes.txt").write_text("not a run")
    assert _find_run_dir(tmp_path, tag) is None


def test_bare_tag_folder_still_accepted(tmp_path: Path) -> None:
    tag = "community-20261215-232713"
    (tmp_path / tag).mkdir()
    assert _find_run_dir(tmp_path, tag) == tmp_path / tag


def test_warning_exit_counts_as_success_only_when_allowed() -> None:
    from daily_cycle import _run

    command = [sys.executable, "-c", "raise SystemExit(2)"]
    assert _run(command, what="warns", warn_codes=(2,)) is True
    assert _run(command, what="fails") is False
