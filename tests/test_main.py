"""Subprocess tests for the CLI in [main.py](../main.py).

Spawns the real script so argparse, exit codes, and stdout formatting all
get exercised the same way a user invokes them.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parent.parent / "main.py"
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_help_exits_zero() -> None:
    res = _run_cli("--help")
    assert res.returncode == 0
    assert "PhotoDupeCleaner" in res.stdout or "uv run main.py" in res.stdout


def test_cli_method0_detects_exact_dupes(image_tree: Path) -> None:
    res = _run_cli("-d", str(image_tree), "-m", "0")
    assert res.returncode == 0, res.stderr
    # Expect one duplicate group containing the three byte-identical copies.
    assert "Found 1 duplicate group" in res.stdout
    assert "a.png" in res.stdout
    assert "a_copy.png" in res.stdout
    assert "sub/a_sub.png" in res.stdout


def test_cli_method2_with_output_copies_survivors(image_tree: Path, output_dir: Path) -> None:
    res = _run_cli(
        "-d",
        str(image_tree),
        "-o",
        str(output_dir),
        "-m",
        "2",
        "-t",
        "10",
    )
    assert res.returncode == 0, res.stderr
    assert "copied=" in res.stdout
    # copy_with_discards mirrors the whole tree minus the dupes: one survivor
    # from the 4-image cluster + c.png + junk/thumb.png + junk/notes.txt.
    files = sorted(
        p.relative_to(output_dir).as_posix() for p in output_dir.rglob("*") if p.is_file()
    )
    assert len(files) == 4
    assert "c.png" in files
    # Three of the four cluster members were discarded; one survives.
    cluster_survivors = [f for f in files if f in {"a.png", "a_copy.png", "b.png", "sub/a_sub.png"}]
    assert len(cluster_survivors) == 1


def test_cli_rejects_missing_directory(tmp_path: Path) -> None:
    res = _run_cli("-d", str(tmp_path / "does_not_exist"))
    assert res.returncode != 0
    assert "does not exist" in res.stderr


def test_cli_rejects_bad_method(image_tree: Path) -> None:
    res = _run_cli("-d", str(image_tree), "-m", "9")
    assert res.returncode != 0
    assert "invalid choice" in res.stderr
