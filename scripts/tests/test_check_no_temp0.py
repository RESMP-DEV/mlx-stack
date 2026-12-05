"""Tests for the zero temperature guard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import scripts.check_no_temp0 as check_no_temp0

SCRIPT = Path(check_no_temp0.__file__).resolve()


def _plist(body: str) -> str:
    """Return a launchd plist whose ProgramArguments holds the given body."""
    return (
        '<plist version="1.0">\n'
        "<dict>\n"
        "    <key>ProgramArguments</key>\n"
        "    <array>\n"
        f"{body}\n"
        "    </array>\n"
        "</dict>\n"
        "</plist>\n"
    )


def test_temp0_plist_fails_and_prints_the_offending_line(tmp_path, capsys):
    plist = tmp_path / "dev.resmp.bad.plist"
    plist.write_text(_plist("        <string>--temp 0</string>"), encoding="utf-8")

    code = check_no_temp0.main([str(plist)])
    captured = capsys.readouterr()

    assert code == 1
    assert str(plist) in captured.out
    assert "--temp 0" in captured.out


def test_temp07_plist_passes(tmp_path, capsys):
    plist = tmp_path / "dev.resmp.good.plist"
    plist.write_text(_plist("        <string>--temp 0.7</string>"), encoding="utf-8")

    code = check_no_temp0.main([str(plist)])
    captured = capsys.readouterr()

    assert code == 0
    assert captured.out == ""


def test_split_plist_elements_are_detected(tmp_path, capsys):
    """The launchd shape: the flag and its value live in separate elements."""
    plist = tmp_path / "dev.resmp.split.plist"
    plist.write_text(
        _plist("        <string>--temp</string>\n        <string>0</string>"),
        encoding="utf-8",
    )

    code = check_no_temp0.main([str(plist)])
    captured = capsys.readouterr()

    assert code == 1
    assert "--temp" in captured.out


def test_cli_entrypoint_exits_one_on_a_temp0_plist(tmp_path):
    plist = tmp_path / "dev.resmp.cli.plist"
    plist.write_text(_plist("        <string>--temp 0</string>"), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(plist)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "--temp 0" in result.stdout
