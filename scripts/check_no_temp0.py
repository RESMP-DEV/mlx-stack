#!/usr/bin/env python3
"""Fail when a launchd plist or a CCR provider config pins sampling to zero.

The local35 MLX server was once bootstrapped with a zero sampling temperature,
outside the regime its model card recommends, and the resulting greedy decode
was later misread as a quality signal.  This guard turns that class of mistake
into a hard failure instead of a silent one.

A zero temperature shows up in four shapes, and every one of them is reported:

  * a command line flag whose value is zero, written with a space or with an
    equals sign;
  * a JSON style entry whose temperature key holds a zero number;
  * an assignment that sets temperature to zero;
  * a launchd plist whose ``ProgramArguments`` array keeps the flag and its
    zero value in two separate string elements, which no line oriented text
    match can see.

Usage:
    python scripts/check_no_temp0.py [PATH ...]

With no PATH the guard scans this repository's launchd plist directory and the
live CCR provider configuration files.  Every offending file and line is
printed on stdout.  The exit status is 1 when at least one was found and 0 when
the scan was clean.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import re
import sys
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

SELF = Path(__file__).resolve()

#: Directory holding the launchd plists this repository owns.
LAUNCHD_PLIST_DIR = Path(__file__).resolve().parent

#: Live CCR provider configuration files.
DEFAULT_TARGETS: tuple[Path, ...] = (
    LAUNCHD_PLIST_DIR,
    Path.home() / ".claude-code-router" / "config.json",
    Path.home() / ".claude-code-router" / "config-auth.json",
)

#: File suffixes scanned when a directory is passed.  Launchd plists and
#: provider configuration only: this repository also ships shell wrappers and
#: probes that deliberately ask for deterministic zero temperature sampling.
SCAN_SUFFIXES = frozenset({".plist", ".json"})

#: Files larger than this are skipped; they are not configuration.
MAX_FILE_BYTES = 1 << 20

#: A number that is exactly zero, in any of its spellings.
_ZERO = r"(?<![\w.])0+(?:\.0+)?(?![\d.])"

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"--temp(?:erature)?[ \t]+" + _ZERO),
        "flag with a zero sampling value",
    ),
    (re.compile(r"--temp(?:erature)?=" + _ZERO), "flag with a zero sampling value"),
    (
        re.compile(r"[\"']temperature[\"'][ \t]*:[ \t]*" + _ZERO),
        "temperature entry with a zero value",
    ),
    (
        re.compile(r"\btemperature[ \t]*=[ \t]*" + _ZERO),
        "temperature assignment with a zero value",
    ),
)

#: XML tags are noise for a text match, but dropping them lets a plist that
#: keeps a flag and its value on one line match as well.
_XML_TAG = re.compile(r"<[^>]*>")

#: Command line flags that select the sampling temperature.
_TEMP_FLAGS = frozenset({"--temp", "--temperature"})

#: Configuration keys that hold the sampling temperature.
_TEMP_KEYS = frozenset({"temperature"})


class Offense(NamedTuple):
    """One zero temperature setting found in one file."""

    path: Path
    lineno: int
    reason: str
    text: str


def _is_zero(value: object) -> bool:
    """Return True when the value is a number that is exactly zero."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, str):
        try:
            return float(value.strip()) == 0.0
        except ValueError:
            return False
    return False


def _variants(path: Path, line: str) -> tuple[str, ...]:
    """Return the spellings of one line that are worth matching."""
    if path.suffix.lower() == ".plist":
        stripped = _XML_TAG.sub(" ", line)
        if stripped != line:
            return (line, stripped)
    return (line,)


def _match_reason(path: Path, line: str) -> str | None:
    """Return why the line is a zero temperature setting, or None."""
    for variant in _variants(path, line):
        for pattern, reason in _PATTERNS:
            if pattern.search(variant):
                return reason
    return None


def _locate(lines: list[str], needle: str) -> tuple[int, str]:
    """Return the one based line number and text of the first hit."""
    for number, line in enumerate(lines, start=1):
        if needle in line:
            return number, line.strip()
    return 0, needle


def _walk_plist(node: object) -> Iterator[tuple[str, str]]:
    """Yield (reason, needle) for every zero temperature setting in a plist."""
    if isinstance(node, dict):
        for key, value in node.items():
            if (
                isinstance(key, str)
                and key.strip().lower() in _TEMP_KEYS
                and _is_zero(value)
            ):
                yield (f"plist key {key!r} with a zero value", key)
            yield from _walk_plist(value)
    elif isinstance(node, list):
        for index in range(len(node) - 1):
            flag, following = node[index], node[index + 1]
            if (
                isinstance(flag, str)
                and flag.strip().lower() in _TEMP_FLAGS
                and _is_zero(following)
            ):
                yield (f"plist argument {flag!r} with a zero value", flag)
        for item in node:
            yield from _walk_plist(item)


def _text_offenses(path: Path, text: str) -> Iterator[Offense]:
    """Yield one offense per line whose text selects a zero temperature."""
    for number, line in enumerate(text.splitlines(), start=1):
        reason = _match_reason(path, line)
        if reason is not None:
            yield Offense(path, number, reason, line.strip())


def _plist_offenses(path: Path, raw: bytes) -> Iterator[Offense]:
    """Yield the offenses that only the plist structure can reveal."""
    try:
        payload = plistlib.loads(raw)
    except Exception:
        return
    lines = raw.decode("utf-8", errors="replace").splitlines()
    for reason, needle in _walk_plist(payload):
        lineno, text = _locate(lines, needle)
        yield Offense(path, lineno, reason, text)


def _within(path: Path, root: Path) -> bool:
    """Return True when the path stays inside the scanned root."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _iter_files(target: Path) -> Iterator[Path]:
    """Yield the files under one target without leaving the scanned root."""
    try:
        resolved = target.resolve(strict=True)
    except (OSError, RuntimeError):
        return
    if resolved.is_file():
        yield resolved
        return
    if not resolved.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            candidate = Path(dirpath) / name
            if candidate.suffix.lower() not in SCAN_SUFFIXES:
                continue
            if candidate.is_symlink():
                try:
                    linked = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not _within(linked, resolved):
                    continue
            yield candidate


def scan(targets: Iterable[Path]) -> list[Offense]:
    """Return every zero temperature setting found under the given targets."""
    offenses: list[Offense] = []
    seen: set[tuple[Path, int]] = set()
    for target in targets:
        for path in _iter_files(Path(target)):
            if path == SELF:
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                raw = path.read_bytes()
            except OSError:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            found = list(_text_offenses(path, text))
            if path.suffix.lower() == ".plist":
                found.extend(_plist_offenses(path, raw))
            for offense in found:
                key = (offense.path, offense.lineno)
                if key in seen:
                    continue
                seen.add(key)
                offenses.append(offense)
    return offenses


def main(argv: list[str] | None = None) -> int:
    """Scan the given paths and report every zero temperature setting."""
    parser = argparse.ArgumentParser(
        prog="check_no_temp0",
        description=(
            "Fail when a launchd plist or a CCR provider configuration pins "
            "the sampling temperature to zero."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=(
            "files or directories to scan; defaults to the repository plist "
            "directory and the CCR provider configurations"
        ),
    )
    args = parser.parse_args(argv)
    targets = args.paths or list(DEFAULT_TARGETS)
    offenses = scan(targets)
    for offense in offenses:
        print(f"{offense.path}:{offense.lineno}: {offense.reason}: {offense.text}")
    if offenses:
        print(
            f"check_no_temp0: {len(offenses)} zero temperature setting(s) found",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
