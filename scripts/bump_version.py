#!/usr/bin/env python3
"""Bump the package version in pyproject.toml and hdr_clustering.__init__."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
INIT = ROOT / "src" / "hdr_clustering" / "__init__.py"


def parse_version(text: str) -> tuple[int, int, int]:
    match = re.search(r'^version = "(\d+)\.(\d+)\.(\d+)"$', text, flags=re.MULTILINE)
    if not match:
        raise RuntimeError("Could not find a MAJOR.MINOR.PATCH version in pyproject.toml")
    return tuple(int(part) for part in match.groups())


def bump(version: tuple[int, int, int], part: str) -> tuple[int, int, int]:
    major, minor, patch = version
    if part == "major":
        return major + 1, 0, 0
    if part == "minor":
        return major, minor + 1, 0
    if part == "patch":
        return major, minor, patch + 1
    if part == "none":
        return version
    raise ValueError(f"Unknown bump part: {part}")


def replace_version(path: Path, pattern: str, version: str) -> None:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(pattern, rf'\g<1>{version}\g<3>', text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Could not update version in {path}")
    path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "part",
        nargs="?",
        choices=["patch", "minor", "major", "none"],
        default="patch",
        help="Version part to bump before publishing.",
    )
    args = parser.parse_args()

    pyproject_text = PYPROJECT.read_text(encoding="utf-8")
    current = parse_version(pyproject_text)
    next_version = ".".join(str(part) for part in bump(current, args.part))

    replace_version(PYPROJECT, r'^(version = ")(\d+\.\d+\.\d+)(")$', next_version)
    replace_version(INIT, r'^(__version__ = ")(\d+\.\d+\.\d+)(")$', next_version)
    print(next_version)


if __name__ == "__main__":
    main()
