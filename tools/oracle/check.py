#!/usr/bin/env python3
# Copyright 2026 Regit.io — Nicolas Koenig
# SPDX-License-Identifier: Apache-2.0
"""Oracle-specific provenance, lock, SPDX, and fixture-drift checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    failures: list[str] = []
    governed = [
        *sorted(ROOT.glob("*.py")),
        ROOT / "README.md",
        ROOT / "THIRD_PARTY.md",
        ROOT / "pyproject.toml",
        ROOT / "requirements.lock",
        ROOT / "requirements-dev.txt",
    ]
    for path in governed:
        if "SPDX-License-Identifier: Apache-2.0" not in path.read_text(encoding="utf-8"):
            failures.append(f"{path}: missing SPDX identifier")
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    if "mpmath==1.4.1" not in lock or "dc4f0ea2304480d4" not in lock:
        failures.append("mpmath correctness dependency is not version-and-hash locked")
    development = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    if "ruff==0.15.22" not in development:
        failures.append("Ruff development tooling is not exactly pinned")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    return subprocess.run(
        [sys.executable, str(ROOT / "oracle.py"), "--check"], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
