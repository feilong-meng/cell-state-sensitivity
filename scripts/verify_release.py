#!/usr/bin/env python3
"""Verify the fixed file inventory supplied with this release."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def main():
    count = 0
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        target = (ROOT / relative).resolve()
        if not target.is_relative_to(ROOT):
            raise SystemExit(f"Invalid inventory path: {relative}")
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or changed release file: {relative}")
        count += 1
    print(f"Verified {count} release files. Newly generated outputs are not part of this inventory.")


if __name__ == "__main__":
    main()
