#!/usr/bin/env python3
"""Retrieve pinned reference inputs, with byte-count and SHA256 verification.

The upstream MATLAB files are read as data by the reproduction script; they
are never executed. Downloads stay outside the tracked release by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def entries(dataset):
    records = []
    if dataset in ("gfl", "all"):
        manifest = json.loads((ROOT / "data/reference/gfl2023/source_manifest.json").read_text())
        records += [dict(path=r["path"], url=r["url"], size=r["bytes"], sha256=r["sha256"])
                    for r in manifest["files"]]
    if dataset in ("hcc38", "all"):
        manifest = json.loads((ROOT / "data/source_manifest.json").read_text())
        records += [dict(path=r["local_path"], url=r["source_url"], size=r["size_bytes"], sha256=r["sha256"])
                    for r in manifest if r["included_in_release"]]
    return records


def safe_path(directory, relative):
    relative = Path(relative)
    target = (directory / relative).resolve()
    if relative.is_absolute() or relative.parts[0] != "data" or not target.is_relative_to(directory.resolve()):
        raise ValueError(f"Unsafe manifest path: {relative}")
    return target


def validate(content, item):
    if len(content) != item["size"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
        raise ValueError(f"Source integrity mismatch: {item['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["gfl", "hcc38", "all"], default="gfl",
                        help="Reference collection to retrieve (default: gfl)")
    parser.add_argument("--check", action="store_true", help="Verify local files without network or writes")
    parser.add_argument("--directory", type=Path, default=ROOT,
                        help="Destination root with the same relative data paths (default: this project)")
    parser.add_argument("--from-local", type=Path,
                        help="Copy from an existing project root instead of downloading")
    args = parser.parse_args()
    for item in entries(args.dataset):
        target = safe_path(args.directory, item["path"])
        if target.exists():
            validate(target.read_bytes(), item)
            print(f"verified: {item['path']}")
            continue
        if args.check:
            raise SystemExit(f"Missing input: {item['path']}; run this command without --check")
        if args.from_local:
            content = safe_path(args.from_local, item["path"]).read_bytes()
        else:
            request = urllib.request.Request(item["url"], headers={"User-Agent": "cell-state-reproduction/1.0"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=20) as response:
                        content = response.read(item["size"] + 1)
                    break
                except (urllib.error.URLError, TimeoutError) as error:
                    if attempt == 2:
                        raise SystemExit(
                            f"Cannot retrieve {item['url']}: {error}. "
                            "Retry later or use --from-local with an existing verified copy."
                        ) from None
                    time.sleep(1 + attempt)
        validate(content, item)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(target)
        print(f"retrieved and verified: {item['path']}")


if __name__ == "__main__":
    main()
