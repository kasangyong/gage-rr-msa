"""Download the raw data files into data/raw/ and verify their md5 checksums.

All files are committed; a file is downloaded only if it is missing. See data/raw/NOTICE.md for sources.

Usage: python scripts/fetch_data.py
"""

from __future__ import annotations

import sys
import urllib.request

from msa import io


def main() -> int:
    io.RAW.mkdir(parents=True, exist_ok=True)
    failed = False
    for src in io.SOURCES.values():
        path = io.RAW / src.filename
        if not path.exists():
            print(f"downloading {src.filename} ...")
            req = urllib.request.Request(src.url, headers={"User-Agent": "msa-fetch/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())
        actual = io.md5sum(path)
        ok = actual == src.md5
        failed |= not ok
        print(f"{'OK ' if ok else 'BAD'} {src.filename} md5 {actual}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
