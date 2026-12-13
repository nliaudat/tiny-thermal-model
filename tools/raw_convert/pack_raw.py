#!/usr/bin/env python3
"""Compress data/raw_data for publishing: <name>.csv to <name>.csv.gz.

The repository is public, so a file is refused if any line is not exactly a time and
a number. That keeps names, addresses or tokens from slipping in.
"""
import gzip
import re
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw_data"
LINE = re.compile(rb"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,-?\d+(\.\d+)?([eE]-?\d+)?\r?\n?")


def main():
    for path in sorted(RAW.glob("*.csv")):
        content = path.read_bytes()
        for number, line in enumerate(content.splitlines(keepends=True), 1):
            if not LINE.fullmatch(line):
                sys.exit(f"{path.name}, line {number}: not 'time,number'. Nothing published from it.")
        target = path.with_name(path.name + ".gz")
        # a fixed time stamp: unchanged data gives an unchanged file
        target.write_bytes(gzip.compress(content, compresslevel=9, mtime=0))
        print(f"{target.name:42} {target.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
