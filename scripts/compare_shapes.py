"""Check that two laptops made identical shapes, before splitting the dataset run.

The even/odd split only works if both laptops' shape files are the same for every ID:
each laptop's samples are made from its own shapes. make_shapes.py writes each shape's
checksum (md5) into data/rift-arch/shapes.jsonl; this compares two such files.

Usage (repo root):
    python scripts/compare_shapes.py <the other laptop's shapes.jsonl>
    python scripts/compare_shapes.py A.jsonl B.jsonl
"""

import argparse
import json
import sys
from pathlib import Path


def read(path):
    shapes = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok":
                shapes[r["id"]] = r  # the latest line per ID wins, as in make_dataset.py
    return shapes


def main():
    p = argparse.ArgumentParser(description="Compare two laptops' shapes.jsonl checksums.")
    p.add_argument("other", type=Path, help="the other laptop's shapes.jsonl")
    p.add_argument("mine", type=Path, nargs="?", default=Path("data/rift-arch/shapes.jsonl"))
    args = p.parse_args()
    a, b = read(args.mine), read(args.other)
    shared = sorted(set(a) & set(b))
    differ = [i for i in shared if a[i].get("md5") != b[i].get("md5")]
    print(f"{args.mine}: {len(a)} shapes; {args.other}: {len(b)} shapes; {len(shared)} IDs in both.")
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a:
        print(f"  only in {args.mine.name} (first): {len(only_a)} IDs, e.g. {only_a[:5]}")
    if only_b:
        print(f"  only in {args.other.name} (second): {len(only_b)} IDs, e.g. {only_b[:5]}")
    if not shared:
        sys.exit("No shared IDs to compare.")
    if differ:
        print(f"DIFFERENT: {len(differ)} of {len(shared)} shared shapes differ, e.g. IDs {differ[:10]}.")
        print("Do not split the run: the two laptops would label different shapes. Check that both use "
              "the same make_shapes.py (generator version) and environment (check_env.py).")
        sys.exit(1)
    print(f"IDENTICAL: all {len(shared)} shared shapes have the same checksum. Safe to split the run.")


if __name__ == "__main__":
    main()
