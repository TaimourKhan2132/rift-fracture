"""How fast a finished dataset run went, from the samples it saved.

Every finished sample's .json is written the moment its shape is done, so the files'
save times show the real pace of the run: it splits them into sessions (a gap of more
than an hour starts a new one, such as the next night) and gives each session's real
time per shape. It also gives the shapes' own times, peak memory and the failures.
Used to log dataset v2's bulk run (docs/data-log.md) the same way on both laptops.

Usage (repo root, rift-teacher active):
    python scripts/run_stats.py                       the whole samples_v2 folder
    python scripts/run_stats.py --ids 0-999           only these IDs (one laptop's range)
"""

import argparse
import json
import statistics as st
import time
from pathlib import Path

DEFAULT = Path("data/rift-arch/samples_v2")


def parse_ids(text):
    ids = set()
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    return ids


def main():
    p = argparse.ArgumentParser(description="Real speed of a finished dataset run, from its saved samples.")
    p.add_argument("--samples-dir", type=Path, default=DEFAULT)
    p.add_argument("--ids", default=None, help="only these IDs, e.g. 0-999")
    p.add_argument("--gap", type=float, default=3600, help="seconds between saves that start a new session")
    args = p.parse_args()
    wanted = parse_ids(args.ids) if args.ids else None

    ok, failed = [], []
    for path in sorted(args.samples_dir.glob("[0-9]*.json")):
        if ".tmp" in path.name:
            continue
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if wanted is not None and r.get("id") not in wanted:
            continue
        (ok if r.get("status") == "ok" else failed).append((path.stat().st_mtime, r))

    print(f"{args.samples_dir}{' IDs ' + args.ids if args.ids else ''}: {len(ok)} made, {len(failed)} failed")
    if ok:
        ids = sorted(r["id"] for _, r in ok)
        print(f"  IDs made: {ids[0]}-{ids[-1]}")
    for _, r in failed:
        print(f"  failed #{r['id']:05d} {r.get('family')}: {str(r.get('error'))[:120]}")
    if len(ok) < 2:
        return

    times = sorted(t for t, _ in ok)
    sessions, current = [], [times[0]]
    for a, b in zip(times, times[1:]):
        if b - a > args.gap:
            sessions.append(current)
            current = [b]
        else:
            current.append(b)
    sessions.append(current)
    print("  sessions (real time per shape = time between the first and last save / shapes after the first):")
    for s in sessions:
        start = time.strftime("%d %b %H:%M", time.localtime(s[0]))
        end = time.strftime("%H:%M", time.localtime(s[-1]))
        pace = f"{(s[-1] - s[0]) / (len(s) - 1):.1f} s per shape" if len(s) > 1 else "one shape"
        print(f"    {start} - {end}: {len(s)} shapes, {pace}")
    long = [s for s in sessions if len(s) > 20]
    if long:
        total_shapes = sum(len(s) - 1 for s in long)
        total_time = sum(s[-1] - s[0] for s in long)
        print(f"  overall (sessions over 20 shapes): {total_time / total_shapes:.1f} s of real time per shape")
    secs = [r["seconds"] for _, r in ok if r.get("seconds")]
    mem = [r["peak_memory_gb"] for _, r in ok if r.get("peak_memory_gb")]
    if secs:
        print(f"  one shape on its own: median {st.median(secs):.0f} s (range {min(secs):.0f}-{max(secs):.0f} s)")
    if mem:
        print(f"  peak memory per shape: median {st.median(mem):.2f} GB, highest {max(mem):.2f} GB")


if __name__ == "__main__":
    main()
