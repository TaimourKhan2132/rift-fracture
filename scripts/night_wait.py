"""Used by the two night launchers: keep Windows awake and wait until there is work.

    python scripts/night_wait.py GPU 12:00

Leaves with 0 when outputs/night/GO_GPU exists, and with 7 when it is time to stop
(the clock time is reached, or outputs/night/STOP exists).
"""
import ctypes
import sys
import time
from datetime import datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "outputs/night"


def main():
    name, until = sys.argv[1], sys.argv[2]
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    print(f"{datetime.now():%H:%M} {name} window ready. Waiting for work, stops at {until}.", flush=True)
    while True:
        now = datetime.now()
        # The night runs from the evening to noon, so only a morning clock can be past the end.
        if (FOLDER / "STOP").exists() or (now.hour < 18 and f"{now:%H:%M}" >= until):
            sys.exit(7)
        if (FOLDER / f"GO_{name}").exists():
            sys.exit(0)
        (FOLDER / f"alive_{name}.txt").write_text(now.isoformat())
        time.sleep(10)


if __name__ == "__main__":
    main()
