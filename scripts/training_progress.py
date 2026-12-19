"""Terminal progress for the pilot. Keep the same metrics in the HTML dashboard."""
import os
import shutil
import sys
import time


def terminal_updates():
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return os.environ.get("TERM") != "dumb"
    # Enable cursor movement and colour on Windows console hosts that support VT.
    import ctypes
    import msvcrt
    kernel = ctypes.windll.kernel32
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
    mode = ctypes.c_ulong()
    return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode)) and
                kernel.SetConsoleMode(handle, mode.value | 0x0004))


def clock(seconds):
    hours, rem = divmod(round(seconds), 3600)
    return f"{hours:02d}:{rem//60:02d}:{rem%60:02d}"


def metric(value):
    return "  --  " if value is None else f"{value:6.4f}"


class LiveProgress:
    def __init__(self, run, epochs):
        self.run = run
        self.epochs = epochs
        self.interactive = terminal_updates()
        self.start = time.monotonic()
        self.phase_start = self.start
        self.last = None
        self.height = 0

    def loop(self, epoch, metrics):
        """Epoch zero is validation. Estimate each phase using its own throughput."""
        if epoch in (0, 1):
            self.phase_start = time.monotonic()
        self.last = None
        self.height = 0

        def update(done, total):
            now = time.monotonic()
            if done != total and self.last is not None and now-self.last < (.5 if self.interactive else 5):
                return
            self.last = now
            count = (epoch-1)*total + done if epoch else done
            size = total*self.epochs if epoch else total
            rate = count / max(now-self.phase_start, 1e-6)
            left = (size-count)/rate
            eta = clock(left) if count >= 5 or count == size else "warming up"
            phase = "Training" if epoch else "Validation"
            label = f"Epoch {epoch}/{self.epochs}" if epoch else "Validation"
            filled = int(24*done/total)
            bar = "#"*filled + "-"*(24-filled)
            lines = [f"{label}  [{bar}] {done/total:6.1%}  {done:,}/{total:,} shapes",
                     f"Elapsed {clock(now-self.start)}   {phase} ETA {eta}   {rate:.1f} shapes/s"]
            if epoch:
                lines.append(f"Training {count/size:.1%}   {count*6:,}/{size*6:,} cases per model")
            else:
                lines.append(f"Validation so far   {done*300:,}/{total*300:,} cases per model")
            rows = metrics(done)
            self.run.sub = " | ".join(rows[1:])
            lines.extend(rows)
            if self.interactive:
                width = max(1, shutil.get_terminal_size().columns-1)
                prefix = f"\033[{self.height}A" if self.height else ""
                lines = ["\033[2K" + ("\033[96m" if i in (0, 3) else "") +
                         line[:width] + "\033[0m" for i, line in enumerate(lines)]
                lines[0] = prefix + lines[0]
                self.height = len(lines)
            print("\n".join(lines), flush=True)
        return update
