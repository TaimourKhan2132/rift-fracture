# Overnight dataset run on two laptops

> **What was actually done (29 Nov – 1 Dec, details in `docs/data-log.md`, "Bulk generation of dataset v2"):**
> - **Split by ranges:** TKR made IDs **0–999**, Waleed **1000–1999**, instead of the blocks of 20 below. Both halves finished, so the full set is the same.
> - **4 workers** on each laptop, not 2: about **44.5 s of real time per shape**, so 1,000 shapes take about **12.4 hours**, under 2 nights. The same shape gives a byte-identical sample with 1 or 4 workers.
> - **Result:** 1,999 samples. Shape #1144 (a wall) fails in fracture-modes' mode solve on every run and is excluded.
>
> The commands used were:
> ```
> scripts\run_dataset.bat --ids 0-999 --workers 4 --until 07:30        (TKR)
> scripts\run_dataset.bat --ids 1000-1999 --workers 4 --until 07:30    (Waleed)
> ```
> The steps below still apply to any later overnight run (for example damaged shapes); `run_dataset.bat tkr|waleed` now also uses 4 workers.

The plan from 29 Nov 2026: make dataset v2 in **4 nights on both laptops at once**, about 8 hours a night (64 hours of compute in all). Each laptop runs several shapes at once (4 in the end) and starts no new shape after 07:30, so it is free in the morning.

**Who makes what:** IDs 0–1999 are split into blocks of 20 (one full cycle of the 7 shape families each), taken in turn:

| Laptop | Command | Shape IDs |
|---|---|---|
| TKR | `scripts\run_dataset.bat tkr 07:30` | 0–19, 40–59, 80–99, … 1960–1979 |
| Waleed | `scripts\run_dataset.bat waleed 07:30` | 20–39, 60–79, 100–119, … 1980–1999 |

Each half has 1,000 shapes with the same family mix (250 walls, 150 L-corners, 150 arches, 150 slabs, 100 beams, 100 square and 100 round pillars). A plain even/odd split was tried first and rejected: it gives one laptop all 500 walls and the other all slabs and beams.

This page is the step-by-step. The full reference (every control and failure case) is `docs/run-dataset.md`.

## Will it fit in 4 nights?

Planned with 2 workers, then run with 4:

| Laptop | 2 at once (measured before the run) | 4 at once (measured in the run) | 1,000 shapes with 4 |
|---|---|---|---|
| TKR (Ryzen 5 8645HS) | 83 s a shape (8 Nov v1 pilot) | 43.7 s a shape (v2 bulk sessions) | about 12.1 h at the measured rate |
| Waleed (Ryzen 7 7445HS) | 87 s a shape (pilot, 29 Nov) | 44.5 s a shape (30 Nov and 1 Dec) | about 12.4 h, under 2 nights |

On TKR's laptop, the observed four-worker v2 throughput was about 1.9× the earlier two-worker v1 pilot. On Waleed's laptop, 4 workers make shapes 2.25× faster than 1 worker on the same 4 shapes, and about 2× faster than 2 workers (data log, "1 worker against 4 workers"). Peak memory with 4 at once stays under 5 GB.

With 2 workers, 4 nights would have left about one night of margin on each laptop. If a laptop is behind after night 3, run it during the day too (`scripts\run_dataset.bat tkr` without a time runs until done). Never lower the teacher settings to save time (project rule: dataset quality beats speed).

## Once, before the first night

In **Miniforge Prompt**, from the repo root, on **both** laptops:

1. **Get the new pipeline and check the environment:**
   ```
   git switch main
   git pull
   conda activate rift-teacher
   python scripts\check_env.py
   ```
   `check_env.py` must report all checks passed (it also checks the MOSEK licence).

2. **Shapes.** TKR's laptop already has all 2,000. Waleed's laptop has its own half (made 29 Nov). To make any missing ones (shapes already made are skipped):
   ```
   python scripts\make_shapes.py --ids 0-1999 --no-pictures
   ```

3. **Check both laptops made the same shapes.** Copy TKR's `data\rift-arch\shapes.jsonl` to Waleed's laptop (USB, Google Drive or WhatsApp), for example to `C:\temp\shapes_tkr.jsonl`. Then on Waleed's laptop:
   ```
   python scripts\compare_shapes.py C:\temp\shapes_tkr.jsonl
   ```
   It must say **IDENTICAL**. If it says DIFFERENT, do not start: the two halves would come from different shapes.

4. **Power settings:**
   - **Settings → System → Power:** when plugged in, *Sleep: Never*.
   - **Control Panel → Power Options → Choose what closing the lid does:** *Plugged in: Do nothing*. The generator keeps Windows from idle-sleeping, but closing the lid still sleeps the laptop.
   - **Settings → Windows Update → Pause updates** for 1 week.

5. **Optional backup:** in the run's window, before starting, type `set BACKUP=G:\My Drive\RIFT\backup_v2_tkr` (or `..._waleed`). Every finished sample is then also copied there.

## Every night

1. Plug in, OMEN performance mode, cooling pad, close VS Code, browsers and Unity.
2. Open **Command Prompt** in the repo folder (or Miniforge Prompt) and start your half:

   **TKR's laptop:**
   ```
   scripts\run_dataset.bat tkr 07:30
   ```
   **Waleed's laptop:**
   ```
   scripts\run_dataset.bat waleed 07:30
   ```
   The launcher activates `rift-teacher` itself and skips every shape already made, so the same command continues where the last night stopped.
3. Check the first lines:
   - `No new shape starts after ... 07:30`
   - `1000 shapes asked for, N already done, M to make`
   - within about 4 minutes, the first finished shape, like `#00020 wall: 160 s, peak 0.6 GB, 450 pieces, 6% strength gives 49 different outcomes from 50 hits`.
4. Leave the laptop open and plugged in, and go to sleep.

## Every morning

- At 07:30 no new shape starts. The running shapes finish a few minutes later, then the window shows the summary and `Stopped: STOP, Ctrl+C or the end time`.
- Check progress at any time, from another window:
  ```
  python scripts\dataset_control.py status
  ```
  It shows shapes finished and failed, and the time left at the current pace.
- **Need the laptop before 07:30?** `python scripts\dataset_control.py stop` (the running shapes finish first), or Ctrl+C in the run's window (the same). A second Ctrl+C stops at once; the running shapes are then made again the next night.
- Post the night's numbers (shapes made, failures) in the team chat; they go into the data log at the end.

## Rules for the 4 days

- **Do not change code on either laptop during the run** (no `git pull` of new code between nights unless both agree): samples made by different code must not mix. The generator refuses to start if the samples folder holds samples made with other settings.
- **Do not run anything heavy next to the generator** (other scripts, games, Unity): it slows every shape.
- If the window shows **"Five shapes failed in a row"**, run `python scripts\check_env.py` (an expired MOSEK licence is the usual cause), fix it, then start again with the failures retried: `scripts\run_dataset.bat --ids 0-1999 --every 2 --offset 1 --block 20 --workers 4 --until 07:30 --retry-failed` (`--offset 0` on TKR's laptop).
- Samples that already exist in a laptop's `samples_v2` from earlier tests are valid v2 samples (same settings) and are kept. Waleed's pilot also made IDs 1, 3, … 19, which are in TKR's half: TKR can copy those 10 into his `samples_v2` before the first night to skip them, or simply make them again.

## After the last night: merge the two halves

1. On each laptop, retry anything that failed, without a time limit:
   ```
   scripts\run_dataset.bat --ids 0-1999 --every 2 --offset 1 --block 20 --workers 4 --retry-failed --timeout 3600
   ```
   (`--offset 0` on TKR's laptop. For the range split that was used: `--ids 0-999` or `--ids 1000-1999` instead of `--ids 0-1999 --every 2 --offset 0|1 --block 20`.) A shape that fails again with the same error, like #1144, fails in the teacher itself: record it and leave it out.
2. Waleed copies his `data\rift-arch\samples_v2\` to Google Drive. TKR copies the `.npz` and `.json` files into his own `data\rift-arch\samples_v2\`. File names are shape IDs, so the halves never clash. Do not copy `_status.json`, `PAUSE` or `STOP`.
3. On TKR's laptop, check the merged set. `python scripts\dataset_control.py status` should show 1,999 finished and 1 failed (#1144). Then `python scripts\make_dataset.py --ids 0-1999` must report `2000 already done, 0 to make` (#1144 counts as done: failed for good): it re-checks every file's checksum and settings.
4. Log the totals and the summary table in `docs/data-log.md`, on a branch, through a pull request.
