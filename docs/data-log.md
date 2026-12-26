# Data log (phase 1)

Measurements and findings while building the RIFT-Arch dataset, oldest first. Week-1 results are in `kill-test-log.md`; decisions are in `decisions.md`.

## Shape generator v1 (7 Nov)

**What it makes:** `scripts/make_shapes.py`. Seven families, in a fixed cycle of 20 IDs: 5 walls, 3 L-corners, 3 arches, 3 slabs, 2 beams, 2 square pillars and 2 round pillars. Any 20 consecutive IDs hold the same mix, so the 20-shape pilot already covers every family. The ID alone decides the shape: the family comes from the cycle, the sizes from a seed made of the master seed (2026), the ID and the attempt number.

Variety in 2,000 IDs (first draw of each, from the sizes alone):

| Family | Shapes | Variants |
|---|---|---|
| wall | 500 | no openings 111, 1 window 122, 2 windows 99, 3 windows 46, a door plus 0–2 windows 122 |
| L-corner | 300 | 0–2 windows, one arm each |
| arch | 300 | semicircular 131, pointed 89, segmental 80; flat top 159, ring top 141 |
| slab | 300 | 0 holes 107, 1 hole 132, 2 holes 61 (square or round) |
| beam | 200 | rectangle 113, T 58, I 29 |
| square pillar | 200 | plain, base, capital, or both (about a quarter each, over both pillar families) |
| round pillar | 200 | as square pillars; base and capital square or round |

**How a shape is built:**

1. Sizes are drawn in metres with y up. fracture-modes scales every shape so its longest side is 1, so only proportions reach the teacher. Thin parts (wall thickness, piers, lintels, flanges) are therefore at least 0.045 of the longest side, which is 3 triangle edges.
2. The solid is a distance formula (negative inside): boxes, cylinders and arch outlines joined with min and cut with max.
3. Its surface is extracted on a grid 0.0075 apart (marching cubes), then re-meshed to triangle edges of 0.015 (Botsch–Kobbelt re-meshing, gpytoolbox). Every shape, and later every damaged shape, reaches the teacher with the same triangle density (Day 6d).
4. Checks: closed, one piece, the expected number of holes (windows and slab holes; a door is a notch, not a hole), faces pointing out, smallest triangle angle at least 5 degrees, volume within -2.5% to +1% of the extracted surface, and an inside/outside test at 20,000 random points: points where the mesh and the formula disagree must be at most 4% of the points inside. A shape that fails is drawn again with new sizes, up to 3 times. Every failed draw is recorded in `shapes.jsonl` with its reason.
5. Each draw runs in a helper process with a 180 s limit, so one stuck shape cannot stall a night run.

**Found while building it (cloud test, same package versions as `rift-teacher`):**

- Re-meshing the output of mesh booleans directly ate 33% of a thin wall's volume: the re-mesher handles long thin triangles badly. Splitting those triangles first kept 99.1%.
- The mesh booleans themselves left zero-area triangles where a round pillar meets its base (456 of 784 triangles had an angle under 1 degree), and the re-mesher then hung for over 10 minutes. The generator therefore uses distance formulas instead of booleans. This also gives exact circles instead of 48-sided ones.
- A simplified copy of each mesh, used to draw previews faster, made flat faces look bumpy. Previews now draw the full mesh. The real surface is within 0.2 mm of the formula on average for a 6 m wall; edges are rounded by up to 9 mm.

**Cloud test, IDs 0–59:** 60 of 60 made on the first draw, none failed. About 2 s per shape, so 2,000 shapes take about 70 minutes plus about 17 minutes of preview pictures. Triangles: median 14,300, range 3,700–44,800 (L-corners largest, round pillars smallest). Worst kept shape: volume 0.981 of the extracted surface, inside test off by 2.7%, smallest angle 21 degrees. The same ID made twice gives a byte-identical file (20 of 20). A draw stopped by the time limit is recorded as failed, and the next shape still works.

**On TKR's laptop (Windows), IDs 0–99:** 100 of 100 made on the first draw, none failed. 1.4 s per shape; 3.5 minutes including the pictures. Triangles: median 14,200, range 3,100–46,100.

- Closest to a limit: square pillar #66 (volume 0.977 of the extracted surface, limit 0.975; inside test off by 3.5%, limit 4%) and thin rectangular beams (volume 0.981–0.986). Thin straight shapes lose the most to edge rounding, so expect a few redraws among them in the full run.
- Same shapes as the cloud test: identical triangles for all 60 shared IDs, and vertex positions equal to within 0.00000000000004 m. The file checksums still differ, because Windows writes different line endings and the last digit can round differently. Compare checksums only between the two Windows laptops.

**Open before bulk generation:**

- Homework time against triangle count. Walls and L-corners reach 20,000–45,000 triangles, against 14,000–16,000 in the Day 6 timings. If homework grows a lot with triangles, raise the edge to 0.02: about half the triangles, but the thinnest part becomes 0.06 of the longest side. Answered by the dataset pilot: it does not, so the edge stays 0.015.
- Which families are held out for testing (the proposal splits by family, for example all arches). To decide before training.
- Shapes are axis-aligned with y up. The teacher sees one orientation per shape, so rotations belong in training-time augmentation, not in the dataset.

## Dataset generator v1 (7 Nov)

**What it makes:** `scripts/make_dataset.py`. For each shape, one sample file (`data/rift-arch/samples/<id>.npz`, about 45 KB) and one record (`<id>.json`: settings, timings, quality numbers). Each shape runs in its own helper process with a 30-minute limit, and finished shapes are skipped on the next run.

| Step | Setting | From |
|---|---|---|
| Teacher | option B, labels only, mass push | D1, D5 (proposed) |
| Cells | 256 Voronoi cells on voxels 0.0075 apart (6 across the thinnest part), 5 Lloyd rounds | Day 5, with a fixed voxel size (below) |
| Strength | 100 calibration hits set one threshold per level: 2, 4, 6, 8, 10, 12% median broken-off share | D3 |
| Hits | 50 random surface points, each labelled at all 6 levels | the push is computed once per hit |
| Labels | fragment per cell (0 = main body), broken or not per link | groups of cells joined by unbroken links |

**Found while building it:**

- Day 5's `voxelize` took the voxel size from the thinnest side of the bounding box. That works for a wall, but an L-corner's box is thick while its walls are thin: it got 183 voxels in total, under one across a wall. Voxels are now a fixed 0.0075 in the unit box, 6 across the thinnest part any shape may have.
- In an arch or an L-corner, a Voronoi cell can take voxels across a gap that do not touch the rest of the cell. Such stray pieces now join the neighbouring cell they touch most, so every cell is one connected chunk. Checked on a made-up case; none of the first four test shapes needed it.
- Cell labels follow the links. Each cell first takes the teacher fragment holding most of its volume; fragments are then the groups of cells still joined by unbroken links. Cell and link labels therefore always agree, which is also how Unity will turn RIFT's link predictions into pieces.
- The cells are stored as a block of voxels (cell number per voxel, -1 outside): 35 KB instead of 400 KB as a list.

**Cloud test (Linux), IDs 0–3.** MOSEK has no licence in the cloud, so fracture-modes' conic solve was swapped for an equivalent linear program (exact for d=1) in a test-only script. The teacher also ran with a 1,000-face cage and 6 modes to save time. These numbers check the pipeline, not label quality.

- 4 of 4 samples made, 66–130 s per shape. Outside the teacher's homework: cells 0.7–2.5 s, calibration 5.4–6.2 s, labels 1.6–2.5 s, picture about 1 s.
- Purity 98.4–99.1%, rebuilt 98–100%, lost volume under 0.05%.
- A link broken at one strength stayed broken at every higher strength in 98.4–100% of cases. The rest is a cell switching to another fragment when more pieces break.
- With so few pieces (15–42), some strength levels shared a threshold. Option B's few hundred pieces should separate them; the pilot checks this.
- Also checked: a run restarts where it stopped, two shapes run at once, a shape over its time limit is stopped and recorded, and a solver error inside a helper is recorded with its traceback.

**Pilot on TKR's laptop (Windows), IDs 0–19, option B, median strength rule:** 20 of 20 made, none failed, 42 minutes, one shape at a time.

- Time: median 122 s per shape (102–158 s). Finding modes takes 61–104 s and the cage 12–70 s; everything after the homework (cells, calibration, labels, picture) 12–19 s. Modes time follows the number of tets, not triangles: round pillars have the fewest triangles but the most tets (about 14,600) and are the slowest. Cage time grows with triangles (L-corners: 57–70 s at 22,000–27,000). Total time hardly follows triangles, so a 0.02 edge would save at most about an eighth (half the cage time): the edge stays 0.015. At this pace 2,000 shapes take about 68 hours on one laptop.
- Labels: purity 96.4–99.4% per shape (worst single hit 89%), lost volume under 1.5%. Debris smaller than a cell disappears: at 12% the teacher makes 10–50 fragments per hit on walls and slabs, the cells 7–18. At 2%, many hits break off only such debris, so the cells' median broken-off share falls below the target (wall #16: 0.1%).
- Strength works on 16 of 20 shapes (all walls, slabs, L-corners and beams, two of three arches, one square pillar): the calibration median is within 0.6 points of every target, the labelled hits' median broken-off share rises at every step, and 40–50 of the 50 hits give different outcomes at 6%.
- Strength fails on 4 shapes that break in big chunks: three of four pillars and arch #14. Damage there comes in jumps (a crack through a pillar's shaft takes everything above it), and the median hit sits on one:
  - #14 (segmental arch): the 8% and 10% levels get the same threshold; the two pictured hits break identically at 2, 6 and 12%. 24–25 different outcomes at 2–10%.
  - #9 (plain round pillar): the same threshold at 8% and 10%; the cells' median broken-off share is 4.8% at 8, 10 and 12%.
  - #18 (round pillar with capital): 11.8–12.0% at every level from 6% up.
  - #6 (square pillar with capital): the calibration median is close to target, but the labelled hits' median is 18.9% at 8% and 34.7% at 10% and 12%: a hit on the shaft takes the whole capital off. With two clusters of outcomes, the 100 calibration hits and the 50 labelled hits can land on different sides of the jump.

  D3 promises the same broken-off share on every shape, and D3's range note asked the pilot to check it. It does not hold for chunky shapes, a fifth of the pilot. The cloud test's warning about shared thresholds stands: a few hundred pieces is not always enough.
- Rebuilt 76–99%: in up to a quarter of hits (L-corners most), a teacher fragment comes out as two or more groups of cells. Not yet known whether that is debris split in two (harmless) or part of the main body shown as broken off (a label error).

**Before bulk generation:** `scripts/strength_audit.py` reruns shapes 0, 1, 3, 6, 9, 10, 14, 16 and 18 and sets the thresholds two ways on the same hits: the median rule (D3 now) and a mean rule (the average calibration hit breaks off the target share). The mean moves in many small steps, one per hit crossing a jump, so it is much less likely to skip a level. The audit also measures false breaks for the rebuilt question. If the mean rule fixes the chunky shapes without hurting the rest, D3 changes and the dataset becomes v2.

## Strength audit (7 Nov)

**What it does:** `scripts/strength_audit.py` rebuilds the teacher for 9 pilot shapes exactly as `make_dataset.py` does (same seeds, same hits) and sets the six thresholds two ways from the same 100 calibration hits: the median rule (dataset v1) and a mean rule (the average calibration hit breaks off the target share). Shapes: the four that failed in the pilot (pillars #6, #9, #18, arch #14), walls #0 and #16, slab #3, L-corners #1 and #10. 22 minutes on TKR's laptop.

| Teacher share broken off by the 50 labelled hits | Median rule | Mean rule |
|---|---|---|
| Repeated thresholds | 2 (#9, #14) | 0 |
| Dead steps (one level up changes fewer than 3 of 50 hits) | 4 (#9, #14) | 0 |
| Worst level against its target, all 9 shapes | 24.7 points (#6: the median hit breaks off 34.7% at 10%) | 3.2 points |
| Worst level against its target, walls, slab and L-corners | 0.4–2.9 points | 0.6–1.1 points |

- Why the median fails: chunky shapes have a cliff. On #6, around a threshold of 0.004 the median calibration hit jumps from about 10% broken off to about 30% (the whole capital). All six median-rule thresholds sit close to that cliff (0.0043–0.0065); the mean-rule thresholds spread over 0.0055–0.0097. Arch #14 has the same cliff at a corner chunk.
- The trade-off: under the mean rule, on the four chunky shapes the median labelled hit breaks off only 0–2.2% at the 6% level, and at 2% only 5–24 of the 50 hits give distinct outcomes. Most hits break nothing; the average comes from hits on weak spots (the capital joint, an arch corner). Every step still changes 3–27 of the 50 hits. Strength there means how many places can break, and the network has to learn which places from the hit location.
- Shapes that already worked hardly change: their thresholds move by 0–19%, and both rules give similar outcomes.
- False breaks: none worth counting. Over all 9 shapes and both rules, cells shown as broken off while the teacher keeps them in the main body average 0.00% of the volume, at most 0.4% in one hit. "Rebuilt" below 100% (76–99%) is debris split into several groups of cells, which is harmless. This closes the rebuilt question.
- Repeatable: the median-rule thresholds for #0, #1 and #3 equal the pilot's.

**Proposed:** amend D3 to the mean rule (decisions.md). That changes every sample, so the bulk run makes dataset v2.

## Two shapes at once (8 Nov)

**Run:** `make_dataset.py --ids 0-3 --workers 2` on TKR's laptop (Ryzen 5 8645HS, 6 cores and 12 threads, 15.2 GB; OMEN performance mode and plugged in, as in all earlier runs; VS Code closed). HWMonitor logged from about one minute after the start (237 s of the 331 s run).

- 4 shapes in 331 s of real time, against 482 s for the same shapes one at a time in the pilot: 1.46 times as many shapes per hour. Each shape took 1.29–1.36 times its pilot time (cage 1.40–1.49 times, modes 1.34–1.39 times). At 83 s per shape, 2,000 shapes take about 46 hours on this laptop (68 hours one at a time).
- Same labels as the pilot: identical thresholds and numbers of distinct outcomes at every level, for all four shapes.
- Not held back by heat or power: package power median 34 W (limit 54 W), package temperature median 83 °C and at most 90 °C; the fastest core averaged 4.5–4.8 GHz and peaked at 5.0 GHz, the chip's maximum. Processor use median 60%. Each shape is slower because the two runs share cores (two threads on one core: logical CPUs 8–11 averaged 65–73% busy) and the cache.
- Memory: 53–72% in use, at least 4.1 GB free. In-use memory fell by about 1.5 GB when the L-corner finished, so one shape holds roughly that much (to be confirmed by the peak-memory record, which this run did not have yet).

**Plan:** two shapes at once per laptop for the bulk run. A third is untested; with threads already sharing cores it would add little and run hotter for two days.

## Dataset generator v2 (22 Nov)

**What changed** (`scripts/make_dataset.py`, `DATASET_VERSION = 2`):

- Strength from the mean calibration hit (D3 amendment), the same `calibrate(..., stat="mean")` as the strength audit. Teacher (option B) and hit push (mass, D5) are unchanged from the pilot.
- Samples go to `data/rift-arch/samples_v2/`. The generator refuses to start if that folder holds samples made with other settings, so v1 samples or test runs can never mix in.
- Long runs (`docs/run-dataset.md`):
  - pause, resume, stop and status from another window (`scripts/dataset_control.py`);
  - Ctrl+C finishes the running shapes, then stops;
  - Windows is kept from idle-sleeping, and time asleep does not count toward a shape's time limit;
  - `--backup-dir` copies every finished sample;
  - `scripts/run_dataset.bat` restarts the generator after a crash and can be put in the Startup folder.
- Fixed in passing:
  - In v1, an interrupted run (Ctrl+C, closing the window) recorded its running shapes as failed, and failed shapes are skipped, so they were silently lost. They now leave no record and are made again.
  - A crashed helper or a MemoryError is retried once more automatically.
  - A finished `.npz` must still match its saved checksum to be skipped.
  - Five failures in a row (a licence or environment problem) stop the run instead of marking every remaining shape failed.

**Pipeline test on Waleed's laptop (Ryzen 7 7445HS):**
- Shapes: IDs 0–3, two at once.
- Settings: a small test teacher (cage 1,000, 6 modes) in separate test folders. These numbers check the pipeline, not label quality.

| Check | Result |
|---|---|
| Pause while two shapes run | Both finished; no new shape started; status showed `paused` with nothing running |
| Resume, then stop | Shapes 2 and 3 started, finished, then the run ended with exit code 10 |
| Start again, all done | 4 of 4 skipped, exit code 0 |
| One `.npz` damaged by hand | Detected by its checksum and remade; the other 3 skipped |
| Same folder, different cage | Refused to start, listing the 4 IDs |
| `--backup-dir` | 8 files copied at start; 0 on the next start (already there) |
| fracture-modes missing (`--fm-dir nowhere`) | Each shape recorded as failed with its error, `retry: false` |
| Five failures in a row | Run stopped, exit code 11; `run_dataset.bat` ended without restarting |
| `run_dataset.bat` with output redirected | First crashed on printing a progress mark (Windows code page): exit code 1, 20 restarts. Fixed by forcing UTF-8 output; then exit code 0 and ended |

The v2 samples themselves: 4 of 4 made, purity 98.7–99.5%, peak memory 0.6–0.9 GB with the test teacher. **Not tested yet:** Ctrl+C in a real console window, the Startup shortcut after a reboot, a real sleep, and a crashed helper. **Next:** the v2 pilot on IDs 0–19 with the real teacher (option B) on TKR's laptop.

## Dataset v2 pilot on Waleed's laptop, and the two-laptop split (29 Nov)

**Plan change:** the bulk run is split across both laptops, over 4 nights of about 8 hours (`docs/overnight-run.md`).

**Pilot:** `run_dataset.bat --ids 1-39 --every 2 --offset 1 --workers 2` on Waleed's laptop (Ryzen 7 7445HS, 15 GB, plugged in, best performance mode). Real teacher (option B), mass push, mean strength rule, two shapes at once.

- **20 of 20 made, none failed.**
- **Time:** 87 s of real time per shape (each shape a median 167 s, range 123–227 s; L-corners slowest). So 1,000 shapes take about 24 hours on this laptop, against about 23 on TKR's (83 s, 8 Nov). Peak memory 0.6–0.9 GB per shape.
- **Strength calibration:** all six thresholds distinct on every shape. The calibration mean hit within 0.4 points of every target.
- **Labels:** purity 96.3–99.3% per shape. Distinct outcomes at 6% strength: 38–50 of 50 on most shapes; 31 and 8 on the two round pillars (#29, #9). On #9 the median labelled hit breaks off 0% at 2% and 6% strength: most hits break nothing and the average comes from a few weak spots, the trade-off the strength audit described.

**Found by the pilot:**
- My first `--until` version broke the run: every start crashed at once (a helper function had been inserted between two of `Control`'s methods). Fixed before any sample was made.
- A plain even/odd split gives one laptop all 500 walls and the other all 300 slabs and 200 beams, because `make_shapes.CYCLE` puts those families on alternate slots (the pilot's 20 odd IDs held no wall). The run is therefore split by alternate blocks of 20 IDs, one full family cycle each (`--block 20`): each half holds 250 walls, 150 L-corners, 150 arches, 150 slabs, 100 beams and 100 of each pillar. Checked with a paused run: Waleed's half of IDs 0–79 is 20–39 and 60–79.
- A run started without the launcher, with its output redirected to a file, crashed while printing a progress mark (Windows code page), so a stopped run ended with code 1 instead of 10. `make_dataset.py` now switches its own output to UTF-8.

## Bulk generation of dataset v2 (29 Nov – 1 Dec)

**Result after the final resume on 5 Dec:** all 2,000 shapes ran through the teacher, and **1,999 samples** succeeded with the original solve. The original solve consistently failed on #1144. [The recovery below](#recovery-of-the-original-wall-1144-5-dec) produced the final sample.

| Laptop | Shape IDs | Workers | Made | Failed |
|---|---|---|---|---|
| TKR (Ryzen 5 8645HS, 6 cores, 12 threads, 15.2 GB) | 0–999 | 4 | 1,000 | 0 |
| Waleed (Ryzen 7 7445HS, 15 GB) | 1000–1999 | 4 | 999 | 1 (#1144) |
| **Total** | **0–1999** | | **1,999** | **1** |

**How the run differed from the plan in `docs/overnight-run.md`** (written 29 Nov, before the run):

- **Split:** two ranges, TKR 0–999 and Waleed 1000–1999, instead of alternating blocks of 20. Both halves finished, so the full set is the same either way; the block split (`--block 20`, `run_dataset.bat tkr|waleed`) stays available for a run that may not finish.
- **Workers:** 4 shapes at once on each laptop instead of 2. Every shape runs in its own helper process, and the worker count is not part of a sample's settings: the same shape gives a byte-identical sample with 1 or 4 workers (checked below).
- **Settings:** dataset v2 throughout (option B, mass push, mean strength rule). Every sample's `.json` records them, and the generator refuses to mix samples made with other settings.

**Speed on Waleed's laptop during the run** (finish times of the 999 samples):

| Night | Shapes made | Real time per shape |
|---|---|---|
| 30 Nov, 01:40–08:47 | 575 | 44.6 s |
| 1 Dec, 00:17–05:17 | 409 | 44.1 s |

The first 15 shapes (29 Nov evening, 63.7 s each) were a short start before the first night.

- Each shape on its own took a median 167 s (106–289 s), because four share the processor.
- Peak memory: median 0.57 GB per shape, highest 1.22 GB, so four at once stay under 5 GB of the 15 GB.
- At about 44.5 s a shape, 1,000 shapes take about 12.4 hours, under 2 nights. With 2 workers the pilot measured 87 s a shape, which is about 24 hours or 3 nights.
**Speed on TKR's laptop** (local sample save times from `python scripts/run_stats.py --ids 0-999`):

| Session | Shapes made | Real time per shape |
|---|---:|---:|
| 29 Nov, 17:51–19:12 | 101 | 48.9 s |
| 30 Nov, 08:51–13:19 | 373 | 43.2 s |
| 30 Nov, 22:53–1 Dec, 00:40 | 151 | 42.9 s |
| 1 Dec, 05:03–09:25 | 364 | 43.3 s |
| 5 Dec, 13:56–14:02 (resume) | 11 | 39.5 s |

- Four workers averaged **43.7 s per shape** across the four bulk sessions (989 samples). The final 11 resumed samples complete IDs 0–999 and are tabulated separately from that average.
- Compared with the earlier two-worker median-rule pilot (83 s per shape), the four-worker mean-rule bulk sessions produced about **1.9× as many shapes per hour**. This compares observed throughput across two different runs.
- Per-shape worker time had a median of 165 s (111–291 s). Peak memory was 0.57 GB median and 1.17 GB maximum per shape.

### 1 worker against 4 workers (3 Dec)

**What was run:** the same 4 shapes (IDs 1000–1003: wall, L-corner, arch, slab), once with 1 worker (one after the other) and once with 4 workers (all at once).
- Laptop: Waleed's, plugged in, best performance mode, nothing else running.
- Command: `run_dataset.bat --ids 1000-1003 --workers 1|4`, into a separate test folder.

| | 1 worker | 4 workers |
|---|---|---|
| Real time for the 4 shapes | 493 s | 219 s |
| Real time per shape (the generator's own measure) | 123 s | 54 s |
| One shape on its own: wall / L-corner / arch / slab | 111 / 148 / 118 / 111 s | 175 / 216 / 180 / 175 s |
| Peak memory per shape | 0.53–0.95 GB | 0.54–0.95 GB |
| Samples | 4 made | 4 made, **byte-identical** to the 1-worker samples (same `.npz` checksums) |

- **4 workers make shapes 2.25× faster** (493 s against 219 s). Each shape is about 1.5× slower on its own, because the four share the processor's cores and cache, but four run at once.
- In the long overnight run, 4 workers averaged 44.5 s a shape. That is faster than the 54 s here, because a 4-shape test includes the start, and the end where fewer than 4 shapes are left. Against one at a time (123 s) that is about **2.8×** the shapes per hour; against the 2-worker pilot (87 s) about **2×**.
- The worker count changes only the speed, never the labels.

### Shape #1144: why the original solve failed

**The shape:** a wall with 2 windows (`data/rift-arch/shapes/01144.obj`).
- 4.115 × 3.510 × 0.198 m, 17,844 triangles.
- Made by `make_shapes.py` on its first draw, and it passed every shape check: closed, one piece, 2 holes, volume ratio 0.993, smallest angle 27.9°.
- It is a correct, ordinary shape.

**The error,** every time the shape is tried: in the bulk run, in a re-run, and when its mesh was rebuilt by hand on 3 Dec:

```
RuntimeError: Factor is exactly singular
  fracture_modes.compute_modes
  -> compute_fracture_modes.py line 35: eigsh(-Q_unexploded, num_modes, massmatrix_unexploded, which='LM', sigma=0)
  -> scipy arpack: splu(-Q_unexploded)    (SuperLU: a zero pivot)
```

It happens in the teacher's homework, at step 3 of 4 (the mode solve), before any hit or label.

**Where in fracture-modes:**
- The first step of the mode solve takes the Laplacian eigenmodes of the tet mesh. `Q_unexploded` is the cotangent Laplacian `igl.cotmatrix(vertices, elements)`, and `massmatrix_unexploded` is the tets' mass matrix.
- They ask scipy's `eigsh` for the eigenvalues nearest zero with **shift-invert at sigma = 0**. That first factorises `-Q - 0·M = -Q` with an LU decomposition.

**Why that can fail:**
- A Laplacian is **always singular**: a constant value at every node has zero Laplacian, so `Q` has a zero eigenvalue on any connected mesh.
- An exact LU factorisation of a singular matrix must meet a zero pivot. On almost every mesh, floating-point rounding leaves that pivot as a tiny non-zero number, so the factorisation and the eigen-solve go through; the zero mode is then just one of the returned modes.
- On #1144's mesh, the rounding happened to give a pivot of exactly zero, and SuperLU stops.
- Nothing is random here. The cage, the tetgen mesh and the factorisation are deterministic, so the same shape fails every time, on any run and with any worker count.

**Checked, 3 Dec:** the teacher's mesh for #1144 was rebuilt exactly as `make_dataset.py` builds it (cage 5,000 faces, grid 256, tetgen minratio 1.5) and compared with two walls that work.

| | #1144 (fails) | #1140 (works) | #1148 (works) |
|---|---|---|---|
| Tet mesh | 10,501 tets, 3,139 nodes | 11,573 tets, 3,295 nodes | 12,802 tets, 3,528 nodes |
| Unused nodes, zero-volume tets, separate pieces | none, none, 1 piece | none, none, 1 piece | none, none, 1 piece |
| Smallest tet volume | 6.7e-8 | 5.5e-8 | 5.5e-8 |
| LU of `-L` (`scipy.sparse.linalg.splu`) | **fails: exactly singular** | succeeds | succeeds |
| Thickness after scaling to unit size | 0.048 | 0.061 | 0.102 |

- The tet mesh of #1144 is healthy: no broken or missing elements.
- The failure is reproduced outside our pipeline with one call, `splu(-igl.cotmatrix(nodes, tets))`. So it is not caused by our code, the mass push (D5) or the strength rule (D3), which all come later.
- #1144 is the thinnest of the three walls: 0.048 of its longest side, just above the generator's minimum of 0.045. A thin shape gives a cage only a few tets thick, which may make an exact zero pivot more likely. With one failure in 2,000 shapes this cannot be tested, so it stays a guess.

**Why the initial run excluded it:**
- Possible fixes are a small non-zero shift (`sigma = -1e-8`), adding a tiny multiple of `M` to `Q`, or a slightly different cage for this shape.
- Each would change fracture-modes' computation or the teacher settings for one sample only, while 1,999 samples use the code as it stands. That breaks the dataset rule that every sample is made the same way. Redrawing the shape (a new attempt number) would also make ID 1144 a different shape than in both laptops' `shapes.jsonl`.
- **Initial decision:** #1144 was excluded, leaving 1,999 samples including 499 walls.
- The original `01144.json` failure record is archived with the laptop transfer. The active dataset now contains the recovered pair.

**Lesson:**
- fracture-modes' mode solve can fail outright on valid input (shift-invert at the Laplacian's own zero eigenvalue).
- Rate in RIFT-Arch v2: 1 in 2,000 shapes (0.05%).
- Worth stating in the report as a limit of the teacher. Any later run (for example damaged shapes for RQ3) should expect occasional failures of this kind and record them, not stop on them. The generator already does that.

## Recovery of the original wall #1144 (5 Dec)

The initial bulk run excluded #1144 after the unshifted Laplacian factorisation failed with a zero pivot. The existing solver wrapper now retries that specific error at a shift of `-1e-8`. The eigenproblem, original wall mesh, and v2 label settings are preserved. The `.json` and `.npz` metadata record `mode_solver_fallback_shift` when the retry is used.

The original wall produced 50 labelled hits at six strengths on 256 cells, with 685 links. The labels passed the cell-fragment/link consistency check, had 97.90% mean purity, and had 48 distinct outcomes at 6% strength. Control walls #4 and #8 produced byte-identical `.npz` files compared with their bulk samples. The initial failure remains part of the run history.

After the transfer, all 2,000 IDs and both files for each sample passed verification against the shape manifest, v2 settings, and saved checksums.

To rebuild the wall and its labels in a fresh output directory, follow the [Windows setup](setup-windows.md) and run these commands from the repo root in Command Prompt.

```bat
call "%USERPROFILE%\miniforge3\Scripts\activate.bat" rift-teacher
python scripts\check_env.py
python scripts\make_shapes.py --ids 1144 --data-dir outputs\reproduce-1144\input --out-dir outputs\reproduce-1144\shapes --no-pictures
python scripts\make_dataset.py --ids 1144 --workers 1 --data-dir outputs\reproduce-1144\input --out-dir outputs\reproduce-1144\labels --no-pictures
certutil -hashfile outputs\reproduce-1144\input\shapes\01144.obj MD5
certutil -hashfile outputs\reproduce-1144\input\samples_v2\01144.npz MD5
```

Expected MD5 checksums with the pinned Windows environment are `52d24f9284bb267b6cb68ef269b597d1` for the OBJ and `0e59509f7b5af1afc9a1b11d328e2c8a` for the NPZ. The label record should report `status: ok` and `mode_solver_fallback_shift: -1e-8`.

## V2 audit and validation baselines (19 Dec 2026)

### Release check

All 2,000 IDs passed, including #1144. The audit checked unique mesh checksums, OBJ and NPZ bytes against their records, v2 settings in both metadata copies, graph inputs and label dimensions, connected fragments, detached volumes and distinct break patterns. All 600,000 hit-strength cases reconstructed from the holding links. Each shape had six strictly decreasing thresholds. These tests check internal consistency. They do not establish physical realism or exclude geometrically similar shapes with different mesh bytes.

Only 25,381,424 of 617,113,200 link labels were breaks (4.11%). Of the 600,000 cases, 111,204 were intact. Eight of 12,000 shape-strength combinations gave the same intact result for all 50 hits. These were IDs 78, 106, 326, 498, 613, 969 and 1755 at 2%, plus 78 at 4%. All had variety at higher strengths. Keep them in the dataset.

The teacher environment passed 20/20 checks with fracture-modes at bdf5051. The training environment has NumPy 2.4.6 and PyTorch 2.15.0+cpu. CUDA was unavailable to PyTorch.

### Family split v1

The proposal requires whole-family holdout. The following assignment was chosen before scoring. It keeps the pillar variants together and reserves both curved openings and long narrow beams for transfer tests.

| Partition | Families | Shapes | Hit-strength cases |
|---|---|---:|---:|
| Train | Wall, L-corner, square pillar, round pillar | 1,200 | 360,000 |
| Validation | Slab | 300 | 90,000 |
| Test | Arch, beam | 500 | 150,000 |

Each shape carries its full set of 50 hit points and six strengths. Any future damaged variants must inherit the parent partition. Only arches and beams qualify as unseen families for a demo with this split. Release integrity checks cover every partition. No test predictions or scores were computed.

The script generates the sorted ID lists in `data/rift-arch/splits/v2-family-v1.json` and refuses to overwrite a different split. The release fingerprint is SHA-256 over the ordered ID, family and two recorded checksums per shape. The expected value is `8e98cc2cca90be1437304ad150df48582df9669a442484205a4fc5335a9c43c8`.

### Validation results

The following are initial implementations of the proposed rules. Their parameters were fixed before the five-slab pilot. Neither rule reads the teacher's calibrated thresholds or measured damage.

- **B1** uses six fixed groups. Start at cell zero, repeatedly choose the centroid farthest from its nearest seed, then assign every cell to its nearest seed.
- **B2** sorts centroids by distance from the hit. Choose the prefix whose cumulative volume fraction comes closest to the requested strength. Its last centroid defines the radius. Split the affected region into an inner half-radius and an outer shell. An empty prefix leaves the shape intact.
- Both rules split disconnected islands into separate fragments. The largest fragment by volume is the main body. The wrong-hit control rotates B2 predictions by one hit within each shape at exactly the same strength.

| Method | Adjusted Rand index | Break-link F1 | Detached-volume IoU | Fragment-count MAE | Link accuracy |
|---|---:|---:|---:|---:|---:|
| Always hold | 0.0677 | 0.0000 | 0.0677 | 6.9199 | 94.05% |
| Fixed groups (B1) | 0.0146 | 0.0886 | 0.0693 | **4.2265** | 82.38% |
| Radius (B2) | **0.6353** | **0.4831** | **0.5466** | 5.2907 | 94.28% |
| B2 with the wrong hit | 0.0021 | 0.0665 | 0.0429 | 5.3103 | 89.67% |

F1 pools true positives, false positives and false negatives over links. Accuracy also pools links. The other scores average over cases. Adjusted Rand index compares cell partitions regardless of fragment names. Detached-volume intersection over union weights cells by volume and scores two empty sets as 1. Mean absolute error (MAE) in fragment count is lower when better.

On slabs, moving the hit reduced F1 by 0.4166. B2 recovered more of the correct fracture boundaries than B1 but missed the fragment count by more. The 90,000 cases share 300 shapes. Use shapes as resampling units for future uncertainty estimates. One validation family cannot establish transfer.

### Reproduction

Run from the repository root in Miniforge Prompt with the merged dataset present.

```bat
conda activate rift-teacher
python scripts/check_env.py
conda activate rift-train
python -m unittest discover -s scripts -v
python scripts/audit_v2.py
python scripts/validate_rules.py --pilot
python scripts/validate_rules.py
```

Eight tests passed. The full reconstruction audit took 53 s. The five-slab pilot took about 1 s (B2 F1 0.5113, wrong-hit F1 0.0669). The two full validation loops took 18 and 19 s and produced byte-identical `outputs/rules_validation/summary.json`. These are batch evaluation times including scoring. Unity impact latency is still unmeasured for the proposed model.

### First model check

Use training wall **0**, zero-based hit indices **1 and 16**, strength index **2** (6%). They detached 6.52% and 6.09% of the volume and broke 63 and 57 links with **zero shared breaks**. A model ignoring hit location cannot give the correct answer to both.

Selection rule on wall 0 at 6% strength: require 4–8% detached volume per hit, at most 0.5 percentage points difference and at least 20 broken links each. Of 55 eligible pairs, minimize intersection over union of broken links and break ties by greatest distance between hit points. This is a deliberately easy diagnostic, unsuitable for estimating generalization.

Give an impact-blind model and a location-aware model the same graph. The blind model must return identical outputs for the two hits in evaluation mode. Check whether the location-aware model can fit both masks and whether swapping hit inputs swaps its predictions. Resolve failures before scaling training. Use only geometry, adjacency, hit coordinates and requested strength as model inputs. Exclude calibrated thresholds and all outcome fields.

## Phase 2 training pilot (19 Dec 2026)

The 40-shape estimates in the proposed Phase 2 plan were useful for spotting class imbalance. Across all 2,000 shapes there are 666–1,331 links per shape. For each strength the break rate below pools all links over all hits. Fragment counts average the stored cell-level counts over 100,000 hits. These are dataset statistics. No model was evaluated on the test families.

| Strength | Broken links | Mean fragments |
|---:|---:|---:|
| 2% | 1.22% | 2.14 |
| 4% | 2.44% | 3.42 |
| 6% | 3.61% | 4.75 |
| 8% | 4.73% | 6.11 |
| 10% | 5.81% | 7.47 |
| 12% | 6.87% | 8.84 |

### Impact check

The four-layer GNN fitted both wall 0 masks exactly after 381 updates, covering 1,850 link decisions. Swapping only the hit locations swapped the predicted masks. Removing the impact inputs produced identical logits. This verifies that location can affect the prediction. It does not measure transfer or memorization of all 300 cases on the wall. The run took 15 s including file verification. The pilot below starts from fresh weights.

### Pilot design

Kept the v2-family-v1 split. A seen-family test would require reserving shapes before training in a separately versioned experiment. All 1,200 training shapes already participate here. Slabs are for validation. Arches and beams stay sealed.

The loader uses cell centroids, volume, adjacency, link area, hit point and requested strength. It excludes hit normals, teacher thresholds, measured damage and outcome fields from inputs. The edge classifier uses sums and absolute differences so endpoint order cannot change its prediction.

| Model | Impact input | Neighbor aggregation |
|---|---|---|
| Per-link multilayer perceptron (MLP) | Location and strength | None |
| Impact-blind graph model (B3) | Neither | Four rounds |
| Graph neural network (GNN) | Location and strength | Four rounds |

Each round uses a dense row-normalized adjacency matrix to average neighboring features. All three models use the same cases, seed 2026, AdamW, learning rate 0.002, positive weight 5 in binary cross-entropy, and a fixed 0.5 probability cutoff. These pilot settings are provisional. The models use three CPU threads. Each pass visits every training shape once with a different sampled hit for each of six strengths. Three passes cover 21,600 distinct cases per model, 6% of the training pool. Each pass saves a checkpoint. No validation examples enter the optimizer.

### Reproduce from the repo root

```bat
conda activate rift-train
python -m unittest discover -s scripts -v
python scripts/audit_v2.py
python scripts/check_impact.py
python scripts/train_pilot.py
python scripts/check_cutoffs.py
```

The pilot writes checkpoints, training history and validation results under `outputs/phase2_pilot/`. To score the saved third-pass checkpoints again, run `python scripts/train_pilot.py --evaluate`. Re-running training overwrites local pilot checkpoints. The 13 tests cover the split, graph reconstruction, metric behavior, endpoint symmetry, cell renumbering, hidden impacts and sampling.

### Training and validation

The table tracks weighted loss and pooled F1 on raw link decisions made during optimization. The weights change within each pass and the sampled cases change between passes. Use the frozen validation results below for model comparisons.

| Pass | MLP loss | MLP F1 | Blind loss | Blind F1 | GNN loss | GNN F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.2297 | 0.5066 | 0.5658 | 0.0020 | 0.2290 | 0.5076 |
| 2 | 0.2124 | 0.5251 | 0.5581 | 0.0000 | 0.2096 | 0.5285 |
| 3 | 0.2063 | 0.5366 | 0.5570 | 0.0000 | 0.2030 | 0.5420 |

Training all three models took 87 s. Reloading the three final checkpoints and evaluating all 90,000 validation cases took 68 s. The full script took 156 s with verification. This is offline batch work. It gives no Unity latency estimate.

Raw F1 compares the network's individual link decisions to the teacher labels. A predicted cut can leave its endpoints connected through another path. Final F1 compares the boundaries of the actual connected fragments, matching the baseline convention.

| Model | Raw F1 | Final F1 | ARI | Detached-volume IoU | Count MAE |
|---|---:|---:|---:|---:|---:|
| Radius B2 | — | 0.4831 | 0.6353 | 0.5466 | 5.2907 |
| Blind B3 | 0.0000 | 0.0000 | 0.0677 | 0.0677 | 6.9199 |
| MLP | 0.6085 | 0.6221 | 0.6230 | 0.5304 | 14.5761 |
| GNN | 0.6050 | 0.6228 | 0.6216 | 0.5297 | 14.3168 |

At 0.5 the GNN found 4,068,238 correct final breaks and introduced 4,203,018 false breaks. The blind baseline produced no final breaks at this operating point. Treat that collapse as a limitation of this run. It cannot establish that every impact-blind approach fails.

The per-link MLP has 4,433 parameters and the GNN has 9,137. Their final F1 gap was below 0.001. The simpler model had slightly higher ARI and IoU. A single seed and one validation family give insufficient evidence that message passing adds value here.

### Cutoff sensitivity

After inspecting the false breaks, we compared four cutoffs on the same validation slabs with frozen weights. The 101 s run reproduced the 0.5 confusion counts exactly. These are exploratory validation results. The teacher averaged 7.92 pieces per case.

| Model | Cutoff | Final F1 | ARI | IoU | Count MAE | Mean pieces |
|---|---:|---:|---:|---:|---:|---:|
| GNN | 0.5 | 0.6228 | 0.6216 | 0.5297 | 14.3168 | 22.1603 |
| GNN | 0.6 | 0.6422 | 0.6235 | 0.5289 | 10.2857 | 17.9265 |
| GNN | 0.7 | 0.6364 | 0.5958 | 0.5020 | 6.6237 | 13.5129 |
| GNN | 0.8 | 0.5267 | 0.4487 | 0.3757 | 3.9142 | 7.2266 |
| MLP | 0.5 | 0.6221 | 0.6230 | 0.5304 | 14.5761 | 22.4399 |
| MLP | 0.6 | 0.6425 | 0.6265 | 0.5307 | 10.4953 | 18.1934 |
| MLP | 0.7 | 0.6405 | 0.5998 | 0.5045 | 6.8426 | 13.8761 |
| MLP | 0.8 | 0.5496 | 0.4554 | 0.3823 | 4.3453 | 8.1130 |

Both models reached their highest observed F1 at 0.6. Both still produced more than twice the reference fragment count. Raising the cutoff to 0.8 brought average counts closer but reduced spatial overlap and partition agreement. The radius rule retained the best ARI and IoU. Next, compare positive weights 1, 2 and 5 on matched cases with the same cutoff grid, and check whether reducing the penalty on missed breaks improves fragment count without losing partition quality. Keep test scores sealed.

## CUDA setup and smoke check (19 Dec 2026)

The original pilot used the CPU build of PyTorch 2.15.0 in `rift-train`. The separate local `.venv` uses Python 3.12.13, PyTorch 2.11.0+cu128 and NumPy 2.5.2 from locally cached packages. The laptop's NVIDIA driver 621.24 and system toolkit 13.2 were left unchanged. The environment is ignored by Git.

From Windows Command Prompt at the repo root, verify the local GPU environment with

```bat
.venv\Scripts\python.exe -m unittest discover -s scripts -v
.venv\Scripts\python.exe scripts\check_impact.py --device cuda
```

All 15 tests passed, including CPU/GPU prediction parity and finite CUDA gradients. Wall 0 fitted both masks exactly after 399 updates on the RTX 4050 Laptop GPU. Swapping the hits and hiding them both passed their expected checks. The run took 38 s including release verification. A separate two-shape smoke run trained all three models for 36 cases each, reloaded them, scored 600 validation cases and reproduced the 0.5 counts during the cutoff check. These checks establish device functionality only. No GPU speedup or full GPU validation score has been measured.

To repeat the full pilot on CUDA, run

```bat
.venv\Scripts\python.exe scripts\train_pilot.py --device cuda
.venv\Scripts\python.exe scripts\check_cutoffs.py --device cuda
```

GPU outputs go to `outputs/impact_check_cuda` and `outputs/phase2_pilot_cuda`. Omitting the device flag keeps the original CPU path. A CUDA request fails explicitly if the selected Python cannot use CUDA.

## GPU pilot validation (19 Dec 2026)

The RTX 4050 completed three passes using the live launcher from PR #26. Each model saw 21,600 sampled training cases and all 90,000 validation cases on 300 slabs. The dataset fingerprint, split, seed, case counts, optimizer settings and 0.5 cutoff matched the CPU pilot. No predictions were made on arches or beams. All nine checkpoints and the GPU summary are under `outputs/phase2_pilot_cuda/`.

| Run | Raw link F1 | Final link F1 | ARI | Volume IoU | Count MAE |
|---|---:|---:|---:|---:|---:|
| CPU GNN | 0.6050 | 0.6228 | 0.6216 | 0.5297 | 14.3168 |
| GPU GNN | 0.6089 | 0.6270 | 0.6247 | 0.5324 | 13.8134 |
| GPU MLP | 0.6083 | 0.6219 | 0.6226 | 0.5300 | 14.5388 |
| GPU B3 | 0.0000 | 0.0000 | 0.0677 | 0.0677 | 6.9199 |

The GPU run took 116.3 s overall, including 78.8 s for training and 35.5 s for validation. The earlier CPU pilot took 155.9 s overall. PyTorch versions differed and each setting ran once. These times describe the two runs only. The GNN's 0.0051 final F1 lead over the GPU MLP is small, and its count error remains well above the radius rule's 5.29.

## Full-data GPU runs 1 and 2 (19–20 Dec 2026)

The pilot visited 6% of the training pool. These two runs test whether more data, a wider network and a decaying learning rate change the picture. Both use `scripts/train_full.py` on Waleed's laptop (RTX 4050 Laptop GPU) in a separate conda environment, `rift-train-gpu`: Python 3.11.18, PyTorch 2.15.0+cu132, NumPy 2.4.6. This differs from the `.venv` above (PyTorch 2.11.0+cu128), so reruns there should give close but not identical numbers.

### What stays the same as the pilot

Split v2-family-v1 (train 1,200 walls, L-corners and pillars; validate on 300 slabs; arches and beams sealed), the `LinkModel` architecture and inputs (cell centroids, volume, adjacency, link area, hit point and requested strength; no hit normals or outcome fields), AdamW, learning rate 0.002 at the start, positive weight 5. The impact-blind model was left out: the pilot already showed its collapse.

### What changes

Every pass visits all 300 cases of all 1,200 training shapes (360,000 cases), in steps of 100 cases from one shape. Validation scores all 90,000 slab cases at cutoffs 0.5, 0.6 and 0.7.

| | Run 1 | Run 2 |
|---|---|---|
| Hidden width | 24 (MLP 4,433 and GNN 9,137 parameters) | 64 |
| Learning rate | constant | cosine decay to 0 over all steps |
| Seeds | 2026 | 2026, 2027, 2028 |
| Passes | 20, validated every 2 | 20, validated every 4 |
| Seconds per pass | MLP 21.6, GNN 29.4 | MLP 36.3, GNN 52.8 |
| Total time | 25 min 35 s | 1 h 41 min |

### Results on validation slabs, cutoff 0.5

Run 1 reports the best of ten validated passes by ARI (pass 18 for both models), so it is optimistic. Run 2 reports the last pass, with no choice made on validation, as the mean ± standard deviation over three seeds.

| Method | Final F1 | ARI | IoU | Count MAE | Mean pieces |
|---|---:|---:|---:|---:|---:|
| Radius B2 | 0.4831 | 0.6353 | 0.5466 | 5.2907 | — |
| Pilot GNN (6% of cases, 3 passes) | 0.6228 | 0.6216 | 0.5297 | 14.3168 | 22.16 |
| Run 1 MLP, pass 18 | 0.6535 | 0.6280 | 0.5286 | 8.0382 | 15.65 |
| Run 1 GNN, pass 18 | 0.6589 | 0.6399 | 0.5448 | 8.7081 | 16.35 |
| Run 2 MLP, pass 20 | 0.6424 ± 0.0040 | 0.6040 ± 0.0044 | 0.5071 ± 0.0042 | 5.6490 ± 0.1762 | 12.64 ± 0.29 |
| Run 2 GNN, pass 20 | 0.6385 ± 0.0043 | 0.6028 ± 0.0068 | 0.5033 ± 0.0068 | 5.2189 ± 0.4209 | 12.21 ± 0.57 |

The teacher averaged 7.92 pieces per case on these slabs. At cutoff 0.7 the run 2 GNN gave 7.86 ± 0.56 pieces, but ARI fell to 0.4954 ± 0.0202.

### What the runs show

- All training cases instead of 6% raised final F1 and cut the fragment count: the run 1 GNN made 16.4 pieces per case against 22.2 in the pilot.
- In run 1, validation swung between passes (GNN validation loss 0.2207 at pass 14, 0.3069 at pass 20) while training loss fell steadily. The GNN was ahead of the MLP at most validated passes, but by a margin of the same size as the swings.
- In run 2 the GNN and the MLP are tied: every difference is within one standard deviation over seeds. Run 1's GNN lead is therefore not confirmed.
- Run 2 brought the fragment-count error down to the radius rule's level (5.22 against 5.29) but gave lower ARI and IoU than the radius rule.
- **Both models overfit the training families.** In run 2, training loss fell to 0.178 (GNN) and 0.189 (MLP) by pass 20, while all six runs had their lowest validation loss at pass 4 or 8. The best validated ARI at 0.5 was 0.6116–0.6295, reached at pass 4–16, against 0.5944–0.6111 at pass 20. The wider network fits walls, L-corners and pillars better and transfers worse to slabs.
- A likely cause: both models receive absolute cell coordinates, which can encode family-specific positions that do not hold on an unseen family. A proposed run 3 removes them, keeping only features measured from the hit, and keeps the best validated pass by a rule fixed in advance.

One validation family and the shared slab cases limit these conclusions. No model was scored on the test families.

### Reproduce from the repo root

```bat
conda activate rift-train-gpu
python scripts\train_full.py
python scripts\train_full.py --width 64 --cosine --seeds 2026,2027,2028 --every 4 --out phase2_run2
```

Outputs, history and checkpoints go to `outputs/phase2_full` and `outputs/phase2_run2` (ignored by Git). Each run keeps the best validated pass by ARI and the last pass for every model and seed.

## Full-data GPU run 3: no absolute positions (21 Dec 2026)

Run 3 tests the likely cause of the overfitting seen in run 2. The new flag `--no-xyz` in `scripts/train_full.py` swaps `LinkModel` for a subclass, `NoXYZModel`. In this subclass the per-cell input drops the absolute centroid (x, y, z) and keeps 6 of the 9 values: relative cell volume, offset to the hit (3), distance to the hit and strength. The graph layers and the link head are unchanged. The head still sees link area, link length, the midpoint distance to the hit and strength, all measured relative to the shape or the hit. Centroids are still used to compute these relative quantities. D2 is unchanged: the model gets only hit location and strength, with no hit direction or hit normal. Without the flag the script behaves exactly as in runs 1 and 2. `rift_model.py` is untouched.

Everything else is as in run 2, except the network is width 24 again, the run is 12 passes long, and validation happens every 2 passes. The cosine learning-rate decay is kept, with seeds 2026, 2027 and 2028, on the same machine and environment. Each pass took MLP 20.5 s and GNN 28.9 s. Total time was 43 min 24 s.

### Results on validation slabs, cutoff 0.5

These are last-pass results (pass 12, with no choice made on validation), as the mean ± standard deviation over three seeds. The run 2 rows and the radius rule are repeated for comparison.

| Method | Final F1 | ARI | IoU | Count MAE | Mean pieces |
|---|---:|---:|---:|---:|---:|
| Radius B2 | 0.4831 | 0.6353 | 0.5466 | 5.2907 | — |
| Run 2 MLP, pass 20 | 0.6424 ± 0.0040 | 0.6040 ± 0.0044 | 0.5071 ± 0.0042 | 5.6490 ± 0.1762 | 12.64 ± 0.29 |
| Run 2 GNN, pass 20 | 0.6385 ± 0.0043 | 0.6028 ± 0.0068 | 0.5033 ± 0.0068 | 5.2189 ± 0.4209 | 12.21 ± 0.57 |
| Run 3 MLP, pass 12 | 0.6312 ± 0.0004 | 0.5924 ± 0.0012 | 0.4907 ± 0.0010 | 6.7838 ± 0.1185 | 13.87 ± 0.15 |
| Run 3 GNN, pass 12 | 0.6474 ± 0.0010 | 0.6200 ± 0.0022 | 0.5246 ± 0.0023 | 7.1491 ± 0.2999 | 14.31 ± 0.38 |

At cutoff 0.7 the run 3 GNN gave 7.53 ± 0.27 pieces, close to the teacher's 7.92, but ARI fell to 0.4845 ± 0.0068. The MLP gave 7.53 ± 0.09 pieces with ARI 0.4522 ± 0.0038.

### What run 3 shows

- **The GNN now leads the MLP**, by 0.016 in F1, 0.028 in ARI and 0.034 in IoU. Each margin is more than 10 times the seed-to-seed standard deviation. Removing absolute positions raised the GNN's scores over run 2 and lowered the MLP's. This fits the idea that the MLP was using absolute position as a stand-in for context, while the GNN can get context from neighbouring cells through its graph layers.
- **Less overfitting.** Final training loss stayed higher (GNN 0.200 against 0.178 in run 2). Two of the three GNN seeds had their lowest validation loss at the last pass (0.2269 and 0.2290); the third had it at pass 8 (0.2197, against 0.2277 at pass 12). The run 2 decline from the best validated pass to the last did not recur for the GNN. The MLP still swung between passes (validation loss 0.229–0.289).
- **The GNN's last-pass F1, ARI and IoU are the best of any run so far that involves no choice made on validation.** They are below the single-seed best pass of run 1 (F1 0.6589, ARI 0.6399), which was chosen on validation.
- **The models still produce too many pieces**, 14.3 per case against the teacher's 7.92. The radius rule still has higher ARI (0.6353) and IoU (0.5466). The models find crack boundaries far better (F1 0.647 against 0.483) but split objects into extra small pieces, and ARI and IoU penalise that. The positive weight of 5 pushes the model towards predicting breaks, so the planned loss-weight test (1, 2, 5) is the natural next step, on top of the run 3 inputs.

One validation family and the shared slab cases limit these conclusions. No model was scored on the test families.

### Reproduce from the repo root

```bat
conda activate rift-train-gpu
set PYTHONIOENCODING=utf-8
python scripts\train_full.py --no-xyz --cosine --seeds 2026,2027,2028 --epochs 12 --every 2 --out phase2_run3
```

Outputs go to `outputs/phase2_run3` (ignored by Git). Checkpoints record `no_xyz: true`. `--max-shapes N` limits training and validation to N shapes for a quick test of the code.

## Overnight GPU queue: attention, a two-step decoder and hidden-family tests (24 Dec 2026)

Built on run 3. The queue ran on TKR's laptop (RTX 4050 Laptop GPU, `.venv`, PyTorch 2.11.0+cu128) with `scripts/night_train.py`. Split v2-family-v1 is unchanged. **Arches and beams stay sealed: no model was scored on them.** The GPU scorer reproduces the radius rule's recorded slab scores exactly (ARI 0.6353, F1 0.4831) and matches `fracture_metrics.py` in the tests.

### What changed in the model

- **Mixed steps.** Each step holds 16 shapes from different families with 25 hits each, instead of 100 hits on one shape.
- **Rule input (`rule`).** Each cell is told where the radius rule would rank it: the share of volume nearer the hit, divided by the strength. This is known before any prediction.
- **No direction (`direction: none`).** The offset vector is dropped. Only distances remain, so turning an object cannot change the answer.
- **Body head (`body`).** A second output per cell: is it knocked loose?
- **Exposure (`geo`) and object summary (`pool`).** How much of a cell's surface touches neighbours, and a volume-weighted average over all cells after every layer.
- **Attention (`attention`).** After every graph layer, each cell also looks at all other cells, with a learned penalty on distance. Still only matrix multiplies (D4). 22,370 parameters.

### Which change helped (slabs, cutoffs body 0.4 and link 0.5, last pass)

These use one fixed cutoff pair from the queue's own report, to compare models with each other. The first two rows have no body head and use link 0.5 alone.

| Model | ARI | IoU | F1 |
|---|---:|---:|---:|
| Run 3 inputs, mixed steps (a01) | 0.6316 | 0.5377 | 0.6519 |
| + rule input, no direction (b05) | 0.6679 | 0.5771 | 0.6780 |
| + body head (b06) | 0.6746 | 0.5819 | 0.6751 |
| + exposure + object summary (b08), mean of 3 seeds | 0.6891 | 0.6010 | 0.6810 |
| b08 without the rule input (c04) | 0.6879 | 0.5996 | 0.6807 |
| b08 without exposure (c03) | 0.6729 | 0.5811 | 0.6775 |
| b08 + attention (b10), mean of 2 seeds | **0.7118** | **0.6268** | **0.6980** |

Seeds barely matter: b08 gave ARI 0.6888, 0.6892 and 0.6894, attention gave 0.7118 twice.

The exposure feature earns its place (0.016 ARI). The rule input does not: removing it from b08 costs 0.001 ARI, so RIFT is not copying the radius rule. It can probably be dropped, which would be a cleaner claim. This was not retested with attention.

### Two-step decoder

Old: cut every link above a cutoff, then take connected pieces. One false break makes a splinter, and one missed break glues two pieces together.

New (`scripts/night_score.py`): first draw the hole (cells cut off from the main body), then join the loose cells by the strongest average bond until no bond beats a limit. The cutoffs were chosen on training families hidden from the model, never on slabs: outline from links at 0.25, join limit 0.25.

### Main result: 300 slabs, 90,000 hits, decoder fixed beforehand

| Method | ARI | IoU | F1 | Count MAE | Mean pieces |
|---|---:|---:|---:|---:|---:|
| Radius rule (B2) | 0.6353 | 0.5466 | 0.4831 | 5.2907 | 3.01 |
| Radius rule tuned on training families | 0.6378 | 0.5422 | 0.5316 | 4.8917 | 3.68 |
| Attention, seed 2026 | **0.7004** | **0.6153** | **0.6946** | 4.8768 | 12.11 |
| Attention, seed 2027 | 0.6976 | 0.6128 | 0.6943 | 4.9793 | 12.21 |

95% intervals of attention (seed 2026) minus B2, resampling whole shapes: ARI +0.062 to +0.069, IoU +0.065 to +0.073, F1 +0.209 to +0.214. The count error beats B2 but only **ties the tuned rule**, so do not claim it as a win.

### Harder test: hide a training family

A slab is close to a wall lying down, so slabs alone are a gentle test. Each row trains on the other three training families and scores the hidden one (every third shape). The decoder cutoffs were chosen on every tenth shape of these same families, averaged over all four, so these rows are slightly less independent than the slab result.

| Hidden family | Radius rule ARI | Attention ARI | Radius rule F1 | Attention F1 |
|---|---:|---:|---:|---:|
| Wall | 0.5717 | **0.6462** | 0.4345 | **0.6276** |
| L-corner | 0.6491 | **0.6980** | 0.4813 | **0.6813** |
| Square pillar | 0.3434 | **0.5876** | 0.3228 | **0.5053** |
| Round pillar | 0.3363 | **0.5721** | 0.3190 | **0.5541** |

With walls hidden (trained on pillars and L-corners only), attention still beats B2 on slabs: ARI 0.6831 against 0.6353, F1 0.6840 against 0.4831. On hidden walls its count error is clearly worse than the rule's (6.19 against 3.63).

### What did not work

- **Spring model of the cell graph (`elastic`).** Training loss improved (0.1820 against 0.1865), slabs did not (ARI 0.6660 against 0.6685; 400 training shapes, 6 passes, CPU).
- **Scale-free sizes (`relative`).** Slightly worse on hidden walls (ARI 0.6397 against 0.6468) and on slabs (0.6664 against 0.6698). Small CPU runs scored on every fifth shape.
- **Grouping loss on all cell pairs (`pair`).** ARI 0.6906 against 0.6891 for b08. Too small to justify 1.8 times the training time.
- **Random turns of the object (`direction: aug`).** Alone it changed little: ARI 0.6357 against 0.6316.
- **Long training of the graph model.** With walls hidden, 12 passes gave slab ARI 0.589 and 2 passes gave 0.664 (body 0.4, link 0.5). It learns the training families too well. Attention at 4 passes did not show this drop.

### Is the limit the data or the network?

Diagnosis only, model discarded: b08 trained on 200 slabs and scored on the other 100 reached ARI 0.688. Never having seen a slab, it reaches 0.689 on all 300. Moving to a new family was not what held b08 back.

### Limits

- Slabs were looked at many times while comparing models. Only the sealed families can give a clean final number.
- RIFT still makes too many small pieces: 12.1 per slab hit against the teacher's 7.9.
- All scores compare to one teacher run per shape. The teacher itself agrees with a re-meshed copy of the same wall at only about 0.65–0.68 ARI (Day 6f), so scores near 1 are not expected.
- Speed outside Unity, one CPU thread: features 0.5 ms, network 4.6 ms, grouping 0.2 ms per hit. Unity timing is still open.
- `night_train.py` prints its own progress and does not feed the dashboard yet.

### Reproduce

```bat
Run_RIFT_Night.cmd
python scripts\night_score.py choose outputs\night\h_wall_att outputs\night\h_lcorner_att outputs\night\h_psquare_att outputs\night\h_pround_att --every 10 --out choose_att
python scripts\night_score.py score outputs\night\b10_attention --outline link --cut .25 --join .25
python scripts\tuned_rule.py
```

The queue file `outputs/night/jobs.jsonl` lists every model and its settings. Each finished model keeps them in `result.json`.

## Second overnight queue: model size, the teacher's own noise, and a viewer (26 Dec 2026)

Same laptop, environment and split as the 24 Dec queue. **Arches and beams stay sealed.** Code: `scripts/big_model.py`, `scripts/night_train.py`, `scripts/final_score.py`, `scripts/night_cpu.py`. The models of 24 Dec need the code at commit `53ed4d8`.

### Changes to the model and the decoder

- **Any size.** Width, depth, heads and hidden neurons are settings. Attention looks at distance in cell widths and at which cells touch.
- **The teacher's formula as an input** (`scripts/impact_physics.py`). fracture-modes turns a push into a jump at every crack with one smoothing solve. The same solve runs on the 256 cells, and its result is given to the network. Without any training this formula alone reaches ARI 0.633 on slabs, about the same as the radius rule. This also corrects the 24 Dec entry: its spring input was a different formula at the wrong scale.
- **Join limit -0.25 instead of 0.25**, chosen on training families hidden from the model (`final_score.py choose`). There the teacher makes 5.7 pieces, RIFT 7.8 at the old limit and 5.2 at the new one.
- **Split for speed.** The part of the network that depends only on the object runs once per object, the rest once per hit.

### Size: 300 slabs, 90,000 hits, final decoder

| Method | Parameters | ARI | IoU | F1 | Count MAE | Mean pieces | CPU, 1 thread (ms per hit) | GPU (ms per hit) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Radius rule (B2) | 0 | 0.6353 | 0.5466 | 0.4831 | 5.29 | 3.0 | | |
| Alone | 9,798 | 0.7005 | 0.6166 | 0.6690 | 2.80 | 8.4 | 3.5 | 3.2 |
| Taught by the 1.8M model | 9,798 | 0.7026 | 0.6185 | 0.6724 | 2.98 | 8.9 | 4.3 | 5.6 |
| Alone | 28,042 | 0.7022 | 0.6177 | 0.6736 | 2.88 | 8.8 | 12.2 | 6.6 |
| **Taught by the 1.8M model** | **28,042** | **0.7038** | **0.6196** | **0.6745** | **2.92** | **8.9** | **8.6** | **4.0** |
| Alone | 127,586 | 0.7057 | 0.6220 | 0.6768 | 2.93 | 9.0 | 15.1 | 6.0 |
| 1.8M cut to 3 of 6 layers and a quarter of the hidden neurons | 571,202 | 0.7041 | 0.6198 | 0.6787 | 2.93 | 9.1 | 28.9 | 8.4 |
| Alone | 1,769,330 | 0.7062 | 0.6220 | 0.6792 | 2.97 | 9.1 | 55.2 | 8.0 |

A 4.9M model got 70 minutes and only 2.6 passes. With the training script's own cutoffs it scores ARI 0.7101, below the 1.8M model (0.7144) and the 128k one (0.7115). It needs 96 ms per hit on one CPU thread.

The teacher makes 7.9 pieces on average. All models beat the radius rule on every metric; the lowest 95% interval for ARI is +0.062 to +0.069 (whole shapes resampled). Network time only, on a laptop that was also running three teacher simulations, so times vary by a few ms.

- **Size is not the limit.** 180 times more parameters add 0.006 ARI.
- **Teaching a small model with a big one helps a little** (+0.002 ARI). The first scores with fixed cutoffs suggested more (+0.005).
- **The GPU does not help small models.** Moving one hit to the GPU and back costs as much as the network. It pays off above about 1M parameters.

### More shapes

Trained on 300 shapes instead of 1,200, for the same number of steps, the 28k model scores ARI 0.7010 instead of 0.7022. More shapes of the same kinds would not help.

### Hidden training families (cutoffs of the training script)

| Hidden family | Model | ARI on it | ARI on slabs |
|---|---|---:|---:|
| Wall | 28k without the formula | 0.6575 | 0.6897 |
| Wall | 28k | 0.6672 | 0.6937 |
| Wall | 128k | 0.6691 | 0.7002 |
| Round pillar | 28k | 0.5844 | 0.7104 |

The formula helps most on a family the model never saw (+0.010 on walls, one seed).

### The ceiling: how well can this teacher be predicted?

`scripts/night_cpu.py` covers a shape's surface with other triangles, runs the teacher again and labels the same cells with the same hits. With the original triangles it reproduces the stored labels exactly. 16 slabs, 4 extra runs each, three runs left out in turn:

| Prediction | ARI | IoU | F1 | Count MAE |
|---|---:|---:|---:|---:|
| Another teacher run | 0.6487 | 0.5588 | 0.6132 | 2.71 |
| Average of 2 teacher runs | 0.6765 | 0.5896 | 0.6672 | 5.20 |
| Average of 4 teacher runs | 0.7023 | 0.6169 | 0.6796 | 4.02 |
| **RIFT 128k** | **0.7109** | **0.6274** | **0.6779** | **2.92** |
| Radius rule | 0.6350 | 0.5471 | 0.4801 | 5.31 |

Scored against the average of all five runs, **RIFT gets ARI 0.8054 and F1 0.7698, the radius rule 0.7049 and 0.5261.** RIFT has learned the typical break. What it misses is mostly the part of a teacher run that depends on the triangles, which no network can know from the shape.

### A steadier teacher: more modes

The dataset uses 20 fracture modes and d=1 (decision D1). D1 compared that only with 40 modes at d=3. Here everything stays the same except the number of modes, and each teacher runs twice on different triangles (`scripts/mode_pilot.py compare`).

| Family (shapes) | F1, 20 modes with itself | F1, 40 modes with itself | ARI, 20 modes | ARI, 40 modes |
|---|---:|---:|---:|---:|
| Slab (8) | 0.604 | **0.737** | 0.649 | **0.706** |
| Wall (3) | 0.588 | **0.717** | 0.656 | **0.693** |
| L-corner (3) | 0.588 | **0.711** | 0.620 | **0.677** |
| Square pillar (3) | 0.451 | **0.635** | 0.636 | **0.653** |
| Round pillar (3) | 0.415 | **0.651** | 0.502 | **0.591** |

- 80 modes on slabs: ARI 0.728, F1 0.790. A much smaller step for far more time.
- Twice the cage instead (10,000 faces, 20 modes) changes nothing: ARI 0.653, F1 0.597.
- 40 modes make more pieces (slabs 11.5 against 7.4) and took about 1.8 times as long. At the measured 44 s per shape for dataset v2, 1,000 shapes would take roughly 22 hours per laptop.
- **The radius rule gains too.** The holes get rounder: against 40 modes it scores ARI 0.684 on slabs instead of 0.622. RIFT as trained today only ties it on walls (0.690 against 0.688) and loses on round pillars (0.383 against 0.548).

So does RIFT keep its lead when it learns from 40 modes? Small pilot: the 28k model fine-tuned for 5 passes on 37 label sets of 25 training shapes, scored on the 8 slabs relabelled with 40 modes. The control uses the same shapes and steps with the old labels.

| Scored against 40 modes | ARI | IoU | F1 | Count MAE |
|---|---:|---:|---:|---:|
| Radius rule | 0.6835 | 0.5928 | 0.5154 | 8.71 |
| RIFT 28k as it is | 0.7469 | 0.6650 | 0.7279 | 4.32 |
| Control: 20-mode labels | 0.7472 | 0.6660 | 0.7255 | 4.54 |
| **40-mode labels, 25 shapes** | **0.7543** | **0.6653** | **0.7889** | **3.73** |
| 40-mode labels, 40 shapes (52 label sets) | 0.7555 | 0.6669 | 0.7903 | 3.75 |

**Proposal for the team, not decided:** make dataset v3 with 40 modes, d=1. The pilot covers 8 slabs and one seed. Before the full run, relabel about 200 training and slab shapes, pillars included, train on them, and check that the lead over the radius rule holds on every family.

### Shipping a model

`Ship_Model.cmd` turns a `model.pt` into a `.rift` file for the browser viewer and, if the `RIFT-K1` project is beside the repo, into two ONNX files for the Unity demo. The JavaScript and C# versions match Python: the radius rule and the network's pieces are identical for a model without the formula. With it, the viewer rebuilds the cell shapes from 64 sample points, and its pieces agree with Python at ARI 0.95. **The Unity demo has still not been run inside Unity.**

### Limits

- Slabs have now been looked at very often. The sealed families stay the only clean final test.
- One seed per model. Differences below about 0.003 ARI mean nothing.
- The mode comparison uses few shapes.
- Later hits on a damaged object are shown in the viewer, but neither trained nor scored.

### Reproduce

```bat
Run_RIFT_Night.cmd
python scripts\final_score.py choose h_wall_physics h_pround_physics --every 10
python scripts\final_score.py models p2_128k d_28k_from_1m8
python scripts\final_score.py ceiling p2_128k
```

`scripts\night_cpu.py` runs in `rift-teacher`. The queue is `outputs/night/jobs.jsonl`; every `result.json` keeps its settings.
