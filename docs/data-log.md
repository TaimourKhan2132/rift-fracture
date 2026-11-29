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
