# CLAUDE.md — project rules for RIFT

Claude Code reads this file at the start of every session. Follow it.

## What this project is

RIFT: Real-Time Inference of Fracture Topology. Final Year Project at UMT, Lahore.

A graph neural network predicts how a game object breaks on impact. The object is pre-cut into Voronoi cells. Each cell is a node; touching cells are linked. Given the impact point and strength, the network classifies each link as hold or break. Connected cells form fragments.

Training labels come from the teacher, **fracture-modes** (Sellán et al., 2022), which is slow and runs offline only.

## Current phase

**19 Dec 2026.** The merged v2 audit and first validation runs of B1 and B2 are complete. See [the data log](docs/data-log.md#v2-audit-and-validation-baselines-19-dec-2026) for the family split, controls, and next model check. Test scores for arches and beams remain sealed.

**Phase 1: data (from 7 Nov 2026).** The week-1 kill test ended with GO (`docs/kill-test-log.md`). Day 6f is done (D5 accepted 22 Nov). The shape generator (`scripts/make_shapes.py`) and the dataset generator (`scripts/make_dataset.py`) are built (v1). The 20-shape pilot and the strength audit are done (`docs/data-log.md`): the median strength rule fails on shapes that break in big chunks, and the mean rule fixes it (D3 amendment, accepted 22 Nov). Two shapes at once give 1.46 times as many shapes per hour. Dataset v2 (mean rule, mass push) is implemented, with pause, stop, backups and automatic restart (`docs/run-dataset.md`). Dataset v2 was generated on both laptops with four workers each (TKR IDs 0–999, Waleed 1000–1999). The merged dataset has **2,000 samples**, including the original wall #1144 recovered after the teacher's singular mode solve (`docs/data-log.md`).

Phase 2 training is open on a feature branch. Keep v2-family-v1 fixed and use rift-train. The [Phase 2 pilot](docs/data-log.md#phase-2-training-pilot-19-dec-2026) uses the same cases for three models. Leave Unity integration and Breaking Bad pretraining for later.

Plan B (decided): if fracture-modes does not run natively on Windows by the end of Day 3, use WSL for the teacher environment only.

## Environment

- Native Windows. No WSL unless Plan B is triggered.
- Repo on TKR's laptop: `C:\Users\taimo\Documents\work\RIFT\rift-fracture` (not synced by OneDrive).
- Shells:
  - VS Code terminal is **cmd**.
  - Conda is not on PATH. Conda commands work in **Miniforge Prompt** only.
  - Claude Code's shell (Git Bash) runs env commands without activating:
    `~/miniforge3/Scripts/conda.exe run -n rift-teacher --no-capture-output python <script>`
- Two environments, never mixed:
  - `rift-teacher`: conda, Python 3.9, fracture-modes and its dependencies. Data generation only.
  - `rift-train`: conda, Python 3.11. Today: torch 2.15.0 (CPU build), onnx 1.23.2, onnxscript 0.7.2. The dense training pilot uses plain PyTorch.
  - The two stages communicate only through files on disk.

### rift-teacher install

- Follow `docs/setup-windows.md` exactly. Do NOT use fracture-modes' own `requirements.txt` (unpinned, and missing `tqdm`).
- Conda owns: python, numpy, scipy, scikit-sparse, mosek. Pip installs the rest and must never upgrade numpy or scipy.
- Pinned versions. Do not change any of these without re-running `scripts/check_env.py`:
  - python 3.9, numpy <2, scikit-sparse 0.4.16 (conda-forge), mosek 11.2 (mosek channel)
  - libigl 2.4.1, gpytoolbox 0.0.1, polyscope 2.5.0, tetgen 0.6.4, scikit-image 0.24.0 (pip)
  - rich 14.3.4 with markdown-it-py 3.0.0, mdurl 0.1.2, pygments 2.21.0 (pip; terminal output only, optional)
  - Reasons are in `docs/setup-windows.md`. Newer libigl and polyscope break fracture-modes.
- `python scripts/check_env.py` must report all checks passed before any data generation.

### fracture-modes

- Lives in `third_party/fracture-modes` (gitignored). Pinned commit: `bdf5051` (recorded in `README.md` and `scripts/check_env.py`).
- Run their scripts from inside `third_party/fracture-modes`: they load data by relative path, and their `scripts/context.py` sets the import path.
- Our own code imports it by adding `third_party/fracture-modes` to `sys.path`.
- **Never copy its code into this repo** (academic, non-commercial licence).
- The MOSEK licence file lives at `%USERPROFILE%\mosek\mosek.lic`. Never copy it into the repo. It expires after 365 days.

## Teacher settings (decisions D1–D4 accepted 7 Nov, D5 and the D3 amendment 22 Nov; see `docs/decisions.md`)

- Option B (D1): cage 5,000 faces, 20 modes, d=1, cage grid 256, tetgen minratio 1.5, `display_mesh=False`. About 111 s per shape on a realistic 14,000-triangle mesh (Day 6e).
- 256 Voronoi cells per shape. Labels and fragment metrics are defined at cell resolution.
- The break threshold is not a constant: calibrate a band per shape. It acts as impact strength.
- Strength rule (D3, amended 8 Nov): set each shape's threshold so the average (mean) calibration hit breaks off a fixed share of its volume (`teacher.target_damage_threshold(..., stat="mean")`). Hit strengths range over 2–12%. The median rule (dataset v1) collapsed strength levels on shapes that break in big chunks (strength audit). The Day 4 "most different outcomes" rule gave very different strengths on near-identical shapes (Day 6c).
- Build the teacher with `build_teacher(..., display_mesh=False)` when only labels are needed: identical labels, homework 278 → 111 s on a 14,000-triangle wall (Day 6e).
- Always build the teacher through `teacher.build_teacher`: it fixes the mode solver's starting vector, without which a shape's teacher depends on the shapes built before it in the same process (Day 6e).
- Known limits: teacher labels depend on the triangle layout (same shape, different triangles: ARI about 0.6 with the corners push, 0.65–0.68 with the mass push; Day 6d, 6f), and a hit's strength depends on how many tet corners lie within 0.05 of it (Day 6c). Never compare RIFT to a single teacher run without stating this ceiling.
- Hit push (D5, accepted 22 Nov): `push="mass"` weights the push by material, the formula in fracture-modes' own comments; `push="corners"` is fracture-modes as its code runs. Mass agrees better across triangulations (ARI 0.65–0.68 vs 0.58–0.60, Day 6f). The dataset uses mass; always record which push was used.
- Samples (dataset v2, `make_dataset.py`; v1 differed only in the median strength rule): 256 cells on voxels 0.0075 apart in the unit box, a fixed size (Day 5's `voxelize` sizes voxels from the bounding box, which gave an L-corner 183 voxels). Every cell is one connected piece. Each hit is labelled at strengths 2, 4, 6, 8, 10 and 12% (D3). A cell's fragment = the group of cells still joined by unbroken links, so cell and link labels always agree. The generator uses the mass push by default (D5). Every dataset version has its own folder (`data/rift-arch/samples_v2/`), and the generator refuses to write into a folder holding samples made with other settings: test runs (another push, cage or mode count) need `--samples-dir`.
- Always use fracture-modes' default projection. `project_on_modes` shatters the wall far from the hit (Day 6b).
- The teacher's breaks do not depend on impact direction (Day 6b, paper Sec. 6). Never claim direction-dependent fracture; RIFT uses impact location and strength (D2).
- Known teacher failure: fracture-modes' zero-shift eigensolve can encounter an exact zero pivot in the cotangent Laplacian. The wrapper retries that specific error at `sigma=-1e-8` and records the shift in the sample metadata when used. This recovered the original wall #1144 with the existing v2 label settings. See the recovery recipe in `docs/data-log.md`.
- Network layers (D4): matrix multiplies on a dense adjacency matrix (at most 256 × 256), run on Sentis' CPU backend. Never scatter operations: they are silently wrong on Sentis' GPU backends.

## Rules

- Never commit `data/`, `outputs/`, checkpoints, model files or licence files.
- Every generated shape gets an integer ID and a random seed. Every output file is named by its ID.
- Generation scripts save each shape's output as soon as it finishes and skip IDs already done, so a crash costs one shape.
- Scripts that run work in parallel must use the `if __name__ == "__main__":` guard (Windows starts new processes from scratch).
- Record every timing and measurement: week 1 in `docs/kill-test-log.md`, phase 1 onwards in `docs/data-log.md`.
- Shapes come only from `scripts/make_shapes.py`. Any change that alters a shape must bump its `GENERATOR_VERSION`, so old and new shapes never mix.
- Ask before installing new packages or changing an environment file. Pin versions once something works.
- Keep changes small and comment anything non-obvious. The team must be able to explain every line in the viva.
- In writing, say "matches a physics-based reference", never "real fracture".
- **Dataset quality beats generation speed.** Never lower teacher settings (cage grid size, cage faces, number of modes) or skip quality checks to save time, unless the Day 4/5 checks show quality holds.
- Every label setting must be checked for variety: if every hit gives the same outcome, the labels are useless (Day 3 red flag).
- Every new long-running script wraps its work in `ui.Run` (steps, `run.track` for loops, `run.table` for results, `run.log_markdown` for the log table), so progress shows in the terminal and on the dashboard. Never print raw Markdown tables to the terminal.

## Scripts

Run from the repo root. Use `rift-teacher` for data generation and `rift-train` for the audit, baselines and model. Outputs go to `outputs/` (gitignored).

- `scripts/audit_v2.py` and `scripts/validate_rules.py`: verify the release, create the family split and reproduce the validation baselines.
- `scripts/check_impact.py`: fit two training impacts and check the effect of swapping them.
- `scripts/train_pilot.py`: train the independent link, blind graph and impact-aware graph models, then score the saved models on validation slabs. Use `--evaluate` for evaluation only.
- `scripts/train_full.py` (**rift-train-gpu**, CUDA only): train the MLP and GNN on every training case for many passes, validate on slabs every few passes, keep the best and last pass. `--width`, `--cosine`, `--seeds`, `--no-xyz` (drop absolute cell positions), `--out` (runs 1–3 in `docs/data-log.md`).

- `scripts/night_train.py`, `scripts/big_model.py` and `scripts/impact_physics.py` (CUDA `.venv`; start with `Run_RIFT_Night.cmd`): train a queue of models of any size from `outputs/night/jobs.jsonl`. A job holds settings only (`big_model.DEFAULTS`): size, time budget, hidden family, share of the shapes, a big model to learn from, or a trained model to cut down. `scripts/night_model.py` holds the GPU scorer; `scripts/test_night.py` checks both.
- `scripts/final_score.py`: `choose` picks the decoder's join limit on hidden training families, `models` scores all 300 slabs with intervals, `ceiling` compares with repeated teacher runs. `scripts/night_score.py` holds the two-step decoder, `scripts/tuned_rule.py` the tuned radius rule.
- `scripts/night_cpu.py` (**rift-teacher**): runs the teacher again on other triangles, or with more modes, and labels the same cells and hits (`outputs/night/teacher_twice/`).
- `scripts/cell_meshes.py`, `scripts/compare_breaks.py`, `scripts/render_breaks.py`, `scripts/caption_breaks.py`: exact piece meshes, typical hits, Blender pictures, captions. They need `manifold3d` and `bpy`, which are in no team environment yet.
- `Ship_Model.cmd` / `scripts/ship_model.py`: turn a `model.pt` into a `.rift` file for the browser viewer (`viewer/`, opened from `outputs/viewer/index.html`) and into ONNX files for `unity/RiftDemo`. The decoder's settings live in `ship_model.DECODE`. `scripts/viewer_objects.py` and `scripts/export_unity.py` pack the objects, `scripts/check_viewer.py` and `scripts/check_unity_core.py` compare the JavaScript and C# with Python, `scripts/film_viewer.py` films the viewer.

- `scripts/check_env.py`: checks the environment can run fracture-modes (must pass 20/20).
- `scripts/make_wall.py`: the Day 3 test shape (wall with a window).
- `scripts/make_shapes.py`: the RIFT-Arch base shapes (walls, L-corners, arches, slabs, beams, square and round pillars). One OBJ per ID in `data/rift-arch/shapes/`, one line per ID in `data/rift-arch/shapes.jsonl`, previews in `outputs/shapes/`. The ID alone decides the shape; IDs already made are skipped.
- `scripts/make_dataset.py`: the RIFT-Arch training samples. For each shape: teacher homework, strength calibration, 50 hits labelled at 6 strengths on 256 cells. One `.npz` and one `.json` per ID in `data/rift-arch/samples_v2/`, pictures in `outputs/dataset/`. Each shape runs in its own process with a time limit; IDs already done are skipped (a finished `.npz` must still match its checksum); an interrupted shape leaves no record and is made again; `--every 2 --offset 0|1` splits IDs between the laptops; `--backup-dir` copies every finished sample. Watches PAUSE and STOP files in the samples folder, keeps Windows from idle-sleeping, and stops after 5 failures in a row. How to run it: `docs/run-dataset.md`.
- `scripts/compare_shapes.py`: compares two laptops' `shapes.jsonl` checksums; must say IDENTICAL before splitting a run between them.
- `scripts/dataset_control.py`: `pause`, `resume`, `stop` or `status` for a running `make_dataset.py`, from another window.
- `scripts/run_dataset.bat`: starts `make_dataset.py` (default: IDs 0–1999, 4 at once; `tkr|waleed [HH:MM]` for one laptop's half (blocks of 20 IDs), any `make_dataset.py` options instead, e.g. `--ids 0-999 --workers 4 --until 07:30` as used for dataset v2, ending at that clock time via `--until`), activating `rift-teacher` itself, and restarts it after a crash; a shortcut in the Startup folder continues the run after a reboot.
- `scripts/strength_audit.py`: dataset pilot follow-up. Rebuilds the teacher for chosen shapes exactly as `make_dataset.py` does and compares the median and mean strength rules on the same hits; also measures false breaks (cell labels showing part of the main body as broken off).
- `scripts/time_fracture.py`: Day 3 timing across cage sizes and mode dimensions.
- `scripts/sweep_threshold.py`: Day 4 break-threshold sweep; writes `outputs/day4/chosen.json`.
- `scripts/cell_graph.py`: Day 5 Voronoi cells, links and break labels from teacher results.
- `scripts/direction_check.py`: Day 6b check of whether impact direction changes the break, for both fracture-modes projections.
- `scripts/second_hit.py`: Day 6c test of whether a second hit on a damaged wall can reuse the intact wall's homework or needs it redone (includes a no-crater control).
- `scripts/repeat_check.py`: Day 6d check of how much the teacher's break depends on the mesh (same file twice, finer triangles, rounded rebuild), and of a target-damage threshold rule.
- `scripts/push_check.py`: Day 6f comparison of fracture-modes' push (every corner equal) with a mass-weighted push, on three versions of the same wall.
- `scripts/label_only_check.py`: Day 6e check that labels are identical when the teacher skips the display-mesh step (`build_teacher(..., display_mesh=False)`), and how much time that saves.
- `scripts/teacher.py`: shared helpers for the scripts above (not run directly).
- `scripts/ui.py`: readable terminal output for every long script: steps with timers, progress bars with time left, aligned tables, and the log table saved as `<out_dir>/log_table.md` (not run directly).
- `scripts/dashboard.py`: builds `outputs/dashboard.html`, a local page with the run in progress and every results folder. Scripts using `ui.Run` keep it updated; `python scripts/dashboard.py --open` rebuilds and opens it.
- `scripts/export_sentis_test.py` (**rift-train**): exports the two Sentis test models (dense vs scatter graph layer) to `outputs/sentis_test/`.
- `unity/SentisTest/SentisSmokeTest.cs`: Unity script that runs those models on every Sentis backend. Copy it into a separate Unity test project; the real Unity project is not in the repo yet.

## Git and commits

- One branch per task, merged through a pull request. Never push to `main` directly.
- Merge pull requests with **Rebase and merge**, never Squash and merge (squashing collapses the commit history).
- Commit after each logical step: one change you can describe in one line. Never batch a whole session into one commit.
- Commit messages: verb + what changed, e.g. `Add cage-size timing script`.
- Push at the end of every session.
- Line endings are LF everywhere (enforced by `.gitattributes`).
