<div align="center">

<img src="docs/assets/rift-hero.svg" width="100%" alt="RIFT: Real-Time Inference of Fracture Topology. The title shatters from a hit and reassembles, and links in a cell graph flash as they break.">

<img src="https://img.shields.io/badge/STATUS-phase%202%20training-141418?style=for-the-badge&labelColor=c8ff2e" alt="Status: phase 2 training">
<img src="https://img.shields.io/badge/PyTorch-141418?style=for-the-badge&logo=pytorch&logoColor=c8ff2e" alt="PyTorch">
<img src="https://img.shields.io/badge/CUDA-141418?style=for-the-badge&logo=nvidia&logoColor=c8ff2e" alt="CUDA">
<img src="https://img.shields.io/badge/Unity%20Sentis-141418?style=for-the-badge&logo=unity&logoColor=c8ff2e" alt="Unity Sentis">
<img src="https://img.shields.io/badge/fracture--modes%20%40%20bdf5051-141418?style=for-the-badge" alt="fracture-modes at commit bdf5051">

**A graph neural network that decides, at the moment of impact, how a game object breaks.**

Final Year Project · BS Data Science · University of Management and Technology (UMT), Lahore<br>
Supervisor: Daniyal Adeeb · Team: Taimour Khan, Waleed Nadeem

</div>

<br>

The network reads a pre-cut object (Voronoi cells) plus where it is hit and how hard, then predicts for each link between neighbouring cells whether it holds or breaks. Cells still linked form one fragment.

The goal: breaks close to a physics-based reference, at roughly the cost of today's pre-broken tricks, on shapes the game has never seen.

## `01` &nbsp;How it works

<img src="docs/assets/how-it-works.svg" width="100%" alt="Animated illustration: an object pre-cut into cells and linked into a graph, a hit, each link marked hold or break, and the broken pieces flying off. Illustration only, not model output.">

<img src="docs/assets/pipeline.svg" width="100%" alt="Pipeline: shape, 256 Voronoi cells, cell graph, graph network with attention, two-step decoder, fragments. Hit point and strength feed the network. fracture-modes provides the training labels offline.">

1. **Teacher labels (offline, slow).** [fracture-modes](https://github.com/sgsellan/fracture-modes) (Sellán et al., ACM TOG 2022) breaks each shape for 50 hits at six strengths, after about 111 s of precomputation per shape. Decisions D1–D5 in [`docs/decisions.md`](docs/decisions.md) fix its settings.
2. **Cell graph.** Each shape is cut into 256 Voronoi cells. Cells are nodes, touching cells are linked, and each link gets a hold or break label from the teacher.
3. **Network (fast).** Graph layers written as dense matrix multiplies (decision D4, so they run correctly on Unity Sentis' CPU backend), plus attention between all cells with a learned distance penalty. Inputs are geometry, the hit point and the requested strength only. Hit direction is not an input, because the teacher's breaks do not depend on it (decision D2).
4. **Two-step decoder.** First mark the cells knocked loose from the main body, then join loose cells into pieces by their strongest average bond. Its two cutoffs are chosen on training families, never on validation.

## `02` &nbsp;Status (26 Dec 2026)

- **Week-1 feasibility test** (27 Oct – 7 Nov 2026): passed, GO approved. [`docs/kill-test-log.md`](docs/kill-test-log.md)
- **Phase 1, the RIFT-Arch dataset:** done. **2,000 shapes in 7 families** (walls, L-corners, arches, slabs, beams, square and round pillars), each with 50 hits at six strengths on 256 cells: **600,000 labelled cases**. All 2,000 passed the v2 audit on 19 Dec. [Data log](docs/data-log.md#v2-audit-and-validation-baselines-19-dec-2026)
- **Phase 2, training:** in progress. The pilot (19 Dec), full-data GPU runs 1–3 (19–21 Dec) and an overnight queue of model variants (24 Dec) are logged in [`docs/data-log.md`](docs/data-log.md#overnight-gpu-queue-attention-a-two-step-decoder-and-hidden-family-tests-24-dec-2026). A second queue (26 Dec) tested model size, distillation and the teacher's own noise: [log](docs/data-log.md#second-overnight-queue-model-size-the-teachers-own-noise-and-a-viewer-26-dec-2026).
- **Viewer:** drag a trained `model.pt` onto `Ship_Model.cmd` and shoot at objects in the browser, side by side with the teacher and the radius rule.
- **Unity demo:** scripts in [`unity/RiftDemo`](unity/RiftDemo/README.md) compile, and their core matches Python outside Unity. They have not been run inside Unity yet.

## `03` &nbsp;Data split

v2-family-v1, fixed before any scoring.

| Partition | Families | Shapes | Hit-strength cases |
|---|---|---:|---:|
| Train | Wall, L-corner, square pillar, round pillar | 1,200 | 360,000 |
| Validation | Slab | 300 | 90,000 |
| Test (sealed) | Arch, beam | 500 | 150,000 |

**Arches and beams are sealed: no model has been scored on them.** The scoring code refuses their IDs.

## `04` &nbsp;Results so far

<img src="docs/assets/results.svg" width="100%" alt="Results on 300 validation slabs: RIFT ARI 0.700, IoU 0.615, F1 0.695 against the radius rule's 0.635, 0.547 and 0.483. With one training family hidden, RIFT beats the radius rule on every family.">

<details>
<summary><b>Exact numbers</b> (validation slabs, 90,000 hits)</summary>

Graph network with attention, decoder cutoffs fixed beforehand on hidden training families. The chart above shows the 24 Dec model. The baseline is the radius rule B2 (break off the cells nearest the hit until the requested share of volume is reached).

| Method | ARI | Detached-volume IoU | Break-link F1 | Fragment-count MAE | Mean pieces |
|---|---:|---:|---:|---:|---:|
| Radius rule (B2) | 0.6353 | 0.5466 | 0.4831 | 5.29 | 3.01 |
| Radius rule tuned on training families | 0.6378 | 0.5422 | 0.5316 | 4.89 | 3.68 |
| RIFT, 24 Dec, 22k parameters | 0.7004 | 0.6153 | **0.6946** | 4.88 | 12.11 |
| **RIFT, 26 Dec, 28k parameters, taught by a 1.8M model** | 0.7038 | 0.6196 | 0.6745 | **2.92** | 8.9 |
| RIFT, 26 Dec, 128k parameters | **0.7057** | **0.6220** | 0.6768 | 2.93 | 9.0 |

The 26 Dec decoder joins loose cells more readily: the piece count is much closer to the teacher's (7.9), for a slightly lower link F1. Size barely matters: 1.8M parameters reach ARI 0.7062.

**The teacher's own noise sets the limit.** Run again on other triangles of the same slab, the teacher agrees with itself at ARI 0.65. RIFT predicts such a run at 0.71, and the average of five runs at 0.81 (radius rule: 0.64 and 0.70).

95% interval of the 28k model minus B2, resampling whole shapes: ARI +0.065 to +0.072. On 24 Dec, with one training family hidden at a time, RIFT beat the radius rule on every hidden family (ARI 0.59–0.70 against 0.34–0.65).

Speed outside Unity on the RTX 4050 laptop, network only, 28k model: about 9 ms per hit on one CPU thread, 5 ms on four, 4 ms on the GPU.

</details>

> [!IMPORTANT]
> **Limits.** Slabs were looked at many times while comparing models, so only the sealed families can give a clean final number. All scores in the table compare to one teacher run per shape, so scores near 1 are not expected. Later hits on a damaged object are shown in the viewer but not scored. Unity timing is still open.

## `05` &nbsp;Repository map

| Path | What it holds |
|---|---|
| `scripts/make_shapes.py`, `scripts/make_dataset.py` | Shape generator and teacher-labelled dataset generator |
| `scripts/run_dataset.bat`, `scripts/dataset_control.py` | Long runs with pause, stop, backups and automatic restart |
| `scripts/audit_v2.py`, `scripts/validate_rules.py` | Release audit, family split, radius and fixed-group baselines |
| `scripts/train_pilot.py`, `scripts/train_full.py` | Phase 2 pilot and full-data training (MLP and GNN) |
| `scripts/night_train.py`, `scripts/big_model.py`, `scripts/impact_physics.py` | Overnight queue: models of any size, distillation, pruning |
| `scripts/final_score.py`, `scripts/night_score.py` | Two-step decoder, final scores, the teacher's own ceiling |
| `Ship_Model.cmd`, `viewer/` | Drag a trained model in, watch it break things in the browser and in Unity |
| `scripts/export_unity.py`, `scripts/check_unity_core.py` | ONNX export for Unity and a C#-against-Python check |
| `scripts/check_env.py` | Teacher environment check (must pass 20/20) |
| `scripts/test_*.py` | Unit tests: split, graph reconstruction, metrics, symmetry, GPU scorer |
| `unity/RiftDemo`, `unity/SentisTest` | Unity demo scripts and the Sentis backend smoke test |
| `docs/` | Decisions, kill-test log, data log, run guides, setup |

`data/`, `outputs/`, checkpoints and model files are never committed.

## `06` &nbsp;Running it

All commands run from the repo root on native Windows. Two environments are kept apart and talk only through files on disk.

<details>
<summary><b>Teacher environment and dataset generation</b></summary>

<br>

`rift-teacher`: conda, Python 3.9, pinned versions. Install steps and the reason for each pin: [`docs/setup-windows.md`](docs/setup-windows.md). fracture-modes is cloned with `--recursive` into `third_party/fracture-modes` (not committed) at pinned commit [`bdf5051`](https://github.com/sgsellan/fracture-modes/commit/bdf5051fb0d78d787f49fabbf75b54bbc6698b17).

```bat
conda activate rift-teacher
python scripts\check_env.py
python scripts\make_shapes.py --ids 0-1999 --no-pictures
scripts\run_dataset.bat --ids 0-999 --workers 4 --until 07:30
```

Long runs, pausing, backups and splitting IDs across two laptops: [`docs/run-dataset.md`](docs/run-dataset.md) and [`docs/overnight-run.md`](docs/overnight-run.md).

</details>

<details>
<summary><b>Audit and baselines</b></summary>

<br>

`rift-train`, with the merged dataset present:

```bat
conda activate rift-train
python -m unittest discover -s scripts -v
python scripts\audit_v2.py
python scripts\validate_rules.py
```

</details>

<details>
<summary><b>Training on the GPU</b></summary>

<br>

Full-data runs use `rift-train-gpu`; the overnight queue uses the local `.venv`.

```bat
python scripts\train_full.py --no-xyz --cosine --seeds 2026,2027,2028 --epochs 12 --every 2 --out phase2_run3
Run_RIFT_Night.cmd
python scripts\final_score.py models p2_128k d_28k_from_1m8
```

`Run_RIFT_Night.cmd` trains every job in `outputs/night/jobs.jsonl` and stops by itself at 09:30. A job holds settings only; the script never runs code from the queue.

</details>

<details>
<summary><b>Viewer and Unity</b></summary>

<br>

Drag a `model.pt` onto `Ship_Model.cmd`. It opens the viewer page and, if the `RIFT-K1` project is beside the repo, fills the Unity demo. The objects are packed once (needs `manifold3d`):

```bat
python scripts\viewer_objects.py
python scripts\export_unity.py --ids 12,20,28,43,59,103
```

The checks need `onnxruntime`, `dotnet` and Node:

```bat
python scripts\check_unity_core.py outputs\night\p2_128k\model.pt
python scripts\check_viewer.py outputs\night\p2_128k\model.pt --modules node_modules
```

Then follow [`unity/RiftDemo/README.md`](unity/RiftDemo/README.md).

</details>

## `07` &nbsp;Licence and credits

fracture-modes is released for academic, non-commercial, non-military use. It is not copied or redistributed in this repository.

Licence for this repository: to be decided before public release.

## Team

Taimour Khan · Waleed Nadeem
