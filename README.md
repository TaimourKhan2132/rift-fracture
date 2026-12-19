# RIFT: Real-Time Inference of Fracture Topology

Final Year Project, BS Data Science, University of Management and Technology (UMT), Lahore.
Supervisor: Daniyal Adeeb.

RIFT decides, at the moment of impact, how a game object breaks. A graph neural network reads a pre-cut object (Voronoi cells) plus where it is hit and how hard, then predicts for each link between neighbouring cells whether it holds or breaks. Cells still linked form one fragment.

The goal: breaks close to a physics-based reference, at roughly the cost of today's pre-broken tricks, on shapes the game has never seen.

## Status

- **Week-1 feasibility test** (27 Oct – 7 Nov 2026): passed, GO approved. [`docs/kill-test-log.md`](docs/kill-test-log.md)
- **Phase 1, the RIFT-Arch dataset** (from 7 Nov): decisions D1–D5 accepted ([`docs/decisions.md`](docs/decisions.md)). Four workers per laptop generated the bulk of v2 between 29 Nov and 1 Dec. The final resume and recovery of the original wall #1144 brought the merged dataset to **2,000 shapes in 7 families**, each with 50 hits at six strengths on 256 cells. [Data log and recovery recipe](docs/data-log.md#recovery-of-the-original-wall-1144-5-dec).
- How to run the generators: [`docs/run-dataset.md`](docs/run-dataset.md), [`docs/overnight-run.md`](docs/overnight-run.md).
- **19 Dec 2026**. All 2,000 samples passed the v2 audit. The fixed-group and radius baselines have validation results on slabs. Arches and beams remain reserved for final evaluation. [Split, measurements and reproduction commands](docs/data-log.md#v2-audit-and-validation-baselines-19-dec-2026).
- **Phase 2 training pilot**. The graph network passed the two-impact check. Three models trained on 21,600 matched cases each. [Training instructions and measurements](docs/data-log.md#phase-2-training-pilot-19-dec-2026).

## Setup (data generation)

The teacher (the slow, accurate method the network learns to copy) is **fracture-modes** (Sellán et al., ACM TOG 2022).

- Repository: https://github.com/sgsellan/fracture-modes
- Location: `third_party/fracture-modes` (not committed; cloned with `--recursive`)
- Pinned commit: [`bdf5051`](https://github.com/sgsellan/fracture-modes/commit/bdf5051fb0d78d787f49fabbf75b54bbc6698b17) (20 Dec 2022, latest on their `main`)

Environment: `rift-teacher` (conda, Python 3.9, native Windows). Install steps and the reasons behind each pinned version: [`docs/setup-windows.md`](docs/setup-windows.md). Check an install with `python scripts/check_env.py`.

## Licence and credits

fracture-modes is released for academic, non-commercial, non-military use. It is not copied or redistributed in this repository.

Licence for this repository: to be decided before public release.

## Team

Taimour Khan · Waleed Nadeem
