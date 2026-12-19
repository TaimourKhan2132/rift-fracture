"""Validation-only sensitivity to the decision cutoff, using frozen pilot weights."""
import argparse
import json
import math
from collections import Counter

import ui
from train_pilot import experiment_args, load_model, predict, score_mask
from rift_model import Shape
from validate_rules import summarize, validation_ids

CUTOFFS = (.5, .6, .7, .8)


def main():
    args, out = experiment_args(argparse.ArgumentParser(description=__doc__))
    summary = json.loads((out / "summary.json").read_text())
    if summary["pos_weight"] != args.pos_weight or summary.get("smoke", False) != args.smoke:
        raise ValueError("Training run does not match the selected experiment")
    baseline = summary["results"]
    models = {name: load_model(name, args.device, out) for name in ("GNN", "MLP")}
    totals = {(name, p): Counter() for name in models for p in CUTOFFS}
    with ui.Run("RIFT validation cutoffs", out, steps=1) as run:
        with run.step("Compare the same checkpoints and hits at four cutoffs"):
            ids = validation_ids()
            if args.smoke:
                ids = ids[:8]
            for i in run.track(ids, "Slabs"):
                graph = Shape(i, args.device)
                for name, model in models.items():
                    logits = predict(model, graph, False)
                    for p in CUTOFFS:
                        totals[name, p].update(score_mask(graph, logits > math.log(p/(1-p))))
        rows, report = [], []
        for (name, p), stat in totals.items():
            result = summarize(stat)
            if p == .5 and result["counts"] != baseline[name]["counts"]:
                raise ValueError(f"failed to reproduce {name} at 0.5")
            result.update(model=name, cutoff=p, mean_fragments=stat["pieces"]/stat["cases"])
            report.append(result)
            rows.append([name, str(p)] + [f"{result[k]:.4f}" for k in
                                         ("f1", "ari", "iou", "count_mae", "mean_fragments")])
        columns = ["Model", "Cutoff", "F1", "ARI", "IoU", "Count MAE", "Pieces"]
        run.table("Validation only", columns, rows)
        run.log_markdown("\n".join("| " + " | ".join(row) + " |"
                                   for row in [columns, ["---"]*len(columns)] + rows), "cutoffs.md")
        (out / "cutoffs.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
