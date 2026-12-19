"""Train three models on matched cases, then score every validation impact."""
import argparse
import json
from collections import Counter

import numpy as np
import torch

import ui
from audit_v2 import FINGERPRINT, ROOT
from check_impact import SEED, update
from fracture_metrics import fragments, scores
from rift_model import LinkModel, Shape, training_args
from validate_rules import verified_ids, summarize

DEPTH = {"MLP": 0, "B3": 4, "GNN": 4}
EPOCHS = 3
POS_WEIGHT = 5.
LR = .002


def pilot_dir(device):
    return ROOT / "outputs" / ("phase2_pilot_cuda" if device == "cuda" else "phase2_pilot")


def schedule(ids):
    """One different hit per strength per epoch, shared across models."""
    rng = np.random.default_rng(SEED)
    hits = {i: np.stack([rng.permutation(50)[:EPOCHS] for _ in range(6)], axis=1)
            for i in ids}
    for epoch in range(EPOCHS):
        yield [(int(i), torch.from_numpy(6*hits[i][epoch] + np.arange(6)).long())
               for i in rng.permutation(ids)]


def f1(tp, predicted, actual):
    return 2*tp / (predicted+actual) if predicted+actual else None


def train(run, ids, device):
    out = pilot_dir(device)
    models = {}
    for name, depth in DEPTH.items():
        torch.manual_seed(SEED)
        models[name] = LinkModel(depth).to(device)
    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR) for k, m in models.items()}
    weight = torch.tensor(POS_WEIGHT, device=device)
    history = []
    for epoch, batches in enumerate(schedule(ids), 1):
        totals = {name: Counter() for name in models}
        for i, rows in run.track(batches, f"Epoch {epoch}"):
            g = Shape(i, device)
            target = g.target[rows].to(device)
            for name, model in models.items():
                loss, logits = update(model, opts[name], g.inputs(rows, name == "B3"), target, weight)
                mask = logits > 0
                totals[name].update(loss=loss, tp=int((mask & target).sum()),
                                    predicted=int(mask.sum()), actual=int(target.sum()))
        for name, stat in totals.items():
            result = dict(epoch=epoch, name=name, loss=stat["loss"]/len(batches),
                          raw_f1=f1(stat["tp"], stat["predicted"], stat["actual"]))
            history.append(result)
            run.note(f"{name} loss {result['loss']:.4f}, online F1 {result['raw_f1']:.4f}")
            torch.save(dict(model=models[name].state_dict(), depth=DEPTH[name], epoch=epoch,
                            fingerprint=FINGERPRINT), out / f"{name}_{epoch}.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))


def load_model(name, device="cpu"):
    out = pilot_dir(device)
    checkpoint = torch.load(out / f"{name}_{EPOCHS}.pt", weights_only=True, map_location="cpu")
    if checkpoint["fingerprint"] != FINGERPRINT or checkpoint["depth"] != DEPTH[name]:
        raise ValueError("incompatible checkpoint")
    model = LinkModel(checkpoint["depth"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, g, blind):
    # Blind features are constant for the entire graph.
    rows = torch.arange(1 if blind else len(g.target))
    logits = torch.cat([model(*g.inputs(part, blind)) for part in rows.split(24)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite validation logits")
    return logits.cpu().numpy()


def score_mask(g, mask):
    links = g.links.numpy()
    volume = g.volume.numpy().astype(float)
    pred = fragments(links, mask, volume)
    pred = np.broadcast_to(pred, g.truth.shape)
    mask = np.broadcast_to(mask, g.target.shape)
    truth = g.target.numpy()
    # A cut with an alternate path may leave its endpoints in the same
    # fragment. Report raw decisions separately from final partition scores.
    totals = Counter(cases=len(truth), raw_tp=int((mask & truth).sum()),
                     raw_predicted=int(mask.sum()), raw_actual=int(truth.sum()),
                     pieces=int((pred.max(axis=1)+1).sum()))
    metrics = scores(g.truth, pred, links, volume)
    totals.update({key: stat.sum().item() for key, stat in metrics.items()})
    return totals


def evaluate_shape(model, g, blind):
    return score_mask(g, predict(model, g, blind) > 0)


def validate(run, ids, device):
    models = {name: load_model(name, device) for name in DEPTH}
    totals = {k: Counter() for k in models}
    for i in run.track(ids, "Validation slabs"):
        g = Shape(i, device)
        for name, model in models.items():
            totals[name].update(evaluate_shape(model, g, name == "B3"))
    results = {}
    for name, counts in totals.items():
        results[name] = summarize(counts)
        results[name]["raw_f1"] = f1(counts["raw_tp"], counts["raw_predicted"], counts["raw_actual"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="reload epoch 3 without retraining")
    args = training_args(parser)
    out = pilot_dir(args.device)
    out.mkdir(parents=True, exist_ok=True)
    with ui.Run("RIFT Phase 2 pilot", out, steps=2 if args.evaluate else 3) as run:
        with run.step("Verify train and validation files"):
            ids = verified_ids("train", "validation")
        if not args.evaluate:
            with run.step("Train on identical shape and hit schedules"):
                train(run, ids["train"], args.device)
        with run.step("Reload saved models and evaluate validation"):
            results = validate(run, ids["validation"], args.device)
        summary = dict(device=args.device, torch_version=str(torch.__version__),
                       seed=SEED, epochs=EPOCHS, pos_weight=POS_WEIGHT, lr=LR,
                       split="v2-family-v1", fingerprint=FINGERPRINT, threshold=.5,
                       train_cases=len(ids["train"])*6*EPOCHS, validation_cases=len(ids["validation"])*300,
                       results=results)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        columns = ["Model", "Raw F1", "Final F1", "ARI", "IoU", "Count MAE"]
        rows = [[k] + [f"{s[key]:.4f}" for key in ("raw_f1", "f1", "ari", "iou", "count_mae")]
                for k, s in results.items()]
        run.table("Validation slabs", columns, rows)
        run.log_markdown("\n".join("| " + " | ".join(row) + " |"
                                   for row in [columns, ["---"]*len(columns)] + rows))


if __name__ == "__main__":
    main()
