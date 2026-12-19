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
from training_progress import LiveProgress, metric
from validate_rules import verified_ids, summarize

DEPTH = {"MLP": 0, "B3": 4, "GNN": 4}
EPOCHS = 3
POS_WEIGHT = 5.
LR = .002


def pilot_dir(device):
    return ROOT / "outputs" / ("phase2_pilot_cuda" if device == "cuda" else "phase2_pilot")


def experiment_args(parser):
    parser.add_argument("--pos-weight", type=int, choices=(1, 2, 5))
    parser.add_argument("--smoke", action="store_true", help="short check using eight shapes per split")
    args = training_args(parser)
    out = pilot_dir(args.device)
    if args.pos_weight is None:
        # Older CMD loops set POS_WEIGHT and pilot_dir before calling main().
        args.pos_weight = POS_WEIGHT
    elif args.pos_weight != 5:
        out = out.with_name(f"weight_{args.pos_weight}_{args.device}")
    if args.smoke:
        out = out.with_name(out.name + "_smoke")
    return args, out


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


def training_rows(totals, done):
    rows = ["Model     Mean loss     Online link F1  (current epoch)"]
    for name, stat in totals.items():
        score = f1(stat["tp"], stat["predicted"], stat["actual"])
        rows.append(f"{name:<8}  {stat['loss']/done:9.4f}     {metric(score)}")
    return rows


def validation_rows(totals):
    rows = ["Model     Final-link F1    ARI       IoU       Count MAE"]
    for name, counts in totals.items():
        s = summarize(counts)
        rows.append(f"{name:<8}  {metric(s['f1'])}           {s['ari']:6.4f}    "
                    f"{s['iou']:6.4f}    {s['count_mae']:6.2f}")
    return rows


def train(run, ids, device, out, live=None, pos_weight=POS_WEIGHT):
    models = {}
    for name, depth in DEPTH.items():
        torch.manual_seed(SEED)
        models[name] = LinkModel(depth).to(device)
    opts = {k: torch.optim.AdamW(m.parameters(), lr=LR) for k, m in models.items()}
    weight = torch.tensor(float(pos_weight), device=device)
    history = []
    for epoch, batches in enumerate(schedule(ids), 1):
        totals = {name: Counter() for name in models}
        report = live.loop(epoch, lambda done: training_rows(totals, done)) if live else None
        for i, rows in run.track(batches, f"Epoch {epoch}", on_progress=report):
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
            if not live:
                run.note(f"{name} loss {result['loss']:.4f}, online F1 {metric(result['raw_f1'])}")
            torch.save(dict(model=models[name].state_dict(), depth=DEPTH[name], epoch=epoch,
                            fingerprint=FINGERPRINT), out / f"{name}_{epoch}.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))


def load_model(name, device="cpu", out=None):
    out = out or pilot_dir(device)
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


def validate(run, ids, device, out, live=None):
    models = {name: load_model(name, device, out) for name in DEPTH}
    totals = {k: Counter() for k in models}
    report = live.loop(0, lambda done: validation_rows(totals)) if live else None
    for i in run.track(ids, "Validation slabs", on_progress=report):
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
    parser.add_argument("--live", action="store_true", help="show live metrics and ETA")
    args, out = experiment_args(parser)
    if args.live:
        ui.HAVE_RICH = False  # only one terminal renderer should move the cursor
    if args.smoke:
        print("Short launcher check only. These scores are not pilot results.")
    if args.evaluate:
        if not out.is_dir():
            parser.error(f"No checkpoints in {out}")
    else:
        if not args.smoke and args.pos_weight != 5 and out.is_dir() and any(out.iterdir()):
            parser.error(f"Refusing to overwrite {out}")
        out.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out}")
    with ui.Run("RIFT Phase 2 pilot", out, steps=2 if args.evaluate else 3) as run:
        live = LiveProgress(run, EPOCHS) if args.live else None
        with run.step("Verify train and validation files"):
            ids = verified_ids("train", "validation")
            if args.smoke:
                ids = {key: group[:8] for key, group in ids.items()}
        if not args.evaluate:
            with run.step("Train on identical shape and hit schedules"):
                train(run, ids["train"], args.device, out, live, args.pos_weight)
        with run.step("Reload saved models and evaluate validation"):
            results = validate(run, ids["validation"], args.device, out, live)
        summary = dict(device=args.device, torch_version=str(torch.__version__),
                       seed=SEED, epochs=EPOCHS, pos_weight=args.pos_weight, lr=LR,
                       split="v2-family-v1", fingerprint=FINGERPRINT, threshold=.5,
                       train_cases=len(ids["train"])*6*EPOCHS, validation_cases=len(ids["validation"])*300,
                       smoke=args.smoke, results=results)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        columns = ["Model", "Raw F1", "Final F1", "ARI", "IoU", "Count MAE"]
        rows = [[k] + [f"{s[key]:.4f}" for key in ("raw_f1", "f1", "ari", "iou", "count_mae")]
                for k, s in results.items()]
        run.table("Validation slabs", columns, rows)
        print(f"Results: {out / 'summary.json'}")
        run.log_markdown("\n".join("| " + " | ".join(row) + " |"
                                   for row in [columns, ["---"]*len(columns)] + rows))


if __name__ == "__main__":
    main()
