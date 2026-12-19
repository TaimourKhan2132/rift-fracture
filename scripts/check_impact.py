"""Overfit the two recorded training hits before a multi-shape experiment."""
import argparse
import json

import torch
from torch.nn import functional as F

import ui
from audit_v2 import ROOT, require
from rift_model import Shape, LinkModel, training_args
from validate_rules import verified_ids

OUT = ROOT / "outputs/impact_check"
SEED = 2026


def update(model, opt, inputs, target, weight):
    opt.zero_grad(set_to_none=True)
    logits = model(*inputs)
    loss = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=weight)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    opt.step()
    return loss.item(), logits.detach()


def check(run, device, out):
    torch.manual_seed(SEED)
    graph = Shape(0, device)
    rows = torch.tensor([1*6+2, 16*6+2])
    inputs, target = graph.inputs(rows), graph.target[rows].to(device)
    require(target.sum(1).tolist() == [63, 57] and not (target[0] & target[1]).any(),
            "wall 0 no longer matches the recorded pair")
    model = LinkModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    weight = torch.tensor(5., device=device)
    with torch.no_grad():
        blind = model(*graph.inputs(rows, blind=True))
        require(torch.allclose(blind[0], blind[1], atol=1e-5), "blind inputs leaked")
    history = []
    for step in run.track(range(1, 1001), "Updates"):
        loss, logits = update(model, opt, inputs, target, weight)
        errors = int(((logits > 0) != target).sum())
        if step == 1 or step % 25 == 0 or errors == 0:
            history.append(dict(step=step, loss=loss, errors=errors))
        if errors == 0:
            with torch.no_grad():
                if torch.equal(model(*inputs) > 0, target):
                    break
    model.eval()
    with torch.no_grad():
        pred = model(*inputs) > 0
        swapped = model(*graph.inputs(rows.flip(0))) > 0
        blind = model(*graph.inputs(rows, blind=True))
    require(torch.equal(pred, target), "pair failed to fit")
    require(torch.equal(swapped, target.flip(0)), "swapped hit predictions failed")
    require(torch.allclose(blind[0], blind[1], atol=1e-5), "blind predictions differ")
    report = dict(device=device, torch_version=str(torch.__version__), seed=SEED, shape=0, rows=rows.tolist(), history=history,
                  swapped=True, blind_max_difference=(blind[0]-blind[1]).abs().max().item())
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    torch.save(model.state_dict(), out / "diagnostic.pt")
    run.table("Wall 0", ["Steps", "Errors", "Swapped", "Blind"], [[step, 0, "pass", "pass"]])
    run.log_markdown(f"Wall 0, hits 1 and 16 at 6%. Both exact after {step} updates. "
                     "Hit swap and blind checks passed.")


if __name__ == "__main__":
    args = training_args(argparse.ArgumentParser(description=__doc__))
    if args.device == "cuda":
        OUT = OUT.with_name("impact_check_cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    with ui.Run("RIFT impact check", OUT, steps=2) as run:
        with run.step("Verify release and training membership"):
            require(0 in verified_ids("train")["train"], "wall 0 outside training")
        with run.step("Fit and swap two hits"):
            check(run, args.device, OUT)
