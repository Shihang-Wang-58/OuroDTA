"""Train with the selected recipes and evaluate saved weights separately."""
import argparse
import json
from copy import copy
from pathlib import Path
import random

import numpy as np
import torch

from .model import (ROOT, DATASETS, SPLITS, METHODS, SEEDS, Affinity, Inputs,
                    checkpoint, infer, interactions)


def settings(dataset, split):
    if dataset == "davis" and split != "warm":
        return dict(batch=32, lr=2e-4, epochs=500, every=20, patience=5,
                    dropout=0.3, scale=False, tf32=False)
    if dataset == "kiba" and split == "cold_target":
        return dict(batch=512, lr=2e-4, epochs=120, every=2, patience=10,
                    dropout=0.3, scale=False, tf32=True)
    binding = dataset == "bindingdb"
    return dict(batch=256, lr=5e-4 if binding else 3.5e-4, epochs=240, every=3,
                patience=16, dropout=0.3 if binding else 0.15, scale=True, tf32=False)


def standardize(data, rows, scale):
    """Estimate feature statistics once per training entity and labels once per row."""
    inputs = copy(data)
    transforms = {}
    mean, std = data.labels.new_zeros(()), data.labels.new_ones(())
    if scale:
        y = data.labels[rows]
        mean, std = y.mean(), y.std(unbiased=False).clamp_min(1e-6)
        for field, key, ids in (("mol", "drug", data.drugs), ("plm", "target", data.targets)):
            x = getattr(data, field)
            if x is not None:
                seen = x[ids[rows].unique()]
                mu, sd = seen.mean(0), seen.std(0, unbiased=False).clamp_min(1e-4)
                transforms[key] = (mu, sd)
                setattr(inputs, field, (x - mu) / sd)
    return inputs, transforms, mean, std


def fold(model, transforms, mean, std):
    """Put scaling in the projection weights and output layer for raw-feature inference."""
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for name, (mu, sd) in transforms.items():
        weight = state[name + ".weight"].div_(sd)
        state[name + ".bias"].sub_(weight @ mu)
    state["head.9.weight"].mul_(std)
    state["head.9.bias"].mul_(std).add_(mean)
    return state


def fit(data, train, valid, seed, method, cfg, replay=None):
    device = train.device
    x, transforms, mean, std = standardize(data, train, cfg["scale"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    model = Affinity(method, cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=5, threshold=0, min_lr=cfg["lr"] / 8
    ) if cfg["scale"] else None
    history = []
    best, best_epoch, stale = float("inf"), 0, 0
    epochs = cfg["epochs"] if replay is None else replay[-1]["epoch"]
    for epoch in range(1, epochs + 1):
        if replay is not None:
            opt.param_groups[0]["lr"] = replay[(epoch - 1) // cfg["every"]]["lr"]
        model.train()
        order = train[torch.randperm(len(train), generator=rng, device=device)]
        for rows in order.split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = (model(x, rows) - (data.labels[rows] - mean) / std).square().mean()
            loss.backward()
            opt.step()
        if replay is not None or (epoch % cfg["every"] != 0 and epoch != epochs):
            continue
        pred = infer(model, x, valid, 512 if cfg["scale"] else cfg["batch"]) * std + mean
        mse = (pred - data.labels[valid]).square().mean().item()
        if not np.isfinite(mse):
            raise ValueError(f"Nonfinite validation MSE at epoch {epoch}")
        history.append(dict(epoch=epoch, validation_mse=mse, lr=opt.param_groups[0]["lr"]))
        if scheduler is not None:
            scheduler.step(mse)
        if mse < best:
            best, best_epoch, stale = mse, epoch, 0
            selected = fold(model, transforms, mean, std)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    if replay is not None:
        return fold(model, transforms, mean, std)
    model.load_state_dict(selected)
    check = (infer(model, data, valid) - data.labels[valid]).square().mean().item()
    if not np.isclose(check, best, atol=1e-4):
        raise ValueError(f"Raw-input replay MSE {check} differs from {best}")
    return selected, history, best_epoch, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="davis")
    parser.add_argument("--split", choices=SPLITS, default="warm")
    parser.add_argument("--method", choices=METHODS, default=METHODS[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, help="Override the epoch budget for a quick check")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/weights"))
    args = parser.parse_args()
    if args.method != "ouro_esm" and args.split != "warm":
        parser.error("Encoder ablations use the warm split.")
    if args.out.resolve() in (ROOT / "weights", ROOT / "extra/weights"):
        parser.error("Choose a separate output directory to protect the released weights.")
    if args.epochs is not None and args.epochs < 1:
        parser.error("Use a positive epoch budget.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds.")
    cfg = settings(args.dataset, args.split)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
    device = torch.device(args.device)
    frame = interactions(args.dataset, args.split)
    data = Inputs(args.dataset, frame, device, args.method)
    train, valid = [torch.as_tensor(np.flatnonzero(frame[args.split].eq(k)), device=device)
                    for k in ("train", "validation")]
    for seed in args.seeds:
        path = checkpoint(args.dataset, args.split, args.method, seed, args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        state, history, epoch, score = fit(data, train, valid, seed, args.method, cfg)
        if args.split != "warm":
            schedule = [row for row in history if row["epoch"] <= epoch]
            state = fit(data, torch.cat((train, valid)), None, seed, args.method, cfg, schedule)
        np.savez_compressed(path, **{k: v.cpu().numpy() for k, v in state.items()})
        record = dict(dataset=args.dataset, split=args.split, method=args.method, seed=seed,
                      config=cfg, best_epoch=epoch, best_validation_mse=score,
                      refit=args.split != "warm", history=history)
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"{path}  selected epoch {epoch}  validation MSE {score:.6f}", flush=True)


if __name__ == "__main__":
    main()
