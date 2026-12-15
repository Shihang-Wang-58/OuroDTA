"""Rank a compound panel against one protein using three warm-split models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import ROOT, DATASETS, SEEDS, Affinity, checkpoint, load_weights


def panel(path):
    if path.is_dir():
        with np.load(path / "drugs.npz", allow_pickle=False) as drugs:
            names, x = drugs["name"], drugs["drug"]
        y = np.load(path / "target.npy", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as arrays:
            names, x, y = arrays["name"], arrays["drug"], arrays["target"]
    if names.ndim != 1 or not len(names) or x.shape != (len(names), 2048) or y.shape != (1, 2560):
        raise ValueError("Expected N names, N x 2048 drug features and 1 x 2560 target features.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite features.")
    return names, torch.from_numpy(x).float(), torch.from_numpy(y).float()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="davis")
    parser.add_argument("--features", type=Path, default=ROOT / "examples/pink1.npz")
    parser.add_argument("--out", type=Path, default=Path("outputs/ranking.csv"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    names, x, y = panel(args.features)
    model = Affinity()
    scores = {}
    for seed in SEEDS:
        load_weights(model, checkpoint(args.dataset, "warm", "ouro_esm", seed))
        target = model.target(y)
        scores[f"seed_{seed}"] = torch.cat([
            model.combine(model.drug(chunk), target.expand(len(chunk), -1))
            for chunk in x.split(512)
        ]).numpy()
    frame = pd.DataFrame(scores)
    frame.insert(0, "score", frame.mean(axis=1))
    frame.insert(0, "compound", names)
    frame.insert(0, "rank", frame.score.rank(method="min", ascending=False).astype(int))
    frame = frame.sort_values("rank", kind="stable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame.head(10).to_string(index=False))
    print(f"Saved {len(frame)} scores to {args.out}")


if __name__ == "__main__":
    main()
