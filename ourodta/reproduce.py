"""Evaluate the released models or recompute metrics from archived predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import METRICS, measure
from .model import (ROOT, DATASETS, SPLITS, METHODS, SEEDS, Affinity, Inputs, checkpoint,
                    infer, interactions, load_weights)


def cases(suite, dataset, split, method):
    if suite == "single":
        yield dataset, split, method
        return
    for d in DATASETS:
        for s in SPLITS:
            if d == "bindingdb" and s != "warm":
                continue
            if suite == "ablation" and s != "warm":
                continue
            for m in METHODS if s == "warm" and suite != "benchmark" else METHODS[:1]:
                yield d, s, m


def evaluate(args, dataset, split, method, scores, published):
    frame = interactions(dataset, split)
    mask = frame[split].eq("test")
    test = frame.loc[mask].reset_index(drop=True)
    out = test[["source_split", "source_row", "drug_id", "target_id", "affinity"]].copy()
    key = f"{dataset}.{split}.{method}"
    if not args.reference:
        inputs = Inputs(dataset, frame, args.device, method)
        rows = torch.as_tensor(np.flatnonzero(mask), device=args.device)
        model = Affinity(method).to(args.device)
    records = []
    reference = scores[key] if args.weights is None else None
    for seed in args.seeds:
        if args.reference:
            pred = reference[:, SEEDS.index(seed)]
        else:
            path = checkpoint(dataset, split, method, seed, args.weights)
            load_weights(model, path)
            pred = infer(model, inputs, rows).cpu().numpy()
        metrics = measure(test, pred, dataset)
        out[f"seed_{seed}"] = pred
        if args.reference:
            expected = published.loc[(dataset, split, method, seed), METRICS]
            np.testing.assert_allclose([metrics[m] for m in METRICS], expected.to_numpy(float),
                                       rtol=0, atol=1e-8, equal_nan=True, err_msg=f"{key}/{seed}")
        record = dict(dataset=dataset, split=split, method=method, seed=seed,
                      test_rows=len(test), **metrics)
        if reference is not None:
            diff = np.abs(pred - reference[:, SEEDS.index(seed)])
            record.update(max_abs_delta=diff.max(), mean_abs_delta=diff.mean())
        records.append(record)
    out.to_csv(args.out / f"{key}.csv.gz", index=False)
    result = pd.DataFrame(records)
    def display(metric):
        values = result[metric]
        return f"{metric} {values.mean():.4f}" + (f" ± {values.std():.4f}" if len(values) > 1 else "")
    print(key, len(test), "rows", display("MSE"), display("CI"), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["single", "benchmark", "ablation", "all"], default="single")
    parser.add_argument("--dataset", choices=DATASETS, default="davis")
    parser.add_argument("--split", choices=SPLITS, default="warm")
    parser.add_argument("--method", choices=METHODS, default="ouro_esm")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", action="store_true", help="Score stored predictions without inference")
    source.add_argument("--weights", type=Path, help="Root directory of newly trained weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Use distinct seeds")
    if args.weights is None and not set(args.seeds).issubset(SEEDS):
        parser.error(f"Released seeds are {SEEDS}")
    if args.suite != "single" and (args.dataset, args.split, args.method) != ("davis", "warm", "ouro_esm"):
        parser.error("Choose a suite or an individual dataset/split/method")
    torch.set_num_threads(2)
    args.device = torch.device(args.device)
    mode = "reference" if args.reference else ("retrained" if args.weights else "inference")
    args.out = args.out or Path("outputs") / mode / args.suite
    args.out.mkdir(parents=True, exist_ok=True)
    published = pd.read_csv(ROOT / "reference/metrics.csv").set_index(["dataset", "split", "method", "seed"])
    with np.load(ROOT / "reference/predictions.npz", allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores["seeds"], SEEDS)
        results = [evaluate(args, *job, scores, published)
                   for job in cases(args.suite, args.dataset, args.split, args.method)]
    runs = pd.concat(results, ignore_index=True)
    runs.to_csv(args.out / "per_seed.csv", index=False)
    summary = runs.groupby(["dataset", "split", "method"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(args.out / "summary.csv")
    print(f"{len(runs)} runs ({mode}) written to {args.out}")


if __name__ == "__main__":
    main()
