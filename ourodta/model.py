"""Frozen feature tables, trainable affinity network and portable NumPy checkpoints."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .branches import GraphRegressor, GraphTables, GatedSequence, sequence_table

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("davis", "kiba", "bindingdb")
SPLITS = ("warm", "cold_drug", "cold_target")
METHODS = ("ouro_esm", "ouro_gated", "graph_esm", "graph_gated")
SEEDS = (42, 2026, 4221)


def asset(relative):
    for base in (ROOT, ROOT / "extra"):
        path = base / relative
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing {relative}. Extract ourodta-assets-v1.zip in the repository root."
    )


def checkpoint(dataset, split, method, seed, directory=None):
    path = Path(dataset) / split / method / f"{seed}.npz"
    if directory is not None:
        return Path(directory) / path
    return asset(Path("weights") / path)


def load_weights(model, path):
    with np.load(path, allow_pickle=False) as arrays:
        state = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
    model.load_state_dict(state, strict=True)
    return model.eval()


def interactions(dataset, split):
    frame = pd.read_csv(ROOT / "data" / dataset / "interactions.csv.gz")
    if split not in SPLITS or split not in frame:
        raise ValueError(f"No released split for {dataset}/{split}")
    if set(frame[split]) != {"train", "validation", "test"}:
        raise ValueError(f"Invalid partition in {dataset}/{split}")
    return frame


class Inputs:
    def __init__(self, dataset, frame, device, method):
        self.drugs = torch.as_tensor(frame.drug_id.values, device=device)
        self.targets = torch.as_tensor(frame.target_id.values, device=device)
        self.labels = torch.as_tensor(frame.affinity.values, dtype=torch.float32, device=device)
        folder = Path("data") / dataset
        self.mol = self.plm = None
        if method != "graph_gated":
            with np.load(asset(folder / "features.npz"), allow_pickle=False) as features:
                if method.startswith("ouro_"):
                    self.mol = torch.from_numpy(features["drug"]).to(device)
                if method.endswith("_esm"):
                    self.plm = torch.from_numpy(features["target"]).to(device)
        if method.startswith("graph_"):
            self.graphs = GraphTables(asset(folder / "graphs.npz"), device)
        if method.endswith("_gated"):
            targets = pd.read_csv(ROOT / folder / "targets.csv.gz", keep_default_na=False)
            self.sequence = sequence_table(targets.sort_values("target_id").target_sequence, device)


class Affinity(nn.Module):
    def __init__(self, method="ouro_esm", dropout=0.3):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.drug = nn.Linear(2048, 128) if method.startswith("ouro_") else GraphRegressor()
        self.target = nn.Linear(2560, 128) if method.endswith("_esm") else GatedSequence()
        self.head = nn.Sequential(
            nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1),
        )

    def combine(self, drug, target):
        return self.head(torch.cat((drug, target), dim=-1)).flatten()

    def forward(self, data, rows):
        d, t = data.drugs[rows], data.targets[rows]
        drug = self.drug(data.mol[d]) if data.mol is not None else self.drug(data, d)
        target = self.target(data.plm[t]) if data.plm is not None else self.target(data, t)
        return self.combine(drug, target)


@torch.inference_mode()
def infer(model, data, rows, batch=512):
    model.eval()
    return torch.cat([model(data, chunk) for chunk in rows.split(batch)])
