"""Optional CUDA encoders for a new compound panel, run in their respective environments."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch


def molecules(panel, args):
    import pandas as pd
    from rdkit import Chem

    if not args.repo or not args.model:
        raise ValueError("Provide --repo and --model for Ouroboros M1c.")
    for directory in (args.repo, args.repo / "ouroboros"):
        sys.path.insert(0, str(directory.resolve()))
    from ouroboros.model.Ouroboros import Ouroboros

    names = [str(item["id"]) for item in panel["compounds"]]
    smiles = [item["smiles"] for item in panel["compounds"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Provide at least one compound and distinct compound IDs.")
    for name, s in zip(names, smiles):
        if not s or Chem.MolFromSmiles(s) is None:
            raise ValueError(f"Invalid SMILES for {name}")
    model = Ouroboros(model_name=str(Path(args.model).resolve()), batch_size=16,
                       predictor_info={}, generator=False, threads=2)
    column = "compound_iso_smiles"
    features = model.extract(pd.DataFrame({column: smiles}), column, as_pandas=False)
    x = torch.as_tensor(features).detach().float().cpu().numpy()
    if x.shape != (len(names), 2048) or not np.isfinite(x).all():
        raise ValueError("Unexpected Ouroboros output.")
    np.savez_compressed(args.out / "drugs.npz", name=names, drug=x)


def protein(panel, args):
    from transformers import AutoModel, AutoTokenizer

    sequence = re.sub("[^A-Z]", "", re.sub("[UZOB]", "X", panel["sequence"].upper()))
    if not sequence:
        raise ValueError("Empty protein sequence.")
    path = args.model or "facebook/esm2_t36_3B_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16)
    model.cuda().eval()
    batch = tokenizer([sequence], padding=True, truncation=True, max_length=1024,
                      return_tensors="pt").to("cuda")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1).to(hidden.dtype)
        y = ((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy()
    if y.shape != (1, 2560) or not np.isfinite(y).all():
        raise ValueError("Unexpected ESM-2 output.")
    np.save(args.out / "target.npy", y, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["drug", "target"])
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, help="Local Ouroboros checkout")
    parser.add_argument("--model", help="M1c weight directory or a local ESM-2 model")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("New feature extraction requires CUDA. Cached examples run on CPU.")
    args.out.mkdir(parents=True, exist_ok=True)
    panel = json.loads(args.panel.read_text())
    (molecules if args.kind == "drug" else protein)(panel, args)
    print(f"Saved {args.kind} features in {args.out}")


if __name__ == "__main__":
    main()
