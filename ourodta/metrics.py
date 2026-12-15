"""Row-weighted regression metrics and macro-averaged within-target ranking."""
from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

METRICS = ["MSE", "RMSE", "MAE", "CI", "Pearson", "Spearman", "target_Spearman", "target_CI", "AP"]


def concordance_all_pairs(observed, predicted):
    """Every unequal-label pair counts once. Equal predictions receive half credit."""
    y = np.asarray(observed, dtype=np.float64).ravel()
    p = np.asarray(predicted, dtype=np.float64).ravel()
    if y.shape != p.shape or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Concordance requires paired, finite observations and predictions")
    total = len(y) * (len(y) - 1) // 2

    def comparable(values):
        counts = np.unique(values, return_counts=True)[1]
        return total - int((counts * (counts - 1) // 2).sum())

    y_pairs, p_pairs = comparable(y), comparable(p)
    if not y_pairs:
        return np.nan
    if not p_pairs:
        return .5
    # tau-b = (concordant - discordant) / sqrt(n_untied_y * n_untied_p).
    tau = stats.kendalltau(y, p, method="asymptotic")[0]
    excess = round(float(tau) * sqrt(y_pairs * p_pairs))
    return .5 * (1 + excess / y_pairs)


def measure(test, predictions, dataset):
    y = test.affinity.to_numpy(np.float32).astype(np.float64)
    p = np.asarray(predictions, dtype=np.float32).astype(np.float64)
    ci = concordance_all_pairs(y, p)
    rows = test[["drug_id", "target_id"]].assign(y=y, p=p)
    pairs = rows.groupby(["target_id", "drug_id"], as_index=False)[["y", "p"]].mean()
    ranks = []
    for _, part in pairs.groupby("target_id"):
        if len(part) < 3 or part.y.nunique() < 2:
            continue
        rho = stats.spearmanr(part.y, part.p)[0] if part.p.nunique() > 1 else np.nan
        ranks.append((rho, concordance_all_pairs(part.y, part.p)))
    targets = pd.DataFrame(ranks, columns=["target_Spearman", "target_CI"])
    threshold = {"davis": 7, "kiba": 12}.get(dataset)
    mse = np.mean((p - y) ** 2)
    return dict(MSE=mse, RMSE=sqrt(mse), MAE=np.abs(p - y).mean(), CI=ci,
                Pearson=np.corrcoef(y, p)[0, 1], Spearman=stats.spearmanr(y, p)[0],
                AP=average_precision_score(y > threshold, p) if threshold else np.nan,
                **targets.mean().to_dict())
