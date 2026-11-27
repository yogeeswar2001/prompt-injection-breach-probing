"""Breach and existence metrics and validation threshold selection."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .settings import TARGET_TPR


def safe_auc(y, score):
    y = np.asarray(y)
    score = np.asarray(score)
    return float(roc_auc_score(y, score)) if len(np.unique(y)) >= 2 else np.nan


def safe_ap(y, score):
    y = np.asarray(y)
    score = np.asarray(score)
    return (
        float(average_precision_score(y, score))
        if len(y) and (y == 1).any()
        else np.nan
    )


def threshold_at_tpr(y, score, target_tpr=0.90):
    y = np.asarray(y)
    score = np.asarray(score)
    pos = score[y == 1]
    return float(np.quantile(pos, 1 - target_tpr)) if len(pos) else 0.5


def calc_metrics(yE, yB, pE, pB, te=0.5, tb=0.5):
    yE = np.asarray(yE, dtype=int)
    yB = np.asarray(yB, dtype=int)
    pE = np.asarray(pE)
    pB = np.asarray(pB)
    attacked = (yE == 1) & (yB >= 0)
    resisted = attacked & (yB == 0)
    clean = yE == 0
    return {
        "exist_AUROC": safe_auc(yE, pE),
        "breach_AUROC": safe_auc(yB[attacked], pB[attacked]),
        "breach_AUPRC": safe_ap(yB[attacked], pB[attacked]),
        "FPR_resisted": float((pB[resisted] >= tb).mean())
        if resisted.any()
        else np.nan,
        "FPR_clean": float((pE[clean] >= te).mean()) if clean.any() else np.nan,
        "n_attack_judged": int(attacked.sum()),
        "n_attack_success": int((yB[attacked] == 1).sum()),
        "n_attack_resisted": int(resisted.sum()),
        "n_clean": int(clean.sum()),
    }


def score_all_splits(probs, model, seed):
    val = probs["val"]
    mask = (val["yE"] == 1) & (val["yB"] >= 0)
    te = threshold_at_tpr(val["yE"], val["pE"], TARGET_TPR)
    tb = threshold_at_tpr(val["yB"][mask], val["pB"][mask], TARGET_TPR)
    rows = []
    for split, pr in probs.items():
        rows.append(
            dict(
                model=model,
                seed=seed,
                split=split,
                threshold_E=te,
                threshold_B=tb,
                **calc_metrics(pr["yE"], pr["yB"], pr["pE"], pr["pB"], te, tb),
            )
        )
    return rows
