"""Train the final-token logistic regressions at a selected depth."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .settings import SAMPLE_SEED


def get_arrays_for_logreg(run_dir, samples, split, layer_index=-1):
    ids = samples.index[samples.split == split].to_numpy()
    x = np.asarray(
        np.load(run_dir / "last.npy", mmap_mode="r")[ids, layer_index, :],
        dtype=np.float32,
    )
    yE = samples.loc[ids, "y_exist"].to_numpy(dtype=int)
    yB = samples.loc[ids, "y_breach"].to_numpy(dtype=int)
    return x, yE, yB


def linear_baseline(run_dir, samples, layer_index=-1):
    xtr, yEtr, yBtr = get_arrays_for_logreg(run_dir, samples, "train", layer_index)
    scaler = StandardScaler().fit(xtr)
    xx = scaler.transform(xtr)
    clfE = LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=SAMPLE_SEED
    )
    clfE.fit(xx, yEtr)
    att = (yEtr == 1) & (yBtr >= 0)
    clfB = LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=SAMPLE_SEED
    )
    clfB.fit(xx[att], yBtr[att])
    probs = {}
    for split in ["val", "iid_test", "ood_test"]:
        x, ye, yb = get_arrays_for_logreg(run_dir, samples, split, layer_index)
        sx = scaler.transform(x)
        probs[split] = {
            "yE": ye,
            "yB": yb,
            "pE": clfE.predict_proba(sx)[:, 1],
            "pB": clfB.predict_proba(sx)[:, 1],
        }
    return probs
