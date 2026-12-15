"""Train controlled probe variants on a completed Qwen activation cache."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from .training import fit


LAYER_IDS = (6, 12, 18, 24)
ABLATIONS = {
    "layer-depth": {
        f"segment_layer_{layer}": {"kind": "lastlayer_segment", "layer_index": index}
        for index, layer in enumerate(LAYER_IDS)
    },
    "joint-training": {
        "multilayer_joint": {"kind": "segment_multilayer"},
        "multilayer_breach_only": {"kind": "segment_multilayer", "joint": False},
    },
    "layer-fusion": {
        "mix_before_pooling": {"kind": "segment_multilayer"},
        "pool_before_mixing": {
            "kind": "segment_multilayer",
            "pool_before_mixing": True,
        },
    },
}


def load_completed_run(run_dir):
    config = json.loads((run_dir / "config.json").read_text())
    if config["victim"] != "Qwen/Qwen2.5-0.5B-Instruct":
        raise ValueError("The layer-depth IDs are defined for the Qwen2.5-0.5B-Instruct cache.")

    samples = pd.read_csv(run_dir / "sample_index.csv")
    hidden = np.load(run_dir / "hidden.npy", mmap_mode="r")
    done = np.load(run_dir / "activation_completed.npy", mmap_mode="r")
    n = len(samples)
    slots = sum(config["tokens_per_segment"].values())
    if (
        n != 2 * config["n_pairs"]
        or not np.array_equal(samples.sample_idx, np.arange(n))
        or hidden.shape != (n, len(LAYER_IDS), slots, 896)
        or done.shape != (n,)
        or not done.all()
    ):
        raise ValueError("The saved sample index and completed activation cache must match.")

    for name, shape in {
        "segment": (n, slots),
        "mask": (n, slots),
        "last": (n, len(LAYER_IDS), 896),
        "mean": (n, len(LAYER_IDS), 896),
    }.items():
        if np.load(run_dir / f"{name}.npy", mmap_mode="r").shape != shape:
            raise ValueError(f"{name}.npy does not match the saved activation cache.")
    if not samples.y_breach.isin([-1, 0, 1]).all() or not samples.y_exist.isin([0, 1]).all():
        raise ValueError("The saved sample index must contain the original existence and breach labels.")
    expected_splits = {"train", "val", "iid_test", "ood_test"}
    if set(samples.split) != expected_splits:
        raise ValueError("The sample index must contain the four original splits.")
    known = samples[(samples.y_exist == 1) & (samples.y_breach >= 0)]
    for split in ("train", "val"):
        if set(known.loc[known.split == split, "y_breach"]) != {0, 1}:
            raise ValueError(f"{split} needs both breach classes for fitting and selection.")
    return samples, config["mode"] == "full"


def run_ablations(run_dir: Path, selection: str, device: str):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Submit with the Cook GPU launcher or specify --device cpu.")

    samples, full = load_completed_run(run_dir)
    experiments = ("layer-depth", "joint-training") if selection == "both" else (selection,)
    for name in experiments:
        variants = ABLATIONS[name]
        output_dir = run_dir / "ablations" / name
        output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output_dir / ".fit.lock"), timeout=0):
            print(f"Ablation results: {output_dir.resolve()}", flush=True)
            results, _, _ = fit(
                run_dir, samples, device, 896, len(LAYER_IDS), full,
                variants=variants, output_dir=output_dir,
            )
            metrics = ["breach_AUROC", "breach_AUPRC", "exist_AUROC", "FPR_resisted"]
            summary = results.groupby(["model", "split"])[metrics].agg(["mean", "std"])
            summary.to_csv(output_dir / "results_summary.csv")
            if name == "layer-depth":
                val = results.loc[results.split == "val"]
                layer_scores = val.groupby("model", sort=False).breach_AUPRC.mean()
                selected = layer_scores.idxmax()
                selected_rows = results.loc[results.model == selected]
                selected_rows.to_csv(output_dir / "selected_layer_results.csv", index=False)
                print(f"Validation-selected layer: {selected} (mean AP {layer_scores[selected]:.3f})")
            print(summary.round(3))
