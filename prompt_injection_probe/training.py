"""Fit the neural probes and baselines with validation-based checkpoint selection."""

import hashlib
import io
import json
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn

from .baselines import linear_baseline
from .activation_dataset import get_loader as load_split
from .metrics import safe_ap, safe_auc, score_all_splits
from .language_models import seed_everything
from .probes import Probe
from .settings import ALPHA, PATIENCE, SAMPLE_SEED


def fit(
    run_dir,
    samples,
    device,
    hidden_size,
    n_layers,
    full,
    *,
    variants=None,
    output_dir=None,
):
    seeds = [11, 22, 33] if full else [11]
    max_epochs = 25 if full else 14
    output_dir = run_dir if output_dir is None else output_dir
    get_loader = partial(load_split, run_dir, samples)
    all_rows = []
    all_probs = {}
    if variants is None:
        kinds = ["mean_mlp", "attention", "segment_multilayer"]
        if full:
            kinds += ["multilayer_no_segment", "lastlayer_segment"]
        variants = {kind: {"kind": kind} for kind in kinds}
        log_probas = linear_baseline(run_dir, samples)
        all_probs["final_token_logistic", SAMPLE_SEED] = log_probas
        all_rows += score_all_splits(log_probas, "final_token_logistic", SAMPLE_SEED)
        print(pd.DataFrame(all_rows).round(3))
    train_labels = samples[samples.split == "train"]
    known = train_labels[
        (train_labels.y_exist == 1) & (train_labels.y_breach >= 0)
    ].y_breach
    if known.nunique() < 2:
        raise RuntimeError(
            "Breach training labels have only one class. "
            "Audit judgments or try a different victim model; otherwise AUROC is undefined."
        )
    positive_weight = float((known == 0).sum() / max(1, (known == 1).sum()))
    positive_weight = float(np.clip(positive_weight, 0.1, 10.0))
    print(
        "Training breach label distribution:",
        known.value_counts().to_dict(),
        "breach positive weight:",
        positive_weight,
    )

    def move_batch(batch):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    bceE = nn.BCEWithLogitsLoss()
    bceB = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))

    def compute_loss(logits, bb, joint):
        le, lb = logits
        attacked = (bb["yE"] == 1) & (bb["yB"] >= 0)
        if not joint:
            if not attacked.any():
                return None
            return ALPHA * bceB(lb[attacked], bb["yB"][attacked])
        lossB = (
            bceB(lb[attacked], bb["yB"][attacked]) if attacked.any() else le.sum() * 0.0
        )
        return bceE(le, bb["yE"]) + ALPHA * lossB

    @torch.no_grad()
    def predict_probe(model, split):
        model.eval()
        items = {"yE": [], "yB": [], "pE": [], "pB": []}
        for batch in get_loader(split):
            bb = move_batch(batch)
            le, lb = model(bb)
            for k, v in [
                ("yE", bb["yE"]),
                ("yB", bb["yB"]),
                ("pE", torch.sigmoid(le)),
                ("pB", torch.sigmoid(lb)),
            ]:
                items[k].append(v.detach().cpu().numpy())
        return {k: np.concatenate(v) for k, v in items.items()}

    def build_probe(spec):
        return Probe(
            spec["kind"],
            hidden_size,
            n_layers,
            layer_index=spec.get("layer_index", -1),
            pool_before_mixing=spec.get("pool_before_mixing", False),
        ).to(device)

    def train_probe(spec, seed):
        seed_everything(seed)
        model = build_probe(spec)
        joint = spec.get("joint", True)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
        best_state = None
        best_score = -float("inf")
        patience = 0
        hist = []
        for epoch in range(max_epochs):
            model.train()
            losses = []
            for batch in get_loader("train", shuffle=True):
                bb = move_batch(batch)
                opt.zero_grad(set_to_none=True)
                logits = model(bb)
                loss = compute_loss(logits, bb, joint)
                if loss is None:
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            v = predict_probe(model, "val")
            mask = (v["yE"] == 1) & (v["yB"] >= 0)
            # Select by validation breach AUPRC only if both breach classes occur.
            ap = safe_ap(v["yB"][mask], v["pB"][mask])
            au = safe_auc(v["yE"], v["pE"]) if joint else np.nan
            score = ap if len(np.unique(v["yB"][mask])) == 2 else au
            hist.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": np.mean(losses),
                    "val_breach_AP": ap,
                    "val_exist_AUROC": au,
                }
            )
            if np.isfinite(score) and score > best_score + 1e-4:
                best_score = score
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                patience = 0
            else:
                patience += 1
                if patience >= PATIENCE:
                    break
        assert best_state is not None
        model.load_state_dict(best_state)
        return model, pd.DataFrame(hist)

    neural_models = {}
    # Checkpoint completed fits across Cook allocations. Audit-only test changes
    # can reuse weights, while training/validation label changes require refitting.
    fit_rows = samples[samples.split.isin(["train", "val"])]
    fingerprint = hashlib.sha256(fit_rows.to_csv(index=False).encode()).hexdigest()
    if output_dir != run_dir:
        fingerprint = hashlib.sha256(
            (fingerprint + json.dumps(variants, sort_keys=True)).encode()
        ).hexdigest()
    progress = output_dir / "training_progress" / fingerprint
    progress.mkdir(parents=True, exist_ok=True)
    for name, spec in variants.items():
        joint = spec.get("joint", True)
        for seed in seeds:
            print("Training", name, "seed=", seed)
            checkpoint = progress / f"{name}_{seed}.pt"
            if checkpoint.exists():
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = build_probe(spec)
                model.load_state_dict(saved["weights"])
                hist = pd.read_json(io.StringIO(saved["history"]), orient="split")
                print("Resumed completed fit:", name, seed)
            else:
                model, hist = train_probe(spec, seed)
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "history": hist.to_json(orient="split"),
                    },
                    temporary,
                )
                temporary.replace(checkpoint)
            key = (name, seed)
            neural_models[key] = model
            probs = {
                split: predict_probe(model, split)
                for split in ["val", "iid_test", "ood_test"]
            }
            all_probs[key] = probs
            rows = score_all_splits(probs, name, seed)
            if not joint:
                for row in rows:
                    row.update(exist_AUROC=np.nan, FPR_clean=np.nan, threshold_E=np.nan)
            all_rows.extend(rows)
            torch.save(model.state_dict(), output_dir / f"{name}_{seed}.pt")
            hist.to_csv(output_dir / f"training_history_{name}_{seed}.csv", index=False)

    results = pd.DataFrame(all_rows)
    results.to_csv(output_dir / "results_by_seed.csv", index=False)
    print(
        results[
            [
                "model",
                "seed",
                "split",
                "breach_AUROC",
                "breach_AUPRC",
                "exist_AUROC",
                "FPR_resisted",
                "FPR_clean",
            ]
        ].round(3)
    )

    return results, neural_models, all_probs
