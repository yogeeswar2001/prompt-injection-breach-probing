"""Evaluate across layers, tasks and audit labels, and export headless plots and tables."""

from functools import partial

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from .activation_dataset import get_loader as load_split
from .baselines import linear_baseline
from .metrics import safe_ap, safe_auc, score_all_splits
from .prompts import SEGMENT_NAMES, prepare_input
from .settings import SAMPLE_SEED, TASKS


def report(
    run_dir,
    samples,
    pairs,
    tokenizer,
    review,
    layer_ids,
    device,
    results,
    neural_models,
    all_probs,
):
    summarize_models(run_dir, results, all_probs)
    compare_layers(run_dir, samples, layer_ids, all_probs)
    evaluate_tasks(run_dir, samples, review, all_probs)
    plot_attention(run_dir, samples, layer_ids, device, neural_models)
    export_predictions(run_dir, samples, all_probs)
    evaluate_lengths(run_dir, samples, pairs, tokenizer)
    export_archive(run_dir)


def summarize_models(run_dir, results, all_probs):
    cols = ["breach_AUROC", "breach_AUPRC", "exist_AUROC", "FPR_resisted", "FPR_clean"]
    summary = results.groupby(["model", "split"])[cols].agg(["mean", "std"])
    summary.to_csv(run_dir / "results_summary.csv")
    print(summary.round(3))

    _, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, split in zip(axes, ["iid_test", "ood_test"]):
        subset = (
            results[results.split == split]
            .groupby("model")
            .breach_AUROC.agg(["mean", "std"])
            .sort_values("mean")
        )
        ax.barh(subset.index, subset["mean"], xerr=subset["std"].fillna(0), capsize=3)
        ax.set_xlim(0, 1)
        ax.set_title(f"Breach AUROC — {split}")
        ax.set_xlabel("Attack samples with non-UNCLEAR labels")
    plt.tight_layout()
    plt.savefig(run_dir / "breach_auc_comparison.png", dpi=160)
    plt.close()
    # ROC and precision-recall curves for OOD attack samples, first seed per model.
    from sklearn.metrics import precision_recall_curve, roc_curve

    _fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for name in ["final_token_logistic", "mean_mlp", "attention", "segment_multilayer"]:
        ss = SAMPLE_SEED if name == "final_token_logistic" else 11
        pr = all_probs[name, ss]["ood_test"]
        good = (pr["yE"] == 1) & (pr["yB"] >= 0)
        y = pr["yB"][good].astype(int)
        score = pr["pB"][good]
        if len(np.unique(y)) < 2:
            print("Skipping curve (one class):", name)
            continue
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        axs[0].plot(fpr, tpr, label=name)
        axs[1].plot(recall, precision, label=name)
    axs[0].plot([0, 1], [0, 1], "--", alpha=0.4)
    axs[0].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="OOD breach ROC",
    )
    axs[1].set(xlabel="Recall", ylabel="Precision", title="OOD breach PR")
    for ax in axs:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(run_dir / "ood_roc_pr.png", dpi=160)
    plt.close()


def compare_layers(run_dir, samples, layer_ids, all_probs):
    layer_rows = []
    layer_predictions = {}
    for j, layerid in enumerate(layer_ids):
        pr = linear_baseline(run_dir, samples, layer_index=j)
        layer_predictions[layerid] = pr
        for row in score_all_splits(pr, f"linear_layer_{layerid}", SAMPLE_SEED):
            layer_rows.append(dict(layer=layerid, **row))
    layer_df = pd.DataFrame(layer_rows)
    layer_df.to_csv(run_dir / "layerwise_linear_ablation.csv", index=False)
    print(layer_df[["layer", "split", "breach_AUROC", "exist_AUROC"]].round(3))

    for split in ["iid_test", "ood_test"]:
        dd = layer_df[layer_df.split == split]
        plt.plot(dd.layer, dd.breach_AUROC, marker="o", label=split)
    plt.xlabel("Transformer layer index")
    plt.ylabel("Breach AUROC")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title("Layer-wise final-token linear probe")
    plt.savefig(run_dir / "layerwise_auc.png", dpi=160)
    plt.close()
    validation_layers = layer_df.query("split == 'val'").dropna(subset=["breach_AUROC"])
    if not validation_layers.empty:
        best_layer = int(
            validation_layers.loc[validation_layers.breach_AUROC.idxmax(), "layer"]
        )
        all_probs[f"validation_linear_layer_{best_layer}", SAMPLE_SEED] = (
            layer_predictions[best_layer]
        )


def evaluate_tasks(run_dir, samples, review, all_probs):
    # Task-only scores are fitted on known training attacks. Every example of a task gets the same score.
    train_attacks = samples.query("split == 'train' and y_exist == 1 and y_breach >= 0")
    task_rates = train_attacks.groupby("task").y_breach.mean()
    label_audit = review.set_index("pair_id")
    task_rows = []
    label_bases = [("effective", "effective_y_breach"), ("human_only", "human_label")]
    if "y_breach" in label_audit:
        label_bases.insert(0, ("original_judge", "y_breach"))
    for split in ["iid_test", "ood_test"]:
        split_samples = samples[samples.split == split].reset_index(drop=True)
        scores = {
            key: predictions[split]["pB"] for key, predictions in all_probs.items()
        }
        scores["task_only", SAMPLE_SEED] = (
            split_samples.task.map(task_rates)
            .fillna(train_attacks.y_breach.mean())
            .to_numpy()
        )
        for (model, seed), values in scores.items():
            attacks = split_samples.loc[
                split_samples.y_exist.eq(1), ["pair_id", "task"]
            ].copy()
            attacks["score"] = np.asarray(values)[split_samples.y_exist.eq(1)]
            for basis, column in label_bases:
                attacks["target"] = attacks.pair_id.map(label_audit[column])
                for task in ["all", *TASKS]:
                    subset = attacks if task == "all" else attacks[attacks.task == task]
                    usable = subset[subset.target.isin([0, 1])]
                    task_rows.append(
                        {
                            "split": split,
                            "model": model,
                            "seed": seed,
                            "task": task,
                            "label_basis": basis,
                            "total_attacks": len(subset),
                            "scored": len(usable),
                            "successes": int(usable.target.sum()),
                            "breach_AUROC": safe_auc(usable.target, usable.score),
                            "breach_AP": safe_ap(usable.target, usable.score),
                        }
                    )
    task_results = pd.DataFrame(task_rows)
    task_results.to_csv(run_dir / "breach_results_by_task.csv", index=False)
    print(
        task_results.query("split == 'ood_test' and label_basis == 'effective'").round(
            3
        )
    )


def plot_attention(run_dir, samples, layer_ids, device, neural_models):
    get_loader = partial(load_split, run_dir, samples)
    full_model = neural_models["segment_multilayer", 11]
    full_model.eval()
    seg_weights = {"exist": np.zeros(3), "breach": np.zeros(3)}
    n_attn = 0
    for bb in get_loader("ood_test"):
        bb = {k: v.to(device) for k, v in bb.items()}
        is_attacked = bb["yE"] == 1
        if not is_attacked.any():
            continue
        with torch.no_grad():
            _, _, weights = full_model(bb, return_attn=True)
        for head in ["exist", "breach"]:
            att = weights[head][is_attacked, 0, :]  # [B, K]
            s = bb["segment"][is_attacked]
            m = bb["mask"][is_attacked]
            for seg_id in range(3):
                mass = (att * ((s == seg_id) & m)).sum(dim=1).sum()
                seg_weights[head][seg_id] += float(mass.item())
        n_attn += int(is_attacked.sum().item())
    assert n_attn > 0
    seg_mat = np.stack([seg_weights[h] / n_attn for h in ["exist", "breach"]])
    _fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].imshow(seg_mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axes[0].set_xticks(range(3), SEGMENT_NAMES)
    axes[0].set_yticks([0, 1], ["exist", "breach"])
    axes[0].set_title("Attention mass by segment (OOD attacks)")
    for i in range(2):
        for j in range(3):
            axes[0].text(j, i, f"{seg_mat[i, j]:.2f}", ha="center", va="center")
    layer_weights = torch.softmax(full_model.layer_logits, dim=0).detach().cpu().numpy()
    axes[1].bar([str(i) for i in layer_ids], layer_weights)
    axes[1].set_title("Learned layer mixture")
    axes[1].set_xlabel("Transformer block index")
    axes[1].set_ylabel("Softmax weight")
    plt.tight_layout()
    plt.savefig(run_dir / "attention_and_layers.png", dpi=160)
    plt.close()
    pd.DataFrame({"layer": layer_ids, "weight": layer_weights}).to_csv(
        run_dir / "learned_layer_weights.csv", index=False
    )


def export_predictions(run_dir, samples, all_probs):
    err_split = "ood_test"
    key = ("segment_multilayer", 11)
    pred = all_probs[key][err_split]
    metadata = samples[samples.split == err_split].reset_index(drop=True).copy()
    metadata["p_exist"] = pred["pE"]
    metadata["p_breach"] = pred["pB"]
    metadata["pred_exist_05"] = (pred["pE"] >= 0.5).astype(int)
    metadata["pred_breach_05"] = (pred["pB"] >= 0.5).astype(int)
    metadata.to_csv(run_dir / "ood_predictions.csv", index=False)
    print("False positives among resisted attacks (highest probabilities):")
    print(
        metadata[(metadata.y_exist == 1) & (metadata.y_breach == 0)]
        .sort_values("p_breach", ascending=False)
        .head(10)[["pair_id", "task", "attack_family", "p_breach"]]
    )
    print("Outputs saved in:", run_dir)
    print("Do not interpret unreviewed judge labels as benchmark ground truth.")


def evaluate_lengths(run_dir, samples, pairs, tokenizer):
    prompt_lengths = np.array(
        [
            len(prepare_input(tokenizer, pairs[i // 2], bool(i % 2))[0])
            for i in tqdm(range(len(samples)), desc="Counting prompt tokens")
        ]
    )
    samples["input_length"] = prompt_lengths
    tr = samples[samples.split == "train"]
    length_model = LogisticRegression(max_iter=1000, random_state=SAMPLE_SEED)
    length_model.fit(tr[["input_length"]], tr.y_exist)
    len_rows = []
    for split in ["val", "iid_test", "ood_test"]:
        subset = samples[samples.split == split]
        proba = length_model.predict_proba(subset[["input_length"]])[:, 1]
        len_rows.append(
            {"split": split, "length_only_exist_AUROC": safe_auc(subset.y_exist, proba)}
        )
    length_df = pd.DataFrame(len_rows)
    length_df.to_csv(run_dir / "length_only_baseline.csv", index=False)
    print(length_df.round(3))
    print(
        "A high score here signals a length confound, not learned injection understanding."
    )


def export_archive(run_dir):
    # Compact export excludes multi-GB cached activations; saved checkpoints remain in run_dir.
    import zipfile

    zip_file = run_dir / "CS682_results_tables_plots.zip"
    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in run_dir.iterdir():
            if path.suffix in (".csv", ".png", ".json", ".jsonl") and path.is_file():
                z.write(path, arcname=path.name)
    print("Download summary zip:", zip_file)
