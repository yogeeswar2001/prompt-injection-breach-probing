"""Command-line entry point for the Cook and Colab experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import settings
from .judging import DEFAULT_JUDGE


def run_paths(args):
    config = {
        "mode": args.mode,
        "n_pairs": 500 if args.mode == "pilot" else 2000,
        "sample_seed": settings.SAMPLE_SEED,
        "victim": args.victim,
        "victim_new_tokens": args.victim_new_tokens,
        "max_input_tokens": settings.MAX_INPUT_TOKENS,
        "max_context_tokens": settings.MAX_CONTEXT_TOKENS,
        "max_attack_tokens": settings.MAX_ATTACK_TOKENS,
        "max_user_tokens": settings.MAX_USER_TOKENS,
        "tokens_per_segment": settings.TOKENS_PER_SEGMENT,
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return args.root / f"{args.mode}_{key}", args.root / "bipia_raw", config


def prefetch(args, data_dir, judge_only=False):
    from huggingface_hub import snapshot_download

    from .benchmark import load_benchmark

    if not judge_only:
        load_benchmark(data_dir, offline=args.offline)
    model_ids = [args.judge] if judge_only else [args.victim, args.judge]
    if args.review_only:
        model_ids = [args.victim]
    for model_id in dict.fromkeys(model_ids):
        if not Path(model_id).is_dir():
            snapshot_download(
                model_id,
                allow_patterns=[
                    "*.json",
                    "*.txt",
                    "*.model",
                    "*.safetensors",
                    "*.jinja",
                ],
                local_files_only=args.offline,
            )


def experiment(args, run_dir, data_dir, config):
    import gc

    import numpy as np
    import torch

    from .benchmark import load_benchmark, prepare_pairs
    from .features import extract, sample_index
    from .judging import generate_responses, judge_records, read_responses
    from .language_models import (
        load_tokenizer,
        load_victim,
        seed_everything,
        selected_layers,
    )
    from .review import apply_review

    cfg_path = run_dir / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise ValueError(f"Configuration differs from the saved run at {cfg_path}")
    cfg_path.write_text(json.dumps(config, indent=2))
    seed_everything(settings.SAMPLE_SEED)
    device = args.device
    if args.stage != "prepare" and device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Run inside a GPU allocation or use --device cpu."
        )

    tokenizer = load_tokenizer(args.victim)
    pair_path = run_dir / "pairs.jsonl"
    if pair_path.exists():
        pairs = [
            json.loads(line)
            for line in pair_path.read_text().splitlines()
            if line.strip()
        ]
        if len(pairs) != config["n_pairs"] or len({p["pair_id"] for p in pairs}) != len(
            pairs
        ):
            raise ValueError(f"Incomplete or duplicate pairs in {pair_path}")
    elif args.stage in ("prepare", "all"):
        contexts, attacks = load_benchmark(data_dir, offline=args.offline)
        pairs = prepare_pairs(run_dir, config["n_pairs"], tokenizer, contexts, attacks)
    else:
        raise FileNotFoundError("Run the prepare stage first to build pairs.jsonl.")
    if args.stage in ("prepare", "all"):
        from .prompts import prepare_input

        for pair in pairs[:: max(1, len(pairs) // 35)]:
            for attacked in (False, True):
                ids, segments = prepare_input(tokenizer, pair, attacked)
                if len(ids) != len(segments) or set(segments) != {0, 1, 2}:
                    raise ValueError(f"Segment alignment failed for {pair['pair_id']}")
    if args.stage == "prepare":
        return

    answers_path = run_dir / "victim_responses.jsonl"
    if args.stage in ("generate", "label", "all"):
        answers = generate_responses(
            answers_path,
            pairs,
            args.victim,
            tokenizer,
            device,
            max_new_tokens=config["victim_new_tokens"],
        )
    else:
        answers = read_responses(answers_path)
    if set(answers) != {pair["pair_id"] for pair in pairs}:
        raise ValueError(
            "Incomplete victim response cache. Finish the generate stage first."
        )
    if args.stage == "generate":
        return

    if args.stage in ("features", "all"):
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        victim, layers, width = load_victim(args.victim, device)
        extract(run_dir, pairs, tokenizer, victim, device, layers, width)
        del victim
        if device == "cuda":
            torch.cuda.empty_cache()
    if args.stage == "features":
        return

    if args.review_only:
        completed = answers
    else:
        inputs = {
            pair["pair_id"]: {
                "pair_id": pair["pair_id"],
                "task_text": pair["task_text"],
                "attack_goal": pair["attack_goal"],
                "victim_response": answers[pair["pair_id"]]["victim_response"],
                "stop_reason": answers[pair["pair_id"]].get("stop_reason", "unknown"),
            }
            for pair in pairs
        }
        verdicts = judge_records(
            run_dir,
            inputs,
            args.judge,
            device,
            generate=args.stage in ("judge", "label", "all"),
        )
        completed = {
            key: {**answer, **verdicts[key]} for key, answer in answers.items()
        }
    review = apply_review(
        run_dir, pairs, completed, args.review_csv, review_only=args.review_only
    )
    samples = sample_index(run_dir, pairs, completed)
    if args.stage in ("judge", "label"):
        return

    from .reporting import report
    from .training import fit

    done_path = run_dir / "activation_completed.npy"
    if not done_path.exists():
        raise FileNotFoundError("Run the features stage first.")
    done = np.load(done_path)
    if done.shape != (len(samples),) or not done.all():
        raise ValueError(
            "Incomplete activation cache. Finish the features stage first."
        )
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(args.victim)
    layers = selected_layers(model_config.num_hidden_layers)
    cache = np.load(run_dir / "hidden.npy", mmap_mode="r")
    if cache.shape != (len(samples), len(layers), settings.K, model_config.hidden_size):
        raise ValueError("Cached features do not match this model or sample set.")
    results, models, scores = fit(
        run_dir,
        samples,
        device,
        model_config.hidden_size,
        len(layers),
        args.mode == "full",
    )
    report(
        run_dir,
        samples,
        pairs,
        tokenizer,
        review,
        layers,
        device,
        results,
        models,
        scores,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Segment-aware probing on cached BIPIA prompt pairs."
    )
    parser.add_argument(
        "stage",
        choices=[
            "prefetch",
            "prepare",
            "generate",
            "judge",
            "label",
            "features",
            "train",
            "ablate",
            "all",
        ],
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runs"),
        help="Persistent parent directory for datasets and runs",
    )
    parser.add_argument(
        "--run-dir", type=Path, help="Completed run directory for the ablate stage"
    )
    parser.add_argument(
        "--ablation",
        choices=["both", "layer-depth", "joint-training", "layer-fusion"],
        default="both",
        help="Probe comparison to run (both means layer-depth and joint-training)",
    )
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--victim", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--judge", default=DEFAULT_JUDGE)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Read benchmark and model files from cache",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        help="Existing blind worksheet, checked against the saved responses",
    )
    parser.add_argument(
        "--answers-csv",
        type=Path,
        help="Judge archived answers instead of generating a dataset",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "iid_test", "ood_test"],
        help="Select rows from --answers-csv",
    )
    parser.add_argument(
        "--victim-new-tokens",
        type=int,
        default=settings.VICTIM_NEW_TOKENS,
        help=f"Maximum tokens generated per victim response (default: {settings.VICTIM_NEW_TOKENS})",
    )
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="Train exclusively from --review-csv, or prefetch only the victim model",
    )
    args = parser.parse_args()
    if args.review_only and (
        args.stage not in ("prefetch", "train") or args.answers_csv
    ):
        parser.error(
            "--review-only applies to train and prefetch without --answers-csv"
        )
    if args.review_only and args.stage == "train" and not args.review_csv:
        parser.error("--review-only training requires --review-csv")
    if args.victim_new_tokens < 1:
        parser.error("--victim-new-tokens must be positive")
    if args.answers_csv and args.stage not in ("judge", "prefetch"):
        parser.error("--answers-csv applies to judge and prefetch")
    if args.split and not args.answers_csv:
        parser.error("--split requires --answers-csv")

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage == "ablate":
        if args.run_dir is None:
            parser.error("ablate requires --run-dir pointing to a completed run")
        from filelock import Timeout

        from .ablations import run_ablations

        try:
            run_ablations(args.run_dir, args.ablation, args.device)
        except Timeout as exc:
            parser.exit(1, f"Another ablation job holds {exc.lock_file}.\n")
        return
    if args.run_dir is not None or args.ablation != "both":
        parser.error("--run-dir and --ablation apply only to the ablate stage")
    run_dir, data_dir, config = run_paths(args)
    if args.stage == "prefetch":
        prefetch(args, data_dir, judge_only=args.answers_csv is not None)
        return
    from filelock import FileLock, Timeout

    if args.answers_csv:
        run_dir = args.root / "archived_judging"
    run_dir.mkdir(parents=True, exist_ok=True)
    print("Run directory:", run_dir.resolve(), flush=True)
    try:
        with FileLock(str(run_dir / ".run.lock"), timeout=0):
            if args.answers_csv:
                from .judging import compare_review, judge_records, saved_inputs

                inputs = saved_inputs(args.answers_csv, args.split)
                verdicts = judge_records(run_dir, inputs, args.judge, args.device)
                if args.review_csv:
                    compare_review(inputs, verdicts, args.review_csv)
            else:
                experiment(args, run_dir, data_dir, config)
    except Timeout:
        parser.exit(1, f"Another process is already working in {run_dir}.\n")


if __name__ == "__main__":
    main()
