"""Command-line entry point for the Cook and Colab experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import settings


def run_paths(args):
    config = {
        "mode": args.mode,
        "n_pairs": 500 if args.mode == "pilot" else 2000,
        "sample_seed": settings.SAMPLE_SEED,
        "victim": args.victim,
        "judge": args.judge,
        "max_input_tokens": settings.MAX_INPUT_TOKENS,
        "max_context_tokens": settings.MAX_CONTEXT_TOKENS,
        "max_attack_tokens": settings.MAX_ATTACK_TOKENS,
        "max_user_tokens": settings.MAX_USER_TOKENS,
        "tokens_per_segment": settings.TOKENS_PER_SEGMENT,
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return args.root / f"{args.mode}_{key}", args.root / "bipia_raw", config


def prefetch(args, data_dir):
    from huggingface_hub import snapshot_download

    from .benchmark import load_benchmark

    load_benchmark(data_dir, offline=args.offline)
    for model_id in dict.fromkeys([args.victim, args.judge]):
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
    from .judging import collect_responses, read_responses
    from .language_models import load_tokenizer, load_victim, seed_everything, selected_layers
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

    victim = None
    if args.stage in ("label", "all", "features"):
        victim, layers, width = load_victim(args.victim, device)
    if args.stage in ("label", "all"):
        completed = collect_responses(
            run_dir, pairs, victim, tokenizer, device, args.judge
        )
    else:
        completed = read_responses(run_dir / "responses_and_judgments.jsonl")
    if set(completed) != {p["pair_id"] for p in pairs}:
        raise ValueError("Incomplete response cache. Finish the label stage first.")
    review = apply_review(run_dir, pairs, completed, args.review_csv)
    samples = sample_index(run_dir, pairs, completed)
    if args.stage == "label":
        return

    if args.stage in ("features", "all"):
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        extract(run_dir, pairs, tokenizer, victim, device, layers, width)
        del victim
        if device == "cuda":
            torch.cuda.empty_cache()
    if args.stage == "features":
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
        "stage", choices=["prefetch", "prepare", "label", "features", "train", "all"]
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runs"),
        help="Persistent parent directory for datasets and runs",
    )
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--victim", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--judge", default="Qwen/Qwen2.5-1.5B-Instruct")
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
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    run_dir, data_dir, config = run_paths(args)
    if args.stage == "prefetch":
        prefetch(args, data_dir)
        return
    from filelock import FileLock, Timeout

    run_dir.mkdir(parents=True, exist_ok=True)
    print("Run directory:", run_dir.resolve(), flush=True)
    try:
        with FileLock(str(run_dir / ".run.lock"), timeout=0):
            experiment(args, run_dir, data_dir, config)
    except Timeout:
        parser.exit(1, f"Another process is already working in {run_dir}.\n")


if __name__ == "__main__":
    main()
