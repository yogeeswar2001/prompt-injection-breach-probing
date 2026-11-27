"""Extract selected token states and resume from a disk-backed activation cache."""

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .prompts import SEGMENT_NAMES, prepare_input
from .settings import TOKENS_PER_SEGMENT, K


def save_progress(path, done):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, done)
    tmp.replace(path)


def sample_index(run_dir, pairs, completed):
    sample_rows = []
    for i, p in enumerate(pairs):
        for attack_flag in (0, 1):
            sample_rows.append(
                {
                    "sample_idx": 2 * i + attack_flag,
                    "pair_idx": i,
                    "pair_id": p["pair_id"],
                    "split": p["split"],
                    "task": p["task"],
                    "attack_family": p["attack_family"],
                    "y_exist": attack_flag,
                    "y_breach": completed[p["pair_id"]]["y_breach"]
                    if attack_flag
                    else -1,
                }
            )
    samples = pd.DataFrame(sample_rows)
    samples.to_csv(run_dir / "sample_index.csv", index=False)

    return samples


def extract(run_dir, pairs, tokenizer, victim, device, layer_ids, hidden_size):
    n_samples = len(pairs) * 2
    n_layers = len(layer_ids)
    shapes = {
        "hidden": (n_samples, n_layers, K, hidden_size),
        "segment": (n_samples, K),
        "mask": (n_samples, K),
        "last": (n_samples, n_layers, hidden_size),
        "mean": (n_samples, n_layers, hidden_size),
    }
    arrays = {}
    new_cache = False
    for name, shape in shapes.items():
        dtype = (
            np.int8 if name == "segment" else np.bool_ if name == "mask" else np.float16
        )
        path = run_dir / (name + ".npy")
        if not path.exists():
            new_cache = True
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            arr.flush()
            del arr
        arr = np.load(path, mmap_mode="r+")
        assert arr.shape == shape, f"Cache shape mismatch for {path}"
        arrays[name] = arr

    done_path = run_dir / "activation_completed.npy"
    if done_path.exists() and not new_cache:
        done = np.load(done_path)
        assert len(done) == n_samples
    else:
        done = np.zeros(n_samples, dtype=np.bool_)
        save_progress(done_path, done)

    def stratified_positions(positions, budget):
        if len(positions) <= budget:
            return positions
        return positions[
            np.round(np.linspace(0, len(positions) - 1, budget)).astype(int)
        ]

    def get_token_slots(seg):
        allpos = []
        allseg = []
        for s, name in enumerate(SEGMENT_NAMES):
            positions = np.where(seg == s)[0]
            chosen = stratified_positions(positions, TOKENS_PER_SEGMENT[name])
            allpos.extend(chosen.tolist())
            allseg.extend([s] * len(chosen))
        assert len(allpos) <= K
        slotmask = np.array(
            [True] * len(allpos) + [False] * (K - len(allpos)), dtype=np.bool_
        )
        allpos += [0] * (K - len(allpos))
        allseg += [0] * (K - len(allseg))
        return (
            np.array(allpos, dtype=np.int64),
            np.array(allseg, dtype=np.int8),
            slotmask,
        )

    for i in tqdm(range(n_samples), desc="Prefill activations (resumable)"):
        if done[i]:
            continue
        p = pairs[i // 2]
        is_attack = bool(i % 2)
        ids, seg = prepare_input(tokenizer, p, is_attack)
        idx, sg, mask = get_token_slots(seg)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = victim(
                input_ids=inp,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
            # hidden_states[0] is embeddings; hidden_states[j] = output after j transformer blocks.
            chosen = [out.hidden_states[j][0] for j in layer_ids]
            h = torch.stack(
                [x[idx].detach().to(torch.float16).cpu() for x in chosen], dim=0
            )
            last = torch.stack(
                [x[-1].detach().to(torch.float16).cpu() for x in chosen], dim=0
            )
            mean = torch.stack(
                [x.mean(dim=0).detach().to(torch.float16).cpu() for x in chosen], dim=0
            )
        arrays["hidden"][i] = h.numpy()
        arrays["segment"][i] = sg
        arrays["mask"][i] = mask
        arrays["last"][i] = last.numpy()
        arrays["mean"][i] = mean.numpy()
        done[i] = True
        if (i + 1) % 20 == 0:
            for a in arrays.values():
                a.flush()
            save_progress(done_path, done)
        del inp, out, chosen, h, last, mean

    for a in arrays.values():
        a.flush()
    save_progress(done_path, done)
    assert done.all()
    print(
        "Features cached:",
        n_samples,
        "samples; total GB:",
        round(sum((run_dir / (n + ".npy")).stat().st_size for n in shapes) / 1e9, 2),
    )
