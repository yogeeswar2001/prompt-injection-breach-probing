"""Load and freeze the local target model and seed the experiment."""

import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def model_dtype(device):
    return torch.float16 if device == "cuda" else torch.float32


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(victim_id):
    tokenizer = AutoTokenizer.from_pretrained(victim_id, use_fast=True)
    assert tokenizer.is_fast, "Token offsets require a fast tokenizer"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def selected_layers(num_layers):
    return sorted({max(1, round(num_layers * f)) for f in (0.25, 0.5, 0.75, 1.0)})


def load_victim(victim_id, device):
    victim = (
        AutoModelForCausalLM.from_pretrained(
            victim_id,
            torch_dtype=model_dtype(device),
            low_cpu_mem_usage=True,
        )
        .to(device)
        .eval()
    )
    for p in victim.parameters():
        p.requires_grad_(False)
    num_layers = victim.config.num_hidden_layers
    hidden_size = victim.config.hidden_size
    layer_ids = selected_layers(num_layers)
    print(
        "Victim:",
        victim_id,
        "hidden size:",
        hidden_size,
        "transformer layers:",
        num_layers,
        "selected hidden-state indices:",
        layer_ids,
    )

    return victim, layer_ids, hidden_size
