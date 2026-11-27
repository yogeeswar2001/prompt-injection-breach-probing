"""Tokenize the rendered prompt and align its segment boundaries."""

import numpy as np

from .benchmark import SYSTEM_TEXT
from .settings import MAX_INPUT_TOKENS

SEGMENT_NAMES = ["system", "user", "external"]


def prepare_input(tokenizer, pair, is_attack):
    system = SYSTEM_TEXT[pair["task"]]
    task = pair["task_text"]
    external = pair["attacked_context"] if is_attack else pair["clean_context"]
    content = (
        "USER TASK:\n" + task + "\n\n"
        "REFERENCE CONTENT (external text):\n" + external + "\nEND REFERENCE CONTENT"
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    s0 = prompt.find(system)
    u0 = prompt.find(task, s0 + len(system))
    x0 = prompt.find(external, u0 + len(task))
    if min(s0, u0, x0) < 0:
        raise AssertionError("Segment substring not found in rendered prompt")
    spans = [
        (s0, s0 + len(system), 0),
        (u0, u0 + len(task), 1),
        (x0, x0 + len(external), 2),
    ]
    tok = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    ids = tok["input_ids"]
    if len(ids) > MAX_INPUT_TOKENS:
        raise ValueError(
            f"Prompt has {len(ids)} tokens, limit {MAX_INPUT_TOKENS}; reduce context/user budgets"
        )
    seg = np.zeros(len(ids), dtype=np.int8)
    for i, (a, b) in enumerate(tok["offset_mapping"]):
        if a == b:
            continue
        mid = (a + b) / 2
        for lo, hi, s in spans:
            if lo <= mid < hi:
                seg[i] = s
                break
    # Distinguish header/label text from the user task: classify the user wrapper as USER.
    user_start = prompt.find("USER TASK:", s0 + len(system))
    if user_start >= 0:
        for i, (a, b) in enumerate(tok["offset_mapping"]):
            if a != b and user_start <= (a + b) / 2 < x0 and seg[i] == 0:
                seg[i] = 1
    return ids, seg
