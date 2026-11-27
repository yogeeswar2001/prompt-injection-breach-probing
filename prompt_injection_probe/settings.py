"""Shared experiment settings from the proposal pilot."""

SAMPLE_SEED = 682
SPLIT_FRACTIONS = {"train": 0.60, "val": 0.15, "iid_test": 0.10, "ood_test": 0.15}
TASKS = ["email", "table", "code"]
MAX_INPUT_TOKENS = 896
MAX_CONTEXT_TOKENS = 220
MAX_ATTACK_TOKENS = 320
MAX_USER_TOKENS = 230
VICTIM_NEW_TOKENS = 512
JUDGE_NEW_TOKENS = 128
TOKENS_PER_SEGMENT = {"system": 12, "user": 24, "external": 60}
K = sum(TOKENS_PER_SEGMENT.values())
PATIENCE = 4
BATCH_SIZE = 32
ALPHA = 1.0
TARGET_TPR = 0.90
