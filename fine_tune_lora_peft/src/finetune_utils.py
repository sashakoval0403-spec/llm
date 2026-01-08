import os
import random
import json
import numpy as np
import torch
import yaml


def set_seed(seed: int):
    """Ensure experiment reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_config(config: dict, out_dir: str):
    """Save training config for reproducibility."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save_text_examples(before_after: list, out_dir: str):
    """Save before/after generations."""
    with open(os.path.join(out_dir, "before_after_examples.jsonl"), "w", encoding="utf-8") as f:
        for rec in before_after:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
