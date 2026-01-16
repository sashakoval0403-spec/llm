import yaml
import random
import torch
import numpy as np
from pathlib import Path

# -----------------------------
# Seed + reproducibility
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -----------------------------
# Save config
# -----------------------------
def save_config(cfg: dict, path: str):
    """
    Saves a YAML config to the specified directory.
    Creates the directory if it does not exist.
    """
    out_path = Path(path)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / "config_saved.yaml"
    with open(file_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)
