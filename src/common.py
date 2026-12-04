"""Shared helpers: config loading, seeding, run naming, git hash."""
import os
import random
import subprocess

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.path.join(REPO_ROOT, "configs", "protocol.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    """Seed controls weight init, data order and augmentation for every optimizer."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def run_name(dataset, optimizer, lr, seed):
    return f"{dataset}_{optimizer}_lr{lr:g}_seed{seed}"


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"
