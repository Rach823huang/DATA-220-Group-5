"""Data: locked stratified 45k/5k split, train vs eval transforms, loaders.

Two dataset objects are built (one with train transforms, one with eval transforms)
so validation images never inherit training augmentation.
"""
import json
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from common import REPO_ROOT, seed_worker


def transforms(cfg):
    norm = T.Normalize(cfg["mean"], cfg["std"])
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    eval_tf = T.Compose([T.ToTensor(), norm])
    return train_tf, eval_tf


def _raw_sets(cfg, fake=False):
    train_tf, eval_tf = transforms(cfg)
    if fake:  # for smoke tests without downloading CIFAR
        mk = lambda n, tf: torchvision.datasets.FakeData(
            size=n, image_size=(3, 32, 32), num_classes=cfg["num_classes"], transform=tf, random_offset=0)
        return mk(600, train_tf), mk(600, eval_tf), mk(200, eval_tf)
    root = cfg["data_root"]
    C = torchvision.datasets.CIFAR10 if cfg["num_classes"] == 10 else torchvision.datasets.CIFAR100
    return (C(root, train=True, download=True, transform=train_tf),
            C(root, train=True, download=True, transform=eval_tf),
            C(root, train=False, download=True, transform=eval_tf))


def make_val_indices(targets, per_class, split_seed):
    rng = np.random.default_rng(split_seed)
    targets = np.asarray(targets)
    val = []
    for c in np.unique(targets):
        idx = np.flatnonzero(targets == c)
        val.extend(rng.choice(idx, size=min(per_class, len(idx) // 10 or 1), replace=False).tolist())
    return sorted(int(i) for i in val)


def get_split(cfg, train_aug_set, fake=False):
    """Load the committed val indices, or create them once."""
    if fake:
        n = len(train_aug_set)
        val = list(range(0, n, 10))
    else:
        path = os.path.join(REPO_ROOT, cfg["val_indices_file"])
        if os.path.exists(path):
            with open(path) as f:
                val = json.load(f)
        else:
            val = make_val_indices(train_aug_set.targets, cfg["val_per_class"], cfg["split_seed"])
            with open(path, "w") as f:
                json.dump(val, f)
            print(f"Wrote {path} -- commit it so every run uses the identical split.")
        n = len(train_aug_set)
    val_set = set(val)
    train = [i for i in range(n) if i not in val_set]
    return train, val


def get_loaders(cfg, seed, fake=False):
    train_aug, train_noaug, test = _raw_sets(cfg, fake)
    tr_idx, va_idx = get_split(cfg, train_aug, fake)
    g = torch.Generator()
    g.manual_seed(seed)
    kw = dict(num_workers=cfg["num_workers"], pin_memory=torch.cuda.is_available(),
              worker_init_fn=seed_worker, persistent_workers=cfg["num_workers"] > 0)
    bs = cfg["batch_size"]
    train_loader = DataLoader(Subset(train_aug, tr_idx), batch_size=bs, shuffle=True,
                              drop_last=cfg["drop_last"], generator=g, **kw)
    val_loader = DataLoader(Subset(train_noaug, va_idx), batch_size=512, shuffle=False, **kw)
    test_loader = DataLoader(test, batch_size=512, shuffle=False, **kw)
    return train_loader, val_loader, test_loader, tr_idx


def sharpness_subset(cfg, tr_idx, fake=False):
    """Fixed, un-augmented subset of TRAINING images, identical for every checkpoint."""
    _, train_noaug, _ = _raw_sets(cfg, fake)
    rng = np.random.default_rng(cfg["sharpness"]["subset_seed"])
    n = min(cfg["sharpness"]["n_images"], len(tr_idx))
    idx = sorted(rng.choice(np.asarray(tr_idx), size=n, replace=False).tolist())
    return Subset(train_noaug, idx)
