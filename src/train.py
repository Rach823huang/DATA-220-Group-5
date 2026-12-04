"""One training script for all three optimizers.

Example:
  python src/train.py --optimizer sfadamw --lr 2.5e-3 --seed 0 --phase B
  python src/train.py --optimizer sgd --lr 0.1 --seed 0 --phase A --epochs 5   # sanity run
  python src/train.py --optimizer adamw --lr 1e-3 --seed 0 --fake_data --epochs 1 --limit_batches 3  # smoke test
"""
import argparse
import csv
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, set_seed, run_name, git_commit  # noqa: E402
from data import get_loaders  # noqa: E402
from model import resnet18_cifar, count_params  # noqa: E402
from optim import build_optimizer, current_lr, optimizer_state_bytes  # noqa: E402


@torch.no_grad()
def recalibrate_bn(model, loader, n_batches, device, limit=None):
    """Recompute BatchNorm running stats at the CURRENT weights (needed for Schedule-Free,
    whose evaluation weights x differ from the training weights y the stats were tracked on).
    Uses an exact cumulative average (momentum=None) over n_batches, no gradient updates."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    old = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    n = n_batches if limit is None else min(n_batches, limit)
    for i, (x, _) in enumerate(loader):
        if i >= n:
            break
        model(x.to(device, non_blocking=True))
    for m, mo in zip(bns, old):
        m.momentum = mo


@torch.no_grad()
def evaluate(model, loader, device, limit=None):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for i, (x, y) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        x, y = x.to(device), y.to(device)
        out = model(x).float()
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        n += y.numel()
    return loss_sum / n, 100.0 * correct / n


def eval_with_correct_weights(model, opt, name, train_loader, loader, device, cfg, limit):
    """Evaluate at the weights the optimizer intends you to use."""
    if name == "sfadamw":
        opt.eval()  # swap parameters y -> x (the averaged sequence)
        recalibrate_bn(model, train_loader, cfg["optimizers"]["sfadamw"]["bn_recal_batches"], device, limit)
    out = evaluate(model, loader, device, limit)
    return out


def save_ckpt(path, model, opt, name, epoch, lr, cfg):
    """For sfadamw this must be called while opt is in eval mode (params hold x)."""
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "optimizer_name": name,
                "epoch": epoch, "lr_at_epoch": lr,
                "betas": cfg["optimizers"][name].get("betas"),
                "momentum": cfg["optimizers"][name].get("momentum")}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", required=True, choices=["sgd", "adamw", "sfadamw"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--phase", choices=["A", "B"], default="B")
    ap.add_argument("--epochs", type=int, default=None, help="override ONLY for sanity runs")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out_dir", default="outputs", help="shared storage: checkpoints/ and logs/")
    ap.add_argument("--fake_data", action="store_true", help="smoke test without CIFAR download")
    ap.add_argument("--limit_batches", type=int, default=None, help="smoke test: cap batches per loop")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["epochs"] = args.epochs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = cfg["amp"] and device == "cuda"
    name = run_name(cfg["dataset"], args.optimizer, args.lr, args.seed)
    ck_dir, log_dir = os.path.join(args.out_dir, "checkpoints"), os.path.join(args.out_dir, "logs")
    os.makedirs(ck_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    set_seed(args.seed)  # same seed -> same init + data order for every optimizer
    train_loader, val_loader, test_loader, _ = get_loaders(cfg, args.seed, args.fake_data)
    model = resnet18_cifar(cfg["num_classes"]).to(device)
    n_params = count_params(model)
    steps_per_epoch = len(train_loader) if args.limit_batches is None else min(len(train_loader), args.limit_batches)
    opt, sched = build_optimizer(args.optimizer, model, args.lr, cfg, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log_path = os.path.join(log_dir, f"{name}.csv")
    fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr",
              "epoch_time_sec", "eval_time_sec", "peak_mem_MB"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    t_total = time.time()
    lr_now = current_lr(opt, args.optimizer)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        if args.optimizer == "sfadamw":
            opt.train()  # params hold y (the point where gradients are taken)
        t0 = time.time()
        loss_sum, correct, n = 0.0, 0, 0
        for i, (x, y) in enumerate(train_loader):
            if args.limit_batches is not None and i >= args.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
                loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lr_now = current_lr(opt, args.optimizer)  # LR used for this step
            if sched is not None:
                sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
            n += y.numel()
        if device == "cuda":
            torch.cuda.synchronize()
        train_time = time.time() - t0

        t1 = time.time()
        val_loss, val_acc = eval_with_correct_weights(model, opt, args.optimizer, train_loader,
                                                      val_loader, device, cfg, args.limit_batches)
        eval_time = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else float("nan")
        row = [epoch, loss_sum / n, 100.0 * correct / n, val_loss, val_acc, lr_now, train_time, eval_time, peak]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[{name}] ep {epoch:3d} loss {row[1]:.4f} train {row[2]:.2f}% val {val_acc:.2f}% "
              f"lr {lr_now:.2e} {train_time:.0f}s")

        if args.phase == "B" and epoch in cfg.get("extra_checkpoint_epochs", []) and epoch < cfg["epochs"]:
            save_ckpt(os.path.join(ck_dir, f"{name}_ep{epoch}.pt"), model, opt, args.optimizer, epoch, lr_now, cfg)

    # ---- end of run: final-epoch weights only (no best-epoch picking) ----
    # For sfadamw the optimizer is still in eval mode from the last validation (params = x, BN recalibrated).
    test_acc = float("nan")
    if args.phase == "B":  # test set is touched exactly once, only for Phase B
        _, test_acc = evaluate(model, test_loader, device, args.limit_batches)
    save_ckpt(os.path.join(ck_dir, f"{name}.pt"), model, opt, args.optimizer, cfg["epochs"], lr_now, cfg)

    summary = {
        "run_name": name, "phase": args.phase, "optimizer": args.optimizer, "lr": args.lr, "seed": args.seed,
        "epochs": cfg["epochs"], "final_val_acc": val_acc, "test_acc": test_acc,
        "total_time_sec": time.time() - t_total,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "git_commit": git_commit(), "n_params": n_params,
        "param_MB": n_params * 4 / 2**20,
        "opt_state_MB": optimizer_state_bytes(opt) / 2**20,
        "peak_mem_MB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else float("nan"),
    }
    with open(os.path.join(log_dir, f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
