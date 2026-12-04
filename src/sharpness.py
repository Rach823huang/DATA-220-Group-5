"""Sharpness = largest Hessian eigenvalue (lambda_max) of the training loss at a checkpoint.

Power iteration with Hessian-vector products (Pearlmutter trick): Hv = d/dw (grad(w) . v).
The 11M x 11M Hessian is never built; each iteration costs about two backward passes.

Also computes, when the checkpoint has Adam state, the PRECONDITIONED sharpness
lambda_max(P^-1/2 H P^-1/2) with P = diag(sqrt(v_hat) + eps). That is the curvature an
Adam-type optimizer actually "sees", and the right quantity for its stability limit
(Cohen et al., 2022).

Usage:
  python src/sharpness.py --ckpts "outputs/checkpoints/cifar10_*_seed*.pt" --out results/sharpness.csv
"""
import argparse
import csv
import glob
import os
import re
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, set_seed  # noqa: E402
from data import _raw_sets, get_split, sharpness_subset  # noqa: E402
from model import resnet18_cifar  # noqa: E402


def hvp(model, params, loader, vec, device):
    """Hessian-vector product of the MEAN loss over the fixed subset (fp32, BN in eval mode)."""
    out = [torch.zeros_like(p) for p in params]
    n_total = len(loader.dataset)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y, reduction="sum") / n_total
        grads = torch.autograd.grad(loss, params, create_graph=True)
        dot = sum((g * v).sum() for g, v in zip(grads, vec))
        hv = torch.autograd.grad(dot, params)
        for o, h in zip(out, hv):
            o.add_(h.detach())
    return out


def _norm(vs):
    return torch.sqrt(sum((v * v).sum() for v in vs))


def power_iteration(model, params, loader, device, max_iters, rel_tol, precond=None, seed=0):
    """Returns (lambda_max, iterations). precond: list of tensors s = P^-1/2 (elementwise) or None.
    Operator is S H S, which is symmetric, so power iteration is valid."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = [torch.randn(p.shape, generator=g).to(device) for p in params]
    nv = _norm(v)
    v = [x / nv for x in v]
    lam_prev = None
    for it in range(1, max_iters + 1):
        u = [x * s for x, s in zip(v, precond)] if precond else v
        Hu = hvp(model, params, loader, u, device)
        Av = [h * s for h, s in zip(Hu, precond)] if precond else Hu
        lam = sum((a * b).sum() for a, b in zip(v, Av)).item()  # Rayleigh quotient v.Av
        nA = _norm(Av)
        v = [a / nA for a in Av]
        if lam_prev is not None and abs(lam - lam_prev) < rel_tol * abs(lam_prev):
            return lam, it
        lam_prev = lam
    return lam, max_iters


def adam_preconditioner(ckpt, model):
    """s = 1/sqrt(sqrt(v_hat)+eps) per parameter, from saved AdamW / Schedule-Free state."""
    sd = ckpt["optimizer"]
    group = sd["param_groups"][0]
    beta2 = group["betas"][1]
    eps = group["eps"]
    params = list(model.parameters())
    pids = [i for g_ in sd["param_groups"] for i in g_["params"]]
    s = []
    for pid, p in zip(pids, params):
        st = sd["state"].get(pid, {})
        if "exp_avg_sq" not in st:
            return None
        k = float(st["step"]) if "step" in st else float(group["k"])  # torch AdamW vs schedulefree
        vhat = st["exp_avg_sq"].float() / (1 - beta2 ** k)
        s.append((1.0 / torch.sqrt(vhat.sqrt() + eps)).to(p.device))
    return s


def stability_ratio(opt_name, lr, lam, lam_pre, momentum, betas):
    """lr * curvature divided by the stability threshold. >1 means the quadratic model is unstable.
    SGD heavy-ball (PyTorch form):    lambda < 2(1+beta)/lr            (= 3.8/lr for beta=0.9)
    AdamW (EMA momentum, precond.):    lambda_pre < 2(1+b1)/((1-b1) lr) (= 38/lr  for b1=0.9)
    Schedule-Free: z takes plain preconditioned steps with gradients from y; we report the
    no-momentum limit lambda_pre < 2/lr as an APPROXIMATION and say so in the report."""
    if opt_name == "sgd":
        return lr * lam / (2 * (1 + momentum))
    if lam_pre is None:
        return float("nan")
    if opt_name == "adamw":
        b1 = betas[0]
        return lr * lam_pre * (1 - b1) / (2 * (1 + b1))
    return lr * lam_pre / 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="glob of checkpoint files")
    ap.add_argument("--out", default="results/sharpness.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--fake_data", action="store_true")
    ap.add_argument("--max_iters", type=int, default=None)
    ap.add_argument("--no_precond", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sc = cfg["sharpness"]
    max_iters = args.max_iters or sc["max_iters"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_aug, _, _ = _raw_sets(cfg, args.fake_data)
    tr_idx, _ = get_split(cfg, train_aug, args.fake_data)
    subset = sharpness_subset(cfg, tr_idx, args.fake_data)
    loader = DataLoader(subset, batch_size=sc["batch_size"], shuffle=False)

    paths = sorted(glob.glob(args.ckpts))
    if not paths:
        sys.exit(f"no checkpoints match {args.ckpts}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["checkpoint", "optimizer", "lr", "seed", "epoch", "lr_at_epoch", "lambda_max", "iters",
                        "lambda_max_precond", "iters_precond", "weight_norm_sq", "stability_ratio"])
        for path in paths:
            ck = torch.load(path, map_location=device, weights_only=False)
            model = resnet18_cifar(cfg["num_classes"]).to(device).float()
            model.load_state_dict(ck["model"])
            model.eval()  # BN fixed -> loss is a deterministic function of the weights
            params = [p for p in model.parameters() if p.requires_grad]
            set_seed(0)
            lam, it = power_iteration(model, params, loader, device, max_iters, sc["rel_tol"])
            lam_pre, it_pre = None, None
            if not args.no_precond and ck["optimizer_name"] in ("adamw", "sfadamw"):
                s = adam_preconditioner(ck, model)
                if s is not None:
                    lam_pre, it_pre = power_iteration(model, params, loader, device, max_iters, sc["rel_tol"], precond=s)
            wn = sum((p.detach() ** 2).sum() for p in params).item()
            base = os.path.basename(path)
            m = re.match(r".*_(sgd|adamw|sfadamw)_lr([0-9.e+-]+)_seed(\d+)", base)
            opt_name, lr, seed = m.group(1), float(m.group(2)), int(m.group(3))
            ratio = stability_ratio(opt_name, ck["lr_at_epoch"], lam, lam_pre, ck.get("momentum"), ck.get("betas"))
            w.writerow([base, opt_name, lr, seed, ck["epoch"], ck["lr_at_epoch"], lam, it,
                        lam_pre if lam_pre is not None else "", it_pre or "", wn, ratio])
            f.flush()
            print(f"{base}: lambda_max={lam:.3f} ({it} it)  precond={lam_pre}  ratio={ratio:.3g}")


if __name__ == "__main__":
    main()
