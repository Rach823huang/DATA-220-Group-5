"""Build the three optimizers and their schedules.

SGD and AdamW: linear warmup (2 epochs) then cosine decay to 0 at the final step.
               The cosine needs the total step count T in advance.
Schedule-Free AdamW: the SAME linear warmup (via the library's warmup_steps), then a
               constant LR. No decay, so T is never needed.
"""
import math

import torch
import schedulefree


def warmup_cosine(warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return f


def build_optimizer(name, model, lr, cfg, steps_per_epoch):
    o = cfg["optimizers"][name]
    total = cfg["epochs"] * steps_per_epoch
    warm = cfg["warmup_epochs"] * steps_per_epoch
    params = model.parameters()  # protocol: weight decay on ALL parameters, same rule for all
    if name == "sgd":
        opt = torch.optim.SGD(params, lr=lr, momentum=o["momentum"], nesterov=o["nesterov"],
                              weight_decay=o["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(warm, total))
    elif name == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, betas=tuple(o["betas"]), eps=o["eps"],
                                weight_decay=o["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(warm, total))
    elif name == "sfadamw":
        opt = schedulefree.AdamWScheduleFree(params, lr=lr, betas=tuple(o["betas"]), eps=o["eps"],
                                             weight_decay=o["weight_decay"], warmup_steps=warm,
                                             weight_lr_power=o["weight_lr_power"])
        sched = None
    else:
        raise ValueError(name)
    return opt, sched


def current_lr(opt, name):
    g = opt.param_groups[0]
    return g.get("scheduled_lr", g["lr"]) if name == "sfadamw" else g["lr"]


def optimizer_state_bytes(opt):
    """Exact bytes held in optimizer state (the 'by code' memory count)."""
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v) and v.numel() > 1:
                total += v.numel() * v.element_size()
    return total
