Training, model, and sharpness code.
- `model.py`: CIFAR ResNet-18 (11,173,962 parameters)
- `data.py`: locked split, train/eval transforms, fixed 2,048-image subset for sharpness
- `optim.py`: SGD / AdamW (warmup + cosine), Schedule-Free AdamW (warmup only); optimizer-state memory count
- `train.py`: one training loop for all three optimizers (per-epoch CSV, checkpoints, run summary)
- `sharpness.py`: λ_max by power iteration with Hessian-vector products (plus preconditioned λ_max for the Adam variants)
