# DATA-220-Group-5
## SGD vs. AdamW vs. Schedule-Free AdamW

### Overview
We compare three optimizers for training ResNet-18 on CIFAR-10,
focusing on test accuracy, Hessian sharpness, and memory usage.

### Research Questions
- Does Schedule-Free AdamW achieve accuracy equivalent to SGD
  and AdamW within ±0.5 percentage points?
- How does solution sharpness relate to test accuracy?
- How much memory does each optimizer require?

### Experiment Plan
- **Model:** ResNet-18 adapted for CIFAR-10
- **Data split:** 45,000 training / 5,000 validation / 10,000 test
- **Phase A:** 9 learning-rate tuning runs
- **Phase B:** 15 main runs — 3 optimizers × 5 seeds
- **Fair comparison:** consistent training settings, matched seeds,
  and recorded GPU/package versions

### Analysis
- Mean test accuracy and 95% confidence intervals
- Difference and equivalence tests accounting for matched seeds
- Hessian sharpness estimates and correlation with accuracy
- Learning curves, comparison plots, and memory table

### Setup and Collaboration
- Use Google Colab with the agreed GPU and package versions.
- Each member completes the environment check and smoke test.
- Store code in GitHub and checkpoints/logs in shared Google Drive.
- Track experiment owners, settings, status, and results in a shared sheet.
- Keep Phase A and B outputs separate.

**Run naming:** `{dataset}_{optimizer}_lr{lr}_seed{seed}`

### Current Status
Environment setup and verification are in progress.
Full experiments and final results are pending.
