# Locked protocol (machine-readable copy: configs/protocol.yaml)

Any change after merge to main needs group agreement and a dated note at the bottom.

## 1. Data
- 50,000 CIFAR-10 training images → 45,000 train / 5,000 validation, **stratified (500 per class)**,
  split once with `split_seed = 42`. The indices are saved to `configs/val_indices.json` and committed.
  *Reason: every run uses the identical split; balanced validation.*
- Two dataset objects (train transforms / eval transforms) + `Subset`, so validation images are never augmented.
- The 10,000 test images are evaluated **once**, at the end of each Phase B run. *Reason: tuning on test inflates results.*

## 2. Preprocessing
Train: RandomCrop(32, pad 4) + horizontal flip + normalize. Val/test: normalize only.
Mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616), the standard CIFAR-10 training-set values.

## 3. Budget (identical for all optimizers)
50 epochs · batch 128 · 352 steps/epoch (drop_last = False) · 17,600 steps · **2-epoch linear warmup for all three** ·
AMP fp16 + GradScaler for training, fp32 for the Hessian · results taken from the **final epoch** (no best-epoch picking).
Extra checkpoints at epochs 10 and 25 (Phase B), for anytime accuracy and step-size stability.

## 4. Optimizers (only the LR is tuned)
| | SGD | AdamW | Schedule-Free AdamW |
|---|---|---|---|
| Fixed settings | momentum 0.9, wd 5e-4 | betas (0.9, 0.999), wd 0.05 | betas (0.9, 0.999), wd 0.05 |
| After warmup | cosine to 0 | cosine to 0 | constant (no decay) |
| LR grid | 0.05, 0.1, 0.2 | 5e-4, 1e-3, 2e-3 | 1e-3, 2.5e-3, 5e-3 |

Weight decay is applied to all parameters for every optimizer. Schedule-Free: `optimizer.train()` before training,
`optimizer.eval()` + 50-batch BatchNorm recalibration before every evaluation and before saving.

## 5. Statistics (pre-registered before any results)
- α = 0.05; equivalence margin ±0.5 pp; n = 5 seeds (0–4), paired by seed.
- Descriptive: mean ± 95% CI (t, df = 4).
- Primary: repeated-measures one-way ANOVA; paired t-tests with Holm correction; paired TOST (SF vs SGD, SF vs AdamW).
- Robustness: Levene; Welch ANOVA; Welch t-tests (Holm); Welch TOST.
- Sharpness: the same ANOVA/pairwise tests on λ_max; Spearman ρ(λ_max, test acc.) over all 15 runs and within each optimizer.
- Anytime accuracy: mean ± 95% CI of validation accuracy at epochs 10 / 25 / 50 (descriptive).

## 6. Seeds & reproducibility
Phase A: seed 0. Phase B: seeds 0–4. The seed is set right before the model and DataLoader are built, so seed k
gives every optimizer the same initial weights, data order and augmentation. cuDNN is non-deterministic
(a small effect, noted as a limitation).

## 7. Why each metric (summary; full reasoning in docs/response_to_feedback.md)
Test accuracy + TOST → Q1 (equivalence). λ_max → Q2 (type of solution). Anytime accuracy → the claimed benefit
(no T needed). Memory/time → "free". Step-size stability → exploratory link to the gradient-descent lecture.

## Change log
- 2026-12-03: Plan revised after instructor feedback: added anytime-accuracy metric; corrected the step-size limit
  formula for momentum/Adam; unified the statistics plan (paired primary, Welch robustness); added extra checkpoints.
