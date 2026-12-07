# DATA-220-Group-5
## Is Schedule-Free AdamW free? SGD vs. AdamW vs. Schedule-Free AdamW on ResNet-18 / CIFAR-10

DATA 220 · Mathematical Methods for Data Analytics · Fall 2026 · Team 5
Calvin Truong · Pablo Nguyen · Chinmayi Bolisetty · Rachel Huang · Anastasiia Gogoleva

**Dataset:** CIFAR-10 ([cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)), downloaded automatically by the code.
**Results:** [`results/stats_report.md`](results/stats_report.md) · **Figures:** [`figures/`](figures/)

---

### Problem
SGD and AdamW reach their best accuracy only with a learning-rate **schedule**: a short warmup, then a decay to zero
(cosine). The decay depends on the total training length *T*, which must be fixed before training starts: stop early and
the model is unfinished, train longer and you must rerun. **Schedule-Free AdamW** (Defazio et al., NeurIPS 2024) claims to
remove the decay, and with it the need to know *T*, without losing accuracy. We test that claim on ResNet-18 / CIFAR-10
under an identical compute budget, with 5 paired seeds and statistical tests that can tell a real difference from noise.

### Research questions and answers

| Question | Answer |
|---|---|
| **Q1. Accuracy:** is Schedule-Free AdamW's test accuracy equivalent (±0.5 pp) to tuned SGD and AdamW? | **Equivalent to AdamW** (TOST p = 0.011), **not to SGD**: SGD is 0.85 pp better. |
| **Q2. Type of solution:** do the optimizers end in minima of different sharpness (λ_max), and does sharpness relate to accuracy? | **Yes, very different minima** (AdamW 1.8, SGD 23.3, Schedule-Free 35.0; ANOVA p < 0.001), but **no link to accuracy** (Spearman ρ = 0.18, p = 0.51). |
| **Benefit check:** is Schedule-Free usable at any epoch, and is it free? | **Usable early:** 91.0% validation accuracy at epoch 10 vs 85.6% (AdamW) and 69.4% (SGD). **Same memory as AdamW**, ~13% longer per run (BatchNorm recalibration before each evaluation). |

---

### Results

**Q1: test accuracy, 5 seeds each (final epoch, test set used once per run)**

| Optimizer | Mean test acc. (%) | 95% CI |
|---|---|---|
| SGD + cosine | **94.19** | [94.07, 94.32] |
| AdamW + cosine | 93.26 | [93.05, 93.48] |
| Schedule-Free AdamW | 93.34 | [93.23, 93.46] |
| *Published ResNet-18 + SGD (kuangliu/pytorch-cifar)* | *93.02* | — |

- Repeated-measures ANOVA: F(2, 8) = 69.5, p < 0.001. SGD beats both Adam variants (Holm-corrected paired t-tests, p = 0.0006); AdamW vs Schedule-Free: p = 0.52.
- **Equivalence (TOST, ±0.5 pp):** Schedule-Free − AdamW = +0.08 pp, 90% CI [−0.17, +0.33] → **equivalent**. Schedule-Free − SGD = −0.85 pp, 90% CI [−0.99, −0.71] → **not equivalent**.

![Test accuracy with 95% CI](figures/fig2_test_accuracy_ci.png)

**Benefit check: anytime accuracy (validation accuracy, mean [95% CI])**

| Epoch | SGD | AdamW | Schedule-Free AdamW |
|---|---|---|---|
| 10 | 69.43 [65.48, 73.38] | 85.62 [85.05, 86.19] | **90.97** [90.67, 91.26] |
| 25 | 79.24 [73.13, 85.36] | 90.15 [89.39, 90.91] | **92.30** [92.03, 92.57] |
| 50 | **93.76** [93.51, 94.02] | 92.93 [92.48, 93.38] | 93.04 [92.85, 93.23] |

![Learning curves](figures/fig1_learning_curves.png)

**Q2: sharpness of the final model (largest Hessian eigenvalue λ_max)**

| Optimizer | Mean λ_max | 95% CI |
|---|---|---|
| SGD | 23.27 | [17.63, 28.91] |
| AdamW | 1.80 | [1.09, 2.52] |
| Schedule-Free AdamW | 34.97 | [31.46, 38.49] |

All pairwise differences are significant (repeated-measures ANOVA F(2, 8) = 265, p < 0.001). Sharpness does not predict
accuracy (Spearman ρ = 0.18, p = 0.51, 15 runs). With BatchNorm, raw λ_max depends on the weight scale, and the final
weight norms differ by about 130× between optimizers, so cross-optimizer sharpness comparisons are suggestive, not causal.

![Sharpness across training](figures/fig3_sharpness.png)
![Sharpness vs accuracy](figures/fig4_sharpness_vs_accuracy.png)

**Cost: memory and time (Phase B means, Tesla T4)**

| Optimizer | Optimizer state, hand count | Optimizer state, measured | Peak GPU memory | Time per run |
|---|---|---|---|---|
| SGD | 42.6 MB (1 copy) | 42.6 MB | 1,228 MB | 20.0 min |
| AdamW | 85.3 MB (2 copies) | 85.3 MB | 1,269 MB | 20.4 min |
| Schedule-Free AdamW | 85.3 MB (2 copies) | 85.3 MB | 1,269 MB | 23.1 min |

Full tables, robustness checks (Levene, Welch ANOVA, Welch t-tests, Welch TOST) and the step-size stability analysis:
[`results/stats_report.md`](results/stats_report.md).

### Limitations
- All three chosen learning rates were the largest in their grids; Schedule-Free was still improving (+0.40 pp from 2.5e-3 to 5e-3).
- One model, one dataset, one 50-epoch budget, 5 seeds per optimizer.
- Raw sharpness depends on weight scale under BatchNorm; SGD and AdamW also end with a learning rate near 0 (cosine), Schedule-Free with a constant one.

**Next steps:** extend each grid one step (SGD 0.4, AdamW 4e-3, Schedule-Free 1e-2); longer budgets and CIFAR-100; scale-invariant sharpness measures.

---

### Method (locked in [`docs/protocol.md`](docs/protocol.md) / `configs/protocol.yaml`)
- **Model:** ResNet-18 adapted for CIFAR-10 (3×3 stem, no max-pool), 11,173,962 parameters
- **Data:** 45,000 train / 5,000 validation (stratified, 500 per class, `configs/val_indices.json`) / 10,000 test, used **once** per run at the end
- **Same budget for all:** 50 epochs · batch 128 · 2-epoch linear warmup · mixed precision (fp16) · same augmentation · results from the final epoch · Tesla T4 for every run
- **Schedules:** SGD and AdamW use cosine decay to 0; Schedule-Free AdamW uses a constant LR after warmup (no decay)
- **Fixed settings:** SGD momentum 0.9, wd 5e-4; AdamW and Schedule-Free betas (0.9, 0.999), wd 0.05. **Only the learning rate is tuned.**
- **Phase A:** 9 tuning runs (3 LRs × 3 optimizers, seed 0, validation accuracy). Chosen: SGD 0.2, AdamW 2e-3, Schedule-Free 5e-3
- **Phase B:** 15 main runs (3 optimizers × seeds 0–4); seed *k* gives every optimizer the same initial weights and data order, so runs are paired by seed
- **Sharpness:** λ_max by power iteration with Hessian-vector products on 2,048 fixed training images (fp32); the 11M × 11M Hessian is never built. Raw λ_max for all, preconditioned λ_max for the Adam variants, at epochs 10, 25 and 50 (45 checkpoints)
- **Statistics:** mean ± 95% CI; repeated-measures ANOVA; paired t-tests with Holm correction; TOST (±0.5 pp); Spearman correlation

Answers to the instructor's feedback (why Schedule-Free still warms up, what its benefit is, why these metrics):
[`docs/response_to_feedback.md`](docs/response_to_feedback.md).

### Reproducing the results
Everything runs from one Colab notebook on a free T4 GPU (~20 min per training run).
1. Open `notebooks/colab_team.ipynb` in Colab (File → Open notebook → GitHub → `Rach823huang/DATA-220-Group-5`), select a **T4 GPU**.
2. Cells 1–4: set up the environment, connect Google Drive (outputs go to `MyDrive/optimizer-project/`) and get CIFAR-10. Cell 5: smoke test on fake data (~1 min).
3. Cell 6: training runs. `bash scripts/my_runs.sh <A|B|C|D|E> <A|B> <outputs_root>` runs one of five run packs; Phase B reads the chosen LRs from `configs/chosen_lrs.sh`. A single run: `python src/train.py --optimizer sgd --lr 0.2 --seed 0 --phase B --out_dir <outputs_root>`.
4. Section 7: `src/sharpness.py` on the Phase B checkpoints, then `analysis/stats.py`. Section 8: `analysis/figures.py`.

Note: because of Colab GPU time limits, we ran `src/sharpness.py` one checkpoint at a time and then merged the per-checkpoint outputs into `results/sharpness.csv` (same script and settings, 45 rows).

Package versions: `requirements.txt` (runs used torch 2.14.1+cu130). Every run summary records the GPU, package versions and git commit.

### Repository layout
```
configs/protocol.yaml      every setting (scripts read it; nothing hard-coded)
configs/val_indices.json   the locked 45k/5k split (500 val images per class)
configs/chosen_lrs.sh      Phase B learning rates (chosen from Phase A)
src/model.py               CIFAR ResNet-18 (3x3 stem, no max-pool) -> 11,173,962 params
src/data.py                split, train/eval transforms, fixed sharpness subset
src/optim.py               SGD / AdamW (warmup + cosine), Schedule-Free AdamW (warmup only); memory count
src/train.py               ONE training loop for all optimizers
src/sharpness.py           lambda_max by power iteration with Hessian-vector products (+ preconditioned)
scripts/my_runs.sh         runs one of the five run packs (A-E) for Phase A or B
analysis/stats.py          CIs, repeated-measures ANOVA, Welch ANOVA, Holm, TOST, Spearman -> stats_report.md
analysis/figures.py        Fig. 1-4 + memory table
notebooks/colab_team.ipynb the notebook used for all runs
tests/smoke_test.sh        whole pipeline on fake data (~1 min)
results/                   stats_report.md, all_runs.csv, sharpness.csv, sharpness_final.csv
figures/                   fig1-fig4 + memory table
docs/                      protocol + response to the instructor's feedback
```
Raw per-run logs and checkpoints (24 runs, 45 checkpoints) are kept in the team's shared Google Drive folder.

### References
1. He et al., "Deep residual learning for image recognition," CVPR 2016.
2. Loshchilov & Hutter, "Decoupled weight decay regularization," ICLR 2019.
3. Defazio et al., "The road less scheduled," NeurIPS 2024.
4. Keskar et al., "On large-batch training for deep learning: Generalization gap and sharp minima," ICLR 2017.
5. Cohen et al., "Gradient descent on neural networks typically occurs at the edge of stability," ICLR 2021.
6. Krizhevsky, "Learning multiple layers of features from tiny images," 2009.
7. K. Liu, pytorch-cifar, GitHub.
8. Lakens, "Equivalence tests: A practical primer for t tests, correlations, and meta-analyses," SPPS 2017.
9. Dinh et al., "Sharp minima can generalize for deep nets," ICML 2017.
