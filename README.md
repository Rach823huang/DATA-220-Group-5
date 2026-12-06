# DATA-220-Group-5
## SGD vs. AdamW vs. Schedule-Free AdamW on ResNet-18 / CIFAR-10

### Overview
SGD and AdamW reach their best accuracy only with a learning-rate **schedule**: a short warmup, then a decay to zero
(cosine). The decay has a hidden cost: its shape depends on the total training length *T*, which must be fixed before
training starts. Stopping early or training longer means rerunning. **Schedule-Free AdamW** (Defazio et al., NeurIPS 2024)
claims to remove the decay, and with it the need to know *T*, without losing accuracy. We test that claim on ResNet-18 /
CIFAR-10 under an identical compute budget, with enough seeds and the right statistical tests to tell a real
difference from noise.

### Research questions
1. **Q1, accuracy:** Is Schedule-Free AdamW's test accuracy statistically **equivalent** (within ±0.5 percentage points) to tuned SGD and AdamW?
2. **Q2, type of solution:** Do the three optimizers end in minima of different **sharpness** (largest Hessian eigenvalue λ_max), and does sharpness relate to accuracy?
3. **Benefit check:** Is Schedule-Free's advantage real (a usable model at any epoch, no need to fix *T*), and is it free (same memory and time)?

### Answers to the instructor's feedback
*Full version with references: [`docs/response_to_feedback.md`](docs/response_to_feedback.md).*

**Why does Schedule-Free AdamW warm up?** "Schedule-free" removes the **decay**, not the warmup. Decay depends on *T*;
a warmup is a fixed ~700 steps whatever the training length (the official library has a `warmup_steps` argument).
Adam-type optimizers need warmup because their per-weight step scale is estimated from very few gradients at the start,
so the first steps move all 11.2M weights by the full learning rate. Schedule-Free also down-weights warmup steps in its
weight average (weight ∝ lr²). **All three optimizers get the identical 2-epoch warmup,** so the only difference left is
*cosine decay* vs *no decay*: exactly the variable we are testing.

**What is the benefit?** No need to choose *T* in advance (the averaged weights are usable at any point), fewer settings
to tune (no decay shape or final LR), and the same memory as AdamW. Costs: `optimizer.train()/eval()` calls and a
BatchNorm recalibration before each evaluation.

**Why these metrics?** Each one answers exactly one question:

| Question | Metric | Why it is needed | Decision rule |
|---|---|---|---|
| Q1 | Test accuracy, 5 seeds per optimizer; mean ± 95% CI | Seed-to-seed noise (~0.1–0.3 pp) is the size of the expected gaps; one run is not enough | — |
| Q1 | Repeated-measures ANOVA + paired t-tests (Holm) | Is there *any* difference among the three? | p < 0.05 |
| Q1 | **Equivalence test (TOST), ±0.5 pp** | A non-significant ANOVA does **not** prove "equal"; only TOST can show equivalence | 90% CI of the difference inside ±0.5 pp |
| Q2 | **λ_max** of the training-loss Hessian (power iteration with Hessian-vector products) | Equal accuracy can hide different minima; a loss curve cannot show this. Flat minima tend to generalize better | ANOVA on λ_max; Spearman ρ with accuracy (suggestive, n = 15) |
| Benefit | **Anytime accuracy**: validation accuracy at epochs 10 and 25 | Directly tests the "no *T* needed" claim; read from the logs, no extra runs | Schedule-Free ahead mid-run and equivalent at the end |
| Benefit | **Optimizer memory** (hand count vs code vs peak GPU) and **wall time** | "Free" means no extra cost | SF memory = AdamW (2 extra weight copies), SGD = 1 |
| Exploratory | Step-size stability: lr × curvature ÷ threshold | Links λ_max to the gradient-descent lecture; not needed for Q1/Q2 | ratio ≈ 1 → "edge of stability" |

**Changes made after the feedback:** added the anytime-accuracy metric; corrected the step-size limit (2/λ is for plain
gradient descent; with momentum 0.9 it is 3.8/lr, and Adam needs the preconditioned curvature, limit 38/lr), now also
measured at epochs 10 and 25; made the statistics plan consistent (paired tests primary, Welch tests as a robustness check);
checked that both AdamW variants apply weight decay the same way (lr × wd per step).

### Experiment plan (locked in [`docs/protocol.md`](docs/protocol.md) / `configs/protocol.yaml`)
- **Model:** ResNet-18 adapted for CIFAR-10 (3×3 stem, no max-pool), 11,173,962 parameters
- **Data:** 45,000 train / 5,000 validation (stratified, 500 per class, `configs/val_indices.json`) / 10,000 test, used **once** at the end
- **Same budget for all:** 50 epochs · batch 128 · 2-epoch linear warmup · mixed precision (fp16) · same augmentation · results from the final epoch
- **Schedules:** SGD and AdamW use cosine decay to 0; Schedule-Free AdamW uses a constant LR after warmup (no decay)
- **Fixed settings:** SGD momentum 0.9, wd 5e-4; AdamW and Schedule-Free betas (0.9, 0.999), wd 0.05. **Only the LR is tuned.**
- **Phase A:** 9 LR-tuning runs (3 LRs × 3 optimizers, seed 0, validation accuracy)
- **Phase B:** 15 main runs (3 optimizers × seeds 0–4 at the chosen LR); seed *k* gives every optimizer the same initial weights and data order
- **Recorded:** GPU (T4 for every run), package versions (`requirements.txt`), git commit hash in every run summary

### Analysis
- Mean test accuracy ± 95% CI; repeated-measures ANOVA; paired t-tests with Holm correction; **TOST (±0.5 pp)** for Schedule-Free vs each baseline
- Robustness: Levene, Welch ANOVA, Welch t-tests, Welch TOST
- λ_max per run, the same tests on λ_max, and Spearman correlation with test accuracy
- Anytime accuracy at epochs 10 / 25 / 50; memory table; learning curves, CI plot, sharpness plots

**Run naming:** `{dataset}_{optimizer}_lr{lr}_seed{seed}` · Phase A and B outputs are kept in separate folders.

### Current status
- ✅ Repo structure, locked protocol, full pipeline code (training, sharpness, statistics, figures, Colab notebook)
- ✅ Plan revised to answer the instructor's feedback (see above)
- ✅ Smoke test passes on a Colab T4; real-data check passed; 5-epoch SGD sanity run reached 84.4% validation accuracy (~20 min per full run)
- ⏳ Next: every member passes the smoke test → Phase A (9 runs) → choose LRs → Phase B (15 runs) → sharpness → statistics → report

---

## ✅ What you need to do (teammates)

### One-time setup (~15 min)
1. **Shared Drive folder:** [optimizer-project](https://drive.google.com/drive/folders/1pJFeKtVhw8Scx5YjvDpFlbOuPmyc-R-N?usp=sharing). Open the link → in Google Drive, go to
   **Shared with me** → right-click `optimizer-project` → **Organize → Add shortcut** → **My Drive**.
   *(Without the shortcut, Colab cannot see the folder. Don't rename it or make your own copy.)*
2. **Run tracker (Google Sheet):** [run tracker](https://docs.google.com/spreadsheets/d/1N3RVhkRKQUPVoQEVH1py46Wgf17-dNeirt4DdYHXcvQ/edit). Set your run to *running* when you start it and *done* when it finishes.
3. **Open the notebook in Colab.** Colab → **File → Open notebook → GitHub** tab → paste
   `Rach823huang/DATA-220-Group-5` → open **`notebooks/colab_team.ipynb`** → **File → Save a copy in Drive**.
4. **Runtime → Change runtime type → T4 GPU → Save.**
5. Run cells **1–5**. Cell 5 must end with **`SMOKE TEST PASSED`**. Post a screenshot in the group chat.

### Your runs
In cell 6 set `MEMBER` to your letter and `PHASE` to the current phase, then run it.
Each run takes **~20 min on a T4**. Results save straight to the shared Drive folder.
If Colab disconnects, rerun cells 1–4 and then cell 6: finished runs are skipped.

| Member | Role | Phase A (seed 0) | Phase B (chosen LR) | Analysis job | Report section |
|---|---|---|---|---|---|
| **A** — Calvin Truong | Training lead | sgd 0.05 · adamw 5e-4 | seed 0: sgd · adamw · sfadamw | repo upkeep, merges, bug fixes; checks all 24 runs (T4, same commit, none missing) | Methods & protocol |
| **B** — Chinmayi Bolisetty | Sharpness lead | sfadamw 1e-3 · sgd 0.1 | seed 1: sgd · adamw · sfadamw | `src/sharpness.py` on all Phase B checkpoints (section 7) | Sharpness λ_max & step-size stability |
| **C** — Anastasiia Gogoleva | Stats lead | adamw 1e-3 · sfadamw 2.5e-3 | seed 2: sgd · adamw · sfadamw | picks Phase B LRs; runs `analysis/stats.py` (section 7) | Results (CIs, ANOVA/TOST, anytime accuracy) |
| **D** — Pablo Nguyen | Figures & memory lead | sgd 0.2 · adamw 2e-3 | seed 3: sgd · adamw · sfadamw | runs `analysis/figures.py` (section 8), checks every chart (axis units, legend, caption, grayscale); memory table (hand vs code vs peak) | Figures, memory |
| **E** — Rachel Huang | Report lead | sfadamw 5e-3 | seed 4: sgd · adamw · sfadamw | optional: one Schedule-Free run without warmup ([response_to_feedback.md](docs/response_to_feedback.md) §2) | Introduction, baselines, discussion, limitations; assembles the report |

Each member: **4–5 runs ≈ 1.5 GPU-hours**, everyone at the same time on their own Colab. In Phase B each member runs one
seed for all three optimizers, so a seed's three runs share one person's Colab sessions: any session-to-session GPU
difference falls on the seed (the pairing factor the paired tests already account for), never on one optimizer.
Write your `torch` version in the run tracker's Notes column (Colab updates it over time; it is also saved in each run summary).

### Order of work
1. **Setup:** everyone passes the smoke test.
2. **Phase A** (9 runs, `PHASE = 'A'`). Uses validation accuracy only; the test set is never touched.
3. **Choose LRs (Member C).** Run the stats cell in section 7 on the Phase A logs. Put the best LR per optimizer into `configs/chosen_lrs.sh`
   and set `CHOSEN=1`. If a best LR is at the edge of its grid (the report flags it), run one extra LR one step further
   first, e.g. `python src/train.py --optimizer sfadamw --lr 1e-2 --seed 0 --phase A --out_dir "$OUT/phaseA"`.
   Commit and push the change, then post "LRs chosen" in the chat.
4. **Phase B** (15 runs, `PHASE = 'B'`). Cell 2 pulls the chosen LRs automatically.
5. **Sharpness (Member B, section 7)**, then **stats (Member C, section 7)**, then **figures + memory table (Member D, section 8)**.
6. **Report:** each member writes their section; Member E assembles it. Slides are made together.

### Rules
- Official runs only with code from `main` (the notebook always uses `main`; the commit hash is saved in each run summary).
- Always a **T4** GPU. Never use the test set for decisions. Don't edit `configs/protocol.yaml` without group agreement.
- Mark each run in the [run tracker](https://docs.google.com/spreadsheets/d/1N3RVhkRKQUPVoQEVH1py46Wgf17-dNeirt4DdYHXcvQ/edit) (todo / running / done / failed).

---

## Repository layout
```
configs/protocol.yaml      every setting (scripts read it; nothing hard-coded)
configs/val_indices.json   the locked 45k/5k split (500 val images per class)
configs/chosen_lrs.sh      Phase B learning rates (set by Member C after Phase A)
src/model.py               CIFAR ResNet-18 (3x3 stem, no max-pool) -> 11,173,962 params
src/data.py                split, train/eval transforms, fixed sharpness subset
src/optim.py               SGD / AdamW (warmup + cosine), Schedule-Free AdamW (warmup only); memory count
src/train.py               ONE training loop for all optimizers
src/sharpness.py           lambda_max by power iteration with Hessian-vector products (+ preconditioned)
scripts/my_runs.sh         runs a member's share: bash scripts/my_runs.sh <A|B|C> <A|B> <outputs_root>
analysis/stats.py          CIs, repeated-measures ANOVA, Welch ANOVA, Holm, TOST, Spearman -> stats_report.md
analysis/figures.py        Fig. 1-4 + memory table
notebooks/colab_team.ipynb the notebook everyone uses
tests/smoke_test.sh        whole pipeline on fake data (~1 min)
docs/                      protocol + response to the professor's feedback
```

Shared Drive layout (created automatically):
```
optimizer-project/
├── outputs/phaseA/{logs,checkpoints}/   cifar10_{optimizer}_lr{lr}_seed{seed}.csv / _summary.json / .pt
├── outputs/phaseB/{logs,checkpoints}/   (+ _ep10.pt and _ep25.pt checkpoints for anytime/stability analysis)
├── data_cache/                          CIFAR-10 archive (saves the 10+ min download)
├── results/                             sharpness.csv, stats_report.md, all_runs.csv
└── figures/                             fig1-fig4 + memory table
```

## Changing code
Work on a branch and open a pull request; Member A reviews before merging into `main`:
```bash
git checkout -b my-change
# edit, then:
git add -A && git commit -m "describe the change" && git push -u origin my-change
```

## Verified so far (Dec 3)
- Smoke test passes on Colab T4.
- Real-data check: 45,000 train / 5,000 val / 352 steps per epoch; 11,173,962 parameters.
- 5-epoch SGD sanity run (lr 0.1, seed 0): validation accuracy 47.9 → 58.8 → 69.7 → 80.7 → **84.4%**, ~21 s/epoch,
  SGD optimizer state 42.6 MB (= one copy of the weights, matches the hand count), peak GPU memory 1.23 GB.
