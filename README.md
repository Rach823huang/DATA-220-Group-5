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
- Is Schedule-Free's benefit (usable at any epoch, no need to fix the training length) real? Measured as validation accuracy at epochs 10 and 25.

### Experiment Plan
- **Model:** ResNet-18 adapted for CIFAR-10
- **Data split:** 45,000 training / 5,000 validation / 10,000 test
- **Phase A:** 9 learning-rate tuning runs
- **Phase B:** 15 main runs — 3 optimizers × 5 seeds
- **Fair comparison:** consistent training settings, matched seeds,
  and recorded GPU/package versions

### Analysis
- Mean test accuracy and 95% confidence intervals (see [`docs/response_to_feedback.md`](docs/response_to_feedback.md) for why each metric is needed)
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
- ✅ Repo structure, protocol, and full pipeline code (training, sharpness, statistics, figures, Colab notebook)
- ✅ Smoke test passes on a Colab T4; real-data check passed; 5-epoch SGD sanity run reached 84.4% validation accuracy
- ⏳ Next: every member passes the smoke test → Phase A (9 runs) → choose LRs → Phase B (15 runs) → analysis

📄 **Read first:** [`docs/response_to_feedback.md`](docs/response_to_feedback.md) answers the professor's feedback (why Schedule-Free uses warmup, what its benefit is, why each metric). Locked settings: [`docs/protocol.md`](docs/protocol.md).

---

## ✅ What you need to do (teammates)

### One-time setup (~15 min)
1. **Shared Drive folder:** [optimizer-project](PASTE_LINK_HERE). Open the link → in Google Drive, go to
   **Shared with me** → right-click `optimizer-project` → **Organize → Add shortcut** → **My Drive**.
   *(Without the shortcut, Colab cannot see the folder. Don't rename it or make your own copy.)*
   *(Without the shortcut, Colab cannot see the folder.)*
2. **Open the notebook in Colab.** Colab → **File → Open notebook → GitHub** tab → paste
   `Rach823huang/DATA-220-Group-5` → open **`notebooks/colab_team.ipynb`** → **File → Save a copy in Drive**.
3. **Runtime → Change runtime type → T4 GPU → Save.**
4. Run cells **1–5**. Cell 5 must end with **`SMOKE TEST PASSED`**. Post a screenshot in the group chat.

### Your runs
In cell 6 set `MEMBER` to your letter and `PHASE` to the current phase, then run it.
Each run takes **~20 min on a T4**. Results save straight to the shared Drive folder.
If Colab disconnects, rerun cells 1–4 and then cell 6: finished runs are skipped.

| Member | Role | Phase A (seed 0) | Phase B (chosen LR) | Analysis job | Report / slides section |
|---|---|---|---|---|---|
| **A** — _name_ | Training lead | low LR of each grid: sgd 0.05 · adamw 5e-4 · sfadamw 1e-3 | sgd s0 · adamw s1 · sfadamw s2 · sgd s3 · adamw s4 | repo upkeep, 5-epoch sanity run, memory table | Methods & protocol, memory |
| **B** — _name_ | Sharpness lead | middle LR: sgd 0.1 · adamw 1e-3 · sfadamw 2.5e-3 | adamw s0 · sfadamw s1 · sgd s2 · adamw s3 · sfadamw s4 | `src/sharpness.py` on all checkpoints (notebook cell 7) | Sharpness λ_max & step-size stability |
| **C** — _name_ | Stats & figures lead | high LR: sgd 0.2 · adamw 2e-3 · sfadamw 5e-3 | sfadamw s0 · sgd s1 · adamw s2 · sfadamw s3 · sgd s4 | picks Phase B LRs; runs stats + figures (cell 7) | Results (CI plot, ANOVA/TOST, anytime accuracy) |

Everyone: **8 runs ≈ 2.7 GPU-hours.** The Phase B lists are rotated, so every seed gets all three optimizers and each
person runs every optimizer. That way any session-to-session GPU differences don't line up with one optimizer.

### Order of work
1. **Setup:** everyone passes the smoke test.
2. **Phase A** (9 runs, `PHASE = 'A'`). Uses validation accuracy only; the test set is never touched.
3. **Choose LRs (Member C).** Run the first part of cell 7. Put the best LR per optimizer into `configs/chosen_lrs.sh`
   and set `CHOSEN=1`. If a best LR is at the edge of its grid (the report flags it), run one extra LR one step further
   first, e.g. `python src/train.py --optimizer sfadamw --lr 1e-2 --seed 0 --phase A --out_dir "$OUT/phaseA"`.
   Commit and push the change, then post "LRs chosen" in the chat.
4. **Phase B** (15 runs, `PHASE = 'B'`). Cell 2 pulls the chosen LRs automatically.
5. **Sharpness (Member B)**, then **stats + figures (Member C)**: cell 7.
6. **Report and slides:** each person writes their section and 2–3 slides; then merge and rehearse.

### Rules (they keep the comparison fair)
- Official runs only with code from `main` (the notebook always uses `main`; the commit hash is saved in each run summary).
- Always a **T4** GPU. Never use the test set for decisions. Don't edit `configs/protocol.yaml` without group agreement.
- Mark each run in the run tracker (todo / running / done / failed).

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

## Verified so far
- Smoke test passes on Colab T4.
- Real-data check: 45,000 train / 5,000 val / 352 steps per epoch; 11,173,962 parameters.
- 5-epoch SGD sanity run (lr 0.1, seed 0): validation accuracy 47.9 → 58.8 → 69.7 → 80.7 → **84.4%**, ~21 s/epoch,
  SGD optimizer state 42.6 MB (= one copy of the weights, matches the hand count), peak GPU memory 1.23 GB.
