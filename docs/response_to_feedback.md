# Response to instructor feedback

The professor's feedback:

> "I do not understand your approach. Why does Schedule-Free AdamW need to warm up? What is the
> benefit of Schedule-Free? What are these metrics for? You should explain why you chose these
> metrics and how these metrics are required to achieve your goal."

Below, each point is answered and the plan changes that follow from it are listed. Section 5
can be pasted into the revised proposal as the new "Approach" section.

---

## 1. The approach in one paragraph (what was unclear)

Normally, SGD and AdamW only reach their best accuracy with a **learning-rate schedule**: the
learning rate ramps up briefly (*warmup*), then decays to zero (*decay*, e.g. cosine). The decay
has a hidden cost. Its shape depends on the total training length **T**, which must be fixed
**before** training starts. If you later want to stop at half of T or train for longer, the
schedule is wrong and you have to rerun. Schedule-Free AdamW (Defazio et al., NeurIPS 2024)
claims to remove the decay, and with it the need to know T, **without losing accuracy**.
Our project tests that claim on ResNet-18 / CIFAR-10 with an equal compute budget, in three parts:

1. **Is it as accurate?** Test accuracy, judged with a statistical *equivalence* test.
2. **Does it reach the same kind of solution?** Sharpness of the final minimum (largest Hessian eigenvalue).
3. **Does the claimed benefit exist, and is it free?** Accuracy part-way through training, plus memory and time.

## 2. "Why does Schedule-Free AdamW need to warm up?"

The name is misleading. **"Schedule-free" removes the *decay*, not the warmup.** These are two different things:

| | Warmup | Decay (cosine) |
|---|---|---|
| What it does | Small LR for the first ~700 steps, ramping linearly to the target LR | Shrinks LR towards 0 by the final step |
| Needs to know total length T? | **No**: a fixed number of steps | **Yes**: the curve is defined relative to T |
| Removed by Schedule-Free? | No: the official library has a `warmup_steps` argument | **Yes**: this is what the method replaces |

So the "free" in Schedule-Free means **free of T**, which is the expensive part. A warmup of
2 epochs is the same whether you train for 10 or 500 epochs.

**Why an Adam-type optimizer needs warmup at all.** At the first step, Adam's per-weight scale
(the second-moment estimate *v*) is computed from a single gradient. So the update is roughly
`lr × sign(gradient)`: **all 11.2 million weights move by the full learning rate at once**,
however small their gradient. On a freshly initialized network this is unstable. Warmup keeps
the steps small until *v* has averaged enough gradients to be reliable. This is the standard
reason Adam-family optimizers are warmed up, and it applies to Schedule-Free AdamW and plain AdamW alike.

**Why warmup and Schedule-Free are designed to go together.** Schedule-Free evaluates a
**running average** *x* of its iterates. Without care, the chaotic early iterates would make up a
large share of that average. In the library code (`schedulefree/adamw_schedulefree.py`), each
iterate's weight in the average is proportional to `lr²` (`weight_lr_power = 2`). During warmup
the LR is tiny, so warmup iterates get almost no weight. Warmup is part of the method's design.

**Why the same warmup for all three optimizers (fairness).** All three optimizers get the
**identical 2-epoch linear warmup**. After warmup, the only difference is "cosine decay (SGD,
AdamW)" vs "constant LR + averaging (Schedule-Free)". That isolates exactly the variable we
want to test. If only the baselines had warmup, an accuracy gap could come from warmup rather
than from the schedule.

*Optional check (2 extra runs, ~1 GPU-hour):* run Schedule-Free with `warmup_steps = 0` at seed 0
to show directly what happens without warmup. Report it as an illustration, not as a test.

## 3. "What is the benefit of Schedule-Free?"

| Benefit | Why it matters | How we test it |
|---|---|---|
| **No need to choose T in advance** | With cosine, the model is only good at the end of the run it was planned for. Stopping early, or extending training, needs a new run. | **Anytime accuracy:** validation accuracy at epochs 10 and 25 of the 50-epoch runs. Mid-run, cosine runs still have a high LR. Schedule-Free's averaged weights should already be usable. |
| **Fewer settings to tune** | No decay shape, no final LR, no schedule length. Only the LR (and the warmup, which is not T-dependent). | Phase A tunes **only LR** for all three optimizers, so tuning effort is equal. The benefit shows when the budget changes: the baselines must be re-run, Schedule-Free does not. |
| **Same accuracy** (the paper's claim) | A method that saves tuning but loses accuracy is not a free lunch. | Q1: equivalence test (TOST) on test accuracy. |
| **Same cost** | "Free" also means no extra memory or time. | Optimizer-state memory (hand count and code count) and wall time per run. |

Known costs, which we will state in the report:
- the code has to call `optimizer.train()` / `optimizer.eval()`;
- BatchNorm statistics must be recomputed (50 forward batches) before every evaluation, because
  the evaluated weights *x* differ from the weights *y* where gradients were taken.

Evidence to cite: the authors report that Schedule-Free matches or beats cosine schedules on
problems from CIFAR to ImageNet and GPT-2. Schedule-Free AdamW also won the self-tuning track of
the MLCommons AlgoPerf 2024 challenge. Our project is an independent, statistically tested
replication on a smaller setting.

## 4. "What are these metrics for, and how are they required for the goal?"

Each metric now answers exactly one question. If we dropped it, that question could not be answered.

| Goal / question | Metric | Why this metric (and not something else) | Decision rule (what result means what) |
|---|---|---|---|
| **Q1. Is Schedule-Free as accurate?** | **Test accuracy**, 5 seeds per optimizer | It is the outcome a user cares about. Test data is used only once at the end, so it is an unbiased estimate. One run is not enough: seed-to-seed noise (~0.1–0.3 pp) is the same size as the gaps we expect. | Mean ± 95% CI (t, df = 4) per optimizer. |
| | **One-way ANOVA + pairwise tests (Holm)** | Answers "is there *any* difference?" among the three, including the SGD vs AdamW context. | p < 0.05 → at least one optimizer differs. |
| | **Equivalence test (TOST), margin ±0.5 pp** | **Required** because a non-significant ANOVA does **not** prove "equal". It may just mean too few runs. TOST is the test whose null hypothesis is "they differ by more than 0.5 pp". Rejecting it shows equivalence. | Equivalent if the 90% CI of (SF − baseline) lies inside [−0.5, +0.5] pp. |
| **Q2. Same kind of solution?** | **Sharpness λ_max** (largest eigenvalue of the training-loss Hessian, by power iteration) | Two models with the same accuracy can sit in very different minima. A loss curve cannot show this. λ_max measures the steepest curvature. Flat minima are associated with better generalization (Keskar et al., 2017). It is also exactly the eigenvalue topic from class. | ANOVA on λ_max across optimizers; Spearman ρ between λ_max and test accuracy. Treated as *suggestive* (n = 15; BatchNorm makes λ_max scale-dependent). |
| **Benefit: usable without knowing T?** | **Anytime accuracy**: val. accuracy at epochs 10, 25 (and 50) | Directly tests the method's main selling point. Without it, the project would only test "is it as good", never "what does it buy". It needs no extra runs: it is read from the per-epoch logs. | If Schedule-Free is clearly ahead mid-run and equivalent at the end, the benefit is real. |
| **Benefit: free?** | **Optimizer memory** (hand count vs `optimizer.state` vs peak GPU) and **wall time** | "Free" requires no extra cost. Hand count: SGD keeps 1 extra copy of the weights (~43 MB), AdamW 2 (m, v), Schedule-Free 2 (z, v). The code check confirms this exactly. | Memory: equal to AdamW. Time: equal within ~5%, plus the small BN-recalibration overhead. |
| *Exploratory* | **Step-size stability**: lr × curvature ÷ stability threshold | Links the eigenvalue to the gradient-descent lecture (a step larger than the threshold diverges on a quadratic). **Not needed** for Q1/Q2, so it is now marked exploratory. | Ratio near 1 → training ran at the "edge of stability" (Cohen et al., 2021). |

### Corrections to the original plan

- **Step-size limit formula.** The original plan compared the step size to **2/λ_max**. That limit is
  only for plain gradient descent. With momentum β = 0.9 (our SGD) the limit is **2(1+β)/η =
  3.8/η**. For Adam the relevant curvature is the *preconditioned* one, with limit 38/η for β₁ = 0.9
  (Cohen et al., 2022). Also, at the end of a cosine schedule η ≈ 0, so the check is trivially
  passed there. It is now measured at epochs 10 and 25 too (extra checkpoints are saved).
  For Schedule-Free we use the no-momentum limit 2/η as an approximation and label it as such.
- **Statistics plan made consistent.** The plan named both Welch ANOVA and repeated-measures ANOVA.
  **Primary:** repeated-measures ANOVA, paired t-tests and paired TOST, because seed *k* gives every
  optimizer the same initial weights and data order. **Robustness check:** Welch versions. Both are
  pre-registered and both are reported.
- **Weight decay matched correctly.** Weight decay is 0.05 for both AdamW and Schedule-Free. We
  checked in the library source that both apply it as `lr × wd` per step, so the same number means
  the same regularization.
- **Equivalence margin justified.** ±0.5 pp is smaller than the spread of published ResNet-18 /
  CIFAR-10 SGD results (~93–95%), and about 2–3× the expected seed noise. It is set before seeing results.
- Removed the unrelated Kaggle link ("name-that-llm") from the proposal header.

## 5. Revised "Approach" paragraph (paste into the proposal)

> We test whether Schedule-Free AdamW, which removes the learning-rate decay and therefore
> the need to fix the training length in advance, matches tuned SGD and AdamW with cosine decay
> when ResNet-18 is trained on CIFAR-10 under an identical budget (50 epochs, batch 128,
> identical 2-epoch linear warmup, identical data split, augmentation and precision). After
> tuning only the learning rate on a held-out validation set, each optimizer is run with 5 seeds.
> **Accuracy (Q1)** is compared with confidence intervals, repeated-measures ANOVA and an
> equivalence test (TOST, ±0.5 pp), because "no significant difference" does not imply
> equivalence. **Solution type (Q2)** is compared via the largest Hessian eigenvalue of the final
> model, computed by power iteration with Hessian-vector products. **The claimed benefit** is
> measured as validation accuracy part-way through training (anytime performance) and as memory and
> time cost. Warmup is kept for all optimizers: Schedule-Free removes only the T-dependent decay, and
> giving every optimizer the same warmup isolates the decay as the single difference.

## References

- Defazio, A., Yang, X., Mehta, H., Mishchenko, K., Khaled, A., Cutkosky, A. (2024). *The Road Less Scheduled.* NeurIPS 2024. arXiv:2405.15682
- Loshchilov, I., Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR 2019.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
- Keskar, N. S., et al. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima.* ICLR 2017.
- Cohen, J., et al. (2021). *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability.* ICLR 2021.
- Cohen, J., et al. (2022). *Adaptive Gradient Methods at the Edge of Stability.* arXiv:2207.14484.
- Lakens, D. (2017). *Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses.* Social Psychological and Personality Science.
