# Where does Grokfast's 50× speed-up come from?

**Deep Learning Project 3 (Fall 2026).** Team: Zhongbo Liu, Mengqi Jia, and Peiwen Peng. Report: [`report/report.pdf`](report/report.pdf).

Grokfast (Lee et al., 2024) reports that amplifying the slow part of the
gradient makes a small transformer "grok" modular multiplication about 50×
faster. In the official README, however, the baseline is trained **without**
weight decay while both Grokfast runs are trained **with** weight decay
(0.01 for Grokfast-MA, 0.005 for Grokfast-EMA), and weight decay is itself a
strong grokking accelerator. This repository separates the two effects.

**Research questions**

1. How much of the speed-up comes from the gradient filter and how much from the weight decay added with it? (2×2 factorial)
2. With an equal tuning budget for both methods, how much advantage does Grokfast keep? (validation for selection, test for reporting)
3. Does the answer change with the amount of training data or the arithmetic task?

## Main results

All numbers: median over seeds of the steps until validation accuracy first
reaches 95% (x·y mod 97, 50% training data unless stated). Every table below
is in `tables/`, every figure in `figures/`, and both are rebuilt from the
saved runs in `results/` by `bash make_figures.sh`.

| Finding | Evidence |
|---|---|
| **Reproduction.** Official setting: baseline 65,440 steps (4/5 seeds grok within 100k), Grokfast-EMA 1,210, Grokfast-MA 1,030; paired speed-up ×53–60 (paper: ×44–50). | `tables/exp1.md`, `tables/exp2.md`, `figures/fig1_curves.png` |
| **The 2×2.** Weight decay alone: ×10–12; EMA filter alone: ×3.0; both: ×53. Effects multiply (EMA filter ×3.0 without and ×5.3 with weight decay); about 60–70% of the speed-up (on a log scale) comes from weight decay. | `tables/exp2.md`, `figures/fig2_factorial.png` |
| **The 2×2 for Grokfast-MA reverses this.** The MA filter alone: ×23 (2,790 steps); adding its official L2 0.01: a further ×2.8 (1,030). The same L2 alone does not help the baseline (2 of 3 seeds do not even fit the training set). About three quarters of the MA speed-up comes from the filter. | `tables/exp2b_factorial_ma.md` |
| **Fair comparison.** Same tuning budget (12 configurations each), selected on validation, reported on test with 5 fresh seeds: tuned baseline (AdamW, wd 1, lr 3e-3) 510 steps vs tuned Grokfast (Adam + L2 0.005, λ 2) 1,510 — baseline ×3.2 faster on every seed. Unchanged when Grokfast gets 6 extra configurations (18 runs) with lr 3e-3, and no α–λ setting beats the official one. | `tables/exp3_final.md`, `tables/exp3b_ranking.txt`, `figures/fig3b_tuning_with_extra.png`, `tables/exp5b_grokfast_hparams.md` |
| **Fair comparison, Grokfast-MA.** The same 12-configuration search for Grokfast-MA selects AdamW 3, λ 5: 750 test steps on the same seeds 100–104. That is ×2.2 faster than tuned Grokfast-EMA but still ×1.5 slower than the tuned baseline, on every seed. All 36 MA tuning runs grokked, and after grokking the tuned MA runs never fell below 95% validation accuracy (baseline: down to 11–59%). | `tables/exp3d_tuning_ma.md`, `tables/exp3d_final_ma.md` |
| **Generalisation.** Baseline ×2.3–3.1 faster on +, −, ×, ÷ and ×2.3–2.5 at 30–60% training data (×6 at 70%, noisy). Neither method groks x²+xy+y² within 20k steps. | `tables/exp4.md`, `tables/exp5.md`, `figures/fig4_fraction.png`, `figures/fig5_operations.png` |
| **Stability (failure case).** The fastest plain configurations keep collapsing after grokking (val acc down to 6–12%) and never stay above 90% within 10k steps. Requiring stable generalisation, the best configuration of each method is similar (baseline 1,890, Grokfast 2,700–3,000 steps on held-out seeds). An apparent stability advantage for Grokfast on seeds 100–102 did not replicate on seeds 103–107. | `tables/exp3c.md`, `tables/exp3c_heldout.md`, `figures/fig3c_stability_all_seeds.png` |
| **Weight norm does not set the grok time.** With weight decay both methods follow the same weight-norm trajectory, yet Grokfast groks at norm ≈50 and the baseline only at ≈20. | `figures/fig2_weight_norm.png` |

### Additional experiments

- **Grokfast-MA factorial (12 runs).** MA reached 95% validation accuracy in all three seeds at each weight decay setting. The median fell from 2,790 steps at weight decay 0 to 1,030 at 0.01. The unfiltered baseline reached the threshold in two of three seeds at 0 and one of three at 0.01 within 100,000 steps. [Table](tables/exp2b_factorial_ma.md) · [Runs](results/exp2b_factorial_ma/)
- **Grokfast-MA fair comparison (36 + 5 runs).** Same budget as experiment 3 (6 regularisers × λ ∈ {2, 5}, window 100, lr 1e-3, 3 tuning seeds), selected on validation, reported on test with seeds 100–104. Tuned MA: 750 steps; tuned baseline: 510; tuned EMA: 1,510. [Tuning table](tables/exp3d_tuning_ma.md) · [Final table](tables/exp3d_final_ma.md) · [Runs](results/exp3d_tuning_ma/), [final runs](results/exp3d_final_ma/)
- **Grokfast-EMA hyperparameters (54 runs).** All seeds reached 95% validation accuracy at λ = 1, 2, and 5 for each tested α. At λ = 10, all seeds reached the threshold at α = 0.90 and 0.99, while none did at α = 0.98. At λ = 20 or 50, none reached 95% within 20,000 steps. The runs recorded zero numerical divergences. [Table](tables/exp5b_grokfast_hparams.md) · [Heatmap](figures/exp5b_heatmap.png) · [Runs](results/exp5b_grokfast_hparams/)

## Setup

Python ≥ 3.10 and PyTorch ≥ 2.1. A single GPU (Colab T4 is enough) is
recommended; the code also runs on CPU or Apple MPS, just more slowly.

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 19 checks, ~30 s on CPU
```

On Colab, open `notebooks/run_on_colab.ipynb`: it clones the repo, saves
results to Google Drive (so a disconnect loses nothing) and runs every
experiment in order.

## One run

```bash
python run.py                                                    # official baseline: no filter, no weight decay
python run.py filter=ema alpha=0.98 lamb=2 weight_decay=0.005 \
       --label grokfast_ema --out results/manual/ema.json        # official Grokfast-EMA command
```

Any key of `DEFAULTS` in `grokstudy/train.py` can be set as `key=value`.

## All experiments

Each config in `configs/` is a set of runs. `sweep.py` runs them in parallel
and resumes where it stopped (finished runs are skipped). One JSON per run is
written to `results/<experiment>/`. Runs with weight decay (fast) start first,
each running job prints a progress line every 5,000 steps, and a run that is
an exact prefix of an existing result (same training settings and seed, it
would only stop earlier) is cut from that result instead of re-trained (e.g.
exp2 reuses exp1, exp4 and exp5 reuse exp2).

| Config | Runs | Question it answers | Assignment task |
|---|---|---|---|
| `exp1_reproduce.yaml` | 9 | Do we reproduce the official 39,890 vs 790 / 910 steps? | Task 1 |
| `exp2_factorial.yaml` | 20 | Filter on/off × weight decay on/off (EMA) | Task 2, controlled exp. |
| `exp2b_factorial_ma.yaml` | 12 | The same 2×2 for Grokfast-MA (completed, 12/12 runs) | – |
| `exp3_tuning.yaml` → `select_best` → final | 72 + 10 | Equal-budget tuning; select on val, report on test with new seeds | Task 3, fair comparison |
| `exp3b_grokfast_extra.yaml` | 18 | Grokfast also gets lr 3e-3 (extra budget for Grokfast only) | Task 3, robustness |
| `exp3c_stability.yaml` | 18 | Top-3 configs per method for 10k steps: does fast grokking stay? | Task 3, failure cases |
| `exp4_fraction.yaml` | 30 | Training fraction 30–70% with each method's tuned config | Controlled exp. |
| `exp5_operations.yaml` | 30 | + − × ÷ and x²+xy+y² with each method's tuned config | Generalisation, failure cases |
| `exp5b_grokfast_hparams.yaml` | 54 | Grokfast-EMA α × λ sweep (completed, 54/54 runs) | – |
| `exp3d_tuning_ma.yaml` → `select_best` → final | 36 + 5 | Equal-budget tuning for Grokfast-MA, reported on test with seeds 100–104 | Task 3, fair comparison |

```bash
python sweep.py configs/exp2_factorial.yaml --dry-run       # list runs
python sweep.py configs/exp2_factorial.yaml --workers 3     # run (3 processes share one GPU)
```

Held-out seeds for the stability check (selection used seeds 100–102):

```bash
python sweep.py configs/exp3c_stability.yaml --seeds 103 104 105 106 107 --results results/heldout
```

Fair-comparison pipeline (experiment 3):

```bash
python sweep.py configs/exp3_tuning.yaml --workers 3
python -m analysis.select_best results/exp3_tuning --out configs/generated/exp3_final.yaml
python sweep.py configs/generated/exp3_final.yaml --workers 3
python -m analysis.summarize results/exp3_final --metric step_test95
```

The same pipeline for Grokfast-MA:

```bash
python sweep.py configs/exp3d_tuning_ma.yaml --workers 3
python -m analysis.select_best results/exp3d_tuning_ma --out configs/generated/exp3d_final_ma.yaml --name exp3d_final_ma
python sweep.py configs/generated/exp3d_final_ma.yaml --workers 3
python -m analysis.summarize results/exp3_final results/exp3d_final_ma --metric step_test95 \
    --pair grokfast_ma_tuned baseline_tuned --pair grokfast_ema_tuned grokfast_ma_tuned
```

## Tables and figures

```bash
python -m analysis.summarize results/exp2_factorial --md tables/exp2.md \
    --pair baseline__weight_decay=0 grokfast_ema__weight_decay=0 \
    --pair baseline__weight_decay=0.005 grokfast_ema__weight_decay=0.005 \
    --pair baseline__weight_decay=0 baseline__weight_decay=0.005
python -m analysis.plot curves  results/exp1_reproduce --out figures/fig1_curves.png
python -m analysis.plot strip   results/exp2_factorial --x weight_decay --out figures/fig2_factorial.png
python -m analysis.plot curves  results/exp2_factorial --metric weight_norm --out figures/fig_norm.png
python -m analysis.plot ranked  results/exp3_tuning --out figures/fig3_tuning.png
python -m analysis.plot line    results/exp4_fraction --x train_frac --out figures/fig4_fraction.png
python -m analysis.plot strip   results/exp5_operations --x task --out figures/fig5_operations.png
python -m analysis.plot heatmap results/exp5b_grokfast_hparams --x lamb --y alpha --out figures/exp5b_heatmap.png
```

`--pair A B` prints the per-seed speed-up steps(A) / steps(B) and its
geometric mean. Seeds are paired: the same seed gives the same data split,
initialisation and minibatch order in every method.

## Protocol

* **Task and model** — exactly the official setup: x·y mod 97 with 0 ≤ x < 97, 0 < y < 97 (9,312 equations); 2-layer decoder-only transformer, width 128, 4 heads, 422,784 parameters; loss on the answer token only.
* **Optimiser** — Adam, lr 1e-3, betas (0.9, 0.98), linear warm-up over 10 updates, batch 512, as in the official code (on GPU we use PyTorch's fused Adam kernel: same update, less overhead). `weight_decay` with `optimizer=adam` is the coupled L2 penalty the official code uses; `optimizer=adamw` is decoupled weight decay.
* **Splits** — 50% train (4,656 equations, the official size); the other half is split equally into validation (2,328) and test (2,328). Hyperparameters are chosen on validation only; final numbers are reported on test with seeds never used for tuning.
* **Metric** — grok step = first evaluation with validation accuracy ≥ 95% (the official definition), evaluated every 10 steps. We also record test-accuracy milestones, the memorisation step (train ≥ 99%), training time excluding evaluation, the weight norm, and the lowest validation accuracy after grokking (instability).
* **Runs that never grok** are kept: medians count them as slower than every run that grokked; mean ± std use only the runs that did; plots show them as hollow triangles at the budget.
* **Stopping** — a run stops `patience_steps` (default 1,000) after validation accuracy first reaches 95% (the grok step), or at `max_steps`. Some runs plateau near 97% and would otherwise run to the budget without changing any reported number.
* **Wall-clock** — parallel workers share the CPU that launches GPU kernels, so a run's ms/step depends on how many other runs were active. Compare per-step cost with the single-run speed check in the notebook (T4: 6.6 ms/step baseline, 6.2 ms/step Grokfast-EMA), and report time to grok as grok steps × that cost.

## Differences from the official code

| | Official | Here | Why |
|---|---|---|---|
| Held-out data | 50% validation | 25% validation + 25% test | select on val, report on test |
| Grokfast-MA | sums the whole 100-gradient window every step | running sum, recomputed exactly every 100 steps | same result, faster; our MA wall-clock is therefore lower |
| Train accuracy | running average during the epoch | full train set at each evaluation | exact value |
| Timing | includes evaluation | training steps only | per-step cost of the filter is not diluted |
| Minibatch order | global RNG | own generator per seed | paired comparisons |

Sanity check (`results/sanity_check_cpu/`, one seed, CPU, short budget; not
part of the experiments): Grokfast-EMA with the official command groks at step
930 (official README: 910).

All tables and figures can be rebuilt from `results/` with `bash make_figures.sh`.

## Repository layout

```
grokstudy/        data.py, model.py, filters.py, train.py, experiments.py
configs/          one YAML per experiment
run.py            single run          sweep.py   parallel, resumable sweeps
analysis/         summarize.py, select_best.py, plot.py
tests/            unit tests (data, filters, model, configs, short runs)
notebooks/        run_on_colab.ipynb
results/          one JSON per run (config, metrics, full history, environment)
figures/, tables/ generated by the analysis scripts
report/           report.pdf, its LaTeX source, and build_pdf.py (typesets the report from its Markdown)
```

## Compute

All experiments ran on one NVIDIA Tesla T4 (Google Colab; the Grokfast-MA fair comparison on Kaggle), three runs at a time.
For the main experiments, 216 runs were trained (2.0 M optimisation steps, 16.9 run-hours, about 5.6 hours
of wall-clock time); 21 more were cut from identical earlier runs. The additional experiments (exp2b, exp5b, exp3d) trained another 95 runs. A single run
takes 6.6 ms per step for the baseline and 6.2 ms for Grokfast-EMA when it has
the GPU to itself (about 20 ms per step when three share it). Each result JSON
records its device, runtime and full configuration.

## Acknowledgements and references

* The model architecture and the Grokfast update rules follow the official
  code, <https://github.com/ironjr/grokfast> (MIT License, © 2024 Jaerin Lee);
  the filters were re-implemented and are unit-tested against the update rules.
* Code in this repository was written with the help of an AI assistant
  (Claude, Anthropic). The team reviewed it and is responsible for it.
* Lee et al., *Grokfast: Accelerated Grokking by Amplifying Slow Gradients*, 2024. <https://arxiv.org/abs/2405.20233>
* Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022. <https://arxiv.org/abs/2201.02177>
* Liu et al., *Omnigrok: Grokking Beyond Algorithmic Data*, ICLR 2023. <https://arxiv.org/abs/2210.01117>
* *A simple method for accelerating grokking*, LessWrong, 2025. <https://www.lesswrong.com/posts/38RcAQezS2AEcaEGv/a-simple-method-for-accelerating-grokking>
* *How to Tame Grokking: Representation Geometry as a Control Signal*, 2026. <https://arxiv.org/abs/2607.11666>
