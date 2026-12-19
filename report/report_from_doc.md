# Where does Grokfast’s 50× speed-up come from? Disentangling gradient filtering from weight decay

Dec 19, 2026 · @zhongbo

## Abstract

Grokfast (Lee et al., 2024) amplifies the slowly varying part of the gradient and reports that a small transformer groks modular multiplication about 50× faster. In the official comparison, however, the baseline is trained without weight decay while Grokfast is trained with it. We reproduce the result (53–60× in our runs) and then separate the two factors with a 2×2 experiment: weight decay alone gives about 10–12× and the gradient filter about 3–5×, and the two effects multiply. We then compare the methods fairly, with the same tuning budget for each, selection on validation data and reporting on test data with fresh seeds. A tuned plain optimiser (AdamW) reaches 95% validation accuracy about 3× sooner than tuned Grokfast. This holds when Grokfast gets extra learning-rate tuning, on four of five arithmetic tasks, and at every training-set size from 30% to 70%. The fastest plain configurations are, however, unstable after grokking. When stable generalisation is required, the best configurations of the two methods perform similarly. A stability advantage for Grokfast that we saw on our first three seeds did not replicate on five held-out seeds.

**Team:** \[Name 1\], \[Name 2\], \[Name 3\] (individual contributions at the end of the report).

**Code, saved runs and notebooks:** [github.com/zhongbooooo/grokfast-study](https://github.com/zhongbooooo/grokfast-study). Every table and figure in this report is rebuilt from the saved runs with `bash make_figures.sh`.

## 1 Introduction

In *grokking*, a network trained on a small algorithmic dataset fits its training set early, but only generalises much later (Power et al., 2022). On modular arithmetic, a two-layer transformer can reach 100% training accuracy within a few hundred steps and still need tens of thousands more steps to generalise. Methods that shorten this delay are interesting both in practice and for understanding what drives generalisation.

Grokfast (Lee et al., 2024) treats the parameter updates as a signal over time. It low-pass filters the gradient and adds the slow component back, amplified. The paper reports that this makes grokking up to 50× faster. In the official repository, the baseline for that comparison is trained with Adam and no weight decay. The two Grokfast runs add a weight decay of 0.01 (moving-average filter) and 0.005 (exponential-moving-average filter). Weight decay is itself one of the strongest known grokking accelerators (Power et al., 2022; Liu et al., 2023), so the headline number mixes two interventions.

We ask three questions:

1. How much of the speed-up comes from the gradient filter, and how much from the weight decay added with it?
2. When both methods get the same tuning budget, how much advantage does Grokfast keep?
3. Do the answers change with the arithmetic task or the amount of training data?

Our findings:

- **Reproduction.** In the official setting Grokfast groks 53–60× faster than the baseline (the paper reports 44–50×).
- **Decomposition.** Weight decay accounts for a factor of about 10–12 and the filter for about 3–5. The two effects multiply, so roughly 60–70% of the speed-up, on a log scale, comes from weight decay.
- **Fair comparison.** With an equal tuning budget, a plain AdamW configuration reaches 95% validation accuracy about 3× sooner than the best Grokfast configuration. This holds on every one of five held-out test seeds, on four of five tasks and at all five training-set sizes.
- **Stability.** The fastest plain configurations keep collapsing after they grok. Measured by *stable* generalisation, the best configurations of both methods are similar. We report one apparent Grokfast advantage that did not survive held-out seeds.

## 2 Related work

**Grokking.** Power et al. (2022) observed delayed generalisation on small algorithmic datasets and found weight decay to be the most effective intervention for speeding it up. Nanda et al. (2023) reverse-engineered a grokked modular-addition transformer: it implements a Fourier-based algorithm. They also showed that weight decay gradually removes the memorising solution. Liu et al. (2023, Omnigrok) tie grokking to the weight norm: large initial weights cause the delay, and keeping the norm at a suitable value removes it. Thilak et al. (2022) describe the *slingshot* effect, a cycle of loss spikes and recoveries late in training with adaptive optimisers. It resembles the repeated collapses we see in Section 4.4.

**Accelerating grokking.** Grokfast (Lee et al., 2024) filters gradients with a moving average (MA) or an exponential moving average (EMA) and adds the filtered signal back, amplified. Tveit et al. (2025) report faster grokking with the Muon optimiser than with AdamW. Two non-peer-reviewed or very recent sources raise the issue we test. A 2025 blog post (LessWrong, 2025) noted that the Grokfast baseline has no weight decay and reported a weight-decay baseline grokking in about 2,000 steps. Kazanskii (2026) found tuned weight decay to accelerate grokking much more than Grokfast. Neither separates the two factors in a factorial design, controls the tuning budget, or examines stability, which is what we add.

**Fair optimiser comparisons.** Choi et al. (2019) show that conclusions about optimisers can reverse when the hyperparameter search is done carefully and equally for each method. We follow their advice: the same number of configurations per method, selection on validation data, and reporting on test data with seeds not used for selection.

## 3 Setup and methods

**Task and data.** We use the official Grokfast setting: each example is the token sequence `[x, op, y, =]`, and the target is x·y mod 97 for 0 ≤ x < 97 and 0 < y < 97, giving 9,312 equations. For Section 4.5 we also use x+y, x−y, x÷y (multiplication by the modular inverse) and x²+xy+y² over the same domain. By default, 50% of the equations are used for training (4,656, the official size). Unlike the official code, we split the remaining half equally into a validation set (2,328) and a test set (2,328).

**Model and optimiser.** The model is identical to the official one: a decoder-only transformer with 2 layers, width 128 and 4 heads (422,784 parameters), trained with cross-entropy on the answer token only. Unless a section says otherwise, we follow the official optimiser settings: Adam with learning rate 10⁻³ and betas (0.9, 0.98), a 10-step linear warm-up and batch size 512. With `optimizer=adam`, weight decay is the coupled L2 penalty the official code uses. With `optimizer=adamw` it is decoupled (Loshchilov and Hutter, 2019).

**Grokfast.** After each backward pass, the EMA variant replaces the gradient g as follows (official defaults α = 0.98, λ = 2):

```latex
h_t = \alpha\, h_{t-1} + (1-\alpha)\, g_t, \qquad \tilde g_t = g_t + \lambda\, h_t, \qquad h_0 = g_0
```

The MA variant adds λ times the mean of the last 100 raw gradients (λ = 5), once that window is full. We re-implemented both filters and unit-test them against these rules.

**Metrics.** The *grok step* is the first evaluation, every 10 steps, at which validation accuracy reaches 95%, as in the Grokfast paper. Runs stop 1,000 steps after that point or at a step budget. A run that never reaches 95% is kept: medians count it as slower than every run that did, and plots show it at the budget. For stability we report the *stable step*, the first step after which validation accuracy reaches 95% and never again falls below 90% for the rest of a 10,000-step run, together with the lowest validation accuracy after grokking. We report medians over seeds and compare methods by paired, per-seed ratios: a given seed fixes the data split, the initialisation and the minibatch order in every method.

**Protocol for the fair comparison.** Each method gets 12 configurations and 3 tuning seeds. Both search the same six regularisers: Adam + L2 ∈ {0.002, 0.005, 0.01} and AdamW ∈ {0.3, 1, 3}. The baseline also tunes the learning rate ∈ {10⁻³, 3·10⁻³}, and Grokfast tunes λ ∈ {2, 5} at learning rate 10⁻³. We select the configuration with the lowest median validation grok step, re-run it on 5 new seeds, and report the test-set grok step. Section 4.3 then gives Grokfast 6 extra configurations (18 runs) with learning rate 3·10⁻³.

**Compute.** All runs used one NVIDIA T4 (Google Colab): 216 trained runs, 2.0 M optimisation steps, about 5.6 hours of wall-clock time with three runs sharing the GPU. On its own, a run takes 6.6 ms per step without the filter and 6.2 ms with Grokfast-EMA, so the filter’s per-step cost is negligible and we compare methods in steps.

## 4 Results

### 4.1 Reproduction

With the three official commands, both Grokfast variants grok in about 1,000 steps: EMA at 930, 1,210 and 1,220 steps, and MA at 1,000, 1,030 and 1,060. The paper reports 910 and 790 for single runs. The baseline is slower than the paper’s single run (39,890 steps). Over five seeds it grokked at 46,600, 54,790, 65,440 and 68,910 steps, and once not at all within 100,000 steps (median 65,440). Paired by seed, Grokfast-EMA is 53× faster (geometric mean over 4 seeds, range 27–87×) and Grokfast-MA 60× faster (2 seeds). The qualitative result reproduces, with a somewhat larger gap than reported.

Figure 1 shows the classic grokking picture for the baseline. Training accuracy reaches 99% at about 400 steps, while validation accuracy climbs slowly and noisily over the next \~60,000 steps. It is not a sudden jump. With either Grokfast variant, memorisation and generalisation nearly coincide: training accuracy reaches 99% at 890 (EMA) and 1,020 (MA) steps.

&#91;image: Figure 1: training and validation accuracy of the official baseline, Grokfast-EMA and Grokfast-MA\]

*Figure 1. Official setting (x·y mod 97, 50% training data, 3 seeds). Solid lines: validation accuracy, median over seeds, with the min–max band. Dashed lines: training accuracy, median. Runs stop 1,000 steps after reaching 99% validation accuracy or at 100,000 steps.*

### 4.2 Separating the filter from weight decay

We cross Grokfast-EMA (on/off) with weight decay (0 or the official 0.005) and keep everything else at the official setting, with 5 paired seeds per cell.

*Table 1. Median steps to 95% validation accuracy (runs that grokked within 100,000 steps / runs).*

|  | Weight decay 0 | Weight decay 0.005 |
| --- | --- | --- |
| Baseline (no filter) | 65,440 (4/5) | 5,600 (5/5) |
| Grokfast-EMA | 17,050 (5/5) | 1,210 (5/5) |

*Table 2. Paired speed-up from switching on one factor: geometric mean over seeds where both runs grokked (range).*

| Factor switched on | Other factor off | Other factor on |
| --- | --- | --- |
| Weight decay 0.005 | ×10.1 (4 seeds; 4.1–22.5) | ×17.0 (5 seeds; 11.8–29.7) |
| Grokfast filter | ×3.0 (4 seeds; 1.9–4.8) | ×5.3 (5 seeds; 2.5–7.5) |

Both factors matter, and their effects roughly multiply: ×10.1 × ×5.3 ≈ ×53, the measured effect of switching both on. On a log scale, weight decay accounts for 58–71% of the combined speed-up, depending on which factor is counted first. The filter’s contribution is real: in all nine paired comparisons it shortened the time to grok. Each factor is somewhat stronger when the other is present, but the seed ranges overlap, so we do not claim an interaction.

The two factors also act differently (Figure 2). Weight decay *delays memorisation*: training accuracy reaches 99% at a median of 5,170 steps instead of 400. Generalisation then follows almost at once, at 5,600 steps. The filter leaves memorisation fast (610 steps without weight decay) and only brings generalisation forward, from 65,440 to 17,050 steps.

&#91;image: Figure 2: steps to 95% validation accuracy in the 2x2 of filter and weight decay\]

*Figure 2. Steps to 95% validation accuracy in the 2×2 (log scale). Dots: individual seeds; black bars: medians; triangle: did not grok within 100,000 steps.*

### 4.3 Fair comparison under an equal tuning budget

*Table 3. Equal-budget tuning: median validation grok step over 3 tuning seeds (–: no seed grokked within 20,000 steps; otherwise all 3 grokked unless noted). Bold: each method’s selected configuration.*

| Regulariser | Baseline, lr 10⁻³ | Baseline, lr 3·10⁻³ | Grokfast, λ = 2 | Grokfast, λ = 5 |
| --- | --- | --- | --- | --- |
| Adam + L2 0.002 | 1,510 | 890 | 1,790 | 1,660 |
| Adam + L2 0.005 | 5,590 | – | **1,210** | 1,810 |
| Adam + L2 0.01 | – | – | 2,010 | 4,190 |
| AdamW 0.3 | 3,410 | 1,270 | 7,490 | 8,310 |
| AdamW 1 | 1,030 | **490** | 2,430 | 3,560 |
| AdamW 3 | 750 | – | 1,220 | 5,860 (2/3) |

The search selects AdamW with weight decay 1 and learning rate 3·10⁻³ for the baseline. For Grokfast it selects exactly the official configuration. Re-run on five fresh seeds and measured on the **test** set, the tuned baseline groks in a median of **510** steps (502 ± 66) and tuned Grokfast in **1,510** (1,606 ± 323). The baseline is faster on every seed, by ×3.2 on average (range 2.5–4.2).

Three checks support this result.

- **Learning rate.** The baseline’s advantage does not come from its learning-rate search. At learning rate 10⁻³ alone, its best configuration (AdamW 3, 750 steps) still beats Grokfast’s best (1,210).
- **Extra budget for Grokfast.** We gave Grokfast 6 more configurations (its two best regularisers and the baseline’s best, λ ∈ {1, 2}) at learning rate 3·10⁻³. Only 5 of these 18 runs grokked within 20,000 steps, and the best median was 12,280 steps. With 18 configurations against the baseline’s 12, Grokfast’s ranking is unchanged (Figure 3).
- **Robustness across configurations.** Grokfast is the more forgiving method in one respect: 11 of its 12 configurations grokked on every tuning seed, against 8 of 12 for the baseline. All four baseline failures used learning rate 3·10⁻³ or the strongest L2.

Table 3 also shows that the filter’s effect depends on how weight decay is applied. With Adam + L2 at 0.005–0.01, the filter helps a lot: it speeds grokking up 4.6× and rescues the L2 0.01 setting, where the baseline does not even fit its training set. With decoupled AdamW decay, it slows grokking down by 1.6–2.4×. One possible explanation, which we did not test: with coupled L2, the penalty passes through Adam’s normalisation together with the loss gradient. Amplifying the loss gradient by up to 1+λ then weakens the penalty’s relative pull, much like using a smaller L2 coefficient. AdamW’s decoupled decay is not affected.

&#91;image: Figure 3: each method's tuning configurations ranked by median validation grok step\]

*Figure 3. Each method’s configurations sorted from best to worst by median validation grok step (3 tuning seeds). Baseline: the 12 equal-budget configurations. Grokfast-EMA: the same 12 plus the 6 extra configurations at learning rate 3·10⁻³. Triangles: did not grok within 20,000 steps.*

### 4.4 Fast is not the same as stable

The tuned baseline sometimes lost most of its validation accuracy right after grokking: the worst value within 1,000 steps of grokking was 11.5%. To check whether fast grokking lasts, we trained the three best configurations of each method for 10,000 steps without early stopping. We first used seeds 100–102, then five held-out seeds, 103–107.

*Table 4. Long runs of the top-3 configurations from Table 3. “Stable”: median step after which validation accuracy never again falls below 90%. Pairs of values give seeds 100–102 / 103–107.*

| Configuration | First 95% | Stable | Lowest val. acc. after grokking (103–107) |
| --- | --- | --- | --- |
| Baseline 1st: AdamW 1, lr 3·10⁻³ | 520 / 440 | 9,600 / 9,900 | 6% |
| Baseline 2nd: AdamW 3, lr 10⁻³ | 840 / 900 | 10,000 / >10,000 | 11% |
| Baseline 3rd: Adam + L2 0.002, lr 3·10⁻³ | 1,040 / 1,190 | 3,600 / **1,890** | 23% |
| Grokfast 1st: official (Adam + L2 0.005, λ 2) | 1,500 / 1,580 | 3,200 / 3,000 | 21% |
| Grokfast 2nd: AdamW 3, λ 2 | 880 / 1,160 | 7,200 / 3,300 | 24% |
| Grokfast 3rd: Adam + L2 0.002, λ 5 | 2,340 / 2,690 | **2,400** / 2,700 | 78% |

The two fastest baseline configurations never settle. Their validation accuracy keeps collapsing to 6–20% and recovering, and the median run is not stable within 10,000 steps (Figure 4). On held-out seeds, baseline 2nd even ends at a median of 70% validation accuracy. These repeated collapses look like the slingshot effect (Thilak et al., 2022). The grok-step metric used for tuning cannot see them: it rewards configurations that touch 95% early, whether or not they stay there.

On seeds 100–102, the configuration that became stable soonest was Grokfast 3rd (2,400 steps, against 3,600 for the best baseline). That suggested Grokfast’s real advantage might be stability rather than speed. However, these seeds were also used to choose the configurations, so we re-ran all six on five new seeds. There the order reverses: baseline 3rd becomes stable in 1,890 steps, and the Grokfast configurations in 2,700–3,300. Under a stability criterion, the best configuration of each method becomes stable in roughly 2,000–3,000 steps, and neither method wins consistently. The one stability property that does replicate is the depth of the dips: the slow, small-L2 Grokfast configuration never fell below 78% after grokking (81% on the first seeds). Because the stored history is sampled every 100 steps after step 2,000, very short dips can be missed, for both methods alike.

&#91;image: Figure 4: accuracy curves of the selected configurations over 8 seeds, 10,000 steps\]

*Figure 4. Validation accuracy (solid) and training accuracy (dashed) of the selected configurations over 8 seeds (100–107), trained for 10,000 steps without early stopping. Lines: medians; bands: min–max. The baseline’s band keeps reaching down after grokking, as individual runs collapse and recover.*

### 4.5 Other tasks and other amounts of data

We re-ran the two tuned configurations from Section 4.3 on four other tasks and at five training-set sizes, with 3 seeds each and a 20,000-step budget. Both configurations were chosen on x·y mod 97 with 50% training data, so neither method was tuned for the new settings.

*Table 5. Median steps to 95% validation accuracy, tuned configurations (–: no seed grokked within 20,000 steps). The paired ratio is Grokfast steps divided by baseline steps, as a geometric mean over seeds.*

| Task | x+y | x−y | x·y | x÷y | x²+xy+y² |
| --- | --- | --- | --- | --- | --- |
| Baseline | 440 | 540 | 490 | 600 | – |
| Grokfast | 1,030 | 1,710 | 1,210 | 1,910 | – |
| Paired ratio | 2.7 | 3.0 | 2.3 | 3.1 | – |

| Training fraction (x·y) | 30% | 40% | 50% | 60% | 70% |
| --- | --- | --- | --- | --- | --- |
| Baseline | 1,000 | 640 | 490 | 340 | 320 |
| Grokfast | 2,370 | 1,780 | 1,210 | 800 | 2,140 |
| Paired ratio | 2.4 | 2.4 | 2.3 | 2.5 | 6.0 |

The fair-comparison result carries over: the tuned baseline is 2.3–3.1× faster on every task that either method solves and at every data size, and more data speeds up both methods. At 70% training data, Grokfast’s three seeds vary widely (900 to 3,960 steps), so we do not read much into its slower median there.

x²+xy+y² is a failure case for both methods: no seed reaches 95% within 20,000 steps (median final validation accuracy 68% for the baseline, 64% for Grokfast). The failures look different, though. One baseline seed lost even its training fit (99% → 57%, validation 36%). All Grokfast runs stayed at 100% training accuracy while validation accuracy crept up (61–72% at the end) and the weight norm fell steadily. Grokfast may therefore just need a longer budget on this task. Plots for this section are in the repository (`figures/fig4_fraction.png`, `figures/fig5_operations.png`).

### 4.6 The weight norm does not set the grokking time

Omnigrok (Liu et al., 2023) explains grokking through the weight norm: training slowly moves the weights from a large-norm memorising solution to a smaller-norm generalising one. If that were the whole story, the filter would speed up grokking by speeding up the decrease in norm. Figure 5 argues against this. With weight decay, the baseline and Grokfast follow the same norm trajectory: the filter does not change how fast the norm shrinks. Yet Grokfast groks at about 1,200 steps, when the norm is near 50, while the baseline only groks at about 5,600 steps, near 20. Without weight decay, both norms grow from their initial value of about 122. Grokfast’s norm grows faster, to about 230 when it groks, and it still groks 4× earlier than the baseline, whose norm is about 350 at that point. Whatever the filter does, it does not act by changing the overall scale of the weights. Our data cannot say what it does instead. A natural next step would be to track the Fourier structure of the embeddings (Nanda et al., 2023) for each method.

&#91;image: Figure 5: weight norm during training in the 2x2\]

*Figure 5. Global L2 norm of all parameters in the 2×2 (median over 5 seeds, with the min–max band). Colour: method; dashed: no weight decay; solid: weight decay 0.005. Dots: median grok step.*

## 5 Discussion

**What the 50× is made of.** Grokfast’s headline speed-up is real but compound. Most of it comes from weight decay, which the official comparison adds to the Grokfast runs only. The gradient filter contributes a consistent but smaller factor of 3–5. Once the baseline is tuned with the same care, a plain AdamW configuration reaches 95% validation accuracy about 3× sooner than the best Grokfast configuration. That holds on held-out test seeds, on four tasks and at five data sizes, and it survives extra tuning for Grokfast. In this setting, Grokfast does not hold up as a way to speed up grokking. Its benefit is largest exactly where the official baseline sits: Adam with coupled L2 and little or no weight decay.

**What the filter is still good for.** Grokfast is more forgiving. More of its configurations grok on every seed, it rescues settings where plain Adam + L2 fails to fit, and its slow, small-L2 configuration had the shallowest dips after grokking. A user who cannot afford a careful search might reasonably prefer it. In our data, though, it is never the fastest option.

**Limitations.** We study one architecture and one task family at small scale, so the conclusions may not transfer to Grokfast’s other benchmarks (MNIST, IMDb, QM9). Most cells have 3–5 seeds, enough for the large effects we report but not for small differences such as the possible interaction in Table 2. The tuning grids are coarse (two learning rates or two λ values per regulariser), and we fixed Grokfast’s α at 0.98. A finer search might move either method, but the 3× gap is wide compared with the variation within each grid. The stable step depends on its thresholds (95%/90%) and on history sampled every 100 steps after step 2,000. Finally, all timings were measured with three runs sharing a GPU, so we compare methods in steps and report the per-step cost separately.

**Lessons learned.**

1. Check what else differs between the two arms of a headline comparison. Here one missing setting accounted for most of a 50× claim.
2. Never select and evaluate on the same seeds. Our most interesting intermediate finding, that Grokfast is more stable, disappeared on held-out seeds.
3. The metric used for tuning shapes the conclusion. “First time above 95%” favours configurations that spike up early and then collapse.
4. Cheap experiments make rigour affordable. Each run took minutes, so we could use paired seeds, censoring-aware statistics and reuse of finished runs. Overall, 216 runs fit into about six GPU-hours.

## Individual contributions and acknowledgements

- **\[Name 1\]:** \[contribution, to be filled in by the team\]
- **\[Name 2\]:** \[contribution, to be filled in by the team\]
- **\[Name 3\]:** \[contribution, to be filled in by the team\]

**External code and AI assistance.** The model architecture and the Grokfast update rules follow the official implementation (github.com/ironjr/grokfast, MIT License). We re-implemented them and checked them with unit tests. The code in our repository and a first draft of this report were written with the help of an AI assistant (Claude, Anthropic). The team reviewed and verified the code, the experiments and every reported number, and is responsible for them.

## References

- Choi, D., Shallue, C. J., Nado, Z., Lee, J., Maddison, C. J., and Dahl, G. E. (2019). [On empirical comparisons of optimizers for deep learning](https://arxiv.org/abs/1910.05446). arXiv:1910.05446.
- Kazanskii, M. A. (2026). [How to tame grokking: Representation geometry as a control signal](https://arxiv.org/abs/2607.11666). arXiv:2607.11666.
- Lee, J., Kang, B. G., Kim, K., and Lee, K. M. (2024). [Grokfast: Accelerated grokking by amplifying slow gradients](https://arxiv.org/abs/2405.20233). arXiv:2405.20233. Code: [github.com/ironjr/grokfast](https://github.com/ironjr/grokfast).
- LessWrong (2025). [A simple method for accelerating grokking](https://www.lesswrong.com/posts/38RcAQezS2AEcaEGv/a-simple-method-for-accelerating-grokking). Blog post.
- Liu, Z., Michaud, E. J., and Tegmark, M. (2023). [Omnigrok: Grokking beyond algorithmic data](https://arxiv.org/abs/2210.01117). ICLR 2023.
- Loshchilov, I. and Hutter, F. (2019). [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101). ICLR 2019.
- Nanda, N., Chan, L., Lieberum, T., Smith, J., and Steinhardt, J. (2023). [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217). ICLR 2023.
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., and Misra, V. (2022). [Grokking: Generalization beyond overfitting on small algorithmic datasets](https://arxiv.org/abs/2201.02177). arXiv:2201.02177.
- Thilak, V., Littwin, E., Zhai, S., Saremi, O., Paiss, R., and Susskind, J. (2022). [The slingshot mechanism: An empirical study of adaptive optimizers and the grokking phenomenon](https://arxiv.org/abs/2206.04817). arXiv:2206.04817.
- Tveit, A., Remseth, B., and Skogvold, A. (2025). [Muon optimizer accelerates grokking](https://arxiv.org/abs/2504.16041). arXiv:2504.16041.
