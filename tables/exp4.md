| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_tuned__train_frac=0.3 | 3 | 3/3 | 1,000 | 1,007 ± 12 | 1,000 | 150 | 20.2 | 20.06 | 0.108 | 0.972 | 2,000 | 0 |
| baseline_tuned__train_frac=0.4 | 3 | 3/3 | 640 | 687 ± 136 | 640 | 230 | 12.4 | 19.51 | 0.052 | 1.000 | 1,580 | 0 |
| baseline_tuned__train_frac=0.5 | 3 | 3/3 | 490 | 477 ± 61 | 490 | 390 | 9.5 | 19.49 | 0.114 | 1.000 | 1,460 | 0 |
| baseline_tuned__train_frac=0.6 | 3 | 3/3 | 340 | 330 ± 75 | 350 | 310 | 7.0 | 21.01 | 0.047 | 0.999 | 1,320 | 0 |
| baseline_tuned__train_frac=0.7 | 3 | 3/3 | 320 | 333 ± 61 | 320 | 340 | 6.6 | 20.65 | 0.059 | 1.000 | 1,330 | 0 |
| grokfast_ema_tuned__train_frac=0.3 | 3 | 3/3 | 2,370 | 2,387 ± 47 | 2,370 | 330 | 47.1 | 19.89 | 0.013 | 1.000 | 2,400 | 0 |
| grokfast_ema_tuned__train_frac=0.4 | 3 | 3/3 | 1,780 | 1,687 ± 457 | 1,780 | 570 | 35.3 | 19.80 | 0.028 | 1.000 | 1,990 | 0 |
| grokfast_ema_tuned__train_frac=0.5 | 3 | 3/3 | 1,210 | 1,120 ± 165 | 1,210 | 890 | 24.2 | 20.11 | 0.526 | 1.000 | 1,820 | 0 |
| grokfast_ema_tuned__train_frac=0.6 | 3 | 3/3 | 800 | 827 ± 152 | 800 | 780 | 17.0 | 21.17 | 0.095 | 1.000 | 1,650 | 0 |
| grokfast_ema_tuned__train_frac=0.7 | 3 | 3/3 | 2,140 | 2,333 ± 1,539 | 2,140 | 2,170 | 44.6 | 19.61 | 0.409 | 1.000 | 2,200 | 0 |

- speed-up grokfast_ema_tuned__train_frac=0.3 -> baseline_tuned__train_frac=0.3: geometric mean x2.37 (per seed: 0: x2.30, 1: x2.37, 2: x2.44; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__train_frac=0.4 -> baseline_tuned__train_frac=0.4: geometric mean x2.42 (per seed: 0: x2.05, 1: x3.27, 2: x2.12; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__train_frac=0.5 -> baseline_tuned__train_frac=0.5: geometric mean x2.34 (per seed: 0: x2.27, 1: x2.28, 2: x2.49; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__train_frac=0.6 -> baseline_tuned__train_frac=0.6: geometric mean x2.52 (per seed: 0: x2.91, 1: x2.76, 2: x2.00; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__train_frac=0.7 -> baseline_tuned__train_frac=0.7: geometric mean x5.97 (per seed: 0: x5.35, 1: x2.81, 2: x14.14; 3 seeds where both grokked)
