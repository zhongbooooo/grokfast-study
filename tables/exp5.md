| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_tuned__task=add | 3 | 3/3 | 440 | 433 ± 31 | 440 | 370 | 8.7 | 19.98 | 0.116 | 0.852 | >20,000 | 0 |
| baseline_tuned__task=div | 3 | 3/3 | 600 | 580 ± 62 | 600 | 470 | 11.7 | 19.51 | 0.026 | 1.000 | 1,550 | 0 |
| baseline_tuned__task=mul | 3 | 3/3 | 490 | 477 ± 61 | 490 | 390 | 9.5 | 19.49 | 0.114 | 1.000 | 1,460 | 0 |
| baseline_tuned__task=poly | 3 | 0/3 | >20,000 | - | >20,000 | 580 | - | 19.48 | - | 0.678 | >20,000 | 0 |
| baseline_tuned__task=sub | 3 | 3/3 | 540 | 560 ± 72 | 540 | 450 | 10.7 | 19.55 | 0.092 | 1.000 | 1,490 | 0 |
| grokfast_ema_tuned__task=add | 3 | 3/3 | 1,030 | 1,167 ± 290 | 1,040 | 910 | 20.4 | 19.68 | 0.316 | 1.000 | 1,950 | 0 |
| grokfast_ema_tuned__task=div | 3 | 3/3 | 1,910 | 1,837 ± 524 | 1,910 | 1,290 | 37.5 | 19.71 | 0.341 | 1.000 | 1,910 | 0 |
| grokfast_ema_tuned__task=mul | 3 | 3/3 | 1,210 | 1,120 ± 165 | 1,210 | 890 | 24.2 | 20.11 | 0.526 | 1.000 | 1,820 | 0 |
| grokfast_ema_tuned__task=poly | 3 | 0/3 | >20,000 | - | >20,000 | 670 | - | 19.51 | - | 0.643 | >20,000 | 0 |
| grokfast_ema_tuned__task=sub | 3 | 3/3 | 1,710 | 1,663 ± 234 | 1,700 | 1,110 | 33.6 | 19.65 | 0.250 | 1.000 | 1,870 | 0 |

- speed-up grokfast_ema_tuned__task=add -> baseline_tuned__task=add: geometric mean x2.65 (per seed: 0: x3.41, 1: x2.24, 2: x2.42; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__task=sub -> baseline_tuned__task=sub: geometric mean x2.97 (per seed: 0: x3.74, 1: x3.17, 2: x2.20; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__task=mul -> baseline_tuned__task=mul: geometric mean x2.34 (per seed: 0: x2.27, 1: x2.28, 2: x2.49; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__task=div -> baseline_tuned__task=div: geometric mean x3.09 (per seed: 0: x3.18, 1: x2.03, 2: x4.55; 3 seeds where both grokked)
- speed-up grokfast_ema_tuned__task=poly -> baseline_tuned__task=poly: no seed where both grokked
