| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_1st | 3 | 3/3 | 520 | 520 ± 80 | 520 | 390 | 10.1 | 19.29 | 0.120 | 1.000 | 9,600 | 0 |
| baseline_2nd | 3 | 2/3 | 840 | 735 ± 148 | 840 | 990 | 14.3 | 19.50 | 0.195 | 0.980 | 10,000 | 0 |
| baseline_3rd | 3 | 3/3 | 1,040 | 1,000 ± 411 | 1,040 | 930 | 20.3 | 19.44 | 0.348 | 1.000 | 3,600 | 0 |
| grokfast_1st | 3 | 3/3 | 1,500 | 1,427 ± 136 | 1,500 | 1,130 | 29.5 | 19.68 | 0.145 | 1.000 | 3,200 | 0 |
| grokfast_2nd | 3 | 2/3 | 880 | 840 ± 57 | 880 | 1,115 | 16.5 | 19.67 | 0.265 | 1.000 | 7,200 | 0 |
| grokfast_3rd | 3 | 3/3 | 2,340 | 2,340 ± 380 | 2,330 | 1,480 | 46.0 | 19.61 | 0.809 | 1.000 | 2,400 | 0 |

- speed-up grokfast_1st -> baseline_1st: geometric mean x2.76 (per seed: 100: x2.88, 101: x2.89, 102: x2.52; 3 seeds where both grokked)
- speed-up grokfast_1st -> baseline_2nd: geometric mean x1.90 (per seed: 101: x1.51, 102: x2.40; 2 seeds where both grokked)
