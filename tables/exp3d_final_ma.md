| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_tuned | 5 | 5/5 | 510 | 502 ± 66 | 510 | 410 | 14.2 | 28.24 | 0.115 | 1.000 | 1,480 | 0 |
| grokfast_ema_tuned | 5 | 5/5 | 1,510 | 1,606 ± 323 | 1,510 | 1,130 | 41.8 | 27.67 | 0.614 | 1.000 | 1,800 | 0 |
| grokfast_ma_tuned | 5 | 5/5 | 750 | 738 ± 59 | 750 | 670 | 12.1 | 19.59 | 0.952 | 1.000 | 750 | 0 |

- speed-up grokfast_ma_tuned -> baseline_tuned: geometric mean x1.48 (per seed: 100: x1.25, 101: x1.70, 102: x1.27, 103: x1.59, 104: x1.64; 5 seeds where both grokked)
- speed-up grokfast_ema_tuned -> grokfast_ma_tuned: geometric mean x2.15 (per seed: 100: x2.31, 101: x1.72, 102: x1.99, 103: x2.65, 104: x2.19; 5 seeds where both grokked)
