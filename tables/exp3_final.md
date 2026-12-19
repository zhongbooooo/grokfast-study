| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_tuned | 5 | 5/5 | 510 | 502 ± 66 | 510 | 410 | 14.2 | 28.24 | 0.115 | 1.000 | 1,480 | 0 |
| grokfast_ema_tuned | 5 | 5/5 | 1,510 | 1,606 ± 323 | 1,510 | 1,130 | 41.8 | 27.67 | 0.614 | 1.000 | 1,800 | 0 |

- speed-up grokfast_ema_tuned -> baseline_tuned: geometric mean x3.17 (per seed: 100: x2.88, 101: x2.93, 102: x2.52, 103: x4.22, 104: x3.59; 5 seeds where both grokked)
