| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_official | 3 | 2/3 | 68,910 | 61,850 ± 9,984 | 68,890 | 400 | 1236.7 | 19.93 | 0.890 | 0.976 | 71,500 | 0 |
| grokfast_ema_official | 3 | 3/3 | 1,210 | 1,120 ± 165 | 1,210 | 890 | 24.2 | 20.11 | 0.526 | 1.000 | 1,820 | 0 |
| grokfast_ma_official | 3 | 3/3 | 1,030 | 1,030 ± 30 | 1,020 | 1,020 | 20.6 | 20.00 | 0.924 | 0.986 | 1,030 | 0 |

- speed-up baseline_official -> grokfast_ema_official: geometric mean x57.92 (per seed: 0: x58.91, 1: x56.95; 2 seeds where both grokked)
- speed-up baseline_official -> grokfast_ma_official: geometric mean x59.68 (per seed: 0: x51.69, 1: x68.91; 2 seeds where both grokked)
