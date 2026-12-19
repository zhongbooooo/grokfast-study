| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline__weight_decay=0 | 5 | 4/5 | 65,440 | 58,935 ± 10,184 | 65,460 | 400 | 1104.1 | 19.93 | 0.851 | 0.929 | >100,000 | 0 |
| baseline__weight_decay=0.005 | 5 | 5/5 | 5,600 | 6,550 ± 3,104 | 5,770 | 5,170 | 115.4 | 20.48 | 0.428 | 0.997 | 6,300 | 0 |
| grokfast_ema__weight_decay=0 | 5 | 5/5 | 17,050 | 19,842 ± 6,040 | 16,530 | 610 | 335.4 | 19.35 | 0.890 | 0.968 | 17,300 | 0 |
| grokfast_ema__weight_decay=0.005 | 5 | 5/5 | 1,210 | 1,170 ± 375 | 1,210 | 890 | 24.2 | 19.83 | 0.259 | 1.000 | 1,820 | 0 |

- speed-up baseline__weight_decay=0 -> baseline__weight_decay=0.005: geometric mean x10.12 (per seed: 0: x9.80, 1: x22.52, 3: x4.06, 4: x11.69; 4 seeds where both grokked)
- speed-up baseline__weight_decay=0 -> grokfast_ema__weight_decay=0: geometric mean x2.96 (per seed: 0: x1.98, 1: x4.83, 3: x1.87, 4: x4.27; 4 seeds where both grokked)
- speed-up baseline__weight_decay=0.005 -> grokfast_ema__weight_decay=0.005: geometric mean x5.33 (per seed: 0: x6.01, 1: x2.53, 2: x5.75, 3: x6.60, 4: x7.47; 5 seeds where both grokked)
- speed-up grokfast_ema__weight_decay=0 -> grokfast_ema__weight_decay=0.005: geometric mean x17.03 (per seed: 0: x29.71, 1: x11.79, 2: x13.98, 3: x14.33, 4: x20.43; 5 seeds where both grokked)
- speed-up baseline__weight_decay=0 -> grokfast_ema__weight_decay=0.005: geometric mean x52.92 (per seed: 0: x58.91, 1: x56.95, 3: x26.78, 4: x87.25; 4 seeds where both grokked)
