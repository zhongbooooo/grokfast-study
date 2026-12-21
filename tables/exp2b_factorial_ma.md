| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline__weight_decay=0 | 3 | 2/3 | 68,910 | 61,850 ± 9,984 | 68,890 | 400 | 1236.7 | 19.93 | 0.903 | 0.929 | >100,000 | 0 |
| baseline__weight_decay=0.01 | 3 | 1/3 | >100,000 | 64,960 ± 0 | >100,000 | - | 1281.0 | 18.33 | 0.665 | 0.361 | >100,000 | 0 |
| grokfast_ma__weight_decay=0 | 3 | 3/3 | 2,790 | 2,877 ± 329 | 2,760 | 360 | 58.7 | 21.32 | 0.935 | 0.972 | 2,800 | 0 |
| grokfast_ma__weight_decay=0.01 | 3 | 3/3 | 1,030 | 1,030 ± 30 | 1,020 | 1,020 | 20.6 | 20.00 | 0.924 | 0.988 | 1,030 | 0 |


