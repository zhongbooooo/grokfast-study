| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grokfast_ma__optimizer=adam__weight_decay=0.002__lamb=2 | 3 | 3/3 | 1,320 | 1,343 ± 186 | 1,540 | 550 | 26.5 | 20.08 | 0.954 | 0.955 | 1,320 | 0 |
| grokfast_ma__optimizer=adam__weight_decay=0.002__lamb=5 | 3 | 3/3 | 1,160 | 1,377 ± 465 | 1,160 | 810 | 23.0 | 19.80 | 0.956 | 0.958 | 1,160 | 0 |
| grokfast_ma__optimizer=adam__weight_decay=0.005__lamb=2 | 3 | 3/3 | 1,020 | 1,127 ± 202 | 1,020 | 840 | 20.6 | 20.22 | 0.951 | 0.954 | 1,020 | 0 |
| grokfast_ma__optimizer=adam__weight_decay=0.005__lamb=5 | 3 | 3/3 | 1,120 | 1,077 ± 84 | >20,000 | 990 | 22.3 | 19.92 | 0.950 | 0.951 | 1,120 | 0 |
| grokfast_ma__optimizer=adam__weight_decay=0.01__lamb=2 | 3 | 3/3 | 3,770 | 4,123 ± 2,807 | 3,770 | 3,670 | 75.4 | 20.00 | 0.951 | 0.849 | >20,000 | 0 |
| grokfast_ma__optimizer=adam__weight_decay=0.01__lamb=5 | 3 | 3/3 | 1,030 | 1,030 ± 30 | 1,050 | 1,020 | 20.6 | 20.00 | 0.952 | 0.962 | 1,030 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=0.3__lamb=2 | 3 | 3/3 | 2,130 | 2,200 ± 360 | 2,110 | 350 | 42.7 | 20.00 | 0.951 | 0.936 | >20,000 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=0.3__lamb=5 | 3 | 3/3 | 1,670 | 1,653 ± 235 | 1,660 | 350 | 33.5 | 20.04 | 0.951 | 0.951 | 1,670 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=1__lamb=2 | 3 | 3/3 | 1,260 | 1,270 ± 135 | 1,250 | 390 | 25.2 | 19.99 | 0.952 | 0.953 | 1,260 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=1__lamb=5 | 3 | 3/3 | 1,080 | 1,120 ± 203 | 1,070 | 410 | 21.6 | 19.99 | 0.954 | 0.957 | 1,080 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=3__lamb=2 | 3 | 3/3 | 580 | 587 ± 80 | 670 | 570 | 11.6 | 19.95 | 0.960 | 0.961 | 580 | 0 |
| grokfast_ma__optimizer=adamw__weight_decay=3__lamb=5 | 3 | 3/3 | 550 | 587 ± 110 | 550 | 510 | 9.9 | 19.85 | 0.960 | 0.963 | 550 | 0 |


