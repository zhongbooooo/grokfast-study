| group | n | grokked | median_steps | mean_std_steps | median_test95 | median_train99 | median_time_to_grok_s | ms_per_step | worst_val_after_grok | median_final_val | median_stable95 | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline__optimizer=adam__weight_decay=0.002__lr=0.001 | 3 | 3/3 | 1,510 | 1,507 ± 405 | 1,510 | 980 | 39.2 | 25.98 | 0.951 | 0.954 | 1,510 | 0 |
| baseline__optimizer=adam__weight_decay=0.002__lr=0.003 | 3 | 3/3 | 890 | 887 ± 25 | 890 | 750 | 23.7 | 26.66 | 0.951 | 0.958 | 890 | 0 |
| baseline__optimizer=adam__weight_decay=0.005__lr=0.001 | 3 | 3/3 | 5,590 | 5,223 ± 2,005 | 7,020 | 4,290 | 115.4 | 20.57 | - | 0.929 | >20,000 | 0 |
| baseline__optimizer=adam__weight_decay=0.005__lr=0.003 | 3 | 0/3 | >20,000 | - | >20,000 | - | - | 27.97 | - | 0.295 | >20,000 | 0 |
| baseline__optimizer=adam__weight_decay=0.01__lr=0.001 | 3 | 0/3 | >20,000 | - | >20,000 | - | - | 27.79 | - | 0.245 | >20,000 | 0 |
| baseline__optimizer=adam__weight_decay=0.01__lr=0.003 | 3 | 0/3 | >20,000 | - | >20,000 | - | - | 27.75 | - | 0.007 | >20,000 | 0 |
| baseline__optimizer=adamw__weight_decay=0.3__lr=0.001 | 3 | 3/3 | 3,410 | 3,647 ± 667 | 3,370 | 430 | 95.3 | 27.96 | 0.952 | 0.945 | >20,000 | 0 |
| baseline__optimizer=adamw__weight_decay=0.3__lr=0.003 | 3 | 3/3 | 1,270 | 1,133 ± 254 | 1,290 | 300 | 36.1 | 28.45 | 0.951 | 0.952 | 1,270 | 0 |
| baseline__optimizer=adamw__weight_decay=1__lr=0.001 | 3 | 3/3 | 1,030 | 1,097 ± 180 | 1,030 | 510 | 29.1 | 28.28 | 0.951 | 0.955 | 1,030 | 0 |
| baseline__optimizer=adamw__weight_decay=1__lr=0.003 | 3 | 3/3 | 490 | 477 ± 61 | 490 | 390 | 14.1 | 28.42 | 0.950 | 0.951 | 490 | 0 |
| baseline__optimizer=adamw__weight_decay=3__lr=0.001 | 3 | 3/3 | 750 | 733 ± 116 | 750 | 680 | 21.5 | 28.19 | 0.951 | 0.959 | 750 | 0 |
| baseline__optimizer=adamw__weight_decay=3__lr=0.003 | 3 | 0/3 | >20,000 | - | >20,000 | - | - | 28.05 | - | 0.198 | >20,000 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.002__lamb=2 | 3 | 3/3 | 1,790 | 1,790 ± 560 | 1,790 | 760 | 50.4 | 28.00 | 0.950 | 0.951 | 1,790 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.002__lamb=5 | 3 | 3/3 | 1,660 | 1,837 ± 624 | 1,630 | 1,410 | 46.8 | 28.11 | 0.953 | 0.954 | 1,660 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.005__lamb=2 | 3 | 3/3 | 1,210 | 1,120 ± 165 | 1,210 | 890 | 24.2 | 20.11 | 0.951 | 0.961 | 1,210 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.005__lamb=5 | 3 | 3/3 | 1,810 | 3,770 ± 3,738 | 8,080 | 1,555 | 50.5 | 27.95 | 0.951 | 0.951 | 1,810 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.01__lamb=2 | 3 | 3/3 | 2,010 | 2,160 ± 964 | >20,000 | 1,950 | 56.5 | 28.13 | 0.951 | 0.938 | >20,000 | 0 |
| grokfast_ema__optimizer=adam__weight_decay=0.01__lamb=5 | 3 | 3/3 | 4,190 | 3,320 ± 1,656 | 4,360 | 4,140 | 117.1 | 27.95 | 0.950 | 0.925 | >20,000 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=0.3__lamb=2 | 3 | 3/3 | 7,490 | 7,093 ± 1,081 | 7,490 | 640 | 211.3 | 28.09 | 0.950 | 0.864 | >20,000 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=0.3__lamb=5 | 3 | 3/3 | 8,310 | 8,080 ± 2,234 | 8,300 | 2,240 | 233.6 | 28.08 | 0.953 | 0.907 | >20,000 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=1__lamb=2 | 3 | 3/3 | 2,430 | 2,270 ± 753 | 2,430 | 690 | 68.0 | 28.07 | 0.951 | 0.889 | >20,000 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=1__lamb=5 | 3 | 3/3 | 3,560 | 3,570 ± 825 | >20,000 | 1,535 | 99.7 | 28.00 | 0.951 | 0.932 | >20,000 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=3__lamb=2 | 3 | 3/3 | 1,220 | 2,293 ± 2,205 | 1,220 | 830 | 34.2 | 28.05 | 0.954 | 0.954 | 1,220 | 0 |
| grokfast_ema__optimizer=adamw__weight_decay=3__lamb=5 | 3 | 2/3 | 5,860 | 3,940 ± 2,715 | 5,830 | - | 80.3 | 18.60 | 0.963 | 0.907 | >20,000 | 0 |


