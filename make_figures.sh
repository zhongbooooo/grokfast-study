#!/usr/bin/env bash
# Rebuild every table and figure from results/ (skips experiments with no results yet).
# Usage: bash make_figures.sh [results_dir]
set -u
R=${1:-results}
has() { compgen -G "$R/$1/*.json" > /dev/null; }

if has exp1_reproduce; then
  python -m analysis.summarize "$R/exp1_reproduce" --md tables/exp1.md \
    --pair baseline_official grokfast_ema_official --pair baseline_official grokfast_ma_official
  python -m analysis.plot curves "$R/exp1_reproduce" --out figures/fig1_curves.png
fi

if has exp2_factorial; then
  python -m analysis.summarize "$R/exp2_factorial" --md tables/exp2.md \
    --pair baseline__weight_decay=0 baseline__weight_decay=0.005 \
    --pair baseline__weight_decay=0 grokfast_ema__weight_decay=0 \
    --pair baseline__weight_decay=0.005 grokfast_ema__weight_decay=0.005 \
    --pair grokfast_ema__weight_decay=0 grokfast_ema__weight_decay=0.005 \
    --pair baseline__weight_decay=0 grokfast_ema__weight_decay=0.005
  python -m analysis.plot strip "$R/exp2_factorial" --x weight_decay --out figures/fig2_factorial.png
  python -m analysis.plot curves "$R/exp2_factorial" --out figures/fig2_curves.png
  python -m analysis.plot curves "$R/exp2_factorial" --metric weight_norm --out figures/fig2_weight_norm.png
fi

if has exp2b_factorial_ma; then
  python -m analysis.summarize "$R/exp2b_factorial_ma" --md tables/exp2b.md \
    --pair baseline__weight_decay=0.01 grokfast_ma__weight_decay=0.01 \
    --pair baseline__weight_decay=0 grokfast_ma__weight_decay=0
  python -m analysis.plot strip "$R/exp2b_factorial_ma" --x weight_decay --out figures/fig2b_factorial_ma.png
fi

if has exp3_tuning; then
  python -m analysis.summarize "$R/exp3_tuning" --md tables/exp3_tuning.md
  python -m analysis.plot ranked "$R/exp3_tuning" --out figures/fig3_tuning.png
fi

if has exp3_final; then
  python -m analysis.summarize "$R/exp3_final" --metric step_test95 --md tables/exp3_final.md \
    --pair baseline_tuned grokfast_ema_tuned
  python -m analysis.plot strip "$R/exp3_final" --metric-steps step_test95 --out figures/fig3_final.png
fi

if has exp4_fraction; then
  python -m analysis.summarize "$R/exp4_fraction" --md tables/exp4.md
  python -m analysis.plot line "$R/exp4_fraction" --x train_frac --style weight_decay --out figures/fig4_fraction.png
fi

if has exp5_operations; then
  python -m analysis.summarize "$R/exp5_operations" --md tables/exp5.md
  python -m analysis.plot strip "$R/exp5_operations" --x task --out figures/fig5_operations.png
fi

if has exp5b_grokfast_hparams; then
  python -m analysis.summarize "$R/exp5b_grokfast_hparams" --md tables/exp5b.md
  python -m analysis.plot heatmap "$R/exp5b_grokfast_hparams" --x lamb --y alpha --out figures/fig5b_hparams.png
fi
