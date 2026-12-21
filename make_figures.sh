#!/usr/bin/env bash
# Rebuild every table and figure from results/ (skips experiments with no results yet).
# Usage: bash make_figures.sh [results_dir]
set -u
R=${1:-results}
has() { compgen -G "$R/$1/*.json" > /dev/null; }
mkdir -p tables figures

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
  python -m analysis.plot curves "$R/exp2_factorial" --groups baseline__weight_decay=0.005 grokfast_ema__weight_decay=0.005 --out figures/fig2_curves.png
  python -m analysis.plot curves "$R/exp2_factorial" --metric weight_norm --style weight_decay --out figures/fig2_weight_norm.png
fi

if has exp2b_factorial_ma; then
  python -m analysis.summarize "$R/exp2b_factorial_ma" --md tables/exp2b_factorial_ma.md \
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
    --pair grokfast_ema_tuned baseline_tuned
  python -m analysis.plot strip "$R/exp3_final" --metric-steps step_test95 --out figures/fig3_final.png
fi

if has exp3b_grokfast_extra; then
  python -m analysis.plot ranked "$R/exp3_tuning" "$R/exp3b_grokfast_extra" --out figures/fig3b_tuning_with_extra.png
  python -m analysis.select_best "$R/exp3_tuning" "$R/exp3b_grokfast_extra" \
    --out configs/generated/exp3_final_with_extra.yaml > tables/exp3b_ranking.txt
fi

if has exp3c_stability; then
  python -m analysis.summarize "$R/exp3c_stability" --md tables/exp3c.md \
    --pair grokfast_1st baseline_1st --pair grokfast_1st baseline_2nd
  python -m analysis.plot curves "$R/exp3c_stability" --groups baseline_1st grokfast_1st \
    --out figures/fig3c_stability.png
fi

if has exp4_fraction; then
  pairs=(); for f in 0.3 0.4 0.5 0.6 0.7; do
    pairs+=(--pair "grokfast_ema_tuned__train_frac=$f" "baseline_tuned__train_frac=$f"); done
  python -m analysis.summarize "$R/exp4_fraction" --md tables/exp4.md "${pairs[@]}"
  python -m analysis.plot line "$R/exp4_fraction" --x train_frac --xlabel "fraction of equations used for training" --out figures/fig4_fraction.png
fi

if has exp5_operations; then
  pairs=(); for t in add sub mul div poly; do
    pairs+=(--pair "grokfast_ema_tuned__task=$t" "baseline_tuned__task=$t"); done
  python -m analysis.summarize "$R/exp5_operations" --md tables/exp5.md "${pairs[@]}"
  python -m analysis.plot strip "$R/exp5_operations" --x task --xorder add sub mul div poly --out figures/fig5_operations.png
fi

if has exp5b_grokfast_hparams; then
  python -m analysis.summarize "$R/exp5b_grokfast_hparams" --md tables/exp5b_grokfast_hparams.md
  python -m analysis.plot heatmap "$R/exp5b_grokfast_hparams" --x lamb --y alpha --out figures/exp5b_heatmap.png
fi

if has exp3d_tuning_ma; then
  python -m analysis.summarize "$R/exp3d_tuning_ma" --md tables/exp3d_tuning_ma.md
fi

if has exp3d_final_ma && has exp3_final; then
  python -m analysis.summarize "$R/exp3_final" "$R/exp3d_final_ma" --metric step_test95 --md tables/exp3d_final_ma.md \
    --pair grokfast_ma_tuned baseline_tuned --pair grokfast_ema_tuned grokfast_ma_tuned
  python analysis/plot_tuned_methods.py "$R" figures/fig_tuned_methods.png
fi

if compgen -G "$R/heldout/exp3c_stability/*.json" > /dev/null; then
  python -m analysis.summarize "$R/heldout/exp3c_stability" --md tables/exp3c_heldout.md
  python -m analysis.plot curves "$R/exp3c_stability" "$R/heldout/exp3c_stability" --groups baseline_1st grokfast_1st \
    --out figures/fig3c_stability_all_seeds.png
fi
