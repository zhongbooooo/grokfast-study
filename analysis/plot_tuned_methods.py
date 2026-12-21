"""Figure: the three tuned configurations on test seeds 100-104 (paired grok steps and validation curves).

Usage: python analysis/plot_tuned_methods.py results figures/fig_tuned_methods.png
"""
import json, glob, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=sys.argv[1]; OUT=sys.argv[2]
SERIES=["#257de0","#f47230","#00b894"]; INK,INK2,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.edgecolor":"#bdbdbd","axes.linewidth":0.8,
  "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,"legend.frameon":False,"legend.fontsize":8.5,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False})
def load(d,lab):
    out={}
    for p in glob.glob(f'{R}/{d}/*.json'):
        r=json.load(open(p))
        if r['label']==lab: out[r['seed']]=r
    return out
M=[('Baseline (AdamW)',load('exp3_final','baseline_tuned')),('Grokfast-EMA',load('exp3_final','grokfast_ema_tuned')),('Grokfast-MA',load('exp3d_final_ma','grokfast_ma_tuned'))]
seeds=sorted(M[0][1])
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,2.6),gridspec_kw={'width_ratios':[1,1.55]})
# panel a: paired per-seed test grok steps
for s in seeds:
    ys=[m[s]['metrics']['step_test95'] for _,m in M]
    a1.plot(range(3),ys,color='#c8c8c8',lw=0.9,zorder=1)
for i,(name,m) in enumerate(M):
    ys=[m[s]['metrics']['step_test95'] for s in seeds]
    a1.scatter([i]*len(ys),ys,s=24,color=SERIES[i],edgecolor='white',zorder=3)
    med=np.median(ys); a1.plot([i-0.22,i+0.22],[med,med],color=INK,lw=1.6,zorder=4)
    a1.annotate(f'{med:,.0f}',(i+0.25,med),va='center',fontsize=8)
a1.set_yscale('log'); a1.set_xticks(range(3)); a1.set_xticklabels(['Baseline\n(AdamW)','Grokfast\nEMA','Grokfast\nMA'])
a1.set_xlim(-0.4,2.75); a1.set_ylabel('steps to 95% test accuracy')
a1.set_yticks([400,600,1000,2000]); a1.set_yticklabels(['400','600','1,000','2,000']); a1.minorticks_off()
a1.set_title('(a) Tuned methods, paired by seed',fontsize=9,loc='left')
# panel b: validation accuracy per seed
for i,(name,m) in enumerate(M):
    for s in seeds:
        h=m[s]['history']; a2.plot(h['step'],h['val_acc'],color=SERIES[i],lw=0.9,alpha=0.85)
a2.axhline(0.95,color=INK2,lw=0.8,ls=':')
a2.set_xlim(0,3200); a2.set_ylim(0,1.02); a2.set_xlabel('optimization step'); a2.set_ylabel('validation accuracy')
a2.set_title('(b) Validation accuracy, 5 seeds per method',fontsize=9,loc='left')
a2.legend([Line2D([],[],color=c,lw=1.5) for c in SERIES],[n for n,_ in M],loc='lower right')
fig.tight_layout(); fig.savefig(OUT,dpi=200)
