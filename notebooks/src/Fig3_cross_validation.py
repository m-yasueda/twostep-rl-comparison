# %% [markdown]
# # Fig. 3 — Cross-validation of RL strategies (posterior-mean LOO-CV)
#
# * **A** Mean normalized likelihood per stage
# * **B** Per-stage boxplots; paired t-tests vs. the perseveration-only base model
#   (black) and vs. model-free (red), Benjamini–Hochberg within stage
# * **C** Hybrid (MF+MB): normalized weights β_mf / (β_mf + β_mb) and β_mb / (β_mf + β_mb)
# * **D** Hybrid (MF + asymmetric inference): normalized W_mf and W_inf
#
# C, D statistics: one-sample t-test of the normalized weight vs 0.5 per stage;
# one-way repeated-measures ANOVA across stages, Bonferroni-corrected paired t-tests.
#
# Input: `results/cv/CV_{model}_{stage}.csv` from `scripts/fit_cv.py`.

# %%
import os, sys
sys.path.insert(0, os.path.abspath('..'))   # repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from twostep import config, stats
from twostep.cvplot import load_cv, cv_pivot, cv_boxplot, model_color, normalized_weight_plot, FIG_STYLE

plt.rcParams.update(FIG_STYLE)
STAGES, STAGE_LABELS = config.STAGES, [config.STAGE_LABELS[s] for s in config.STAGES]

# %% [markdown]
# ## A — mean CV per stage
# Reward as cue = `rac_p_f0` (forgetting toward 0, as in Methods), same as panel B.

# %%
FIGA_MODELS = [('hyb_p', '-'), ('mb_p', '-'), ('mf_p', '-'),
               ('ls_asym_p', '--'), ('rac_p_f0', '--'), ('p_only', '--')]

fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
for m, ls in FIGA_MODELS:
    piv = cv_pivot(m)
    ax.plot(range(3), piv.mean().values, linestyle=ls, marker='o', markersize=7,
            linewidth=2.2, color=model_color(m), label=m)
ax.axhline(0.5, color='k', linestyle=':', linewidth=1.5, alpha=0.7)
ax.set_xticks(range(3))
ax.set_xticklabels(STAGE_LABELS)
ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3))
plt.tight_layout()
plt.savefig(config.figure_path('Fig3A_cv_by_stage.png'))
plt.show()

pd.DataFrame({m: cv_pivot(m).mean() for m, _ in FIGA_MODELS}).T.round(4)

# %% [markdown]
# ## B — per-stage boxplots and paired t-tests

# %%
FIGB_MODELS = ['hyb_p', 'mb_p', 'mf_p', 'ls_asym_p', 'rac_p_f0', 'p_only']

for stage in STAGES:
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    cv_boxplot(ax, FIGB_MODELS, stage)
    ax.axhline(0.5, color='k', linestyle=':', linewidth=1.5, alpha=0.7)
    plt.tight_layout()
    plt.savefig(config.figure_path(f'Fig3B_cv_boxplot_{stage}.png'))
    plt.show()

rows = []
for ref in ('p_only', 'mf_p'):
    for stage in STAGES:
        others = [m for m in FIGB_MODELS if m != ref]
        a = cv_pivot(ref)[stage]
        tp = [sps.ttest_rel(cv_pivot(m)[stage].loc[a.index], a) for m in others]
        q = stats.bh_fdr([r.pvalue for r in tp])
        for m, r, qq in zip(others, tp, q):
            rows.append({'reference': ref, 'stage': stage, 'model': m, 't': r.statistic,
                         'p': r.pvalue, 'q_BH': qq, 'sig': stats.stars(qq)})
figB_stats = pd.DataFrame(rows)
figB_stats.round(4)

# %% [markdown]
# ## C, D — normalized hybrid weights

# %%
def weight_stats(model, w2):
    """Normalized w2 / (Wmf + w2): t-test vs 0.5 per stage, RM-ANOVA, Bonferroni post hoc."""
    cv = load_cv(model)
    piv = cv.pivot(index='Subject', columns='stage', values='Wmf').div(
        cv.pivot(index='Subject', columns='stage', values='Wmf')
        + cv.pivot(index='Subject', columns='stage', values=w2))[STAGES]   # Wmf share
    one = pd.DataFrame([{'stage': s, 'Wmf_norm_mean': piv[s].mean(), 'sem': piv[s].sem(),
                         **dict(zip(('t', 'p'), sps.ttest_1samp(piv[s], 0.5)))} for s in STAGES])
    one['sig'] = one.p.map(stats.stars)
    anova = stats.rm_anova_oneway((1 - piv).values)
    post = stats.paired_posthoc(1 - piv, correction='bonferroni')
    return piv, one, anova, post


for model, w2, colors, tag in [('hyb_p', 'Wmb', ('#E41E27', '#1976D2'), 'Fig3C'),
                               ('hyb_inf', 'Winf', ('#E41E27', '#6F3996'), 'Fig3D')]:
    piv, one, anova, post = weight_stats(model, w2)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    normalized_weight_plot(ax, piv, colors)
    plt.tight_layout()
    plt.savefig(config.figure_path(f'{tag}_{model}_normalized_weights.png'))
    plt.show()
    print(f'{tag} ({model}): Wmf / (Wmf + {w2}) vs 0.5')
    display(one.round(4))
    print('RM-ANOVA on', w2, 'share:', stats.format_anova(anova))
    display(post.round(4))
