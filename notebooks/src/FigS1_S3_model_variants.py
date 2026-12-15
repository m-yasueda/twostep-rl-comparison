# %% [markdown]
# # S1 Fig and S3 Fig — cross-validation of all model variants
#
# * **S1 Fig** All 26 models, one panel per stage, sorted by mean CV
# * **S3 Fig A** Fixed vs learned transition probabilities (MB+P, Hybrid+P)
# * **S3 Fig B** Mean learned P(common transition) per mouse (replay of each
#   mouse's sessions with its fold-mean PM-CV parameters)
# * **S3 Fig C** Normalized weights of Hybrid+P+TL (reset/session); statistics as Fig 3C
#
# Input: `results/cv/CV_{model}_{stage}.csv` from `scripts/fit_cv.py`.

# %%
import os, sys
sys.path.insert(0, os.path.abspath('..'))   # repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from twostep import config, stats, cv
from twostep.cvplot import (cv_pivot, cv_boxplot, model_color, scatter_subjects,
                            normalized_weight_plot, FIG_STYLE)
from twostep.models import MODEL_LABELS
from twostep.models.transition_learning import forward_tl, p_common

plt.rcParams.update(FIG_STYLE)
STAGES = config.STAGES

# %% [markdown]
# ## S1 Fig — all models

# %%
for stage in STAGES:
    models = sorted(MODEL_LABELS, key=lambda m: cv_pivot(m)[stage].mean(), reverse=True)
    fig, ax = plt.subplots(figsize=(max(8, 0.42 * len(models)), 8), dpi=300)
    cv_boxplot(ax, models, stage, labels=True, rotation=70)
    ax.axhline(0.5, color='grey', linewidth=0.9, linestyle=':', zorder=0)
    ax.set_title(f'{config.STAGE_LABELS[stage]} Stage')
    plt.tight_layout()
    plt.savefig(config.figure_path(f'FigS1_all_models_{stage}.png'))
    plt.show()

pd.DataFrame({MODEL_LABELS[m]: cv_pivot(m).mean() for m in MODEL_LABELS}).T.round(4)

# %% [markdown]
# ## S3 Fig A — transition-learning variants

# %%
TL_FAMILIES = {'Hybrid': ('hyb_p', ['hyb_p_tlc', 'hyb_p_tlc_inherit', 'hyb_p_tlc_chain']),
               'MB': ('mb_p', ['mb_p_tlc', 'mb_p_tlc_inherit'])}
TL_MODELS = [m for ref, tl in TL_FAMILIES.values() for m in [ref] + tl]

for stage in STAGES:
    models = sorted(TL_MODELS, key=lambda m: cv_pivot(m)[stage].mean(), reverse=True)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300)
    cv_boxplot(ax, models, stage, labels=True, rotation=50)
    ax.axhline(0.5, color='k', linestyle=':', linewidth=1.5, alpha=0.7)
    ax.set_title(f'{config.STAGE_LABELS[stage]} Stage')
    plt.tight_layout()
    plt.savefig(config.figure_path(f'FigS3A_transition_learning_cv_{stage}.png'))
    plt.show()

rows = []
for fam, (ref, tl) in TL_FAMILIES.items():
    for stage in STAGES:
        v0 = cv_pivot(ref)[stage]
        res = [sps.ttest_rel(cv_pivot(m)[stage].loc[v0.index], v0) for m in tl]
        for m, r, q in zip(tl, res, stats.bh_fdr([r.pvalue for r in res])):
            rows.append({'reference': ref, 'stage': stage, 'model': m,
                         'dCV': (cv_pivot(m)[stage] - v0).mean(), 't': r.statistic,
                         'p': r.pvalue, 'q_BH': q, 'sig': stats.stars(q)})
pd.DataFrame(rows).round(4)

# %% [markdown]
# ## S3 Fig B — learned P(common)
# Each mouse's sessions are replayed with the stage's fold-mean PM-CV parameters.
# reset/session: 0.5 at every session; reset/stage: carried across sessions,
# 0.5 at the start of the stage; no reset: also carried across stages.

# %%
TL_ALL = ['hyb_p_tlc', 'hyb_p_tlc_inherit', 'hyb_p_tlc_chain', 'mb_p_tlc', 'mb_p_tlc_inherit']
TRUE_COMMON = 0.8


def replay(m, subject):
    """{stage: mean learned P(common) over all trials of the stage} for one mouse."""
    out, state = {}, None
    carry = m.endswith(('_inherit', '_chain'))
    for s in STAGES:
        p_tab = pd.read_csv(config.cv_csv(m, s)).set_index('Subject')
        param = p_tab.loc[subject].to_dict()
        if not m.endswith('_chain'):
            state = None
        S, T, c, ss, tt, r, PR, PL = cv.stage_arrays(subject, s)
        pcs = []
        for i in range(S):
            d = (c[i].astype(int), ss[i].astype(int), tt[i].astype(int), r[i],
                 PR[:, i], PL[:, i], int(T[i]))
            _, _, traj = forward_tl(param, *d, hybrid=m.startswith('hyb'), mirrored=True,
                                    trans_init=state if carry else None)
            state = traj['trans_final']
            pcs.append(p_common(traj, d[5]))
        out[s] = np.concatenate(pcs).mean()
    return out


TL_PC = pd.DataFrame([{'model': m, 'Subject': subj, 'stage': s, 'pc_mean': v}
                      for m in TL_ALL for subj in config.SUBJECTS
                      for s, v in replay(m, subj).items()])

rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, len(STAGES), figsize=(13, 3.6), dpi=300, sharey=True)
for ax, s in zip(axes, STAGES):
    ax.axhline(TRUE_COMMON, color='k', ls='--', lw=2, alpha=0.9)
    for i, m in enumerate(TL_ALL):
        d = TL_PC[(TL_PC.stage == s) & (TL_PC.model == m)]
        ax.boxplot(d.pc_mean.values, positions=[i], widths=0.5, patch_artist=True,
                   showfliers=False, medianprops=dict(color='black', lw=1.5),
                   boxprops=dict(facecolor=model_color(m), alpha=0.35, edgecolor=model_color(m)))
        scatter_subjects(ax, i, d.Subject.values, d.pc_mean.values, model_color(m),
                         jitter=0.12, rng=rng)
    ax.set_xticks(range(len(TL_ALL)))
    ax.set_xticklabels([MODEL_LABELS[m].split('+TL ')[-1] for m in TL_ALL], rotation=45,
                       ha='right', rotation_mode='anchor', fontsize=12)
    ax.set_ylim(0.6, 1.0)
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.set_title(f'{config.STAGE_LABELS[s]} Stage')
plt.tight_layout()
plt.savefig(config.figure_path('FigS3B_learned_p_common.png'))
plt.show()
TL_PC.groupby(['model', 'stage']).pc_mean.agg(['mean', 'std']).round(3)

# %% [markdown]
# ## S3 Fig C — Hybrid+P+TL (reset/session): normalized weights

# %%
m = 'hyb_p_tlc'
share = cv_pivot(m, 'Wmf') / (cv_pivot(m, 'Wmf') + cv_pivot(m, 'Wmb'))
fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
normalized_weight_plot(ax, share, ('#E41E27', '#1976D2'))
plt.tight_layout()
plt.savefig(config.figure_path('FigS3C_hyb_p_tlc_normalized_weights.png'))
plt.show()

one = pd.DataFrame([{'stage': s, 'Wmf_norm_mean': share[s].mean(), 'sem': share[s].sem(),
                     **dict(zip(('t', 'p'), sps.ttest_1samp(share[s], 0.5)))} for s in STAGES])
one['sig'] = one.p.map(stats.stars)
display(one.round(4))
print('RM-ANOVA on Wmb share:', stats.format_anova(stats.rm_anova_oneway((1 - share).values)))
stats.paired_posthoc(1 - share, correction='bonferroni').round(4)
