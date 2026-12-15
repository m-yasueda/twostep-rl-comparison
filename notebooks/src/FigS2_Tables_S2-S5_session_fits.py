# %% [markdown]
# # S2 Fig, S2 Table, S3–S5 Tables
#
# * **S2 Table** WBIC per free-choice trial (WBIC / n_free per session, averaged per
#   mouse; mean ± SD across mice). Input: `results/wbic/` from `scripts/fit_wbic.py`.
# * **S2 Fig** Raw hybrid weights β_mf, β_mb from session-wise fits (posterior means,
#   beta = 1), stages 4.2–4.8. Statistics: 2 (strategy) × 3 (stage 4.6–4.8)
#   repeated-measures ANOVA on the per-mouse stage means, then paired comparisons of
#   β_mf vs β_mb within stage. Input: `results/posterior/` from `scripts/fit_posterior.py`.
# * **S3–S5 Tables** Parameters of MF+P, MB+P and Hybrid+P: mean ± s.e.m. across mice
#   of the mouse-level PM-CV parameters (fold means; `results/cv/`). This is what the
#   submitted tables contain (see the note at the end).

# %%
import os, sys
sys.path.insert(0, os.path.abspath('..'))   # repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from scipy import stats as sps

from twostep import config, stats

# %% [markdown]
# ## S2 Table — WBIC per free-choice trial

# %%
WBIC_MODELS = {'mf_p': 'MF', 'mb_p': 'MB', 'hyb_p': 'Hybrid (MF+MB)', 'rac_p': 'RAC',
               'ls': 'LS', 'ls_asym_p': 'Asym Inf', 'hyb_inf': 'Hybrid (MF+AsymInf)'}

w = pd.concat([pd.read_csv(config.wbic_csv(m, s), dtype={'stage': str})
               for m in WBIC_MODELS for s in config.ALL_STAGES], ignore_index=True)
w['wbic_per_trial'] = w['WBIC'] / w['n_fc']
per_mouse = w.groupby(['model', 'stage', 'subject'])['wbic_per_trial'].mean()
summ = per_mouse.groupby(['model', 'stage']).agg(['mean', 'std'])
tableS2 = (summ['mean'].round(3).astype(str) + ' ± ' + summ['std'].round(3).astype(str)) \
    .unstack('stage').reindex(index=list(WBIC_MODELS)).rename(index=WBIC_MODELS)
tableS2.to_csv(config.results_path('tables', 'TableS2_wbic_per_trial.csv'))
# best and second best (lowest mean) per stage
rank = summ['mean'].unstack('stage').rank()
print('Best two per stage:', {s: list(rank[s].nsmallest(2).index.map(WBIC_MODELS))
                              for s in config.ALL_STAGES})
tableS2

# %% [markdown]
# ## S2 Fig — raw hybrid weights from session-wise fits

# %%
W_STAGES = config.ALL_STAGES
W_COLORS = {'Wmf': '#E41E27', 'Wmb': '#1976D2'}
_dark = np.array([0xD6, 0xC0, 0x9B]) / 255
STAGE_BG = {s: to_hex(_dark + (1 - _dark) * t)
            for s, t in zip(W_STAGES, np.linspace(0, 1, len(W_STAGES)))}

W = (pd.concat([pd.read_csv(config.posterior_csv('hyb_p', s)).assign(stage=s) for s in W_STAGES],
               ignore_index=True)
     .sort_values(['subject', 'date']).reset_index(drop=True))

# A: one panel per mouse, sessions in date order
fig, axes = plt.subplots(2, 3, figsize=(12, 6), dpi=300)
for ax, subj in zip(axes.ravel(), config.SUBJECTS):
    d = W[W.subject == subj].reset_index(drop=True)
    for st in pd.unique(d.stage):
        xs = np.where(d.stage == st)[0]
        ax.axvspan(xs.min() - 0.5, xs.max() + 0.5, color=STAGE_BG[st], lw=0, zorder=0)
    for p in ('Wmf', 'Wmb'):
        ax.plot(np.arange(len(d)), d[f'{p}_mean'], color=W_COLORS[p], lw=1.6, zorder=3)
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.set_title(subj, loc='left', fontweight='bold')
    ax.set_xlabel('Session')
    ax.set_ylabel('Parameter Value')
    ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(config.figure_path('FigS2A_hybrid_raw_weights_per_mouse.png'))
plt.show()

# B: per-mouse stage means, mean ± SEM across mice
pm = W.groupby(['subject', 'stage'])[['Wmf_mean', 'Wmb_mean']].mean()
fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
x = np.arange(len(W_STAGES))
for i, st in enumerate(W_STAGES):
    ax.axvspan(i - 0.5, i + 0.5, color=STAGE_BG[st], lw=0, zorder=0)
for p in ('Wmf', 'Wmb'):
    tab = pm[f'{p}_mean'].unstack('stage')[W_STAGES]
    for _, row in tab.iterrows():
        ax.plot(x, row.values, color=W_COLORS[p], lw=1, alpha=0.3, zorder=2)
    ax.errorbar(x, tab.mean(), yerr=tab.sem(), color=W_COLORS[p], marker='o', ms=8, lw=2.2,
                capsize=4, capthick=1.4, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(W_STAGES)
ax.set_xlim(-0.5, len(W_STAGES) - 0.5)
ax.set_xlabel('Training Stage')
ax.set_ylabel('Parameter Value')
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(config.figure_path('FigS2B_hybrid_raw_weights_by_stage.png'))
plt.show()

# %%
# 2 (strategy) x 3 (stage) repeated-measures ANOVA, stages 4.6-4.8
Y = np.stack([pm[f'{p}_mean'].unstack('stage')[config.STAGES].values
              for p in ('Wmf', 'Wmb')], axis=1)            # mice x strategy x stage
for k, r in stats.rm_anova_twoway(Y).items():
    print(f"{ {'A': 'strategy', 'B': 'stage', 'AxB': 'strategy x stage'}[k]:<17} "
          f"F({r['df1']},{r['df2']}) = {r['F']:.2f}, p = {r['p']:.3g}")

# beta_mf vs beta_mb within each stage: simple-effects test, paired t-test (F(1,5) = t^2).
# One comparison per stage, so no multiple-comparison adjustment applies (as in SPSS
# EMMEANS pairwise comparisons). p_bonferroni (x3 stages) is shown for reference only.
rows = []
for j, s in enumerate(config.STAGES):
    t, p = sps.ttest_rel(Y[:, 0, j], Y[:, 1, j])
    rows.append({'stage': s, 'beta_mf': Y[:, 0, j].mean(), 'beta_mb': Y[:, 1, j].mean(),
                 'F(1,5)': t ** 2, 'p': p, 'p_bonferroni': min(1.0, 3 * p)})
posthoc = pd.DataFrame(rows)
# stars in S2 Fig B use the simple-effects p (* < 0.05, ** < 0.01, *** < 0.001)
posthoc['sig'] = posthoc['p'].map(
    lambda q: '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else 'ns')
posthoc.round(4)

# %% [markdown]
# ## S3–S5 Tables — parameter estimates

# %%
TABLE_PARAMS = {'mf_p': ['alpha', 'forget', 'lambda', 'Wmf', 'P'],
                'mb_p': ['alpha', 'forget', 'Wmb', 'P'],
                'hyb_p': ['alpha', 'forget', 'lambda', 'Wmf', 'Wmb', 'P']}
for name, (m, ps) in zip(['S3', 'S4', 'S5'], TABLE_PARAMS.items()):
    rows = {}
    for s in config.STAGES:
        d = pd.read_csv(config.cv_csv(m, s))[ps]
        rows[s] = (d.mean().map('{:.3f}'.format) + ' ± ' + d.sem().map('{:.3f}'.format))
    tab = pd.DataFrame(rows).T
    tab.to_csv(config.results_path('tables', f'Table{name}_{m}_parameters.csv'))
    print(f'Table {name}: {m}')
    display(tab)

# %% [markdown]
# Note: the captions of S3–S5 Tables describe "per-session posterior-mean estimates",
# but the submitted values are the mouse-level PM-CV parameters above. The per-session
# posterior means used in the simulations (`results/posterior/`) give different values:

# %%
for m, ps in TABLE_PARAMS.items():
    rows = {}
    for s in config.STAGES:
        g = pd.read_csv(config.posterior_csv(m, s)).groupby('subject')[[f'{p}_mean' for p in ps]].mean()
        rows[s] = g.mean().map('{:.3f}'.format) + ' ± ' + g.sem().map('{:.3f}'.format)
    print(m)
    display(pd.DataFrame(rows).T)
