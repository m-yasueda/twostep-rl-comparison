# %% [markdown]
# # S4 Fig — parameter and model recovery
#
# * **A** Parameter recovery: Pearson r between true and recovered (posterior-mean)
#   parameters of single synthetic sessions (design paramcommon: the same ranges for
#   every strategy). The hybrid MB share w_mb is reported in the text only.
# * **B** Model recovery: fraction of synthetic mice (design mouse, 20 data sets x 6
#   mice per generating strategy and stage) best fitted by each strategy, by PM-CV
#   (top) and WBIC per free-choice trial (bottom).
#
# Inputs (`results/recovery/`): `scripts/recovery_simulate.py`,
# `scripts/recovery_fit_params.py`, `scripts/recovery_fit_models.py`.

# %%
import os, sys
sys.path.insert(0, os.path.abspath('..'))   # repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from twostep import config
from twostep import recovery as R

MODELS, STAGES = R.MODELS, R.STAGES
MODEL_LABEL = {'mf_p': 'MF', 'mb_p': 'MB', 'hyb_p': 'Hybrid', 'p_only': 'P only'}
MODEL_TITLE = {'mf_p': 'Model-free', 'mb_p': 'Model-based', 'hyb_p': 'Hybrid',
               'p_only': 'Perseveration\nonly'}
PARAM_LABEL = {'alpha': r'$\alpha$', 'forget': r'$f$', 'lambda': r'$\lambda$',
               'Wmf': r'$W_{mf}$', 'Wmb': r'$W_{mb}$', 'P': r'$P$'}
STAGE_COLOR = {'4.6': '#9ecae1', '4.7': '#4292c6', '4.8': '#08306b'}
INK = '#222222'

# %% [markdown]
# ## A — parameter recovery

# %%
prm = R.load_param('paramcommon')
summ = R.param_summary(prm)
print('Synthetic sessions per strategy and stage:',
      prm.groupby(['model', 'stage']).size().unstack().iloc[0].to_dict())
print('Fits with max R-hat <= 1.01:', f'{np.mean(prm.max_rhat <= 1.01):.1%}')

ps = {m: list(summ[summ.model == m].param.drop_duplicates()) for m in MODELS}
fig, axes = plt.subplots(1, len(MODELS), figsize=(10, 3.0), sharey=True,
                         gridspec_kw={'width_ratios': [max(len(ps[m]), 2) + 0.6 for m in MODELS]})
for ax, m in zip(axes, MODELS):
    for k, st in enumerate(STAGES):
        s = summ[(summ.model == m) & (summ.stage == st)].set_index('param').reindex(ps[m])
        ax.scatter(np.arange(len(ps[m])) + (k - 1) * 0.18, s.pearson_r, s=22,
                   color=STAGE_COLOR[st], label=config.STAGE_LABELS[st], zorder=3)
    ax.set_xticks(range(len(ps[m])), [PARAM_LABEL[p] for p in ps[m]], fontsize=8)
    ax.set_xlim(-0.6, len(ps[m]) - 0.4)
    ax.set_ylim(0, 1)
    ax.axhline(0.6, color='#8a8a8a', lw=0.6, ls=':', zorder=1)
    ax.set_title(MODEL_TITLE[m], fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)
axes[0].set_ylabel('Pearson r (true vs recovered PM)', fontsize=8)
axes[-1].legend(fontsize=7, frameon=False, loc='lower center')
plt.savefig(config.figure_path('FigS4A_parameter_recovery.png'), dpi=600, bbox_inches='tight')
plt.show()

# hybrid MB share w_mb = Wmb / (Wmf + Wmb) (text)
h = prm[prm.model == 'hyb_p']
for st in STAGES:
    d = h[h.stage == st]
    print(st, 'w_mb r =', round(pearsonr(d.true_Wmb / (d.true_Wmf + d.true_Wmb),
                                         d.rec_Wmb / (d.rec_Wmf + d.rec_Wmb))[0], 2))
summ.pivot_table(index=['model', 'param'], columns='stage', values='pearson_r').round(2)

# %% [markdown]
# ## B — model recovery

# %%
fig, axes = plt.subplots(2, len(STAGES), figsize=(10, 5.6), sharex=True, sharey=True)
lab = [MODEL_LABEL[m] for m in MODELS]
for i, method in enumerate(('cv', 'wbic')):
    conf = R.confusion(method)
    for j, st in enumerate(STAGES):
        P, n_gen = conf[st]
        ax = axes[i, j]
        im = ax.imshow(P, cmap='Blues', vmin=0, vmax=1)
        for a in range(len(MODELS)):
            for b in range(len(MODELS)):
                ax.text(b, a, f'{P[a, b]:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if P[a, b] > 0.55 else INK)
        ax.set_xticks(range(len(MODELS)), lab, fontsize=7, rotation=45)
        ax.set_yticks(range(len(MODELS)), lab, fontsize=7)
        ax.tick_params(length=0)
        if i == 0:
            ax.set_title(config.STAGE_LABELS[st], fontsize=9)
        if i == 1:
            ax.set_xlabel('fit model', fontsize=8)
        if j == 0:
            ax.set_ylabel(f'{"CV (PM)" if method == "cv" else "WBIC"}\nsimulated model', fontsize=8)
        print(method, st, 'synthetic mice per generating model:', dict(zip(lab, n_gen)))
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label='P(best fit | generating)')
plt.savefig(config.figure_path('FigS4B_model_recovery.png'), dpi=600, bbox_inches='tight')
plt.show()
