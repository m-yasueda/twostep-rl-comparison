# %% [markdown]
# # Fig. 4, Fig. 5, S5 Fig — closed-loop simulation of MF, MB and hybrid agents
#
# * **Fig 4A** Stay probability (C1, R1, C0, R0): bars = mean and 95% interval over
#   10,000 repeats; black symbols = mice; blue diamond = mouse mean
# * **Fig 4B** C1 − R1 across stages; **Fig 4C** correct-choice rate across stages.
#   Simulation: per repeat, per-mouse values averaged over mice; point = mean over
#   repeats, error bar = 95% interval over repeats. Mice: mean ± SEM across mice.
# * **Fig 5** Distribution over repeats of the Wasserstein distance between the
#   simulated and mouse trials-to-criterion (TTC) distributions
# * **S5 Fig** TTC histograms of the repeat with the median W
#
# Input: `results/simulation/` from `scripts/simulate_closed_loop.py`.

# %%
import os, sys
sys.path.insert(0, os.path.abspath('..'))   # repository root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import mannwhitneyu, wilcoxon

from twostep import config
from twostep import simulate as sim

STAGES, MODELS = config.STAGES, sim.SIM_MODELS
SUBJECTS = config.SUBJECTS
MODEL_LABELS = {'mf_p': 'Model-free', 'mb_p': 'Model-based', 'hyb_p': 'Hybrid'}
HIST_COLORS = {'mf_p': '#E57373', 'mb_p': '#64B5F6', 'hyb_p': '#81C784'}
LINE_COLORS = {'mf_p': '#E73834', 'mb_p': '#3B83C4', 'hyb_p': '#42A147'}
STAY_CONDS = sim.STAY_CONDS
STAY_COLS = [f'stay_{k}' for k in STAY_CONDS]

df = pd.concat([pd.read_csv(config.simulation_path('wasserstein', m, s, 'csv'), dtype={'stage': str})
                for s in STAGES for m in MODELS], ignore_index=True)

MOUSE_TTC, MOUSE_ACC, MOUSE_STAY = {}, {}, {}
for s in STAGES:
    MOUSE_TTC[s], MOUSE_ACC[s], MOUSE_STAY[s] = sim.mouse_measures(sim.load_stage_sessions(s), s)

# %% [markdown]
# ## Fig 4A — stay probability

# %%
COND_COLORS = ['#10A551', '#F6921E', '#10A551', '#F6921E']
COND_ALPHA = [1.0, 1.0, 0.5, 0.5]
SUBJ_MARKERS = dict(zip(SUBJECTS, ['o', 's', '^', 'v', 'P', 'X']))
x = np.arange(4)
subj_dx = np.linspace(-0.22, 0.22, len(SUBJECTS))

for stage in STAGES:
    fig, axes = plt.subplots(1, len(MODELS), figsize=(2.4 * len(MODELS), 2.4), dpi=500, sharey=True)
    for ax, m in zip(axes, MODELS):
        vals = df[(df.stage == stage) & (df.model == m)][STAY_COLS].values
        mean = np.nanmean(vals, axis=0)
        lo, hi = np.nanquantile(vals, [0.025, 0.975], axis=0)
        for k in range(4):
            ax.bar(k, mean[k], color=COND_COLORS[k], alpha=COND_ALPHA[k])
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt='none', ecolor='k', lw=1)
        for si, s in enumerate(SUBJECTS):
            ax.scatter(x + subj_dx[si], MOUSE_STAY[stage][s], color='k', s=8, zorder=3,
                       marker=SUBJ_MARKERS[s], lw=0)
        ax.scatter(x, MOUSE_STAY[stage]['all'], marker='D', color='#1F5FD1', s=18, zorder=4,
                   edgecolor='white', lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(config.figure_path(f'Fig4A_stay_probability_{stage}.png'))
    plt.show()

stay_tab = df.groupby(['stage', 'model'])[STAY_COLS].mean()
for s in STAGES:
    stay_tab.loc[(s, 'mouse'), :] = MOUSE_STAY[s]['all']
stay_tab.columns = ['C1', 'R1', 'C0', 'R0']
stay_tab.sort_index().round(3)

# %% [markdown]
# ## Fig 4B, 4C — C1 − R1 and correct-choice rate across stages

# %%
def sim_line(values_by_stage):
    """mean and 95%-interval error bars over repeats."""
    mean = np.array([v.mean() for v in values_by_stage])
    lo = np.array([np.quantile(v, 0.025) for v in values_by_stage])
    hi = np.array([np.quantile(v, 0.975) for v in values_by_stage])
    return mean, [mean - lo, hi - mean]


def mouse_line(ax, per_mouse):
    """per_mouse: {stage: {subject: value}} -> grey lines + mean ± SEM."""
    xs = np.arange(len(STAGES))
    for s in SUBJECTS:
        ax.plot(xs, [per_mouse[st][s] for st in STAGES], color='gray', lw=0.8, alpha=0.6,
                marker='o', ms=2.5, zorder=1)
    v = [np.array([per_mouse[st][s] for s in SUBJECTS]) for st in STAGES]
    ax.errorbar(xs, [a.mean() for a in v], yerr=[a.std(ddof=1) / np.sqrt(len(a)) for a in v],
                color='k', marker='s', ms=6, lw=2, capsize=3, zorder=3)


i1, i2 = STAY_CONDS.index('rew_com'), STAY_CONDS.index('rew_rare')
offsets = dict(zip(MODELS, np.linspace(-0.08, 0.08, len(MODELS))))
xs = np.arange(len(STAGES))

for tag, sim_values, mouse_values, yticks, pct in [
    ('Fig4B_stay_C1_minus_R1',
     lambda d: (d['stay_rew_com'] - d['stay_rew_rare']).dropna().values,
     {st: {s: MOUSE_STAY[st][s][i1] - MOUSE_STAY[st][s][i2] for s in SUBJECTS} for st in STAGES},
     [-0.1, 0, 0.25, 0.5], False),
    ('Fig4C_correct_choice',
     lambda d: d[[f'acc_{s}' for s in SUBJECTS]].mean(axis=1).dropna().values,
     {st: {s: MOUSE_ACC[st][s] for s in SUBJECTS} for st in STAGES},
     [0.4, 0.5, 0.6, 0.7], True)]:
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    mouse_line(ax, mouse_values)
    for m in MODELS:
        mean, err = sim_line([sim_values(df[(df.stage == s) & (df.model == m)]) for s in STAGES])
        ax.errorbar(xs + offsets[m], mean, yerr=err, color=LINE_COLORS[m], marker='o', ms=4,
                    lw=2.5, capsize=2, alpha=0.9, zorder=2)
    ax.axhline(0.5 if pct else 0, color='gray', lw=0.6, ls=':')
    ax.set_xticks(xs)
    ax.set_xticklabels([])
    ax.set_xlim(-0.3, len(STAGES) - 0.7)
    ax.set_yticks(yticks)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.tick_params(labelsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(config.figure_path(f'{tag}.png'))
    plt.show()

acc_tab = df.groupby(['stage', 'model'])[[f'acc_{s}' for s in SUBJECTS]].mean().mean(axis=1).unstack()
acc_tab['mouse'] = [np.mean([MOUSE_ACC[s][x] for x in SUBJECTS]) for s in acc_tab.index]
acc_tab.round(3)

# %% [markdown]
# ## Fig 5 — Wasserstein distance between simulated and mouse TTC

# %%
W_XLIM = {'4.8': (0, 5)}   # other stages: automatic range


def three_int_ticks(lo, hi):
    a = int(np.floor(lo))
    step = max(1, int(np.ceil((np.ceil(hi) - a) / 2)))
    t = [a, a + step, a + 2 * step]
    return t, t[0], t[-1]


NICE = [0.01, 0.02, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.4, 0.5, 1, 2, 5]
fig, axes = plt.subplots(1, len(STAGES), figsize=(4.3 * len(STAGES), 3.6), dpi=150)
for ax, stage in zip(axes, STAGES):
    d = df[df.stage == stage]
    if stage in W_XLIM:
        lo, hi = W_XLIM[stage]
        xt = [lo, (lo + hi) / 2, hi]
    else:
        xt, lo, hi = three_int_ticks(d.W.min(), d.W.quantile(0.999))
    bins = np.linspace(lo, hi, 60)
    for m in MODELS:
        ax.hist(d[d.model == m].W, bins=bins, color=HIST_COLORS[m], alpha=0.6, density=True)
    ax.set_xlim(lo, hi)
    ax.set_xticks(xt)
    ymax = ax.get_ylim()[1]
    s_ = max([q for q in NICE if 2 * q <= ymax] or [NICE[0]])
    ax.set_yticks([0, s_, 2 * s_])
    ax.set_ylim(0, ymax)
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%g'))
    ax.tick_params(labelsize=15)
    ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(config.figure_path('Fig5_wasserstein.png'), dpi=600)
plt.show()

summary = df.groupby(['stage', 'model']).W.agg(
    median='median', mean='mean', lo95=lambda w: w.quantile(0.025),
    hi95=lambda w: w.quantile(0.975)).round(2)
summary

# %%
# MF vs MB: effect size over repeats and per-mouse Wilcoxon test (n = 6)
rows = []
for stage in STAGES:
    d = df[df.stage == stage]
    wa = d[d.model == 'mf_p'].sort_values('repeat').W.values
    wb = d[d.model == 'mb_p'].sort_values('repeat').W.values
    u, _ = mannwhitneyu(wa, wb, alternative='two-sided')
    p_sup = 1 - u / (len(wa) * len(wb))
    sa = np.array([d[d.model == 'mf_p'][f'W_{s}'].median() for s in SUBJECTS])
    sb = np.array([d[d.model == 'mb_p'][f'W_{s}'].median() for s in SUBJECTS])
    rows.append({'stage': stage, 'median W mf': np.median(wa), 'median W mb': np.median(wb),
                 'P(W_mf < W_mb)': p_sup, 'mice mf < mb': f'{np.sum(sa < sb)}/6',
                 'Wilcoxon p (mice)': wilcoxon(sa, sb).pvalue})
pd.DataFrame(rows).round(3)

# %% [markdown]
# ## S5 Fig — TTC histograms of the median-W repeat

# %%
XMAX = {'4.6': 200, '4.7': 160, '4.8': 120}
for stage in STAGES:
    edges = np.linspace(0, XMAX[stage], 31)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.3 * len(MODELS), 2.6), dpi=300, sharey=True)
    for ax, m in zip(axes, MODELS):
        z = np.load(config.simulation_path('ttc_example', m, stage, 'npz'))
        ax.hist(z['ttc'], bins=edges, density=True, color=HIST_COLORS[m], alpha=0.7)
        ax.hist(MOUSE_TTC[stage]['all'], bins=edges, density=True, color='gray', alpha=0.6)
        ax.text(0.97, 0.95, f"W = {float(z['W']):.2f}", transform=ax.transAxes, ha='right',
                va='top', fontsize=13)
        ax.set_xlim(0, XMAX[stage])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=2))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.tick_params(labelsize=15)
        ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(config.figure_path(f'FigS5_ttc_histograms_{stage}.png'))
    plt.show()
