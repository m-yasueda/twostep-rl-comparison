"""Loading and plotting helpers for the cross-validation figures (Fig 3, S1 Fig, S3 Fig)."""
import os

import matplotlib as mpl
import numpy as np
import pandas as pd

from . import config
from .models import MODEL_LABELS

FIG_STYLE = {
    'font.family': 'sans-serif', 'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 15,
    'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 13,
    'axes.linewidth': 1.3, 'xtick.major.width': 1.3, 'ytick.major.width': 1.3,
    'xtick.major.size': 5, 'ytick.major.size': 5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
}

FAMILY_COLORS = {'MF': '#E41E27', 'Hybrid': '#43A047', 'MB': '#1976D2', 'RAC': '#00ACC1',
                 'AsymInf': '#7B1FA2', 'LS': '#CE93D8', 'Base': '#7f7f7f'}
# Transition-learning variants: darker the longer the learned transition is kept.
COLOR_OVERRIDE = {'mb_p_tlc': '#1150A8', 'mb_p_tlc_inherit': '#08285C',
                  'hyb_p_tlc': '#2E7D32', 'hyb_p_tlc_inherit': '#1B5E20',
                  'hyb_p_tlc_chain': '#0B3D12'}

SUBJ_MARKERS = dict(zip(config.SUBJECTS, ['o', 's', '^', 'v', 'P', 'X']))
SUBJ_MARKER_SCALE = {'P': 1.3, 'X': 1.3}


def model_family(m):
    if m == 'p_only':
        return 'Base'
    if m.startswith(('hyb_inf',)) or m.startswith('hyb'):
        return 'Hybrid'
    for prefix, fam in (('mf', 'MF'), ('mb', 'MB'), ('rac', 'RAC'), ('ls_asym', 'AsymInf'),
                        ('ls', 'LS')):
        if m.startswith(prefix):
            return fam
    raise KeyError(m)


def model_color(m):
    return COLOR_OVERRIDE.get(m, FAMILY_COLORS[model_family(m)])


def load_cv(model, stages=None):
    """Per-subject PM-CV table of one model, all stages stacked (column 'stage')."""
    out = []
    for s in stages or config.STAGES:
        d = pd.read_csv(config.cv_csv(model, s))
        d['stage'] = s
        out.append(d)
    return pd.concat(out, ignore_index=True)


def cv_pivot(model, value='Cross validation', stages=None):
    """Subject x stage table of the CV score (or a fold-mean parameter)."""
    stages = stages or config.STAGES
    return load_cv(model, stages).pivot(index='Subject', columns='stage', values=value)[stages]


def scatter_subjects(ax, x, subjects, values, color, s=22, jitter=0.0, rng=None):
    for subj, v in zip(subjects, values):
        xo = x + (rng.uniform(-jitter, jitter) if rng is not None and jitter else 0.0)
        mk = SUBJ_MARKERS.get(subj, 'o')
        ax.scatter(xo, v, color=color, marker=mk, s=s * SUBJ_MARKER_SCALE.get(mk, 1.0),
                   zorder=3, edgecolors='none')


def cv_boxplot(ax, models, stage, labels=False, rng=None, box_width=0.6, label_fontsize=14,
               rotation=45):
    """Box (no fliers) + mean (triangle) + one symbol per mouse, one position per model."""
    rng = rng or np.random.default_rng(42)
    for i, m in enumerate(models):
        v = cv_pivot(m)[stage].dropna()
        color = model_color(m)
        ax.boxplot(v.values, positions=[i], widths=box_width * 0.82, patch_artist=True,
                   showfliers=False, showmeans=True,
                   meanprops=dict(marker='^', markerfacecolor='black',
                                  markeredgecolor='black', markersize=9),
                   medianprops=dict(color='black', linewidth=1.8),
                   whiskerprops=dict(color='#555555', linewidth=1.0),
                   capprops=dict(color='#555555', linewidth=1.0),
                   boxprops=dict(facecolor=color, alpha=0.5, edgecolor='none', linewidth=0))
        scatter_subjects(ax, i, v.index, v.values, color, jitter=box_width * 0.22, rng=rng)
    ax.set_xticks(range(len(models)))
    if labels:
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=rotation, ha='right',
                           rotation_mode='anchor', fontsize=label_fontsize)
    else:
        ax.set_xticklabels([])
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3))


def normalized_weight_plot(ax, wmf_share, colors):
    """Fig 3C/D style: Wmf share (colors[0]) and 1 - share (colors[1]) per stage.

    wmf_share : subject x stage table of Wmf / (Wmf + W2).
    """
    x = np.arange(wmf_share.shape[1])
    for tab, color in ((wmf_share, colors[0]), (1 - wmf_share, colors[1])):
        for _, row in tab.iterrows():
            ax.plot(x, row.values, color=color, alpha=0.25, linewidth=1.0, linestyle='--',
                    marker='o', markersize=4, zorder=1)
        ax.errorbar(x, tab.mean().values, yerr=tab.sem().values, color=color, linewidth=2.8,
                    marker='o', markersize=9, capsize=7, capthick=2.2, elinewidth=2.2, zorder=2)
    ax.axhline(0.5, color='grey', linewidth=0.9, linestyle=':', zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([config.STAGE_LABELS.get(s, s) for s in wmf_share.columns])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
