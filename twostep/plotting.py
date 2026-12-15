"""Shared figure style and plotting helpers."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from . import config
from .behavior import exponential_moving_average, p_reward_left

TICK_FONTSIZE = 16

# Stay-probability conditions: C1, R1, C0, R0
COND_COLORS = ['#10A551', '#F6921E', '#10A551', '#F6921E']
COND_ALPHA = [1.0, 1.0, 0.5, 0.5]

SUBJ_MARKERS = dict(zip(config.SUBJECTS, ['o', 's', '^', 'v', 'P', 'X']))
_MARKER_AREA = {'P': 40, 'X': 40}
SUBJ_XOFF = dict(zip(config.SUBJECTS, np.linspace(-0.22, 0.22, len(config.SUBJECTS))))


def despine(ax):
    ax.spines[['top', 'right']].set_visible(False)


def stay_bars(ax, subj):
    """Four bars (mean +/- SEM across subjects) with one marker per subject.

    subj : DataFrame indexed by subject with the four stay columns in order.
    """
    x = np.arange(4)
    m, sem = subj.mean().values, subj.sem().values
    for xi in x:
        ax.bar(xi, m[xi], yerr=sem[xi], color=COND_COLORS[xi], alpha=COND_ALPHA[xi],
               capsize=4, width=0.7, error_kw={'linewidth': 1.5})
    for s, vals in subj.iterrows():
        mk = SUBJ_MARKERS.get(s, 'o')
        ax.scatter(x + SUBJ_XOFF.get(s, 0.0), vals.values, marker=mk,
                   s=_MARKER_AREA.get(mk, 30), color='k', alpha=0.8,
                   edgecolors='none', zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=TICK_FONTSIZE)
    despine(ax)


def subject_legend(ax, fontsize=12):
    handles = [Line2D([], [], marker=SUBJ_MARKERS[s], ls='none', ms=8,
                      markerfacecolor='k', markeredgecolor='none', label=s)
               for s in config.SUBJECTS]
    ax.legend(handles=handles, title='Subject', fontsize=fontsize,
              title_fontsize=fontsize, frameon=False, loc='upper left',
              bbox_to_anchor=(1.01, 1.0))


def stage_lines(ax, pivot, percent=False, chance=None, subject_markers=False):
    """Per-subject grey lines plus black mean +/- SEM across stages."""
    scale = 100 if percent else 1
    x = np.arange(pivot.shape[1])
    for s in pivot.index:
        mk = SUBJ_MARKERS.get(s, 'o') if subject_markers else 'o'
        ax.plot(x, pivot.loc[s].values * scale, '-', marker=mk, color='gray',
                alpha=0.5, ms=4, lw=0.8)
    ax.errorbar(x, pivot.mean().values * scale, yerr=pivot.sem().values * scale,
                fmt='s-', color='black', capsize=5, capthick=1.5, lw=2, ms=7)
    if chance is not None:
        ax.axhline(chance * scale, color='gray', lw=0.6, ls='--', alpha=0.6)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xticks(x)
    ax.set_xticklabels([config.STAGE_LABELS.get(s, s) for s in pivot.columns])
    ax.tick_params(labelsize=TICK_FONTSIZE)
    despine(ax)


def session_trace(tr, tau=8):
    """Example-session trace: choices/outcomes, choice EMA and reward probability."""
    ch, out, free = tr.choice, tr.outcome, tr.free_choice
    p = p_reward_left(tr)
    n = len(ch)
    x = np.arange(1, n + 1)
    ema = exponential_moving_average(ch, tau)
    cp = np.flatnonzero(np.diff(p)) + 1
    starts, ends = np.r_[0, cp], np.r_[cp, n]

    fig, (ax_r, ax) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                                   gridspec_kw={'height_ratios': [1, 4], 'hspace': 0.05})
    block_col = {0.8: '#fbdede', 0.2: '#dde7fb', 0.5: '#ececec'}
    for st, en in zip(starts, ends):
        for a in (ax_r, ax):
            a.axvspan(st + 0.5, en + 0.5, color=block_col[p[st]], lw=0, zorder=0)

    side_col = {1: 'tab:red', 0: 'tab:blue'}
    for side, col in side_col.items():
        base = (ch == side) & free
        rew, unrew = base & (out == 1), base & (out == 0)
        ax_r.scatter(x[rew], np.full(rew.sum(), side), s=22, color=col, zorder=3)
        ax_r.scatter(x[unrew], np.full(unrew.sum(), side), s=22, facecolors='none',
                     edgecolors=col, lw=1.2, zorder=3)
    ax_r.set_yticks([0, 1], ['Right', 'Left'])
    ax_r.set_ylim(-0.7, 1.7)
    ax_r.tick_params(axis='x', bottom=False)
    for sp in ('top', 'right', 'bottom'):
        ax_r.spines[sp].set_visible(False)

    ax.axhline(0.5, color='0.4', ls=':', lw=1, zorder=1)
    ax.plot(x, p, color='green', lw=2, ls='--', drawstyle='steps-mid', zorder=2)
    ax.plot(x, ema, color='k', lw=2, zorder=3)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.5, 0.8, 1])
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylabel('P(choose Left)', fontsize=18)
    ax.set_xlabel('Trial', fontsize=18)
    despine(ax)

    handles = [
        Line2D([], [], color='k', lw=2, label=f'Choice EMA (τ={tau})'),
        Line2D([], [], color='green', lw=2, ls='--', label='P(reward | Left)  $p_1$'),
        Line2D([], [], marker='o', ls='', color='0.2', label='Rewarded'),
        Line2D([], [], marker='o', ls='', mfc='none', color='0.2', label='Unrewarded'),
        Patch(color=block_col[0.8], label='Left-good block'),
        Patch(color=block_col[0.5], label='Neutral block'),
        Patch(color=block_col[0.2], label='Right-good block'),
    ]
    ax_r.legend(handles=handles, ncol=4, frameon=False, fontsize=17,
                loc='lower center', bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.1)
    return fig, (ax_r, ax)
