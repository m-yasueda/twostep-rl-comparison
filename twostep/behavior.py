"""Model-free behavioral measures (Fig. 2)."""
import numpy as np
import pandas as pd

from . import config
from .io import load_trials

STAY_CONDITIONS = ['rew_com', 'rew_rare', 'unrew_com', 'unrew_rare']


def stay_counts(tr, include_forced=False):
    """Stay and pair counts in the four (outcome x transition) conditions.

    Uses adjacent trial pairs (t, t+1) where t+1 is a free choice and, unless
    ``include_forced``, t is also a free choice. Returns ``(n_stay, n_pair)``,
    each an int array ordered as ``STAY_CONDITIONS``.
    """
    n_stay, n_pair = np.zeros(4, dtype=int), np.zeros(4, dtype=int)
    common = tr.common
    for t in range(tr.n_trials - 1):
        if not tr.free_choice[t + 1]:
            continue
        if not include_forced and not tr.free_choice[t]:
            continue
        cond = 2 * (tr.outcome[t] != 1) + (not common[t])
        n_stay[cond] += tr.choice[t + 1] == tr.choice[t]
        n_pair[cond] += 1
    return n_stay, n_pair


def stay_probability(tr, include_forced=False):
    """Per-session stay probability (NaN where a condition has no pairs)."""
    n_stay, n_pair = stay_counts(tr, include_forced)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n_pair > 0, n_stay / n_pair, np.nan)


def better_choice(tr):
    """Correct first-step choice per trial (1=left, 0=right; -1 in neutral blocks).

    The correct choice is the action whose common transition leads to the
    currently rewarded second-step state.
    """
    left_leads_up = tr.trans_type == 'A'
    up_rewarded = tr.block == 1
    correct = np.where(up_rewarded == left_leads_up, 1, 0)
    return np.where(tr.block == 2, -1, correct)


def better_choice_rate(tr):
    """Fraction of free-choice, non-neutral trials with the correct choice."""
    correct = better_choice(tr)
    use = tr.free_choice & (correct >= 0)
    n = int(use.sum())
    rate = (tr.choice[use] == correct[use]).mean() if n else np.nan
    return rate, n


def p_reward_left(tr):
    """Reward probability of the second-step state commonly reached by 'left'."""
    good = np.where(better_choice(tr) == 1, 0.8, 0.2)
    return np.where(tr.block == 2, 0.5, good)


def exponential_moving_average(x, tau=8, init_value=0.5):
    m = np.exp(-1 / tau)
    out, v = np.empty(len(x)), init_value
    for i, xi in enumerate(x):
        v = m * v + (1 - m) * xi
        out[i] = v
    return out


# ── Per-session tables ──────────────────────────────────────────────────────

def session_table(stages=None, subjects=None, include_forced=False):
    """One row per session: trial counts, stay probabilities, better-choice rate."""
    rows = []
    for stage in stages or config.STAGES:
        for subject in subjects or config.SUBJECTS:
            for tr in load_trials(subject, stage):
                n_stay, n_pair = stay_counts(tr, include_forced=include_forced)
                rate, n_bc = better_choice_rate(tr)
                with np.errstate(invalid='ignore', divide='ignore'):
                    sp = np.where(n_pair > 0, n_stay / n_pair, np.nan)
                rows.append({
                    'subject': subject, 'stage': stage,
                    'session_idx': tr.session_idx, 'date': tr.date,
                    'trans_type': tr.trans_type,
                    'n_trials': tr.n_trials, 'n_free': int(tr.free_choice.sum()),
                    **{f'stay_{c}': sp[i] for i, c in enumerate(STAY_CONDITIONS)},
                    **{f'nstay_{c}': n_stay[i] for i, c in enumerate(STAY_CONDITIONS)},
                    **{f'npair_{c}': n_pair[i] for i, c in enumerate(STAY_CONDITIONS)},
                    'better_rate': rate, 'n_better': n_bc,
                })
    return pd.DataFrame(rows)


def subject_means(df, cols):
    """Average session rows within (stage, subject)."""
    return df.groupby(['stage', 'subject'])[cols].mean().reset_index()


def subject_stay(df):
    """Per-subject stay probability from counts pooled over sessions.

    For each (stage, subject) and condition: sum of stays / sum of pairs
    across all sessions. This weights sessions by their number of trial
    pairs, and matches how stay probability is computed for simulations.
    """
    g = df.groupby(['stage', 'subject'])
    out = pd.DataFrame(index=g.size().index)
    for c in STAY_CONDITIONS:
        n_stay, n_pair = g[f'nstay_{c}'].sum(), g[f'npair_{c}'].sum()
        out[f'stay_{c}'] = (n_stay / n_pair).where(n_pair > 0)
    return out.reset_index()


def stage_pivot(df_subj, value, stages=None):
    """subject x stage matrix of one measure, dropping subjects missing a stage."""
    stages = stages or config.STAGES
    return df_subj.pivot(index='subject', columns='stage', values=value)[stages].dropna()
