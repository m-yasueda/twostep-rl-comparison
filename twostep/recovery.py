"""Parameter and model recovery (S4 Fig): synthetic data sets and their summaries.

Synthetic data (scripts/recovery_simulate.py) replay the real session list of a
stage (number of trials, free/forced sequence and forced side, transition type,
starting block) with a closed-loop agent (twostep.simulate):

  paramcommon  parameter recovery. One random parameter set per synthetic session,
               drawn from the same ranges for every model (simulate.common_ranges);
               10 copies of the session list.
  mouse        model recovery. One random parameter set per synthetic mouse, shared
               by all its sessions (simulate.param_ranges); 20 data sets of 6 mice.

Synthetic data file ``results/recovery/synth/synth_{design}_{model}_{stage}.npz``:
  choice, state, outcome, block   (N, n_trials_total) int8, sessions concatenated
  tt                              (n_trials_total,) the mouse's free/forced sequence
  sess_subject, sess_idx, sess_date, sess_trans_type, sess_n_trials, sess_offset
  true_<p>                        (N, n_sessions) generating parameters
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from . import config

MODELS = ['mf_p', 'mb_p', 'hyb_p', 'p_only']
STAGES = ['4.6', '4.7', '4.8']
DESIGN_N = {'paramcommon': 10, 'mouse': 20}
SEED = 2026
PARAM_ORDER = ['alpha', 'forget', 'lambda', 'Wmf', 'Wmb', 'P']


def synth_npz(design, model, stage):
    return config.recovery_path('synth', f'synth_{design}_{model}_{stage}.npz')


def param_csv(model, stage, design='paramcommon'):
    """Parameter recovery fits (posterior mean, beta = 1), one row per synthetic session."""
    return config.recovery_path(f'param_recovery_pm_{design}_{model}_{stage}.csv')


def model_csv(method, gen, fit, stage, design='mouse'):
    """Model recovery fits. method 'cv' (PM-CV, one row per fold) or 'wbic' (per session)."""
    tag = 'cv_pm' if method == 'cv' else method
    return config.recovery_path('model_recovery', f'{tag}_{design}_{gen}_{fit}_{stage}.csv')


def session_arrays(d, ds, k):
    """Session k of data set ds of a synthetic data file -> ``T, c, ss, tt, r, PR, PL``."""
    T = int(d['sess_n_trials'][k])
    sl = slice(int(d['sess_offset'][k]), int(d['sess_offset'][k]) + T)
    c = d['choice'][ds, sl].astype(int)
    ss = d['state'][ds, sl].astype(int)
    r = d['outcome'][ds, sl].astype(float)
    tt = d['tt'][sl].astype(int)
    if d['sess_trans_type'][k] == 'A':
        PL, PR = np.array([0.8, 0.2]), np.array([0.2, 0.8])
    else:
        PL, PR = np.array([0.2, 0.8]), np.array([0.8, 0.2])
    return T, c, ss, tt, r, PR, PL


def mouse_arrays(d, ds, ks):
    """Sessions ks of data set ds -> ``S, T, c, ss, tt, r, PR, PL`` (multi-session Stan
    format; c / ss / tt padded with 0, r with -1)."""
    sess = [session_arrays(d, ds, k) for k in ks]
    S = len(sess)
    T = np.array([s[0] for s in sess])
    T_max = int(T.max())
    c, ss, tt = (np.zeros((S, T_max)) for _ in range(3))
    r = np.zeros((S, T_max)) - 1
    PR, PL = np.zeros((2, S)), np.zeros((2, S))
    for i, (Ti, ci, ssi, tti, ri, PRi, PLi) in enumerate(sess):
        c[i, :Ti], ss[i, :Ti], tt[i, :Ti], r[i, :Ti] = ci, ssi, tti, ri
        PR[:, i], PL[:, i] = PRi, PLi
    return S, T, c, ss, tt, r, PR, PL


# ── Parameter recovery ───────────────────────────────────────────────────────
def load_param(design='paramcommon'):
    files = [param_csv(m, s, design) for m in MODELS for s in STAGES]
    return pd.concat([pd.read_csv(f, dtype={'stage': str}) for f in files if os.path.exists(f)],
                     ignore_index=True)


def param_summary(df):
    """Per model x stage x parameter: Pearson r, Spearman rho, bias, RMSE (true vs posterior mean)."""
    rows = []
    for m in MODELS:
        for st in STAGES:
            d = df[(df.model == m) & (df.stage == st)]
            if len(d) < 3:
                continue
            for p in PARAM_ORDER:
                if f'true_{p}' not in d or d[f'true_{p}'].isna().all():
                    continue
                t, r = d[f'true_{p}'].values, d[f'rec_{p}'].values
                rows.append({'model': m, 'stage': st, 'param': p, 'n': len(d),
                             'n_datasets': d['dataset'].nunique(),
                             'pearson_r': pearsonr(t, r)[0], 'spearman_rho': spearmanr(t, r)[0],
                             'bias': np.mean(r - t), 'rmse': np.sqrt(np.mean((r - t) ** 2)),
                             'true_sd': np.std(t, ddof=1),
                             'share_converged': np.mean(d['max_rhat'] <= 1.01)})
    return pd.DataFrame(rows)


# ── Model recovery ───────────────────────────────────────────────────────────
def load_model(method, design='mouse'):
    files = [model_csv(method, g, f, s, design) for g in MODELS for f in MODELS for s in STAGES]
    return pd.concat([pd.read_csv(f, dtype={'stage': str}) for f in files if os.path.exists(f)],
                     ignore_index=True)


def mouse_scores(method, design='mouse'):
    """One row per (stage, gen, dataset, subject, fit): score, higher = better.

    CV: exp(mean over folds of ll / n_free). WBIC: -mean over sessions of WBIC / n_free.
    Only complete units (every fitted model, same number of folds / sessions) are kept.
    """
    df = load_model(method, design)
    keys = ['stage', 'gen', 'dataset', 'subject', 'fit']
    if method == 'cv':
        g = df.groupby(keys).agg(score=('nl', lambda x: np.exp(np.mean(x))), n=('nl', 'size'))
    else:
        df['wpt'] = df['WBIC'] / df['n_fc']
        g = df.groupby(keys).agg(score=('wpt', lambda x: -np.mean(x)), n=('wpt', 'size'))
    g = g.reset_index()
    unit = ['stage', 'gen', 'dataset', 'subject']
    return g.groupby(unit).filter(lambda x: x['fit'].nunique() == len(MODELS) and x['n'].nunique() == 1)


def confusion(method, design='mouse'):
    """P(best-fitting model | generating model) per stage, unit = synthetic mouse.

    Returns {stage: (P, n_gen)} with P a len(MODELS) x len(MODELS) array (rows = gen).
    """
    sc = mouse_scores(method, design)
    unit = ['stage', 'gen', 'dataset', 'subject']
    best = sc.loc[sc.groupby(unit)['score'].idxmax(), unit + ['fit']]
    cnt = best.rename(columns={'fit': 'best'}).groupby(['stage', 'gen', 'best']).size()
    out = {}
    for st in STAGES:
        C = (cnt.loc[st].unstack(fill_value=0)
             .reindex(index=MODELS, columns=MODELS, fill_value=0).values.astype(float))
        out[st] = (C / C.sum(1, keepdims=True), C.sum(1).astype(int))
    return out
