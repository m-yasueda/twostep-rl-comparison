"""Closed-loop simulation of MF / MB / hybrid agents (Fig 4, Fig 5, S5 Fig).

Usage (from the repository root, after scripts/fit_posterior.py):
    python scripts/simulate_closed_loop.py

Every mouse session (stages 4.6-4.8) is simulated N_REPEAT times with that
session's posterior-mean parameters (results/posterior/), under the task's block
rule (twostep.simulate). Forced-choice trials are kept at the mouse's positions
and sides. One random stream (seed SEED) is used in the order stage -> model.

Outputs (results/simulation/):
  closedloop_wasserstein_{model}_{stage}.csv   one row per repeat: W (Wasserstein
      distance of the pooled TTC to the mouse TTC), n_rev, mean_ttc, acc,
      stay_<cond>, and per mouse W_<subject>, acc_<subject>
  closedloop_ttc_example_{model}_{stage}.npz   TTC values of the repeat whose W is
      closest to the median W (S5 Fig)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from twostep import config
from twostep import simulate as sim

N_REPEAT = 10000
SEED = 21
STAGES = ['4.6', '4.7', '4.8']
SUBJECTS = config.SUBJECTS


def load_params(model, stage, sessions):
    """Per-session posterior means, indexed by (subject, session_idx); dates checked."""
    d = pd.read_csv(config.posterior_csv(model, stage)).set_index(['subject', 'session_idx'])
    out = {}
    for subject, k, date, _ in sessions:
        row = d.loc[(subject, k)]
        assert row['date'] == date, (model, stage, subject, k)
        out[(subject, k)] = {p: float(row[f'{p}_mean']) for p in sim.PARAM_NAMES[model]}
    return out


def _split_by_repeat(rep, val, n_rep):
    order = np.argsort(rep, kind='stable')
    counts = np.bincount(rep, minlength=n_rep)
    return np.split(val[order], np.cumsum(counts)[:-1])


def simulate_stage_model(model, stage, sessions, p_neutral, mouse_ttc, rng):
    fb = stage != '4.8'
    params = load_params(model, stage, sessions)
    nS = len(SUBJECTS)
    reps, vals, subjs = [], [], []
    n_corr, n_elig = np.zeros((nS, N_REPEAT)), np.zeros((nS, N_REPEAT))
    n_stay, n_pair = np.zeros((nS, 4, N_REPEAT)), np.zeros((nS, 4, N_REPEAT))
    for subject, k, _, (T, c, ss, tt, r, PR, PL, B) in sessions:
        si = SUBJECTS.index(subject)
        c_sim, B_sim, ss_sim, r_sim = sim.simulate_closed_loop(
            params[(subject, k)], T, tt, c, PR, PL, B[0], sim.REWARD_PROBS[stage],
            p_neutral, N_REPEAT, rng)
        idx, val = sim.ttc_vectorized(c_sim, tt, B_sim, PR, PL, incomplete_fallback=fb)
        reps.append(idx); vals.append(val); subjs.append(np.full(len(idx), si, dtype=np.int8))
        kc, e = sim.correct_counts(c_sim, tt, B_sim, PR, PL)
        n_corr[si] += kc; n_elig[si] += e
        ks, ps = sim.stay_counts(c_sim, ss_sim, r_sim, tt, PL)
        n_stay[si] += ks; n_pair[si] += ps
    reps, vals, subjs = np.concatenate(reps), np.concatenate(vals), np.concatenate(subjs)

    pooled = _split_by_repeat(reps, vals, N_REPEAT)
    res = pd.DataFrame({
        'model': model, 'stage': stage, 'repeat': np.arange(N_REPEAT),
        'W': [wasserstein_distance(v, mouse_ttc['all']) if len(v) else np.nan for v in pooled],
        'n_rev': [len(v) for v in pooled],
        'mean_ttc': [v.mean() if len(v) else np.nan for v in pooled],
        'acc': n_corr.sum(axis=0) / n_elig.sum(axis=0),
    })
    # Stay probability: pooled over sessions within a mouse, then mean over mice
    with np.errstate(invalid='ignore', divide='ignore'):
        stay_subj = n_stay / n_pair
    for k, cond in enumerate(sim.STAY_CONDS):
        res[f'stay_{cond}'] = np.nanmean(stay_subj[:, k][n_pair[:, k].sum(axis=1) > 0], axis=0)
    for si, s in enumerate(SUBJECTS):
        if len(mouse_ttc.get(s, [])) == 0:
            continue
        msk = subjs == si
        split = _split_by_repeat(reps[msk], vals[msk], N_REPEAT)
        res[f'W_{s}'] = [wasserstein_distance(v, mouse_ttc[s]) if len(v) else np.nan for v in split]
        res[f'acc_{s}'] = n_corr[si] / n_elig[si]

    res.to_csv(config.simulation_path('wasserstein', model, stage, 'csv'), index=False)
    W = res.W.values
    k_med = int(np.nanargmin(np.abs(W - np.nanmedian(W))))
    np.savez_compressed(config.simulation_path('ttc_example', model, stage, 'npz'),
                        ttc=pooled[k_med], W=W[k_med], W_median=np.nanmedian(W),
                        repeat=k_med, n_repeat=N_REPEAT)
    return res


def main():
    rng = np.random.default_rng(SEED)
    for stage in STAGES:
        sessions = sim.load_stage_sessions(stage)
        p_neutral = sim.p_to_neutral(sessions)
        mouse_ttc, _, _ = sim.mouse_measures(sessions, stage)
        for model in sim.SIM_MODELS:
            t0 = time.time()
            res = simulate_stage_model(model, stage, sessions, p_neutral, mouse_ttc, rng)
            print(f'[{model} | {stage}] median W = {res.W.median():.2f}, '
                  f'acc = {res.acc.mean():.3f} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
