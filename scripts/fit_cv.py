"""Posterior-mean leave-one-session-out cross-validation (Fig 3A-D, S1 Fig, S3 Fig).

Usage (from the repository root):
    python scripts/fit_cv.py MODEL [MODEL ...]
    python scripts/fit_cv.py --all              # the 26 models of the paper

For each model and stage (4.6 -> 4.7 -> 4.8, in this order):
  1. every fold of every mouse is fitted with cv.SAMPLING;
  2. folds with R-hat > cv.RHAT_THRESHOLD are refitted once with cv.REFIT_SAMPLING
     (rows get rerun = 1 and keep the first fit's diagnostics in *_before);
  3. the per-subject table is written.

Outputs: results/cv/CV_{model}_{stage}_folds.csv (one row per fold) and
results/cv/CV_{model}_{stage}.csv (per subject). Resumable: mice already in the
folds file are skipped.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pystan

from twostep import config, cv
from twostep.models import MODEL_LABELS, get_model

STAGES = ['4.6', '4.7', '4.8']


def refit_flagged(model, sm, done, subject_data, stage):
    """Step 2: refit folds with R-hat above the threshold (once)."""
    for col, src in (('rerun', None), ('rhat_before', 'max_rhat'),
                     ('neff_before', 'min_neff'), ('div_before', 'n_divergent')):
        if col not in done:
            done[col] = 0 if src is None else np.nan
    todo = done[(done['max_rhat'] > cv.RHAT_THRESHOLD) & (done['rerun'].fillna(0) == 0)]
    for subject, sub in todo.groupby('Subject', sort=False):
        init_state = (cv.chain_start_state(model, subject, stage)
                      if model.init_from_previous_stage else None)
        new = cv.loo(model, sm, *subject_data[subject], init_state=init_state,
                     sampling=cv.REFIT_SAMPLING, folds=sub['held_out'])
        for row in new:
            k = done.index[(done['Subject'] == subject) & (done['held_out'] == row['held_out'])][0]
            done.loc[k, 'rhat_before'] = done.loc[k, 'max_rhat']
            done.loc[k, 'neff_before'] = done.loc[k, 'min_neff']
            done.loc[k, 'div_before'] = done.loc[k, 'n_divergent']
            for key, val in row.items():
                done.loc[k, key] = val
            done.loc[k, 'rerun'] = 1
            print(f'    refit {subject} fold {row["held_out"]}: R-hat '
                  f'{done.loc[k, "rhat_before"]:.3f} -> {row["max_rhat"]:.3f}', flush=True)
    return done


def run(model_key):
    model = get_model(model_key)
    sm = None
    for stage in STAGES:
        f_folds = config.cv_folds_csv(model_key, stage)
        done = pd.read_csv(f_folds) if os.path.exists(f_folds) else pd.DataFrame()
        done_subj = set(done['Subject']) if len(done) else set()
        subject_data = {s: cv.stage_arrays(s, stage) for s in config.SUBJECTS}
        subject_data = {s: a for s, a in subject_data.items() if a[0] > 0}

        for subject, arrays in subject_data.items():
            if subject in done_subj:
                continue
            if sm is None:
                sm = pystan.StanModel(model_code=model.stan_code)
            t0 = time.time()
            init_state = (cv.chain_start_state(model, subject, stage)
                          if model.init_from_previous_stage else None)
            fd = pd.DataFrame(cv.loo(model, sm, *arrays, init_state=init_state))
            fd.insert(0, 'Subject', subject)
            done = pd.concat([done, fd], ignore_index=True)
            done.to_csv(f_folds, index=False)
            print(f'[{model_key} | {stage}] {subject} (S={arrays[0]}): '
                  f'CV = {np.exp(fd.nl.mean()):.4f} ({time.time() - t0:.0f} s)', flush=True)

        if (done['max_rhat'] > cv.RHAT_THRESHOLD).any():
            if sm is None:
                sm = pystan.StanModel(model_code=model.stan_code)
            done = refit_flagged(model, sm, done, subject_data, stage)
            done.to_csv(f_folds, index=False)

        summ = cv.summarise_folds(model, done)
        summ.to_csv(config.cv_csv(model_key, stage), index=False)
        print(f'[{model_key} | {stage}] mean CV = {summ["Cross validation"].mean():.4f}', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    for m in (list(MODEL_LABELS) if args == ['--all'] else args):
        run(m)
