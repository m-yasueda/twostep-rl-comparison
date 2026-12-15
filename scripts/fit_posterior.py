"""Per-session posterior (beta = 1): simulation parameters (Fig 4, Fig 5),
session-wise hybrid weights (S2 Fig) and parameter tables (S3-S5 Tables).

Usage (from the repository root):
    python scripts/fit_posterior.py --all
    python scripts/fit_posterior.py MODEL STAGE [STAGE ...]

--all fits hyb_p at stages 4.2-4.8 and mf_p, mb_p, p_only at 4.6-4.8
(p_only is used only for the parameter ranges of the recovery analysis).
NUTS, 4 chains x 2000 iterations, 1000 warm-up; seed 123 + session_idx.

Outputs (results/posterior/):
  posterior_{model}_{stage}.npz          draws (sessions x draws x params), param_names,
                                         subject, session_idx, date, n_trials
  posterior_summary_{model}_{stage}.csv  one row per session: <p>_mean, _sd, _q025, _q50,
                                         _q975, _rhat, _ess, n_divergent
Existing outputs are skipped.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from twostep import config, io
from twostep.session_fit import WBIC_MODELS, compile_posterior_models, fit_posterior_session

PAPER_FITS = {'hyb_p': config.ALL_STAGES,
              'mf_p': config.STAGES, 'mb_p': config.STAGES, 'p_only': config.STAGES}
SAMPLING = dict(n_iter=2000, n_warmup=1000, n_chains=4)
SEED = 123


def run(model_key, stages):
    todo = [s for s in stages if not (os.path.exists(config.posterior_npz(model_key, s))
                                      and os.path.exists(config.posterior_csv(model_key, s)))]
    if not todo:
        print(f'[{model_key}] done')
        return
    sm = compile_posterior_models([model_key])[model_key]
    info = WBIC_MODELS[model_key]
    params = info.param_names
    for stage in todo:
        draws_all, meta, rows = [], [], []
        for subject in config.SUBJECTS:
            for tr in io.load_trials(subject, stage):
                draws, diag = fit_posterior_session(sm, info, *io.session_arrays(tr),
                                                    seed=SEED + tr.session_idx, **SAMPLING)
                draws_all.append(draws.astype(np.float32))
                meta.append((subject, tr.session_idx, tr.date, diag['n_trials']))
                row = {'subject': subject, 'session_idx': tr.session_idx, 'date': tr.date,
                       'stage': stage, 'model': model_key, 'n_trials': diag['n_trials'],
                       'n_divergent': diag['n_divergent']}
                q = np.percentile(draws, [2.5, 50, 97.5], axis=0)
                for j, p in enumerate(params):
                    row.update({f'{p}_mean': draws[:, j].mean(), f'{p}_sd': draws[:, j].std(ddof=1),
                                f'{p}_q025': q[0, j], f'{p}_q50': q[1, j], f'{p}_q975': q[2, j],
                                f'{p}_rhat': diag[f'rhat_{p}'], f'{p}_ess': diag[f'ess_{p}']})
                rows.append(row)
                print(f'[{model_key} | {stage}] {subject} {tr.session_idx}', flush=True)
        subj, sidx, date, ntr = map(np.array, zip(*meta))
        np.savez_compressed(config.posterior_npz(model_key, stage),
                            draws=np.stack(draws_all), param_names=np.array(params),
                            subject=subj, session_idx=sidx.astype(int),
                            date=date, n_trials=ntr.astype(int))
        pd.DataFrame(rows).to_csv(config.posterior_csv(model_key, stage), index=False)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['--all']:
        for m, st in PAPER_FITS.items():
            run(m, st)
    elif len(args) >= 2:
        run(args[0], args[1:])
    else:
        sys.exit(__doc__)
