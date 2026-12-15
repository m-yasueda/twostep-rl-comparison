"""Recovery analyses, step 2: parameter recovery (S4 Fig B).

Usage (from the repository root):
    python scripts/recovery_fit_params.py MODEL [--stages 4.6 4.7 4.8]

Fits every synthetic session of design paramcommon with the beta = 1 posterior
(same Stan code, priors and sampler settings as scripts/fit_posterior.py;
seed 123 + 10000 * dataset + session) and stores the posterior mean.
Output: results/recovery/param_recovery_pm_paramcommon_{model}_{stage}.csv (resumable).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from twostep import recovery as R
from twostep.session_fit import WBIC_MODELS, compile_posterior_models, fit_posterior_session

SAMPLING = dict(n_iter=2000, n_warmup=1000, n_chains=4)
DESIGN = 'paramcommon'


def save(rows, out):
    tmp = out + '.tmp'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=R.MODELS)
    ap.add_argument('--stages', nargs='+', default=R.STAGES)
    a = ap.parse_args()
    info = WBIC_MODELS[a.model]
    params = info.param_names
    sm = compile_posterior_models([a.model])[a.model]
    for stage in a.stages:
        out = R.param_csv(a.model, stage, DESIGN)
        d = np.load(R.synth_npz(DESIGN, a.model, stage), allow_pickle=False)
        rows = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []
        have = {(r['dataset'], r['session']) for r in rows}
        for ds in range(d['choice'].shape[0]):
            for k in range(len(d['sess_n_trials'])):
                if (ds, k) in have:
                    continue
                T, c, ss, tt, r, PR, PL = R.session_arrays(d, ds, k)
                draws, diag = fit_posterior_session(sm, info, T, c, ss, tt, r, PR, PL,
                                                    seed=123 + 10000 * ds + k, **SAMPLING)
                row = {'model': a.model, 'stage': stage, 'design': DESIGN, 'dataset': ds,
                       'session': k, 'subject': str(d['sess_subject'][k]),
                       'session_idx': int(d['sess_idx'][k]), 'n_trials': T,
                       'n_fc': int(np.sum(tt == 1)), 'n_divergent': diag['n_divergent'],
                       'max_rhat': max(diag[f'rhat_{p}'] for p in params),
                       'min_ess': min(diag[f'ess_{p}'] for p in params)}
                for j, p in enumerate(params):
                    row[f'true_{p}'] = float(d[f'true_{p}'][ds, k])
                    row[f'rec_{p}'] = float(draws[:, j].mean())
                    row[f'sd_{p}'] = float(draws[:, j].std(ddof=1))
                    row[f'rhat_{p}'] = diag[f'rhat_{p}']
                    row[f'ess_{p}'] = diag[f'ess_{p}']
                rows.append(row)
                if k % 10 == 9:
                    save(rows, out)
            save(rows, out)
            print(f'{a.model} {stage}: data set {ds} done', flush=True)


if __name__ == '__main__':
    main()
