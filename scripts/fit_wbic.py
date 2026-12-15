"""Per-session WBIC (S2 Table).

Usage (from the repository root):
    python scripts/fit_wbic.py MODEL [MODEL ...]
    python scripts/fit_wbic.py --all       # mf_p mb_p hyb_p rac_p ls ls_asym_p hyb_inf

Each session of stages 4.2-4.8 is fitted with the tempered posterior
(beta = 1 / log T; 4 chains x 5000 iterations, 750 warm-up, seed 123).
Output: results/wbic/WBIC_{model}_{stage}.csv, one row per session:
subject, session_idx, date, stage, model, WBIC, n_trials, n_fc, <posterior means>.
Existing files are skipped.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from twostep import config, io
from twostep.session_fit import WBIC_MODELS, compile_wbic_models, fit_wbic_session

PAPER_MODELS = ['mf_p', 'mb_p', 'hyb_p', 'rac_p', 'ls', 'ls_asym_p', 'hyb_inf']
SAMPLING = dict(n_iter=5000, n_warmup=750, n_chains=4, seed=123)


def run(model_key):
    todo = [s for s in config.ALL_STAGES if not os.path.exists(config.wbic_csv(model_key, s))]
    if not todo:
        print(f'[{model_key}] all stages done')
        return
    sm = compile_wbic_models([model_key])[model_key]
    for stage in todo:
        rows = []
        for subject in config.SUBJECTS:
            for tr in io.load_trials(subject, stage):
                res = fit_wbic_session(sm, WBIC_MODELS[model_key], *io.session_arrays(tr),
                                       **SAMPLING)
                rows.append({'subject': subject, 'session_idx': tr.session_idx, 'date': tr.date,
                             'stage': stage, 'model': model_key, **res})
                print(f'[{model_key} | {stage}] {subject} {tr.session_idx}: '
                      f'WBIC = {res["WBIC"]:.2f}', flush=True)
        pd.DataFrame(rows).to_csv(config.wbic_csv(model_key, stage), index=False)


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    for m in (PAPER_MODELS if args == ['--all'] else args):
        run(m)
