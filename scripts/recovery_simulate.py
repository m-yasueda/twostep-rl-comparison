"""Recovery analyses, step 1: synthetic data sets (S4 Fig).

Usage (from the repository root, after scripts/fit_posterior.py):
    python scripts/recovery_simulate.py

Designs paramcommon (parameter recovery) and mouse (model recovery), models
mf_p, mb_p, hyb_p, p_only, stages 4.6-4.8; see twostep.recovery. Parameter
ranges come from the per-session posterior means (results/posterior/).
Each (design, model, stage) uses its own seed [2026, crc32('design|model|stage')].
Output: results/recovery/synth/synth_{design}_{model}_{stage}.npz (existing files skipped).
"""
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from twostep import config, recovery as R
from twostep import simulate as S


def generating_params(design, model, sess, n, rng):
    """{p: array (n, n_sessions)} of generating parameters."""
    names = S.PARAM_NAMES[model]
    if design == 'paramcommon':
        flat = S.sample_params(model, S.common_ranges(model), n * len(sess), rng)
        return {p: flat[p].reshape(n, len(sess)) for p in names}
    # mouse: one parameter set per synthetic mouse
    subj = [s[0] for s in sess]
    mice = sorted(set(subj), key=config.SUBJECTS.index)
    flat = S.sample_params(model, S.param_ranges(model), n * len(mice), rng)
    col = np.array([mice.index(s) for s in subj])
    return {p: flat[p].reshape(n, len(mice))[:, col] for p in names}


def main():
    for stage in R.STAGES:
        sess = S.load_stage_sessions(stage)
        p_neu = S.p_to_neutral(sess)
        Ts = np.array([s[3][0] for s in sess])
        offs = np.concatenate([[0], np.cumsum(Ts)[:-1]])
        tot = int(Ts.sum())
        for design, n in R.DESIGN_N.items():
            for model in R.MODELS:
                out = R.synth_npz(design, model, stage)
                if os.path.exists(out):
                    continue
                seed = [R.SEED, zlib.crc32(f'{design}|{model}|{stage}'.encode())]
                rng = np.random.default_rng(seed)
                true = generating_params(design, model, sess, n, rng)
                arr = {k: np.zeros((n, tot), dtype=np.int8)
                       for k in ('choice', 'block', 'state', 'outcome')}
                tt_all = np.zeros(tot, dtype=np.int8)
                for k, (subj, idx, date, (T, c, ss, tt, r, PR, PL, B)) in enumerate(sess):
                    prm = {p: true[p][:, k] for p in true}
                    cs, Bs, sss, rs = S.simulate_closed_loop(
                        prm, T, tt, c, PR, PL, int(B[0]), S.REWARD_PROBS[stage], p_neu, n, rng)
                    sl = slice(offs[k], offs[k] + T)
                    arr['choice'][:, sl], arr['block'][:, sl] = cs, Bs
                    arr['state'][:, sl], arr['outcome'][:, sl] = sss, rs
                    tt_all[sl] = tt
                np.savez_compressed(
                    out, **arr, tt=tt_all,
                    sess_subject=np.array([s[0] for s in sess]),
                    sess_idx=np.array([s[1] for s in sess]),
                    sess_date=np.array([s[2] for s in sess]),
                    sess_trans_type=np.array(['A' if s[3][6][0] > 0.5 else 'B' for s in sess]),
                    sess_n_trials=Ts, sess_offset=offs,
                    **{f'true_{p}': v for p, v in true.items()},
                    design=design, model=model, stage=stage, seed=np.array(seed),
                    p_to_neutral=p_neu)
                print(f'{design} {model} {stage}: {n} data sets -> {out}', flush=True)


if __name__ == '__main__':
    main()
