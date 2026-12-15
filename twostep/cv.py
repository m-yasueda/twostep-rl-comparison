"""Leave-one-session-out cross-validation with posterior-mean parameters (PM-CV).

For each held-out session, the multi-session Stan model of ``twostep.models`` is
sampled with NUTS on the remaining sessions of that mouse and stage; the
posterior mean of each parameter is then used to compute the log-likelihood of
the free choices in the held-out session. The CV score of a mouse is
``exp(mean over folds of ll / n_free)`` (normalized likelihood, Fig. 3).
"""
import numpy as np
import pandas as pd

from . import config, io

# Sampler settings of the paper (Methods): 4 chains x 1000 iterations, 500 warm-up.
SAMPLING = dict(n_iter=1000, n_warmup=500, n_chains=4, n_jobs=4, seed=123)
# Folds with R-hat > RHAT_THRESHOLD are refitted once with longer chains.
RHAT_THRESHOLD = 1.05
REFIT_SAMPLING = dict(n_iter=4000, n_warmup=2000, n_chains=4, n_jobs=4, seed=123,
                      adapt_delta=0.95)
# Stage order for models whose state is carried across stages (hyb_p_tlc_chain).
CHAIN_STAGES = ('4.6', '4.7', '4.8')


def stage_arrays(subject, stage):
    """``S, T, c, ss, tt, r, PR, PL`` for all sessions of one mouse and stage."""
    return io.to_model_arrays(io.load_trials(subject, stage))


def fit_posterior_mean(sm, model, data, n_iter=1000, n_warmup=500, n_chains=4,
                       n_jobs=-1, seed=123, adapt_delta=None, max_treedepth=None):
    """Posterior mean of each model parameter from NUTS on ``data`` (beta = 1).

    Returns ``(param, diag)``: param = {name: posterior mean}; diag = max R-hat,
    min n_eff and number of divergent transitions over the model parameters.
    """
    control = {k: v for k, v in (('adapt_delta', adapt_delta),
                                 ('max_treedepth', max_treedepth)) if v is not None}
    fit = sm.sampling(data=data, iter=n_iter, warmup=n_warmup, chains=n_chains,
                      n_jobs=n_jobs, seed=seed, refresh=0, control=control or None)
    ext = fit.extract(pars=list(model.param_names), permuted=True)
    param = {p: float(np.mean(ext[p])) for p in model.param_names}

    s = fit.summary(pars=list(model.param_names))
    cols = list(s['summary_colnames'])
    summ = np.asarray(s['summary'])
    divergent = sum(int(np.sum(sp['divergent__']))
                    for sp in fit.get_sampler_params(inc_warmup=False))
    diag = {'max_rhat': float(np.nanmax(summ[:, cols.index('Rhat')])),
            'min_neff': float(np.nanmin(summ[:, cols.index('n_eff')])),
            'n_divergent': divergent}
    return param, diag


def heldout_loglik(model, param, i, T, c, ss, tt, r, PR, PL, init_state=None):
    """Log-likelihood of session i with fixed parameters.

    Models whose state carries across sessions (V for mb_p_vinherit, the learned
    transition for *_tlc_inherit / *_tlc_chain) first replay sessions 0..i-1 with
    the same parameters to obtain the state at the start of session i. Sessions
    must therefore be in chronological order.
    """
    r_arr = r.astype(int) if model.r_is_int else r

    def sess(k):
        return (c[k, :].astype(int), ss[k, :].astype(int), tt[k, :].astype(int),
                r_arr[k, :], PR[:, k], PL[:, k], int(T[k]))

    if model.name == 'mb_p_vinherit':
        from .models.model_based import forward_mb_p_vinherit
        V = None
        for k in range(i):
            _, _, V = forward_mb_p_vinherit(param, *sess(k), V_init=V)
        return model.log_likelihood(param, *sess(i), V_init=V)
    if model.carry_state is not None:
        state = init_state
        for k in range(i):
            state = model.carry_state(param, *sess(k), state_init=state)
        return model.log_likelihood(param, *sess(i), state_init=state)
    return model.log_likelihood(param, *sess(i))


def loo(model, sm, S, T, c, ss, tt, r, PR, PL, init_state=None, sampling=None, folds=None):
    """Leave-one-session-out CV of one mouse.

    Returns one dict per fold: held_out, n_fc, nl (= ll / n_fc), the fold's
    posterior-mean parameters and sampler diagnostics.
    folds: held-out session indices to run (default: all).
    init_state: start state of the stage for models with
    ``init_from_previous_stage`` (from :func:`chain_start_state`; None = 0.5).
    """
    r_arr = r.astype(int) if model.r_is_int else r
    T_max = int(T.max())
    out = []
    for i in range(S) if folds is None else sorted(int(k) for k in folds):
        train = {
            'S': S - 1, 'T_max': T_max, 'T': np.delete(T, i),
            'PL': np.delete(PL, i, 1), 'PR': np.delete(PR, i, 1),
            'c': np.delete(c.astype(int), i, 0), 'ss': np.delete(ss.astype(int), i, 0),
            'tt': np.delete(tt.astype(int), i, 0), 'r': np.delete(r_arr, i, 0),
        }
        if model.init_from_previous_stage:
            train['m0'] = 0.5 if init_state is None else float(init_state[0])
        param, diag = fit_posterior_mean(sm, model, train, **(sampling or SAMPLING))
        ll, n_fc = heldout_loglik(model, param, i, T, c, ss, tt, r, PR, PL, init_state)
        out.append({'held_out': i, 'n_fc': int(n_fc), 'nl': ll / n_fc,
                    **{p: float(np.squeeze(param[p])) for p in model.param_names}, **diag})
    return out


def summarise_folds(model, folds):
    """Per-subject table from the folds table: CV score and fold-mean parameters."""
    params = [p for p in model.param_names if p in folds.columns]
    return (folds.groupby('Subject', sort=False)
                 .agg(**{'Cross validation': ('nl', lambda x: np.exp(np.mean(x)))},
                      **{p: (p, 'mean') for p in params})
                 .reset_index())


def chain_start_state(model, subject, stage, stages=CHAIN_STAGES):
    """Start state of ``stage`` for models with ``init_from_previous_stage``.

    Replays the previous stage's sessions (date order) with that stage's
    subject-level PM-CV parameters (``config.cv_csv``), starting from the previous
    stage's own start state (recursive). The first stage starts from None (= 0.5).
    Requires the previous stage's result, so stages must be fitted in order.
    """
    k = stages.index(stage)
    if k == 0:
        return None
    prev = stages[k - 1]
    params = pd.read_csv(config.cv_csv(model.name, prev)).set_index('Subject')
    if subject not in params.index:
        return None
    state = chain_start_state(model, subject, prev, stages)
    S, T, c, ss, tt, r, PR, PL = stage_arrays(subject, prev)
    r_arr = r.astype(int) if model.r_is_int else r
    param = params.loc[subject].to_dict()
    for i in range(S):
        state = model.carry_state(param, c[i, :].astype(int), ss[i, :].astype(int),
                                  tt[i, :].astype(int), r_arr[i, :], PR[:, i], PL[:, i],
                                  int(T[i]), state_init=state)
    return state
