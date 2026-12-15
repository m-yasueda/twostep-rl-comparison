"""Closed-loop simulation of the two-step task (Fig 4, Fig 5, S5 Fig) and
random generating parameters for the recovery analyses (S4 Fig).

Task rule, as in the pyControl task and reconstructed from the mouse data
(:func:`block_rule_stats`):

* The exponential moving average (EMA, tau = 8 free-choice trials) of correct
  first-step choices in non-neutral blocks is tracked. When it first exceeds
  0.75, the block switches after a random delay of REVERSAL_DELAY trials.
* The next block is neutral with the empirical probability of the stage
  (:func:`p_to_neutral`), otherwise the opposite rewarded block. Neutral blocks
  last NEUTRAL_LEN trials and are followed by a random U / D block.
* The EMA is set to 1 - EMA at a direct reversal, to 0.5 around neutral blocks.

Agent (mf_p / mb_p / hyb_p / p_only; missing weights and rates are 0, the
same update as the Stan code in :mod:`twostep.session_fit`)::

    Qmf[c] <- (1-a) Qmf[c] + a (lambda r + (1-lambda) V[s]);  Qmf[other] <- (1-f) Qmf[other]
    V[s]   <- (1-a) V[s] + a r;                               V[other]   <- (1-f) V[other]
    Qnet   =  Wmf Qmf + Wmb Qmb + P prev_c      (P on left only; prev_c = +-0.5)

Forced-choice trials keep the mouse's trial type and forced side; the second
step and reward are drawn from the agent's own current block.

Session arrays: ``T, c, ss, tt, r, PR, PL, B`` = :func:`session_arrays` (c: 1=left /
2=right, ss: 1=up / 2=down, tt: 1=free / 2=forced, B: 0=D / 1=U / 2=neutral).
"""
import math

import numpy as np

from . import config, io

# ── Task rule ────────────────────────────────────────────────────────────────
EMA_TAU = 8
EMA_CRITERION = 0.75
EMA_DECAY = math.exp(-1.0 / EMA_TAU)
REVERSAL_DELAY = (7, 17)   # trials from EMA crossing to block switch (inclusive)
NEUTRAL_LEN = (21, 31)     # neutral block length in trials (inclusive)

SIM_MODELS = ['mf_p', 'mb_p', 'hyb_p']
PARAM_NAMES = {
    'mf_p':   ['alpha', 'forget', 'lambda', 'Wmf', 'P'],
    'mb_p':   ['alpha', 'forget', 'Wmb', 'P'],
    'hyb_p':  ['alpha', 'forget', 'lambda', 'Wmf', 'Wmb', 'P'],
    'p_only': ['P'],
}


def _reward_table(high, low):
    """P(reward) keyed by (block, second step): block 0=D/1=U/2=N, ss 1=up/2=down."""
    return {(0, 1): low, (0, 2): high, (1, 1): high, (1, 2): low, (2, 1): 0.5, (2, 2): 0.5}


REWARD_PROBS = {
    '4.6': _reward_table(0.9, 0.1),
    '4.7': _reward_table(0.8, 0.2),
    '4.8': _reward_table(0.8, 0.2),
}


# ── Sessions ─────────────────────────────────────────────────────────────────
def session_arrays(tr):
    """``T, c, ss, tt, r, PR, PL, B`` of one session (:class:`twostep.io.Trials`)."""
    return (*io.session_arrays(tr), tr.block)


def load_stage_sessions(stage, subjects=None, data_dir=None):
    """``[(subject, session_idx, date, arrays), ...]`` for one stage, in SUBJECTS order."""
    return [(tr.subject, tr.session_idx, tr.date, session_arrays(tr))
            for s in (subjects or config.SUBJECTS)
            for tr in io.load_trials(s, stage, data_dir)]


def _correct_choice(block_state, PR, PL):
    """Correct first-step choice (1=left, 2=right) given the block; None if neutral."""
    if block_state == 0:
        return 1 if PL[1] > PR[1] else 2
    elif block_state == 1:
        return 1 if PL[0] > PR[0] else 2
    return None


# ── Block rule reconstructed from the mouse data ─────────────────────────────
def block_rule_stats(c, tt, B, PR, PL):
    """``(delays, neutral_lengths, n_to_neutral, n_to_opposite)`` for one session."""
    cc_up, cc_down = _correct_choice(1, PR, PL), _correct_choice(0, PR, PL)
    delays, nlens, to_n, to_opp = [], [], 0, 0
    ema, cross, start = 0.5, None, 0
    for t in range(len(c)):
        if t > 0 and B[t] != B[t - 1]:
            if B[t - 1] != 2:
                delays.append(t - cross if cross is not None else -1)
                to_n += int(B[t] == 2); to_opp += int(B[t] != 2)
            else:
                nlens.append(t - start)
            ema = 1 - ema if (B[t - 1] != 2 and B[t] != 2) else 0.5
            cross, start = None, t
        if B[t] != 2 and tt[t] == 1:
            ema = EMA_DECAY * ema + (1 - EMA_DECAY) * (c[t] == (cc_up if B[t] == 1 else cc_down))
            if cross is None and ema > EMA_CRITERION:
                cross = t
    return delays, nlens, to_n, to_opp


def p_to_neutral(stage_sessions):
    """Empirical P(next block is neutral | leaving a non-neutral block) for one stage."""
    to_n = to_opp = 0
    for *_, (T, c, ss, tt, r, PR, PL, B) in stage_sessions:
        _, _, a, b = block_rule_stats(c, tt, B, PR, PL)
        to_n += a; to_opp += b
    return to_n / (to_n + to_opp)


# ── Closed-loop simulator ────────────────────────────────────────────────────
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def simulate_closed_loop(param, T, tt, c_exp, PR, PL, B0, reward_probs, p_to_neutral,
                         n, rng_obj):
    """Simulate n independent agents on one session.

    param: dict; each value a scalar or an array of length n (one per agent).
    tt / c_exp: trial types (1 = free, 2 = forced) and the mouse's choices (used on
    forced trials only). B0: block of the mouse's first trial.
    Returns c (n x T, 1=left/2=right), B (n x T, 0=D/1=U/2=N), ss (n x T, 1=up/2=down)
    and r (n x T, 0/1).
    """
    alpha  = param.get('alpha', 0.0)
    forget = param.get('forget', 0.0)
    P      = param['P']
    lamda = param.get('lambda', 1.0)
    Wmf   = param.get('Wmf', 0.0)
    Wmb   = param.get('Wmb', 0.0)
    high, low = reward_probs[(1, 1)], reward_probs[(1, 2)]
    cc_up, cc_down = _correct_choice(1, PR, PL), _correct_choice(0, PR, PL)

    rows  = np.arange(n)
    c_out = np.zeros((n, T), dtype=np.int8)
    B_out = np.zeros((n, T), dtype=np.int8)
    ss_out = np.zeros((n, T), dtype=np.int8)
    r_out  = np.zeros((n, T), dtype=np.int8)
    Qmf, V, Qnet = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))

    # Task state
    blk     = np.full(n, B0, dtype=np.int8)
    ema     = np.full(n, 0.5)
    crossed = np.zeros(n, dtype=bool)
    cross_t = np.zeros(n, dtype=int)
    delay   = np.zeros(n, dtype=int)
    nstart  = np.zeros(n, dtype=int)
    nlen    = rng_obj.integers(NEUTRAL_LEN[0], NEUTRAL_LEN[1] + 1, n)

    for t in range(T):
        B_out[:, t] = blk

        # Choice, transition, reward
        if tt[t] == 1:
            left = rng_obj.random(n) < _sigmoid(Qnet[:, 0] - Qnet[:, 1])
        else:
            left = np.full(n, c_exp[t] == 1)
        c_out[:, t] = np.where(left, 1, 2)
        up    = rng_obj.random(n) < np.where(left, PL[0], PR[0])
        p_rew = np.where(blk == 2, 0.5, np.where((blk == 1) == up, high, low))
        r     = (rng_obj.random(n) < p_rew).astype(float)
        ss_out[:, t] = np.where(up, 1, 2)
        r_out[:, t]  = r

        # Value update
        ci, si = (~left).astype(int), (~up).astype(int)
        Vs = V[rows, si]
        Qmf[rows, ci]     = (1 - alpha) * Qmf[rows, ci] + alpha * (lamda * r + (1 - lamda) * Vs)
        Qmf[rows, 1 - ci] = (1 - forget) * Qmf[rows, 1 - ci]
        V[rows, si]       = (1 - alpha) * Vs + alpha * r
        V[rows, 1 - si]   = (1 - forget) * V[rows, 1 - si]
        prev_c = np.where(left, 0.5, -0.5)
        Qnet[:, 0] = Wmf * Qmf[:, 0] + Wmb * (PL[0] * V[:, 0] + PL[1] * V[:, 1]) + P * prev_c
        Qnet[:, 1] = Wmf * Qmf[:, 1] + Wmb * (PR[0] * V[:, 0] + PR[1] * V[:, 1])

        # Task: EMA and criterion crossing
        if tt[t] == 1:
            m = blk != 2
            correct = np.where(blk == 1, cc_up, cc_down) == c_out[:, t]
            ema = np.where(m, EMA_DECAY * ema + (1 - EMA_DECAY) * correct, ema)
            new = m & ~crossed & (ema > EMA_CRITERION)
            if new.any():
                crossed |= new
                cross_t[new] = t
                delay[new] = rng_obj.integers(REVERSAL_DELAY[0], REVERSAL_DELAY[1] + 1, new.sum())

        # Task: block switches take effect from trial t+1
        sw_rev = (blk != 2) & crossed & (t + 1 - cross_t == delay)
        sw_neu = (blk == 2) & (t + 1 - nstart == nlen)
        if sw_rev.any():
            to_n   = sw_rev & (rng_obj.random(n) < p_to_neutral)
            to_opp = sw_rev & ~to_n
            blk[to_opp] = 1 - blk[to_opp]
            ema[to_opp] = 1 - ema[to_opp]
            blk[to_n]    = 2
            ema[to_n]    = 0.5
            nstart[to_n] = t + 1
            nlen[to_n]   = rng_obj.integers(NEUTRAL_LEN[0], NEUTRAL_LEN[1] + 1, to_n.sum())
            crossed[sw_rev] = False
        if sw_neu.any():
            blk[sw_neu] = rng_obj.integers(0, 2, sw_neu.sum())
            ema[sw_neu] = 0.5
            crossed[sw_neu] = False

    return c_out, B_out, ss_out, r_out


# ── Behavioural measures (mouse: 1-D arrays; simulation: n x T) ──────────────
def trials_to_criterion(c, tt, B, PR, PL, incomplete_fallback=False,
                        tau=EMA_TAU, criterion=EMA_CRITERION):
    """Trials to criterion of one session: list, one value per reversal reached.

    Number of free-choice trials after a block switch until the EMA first exceeds
    the criterion. incomplete_fallback (training stages 4.6-4.7): a session that
    never reaches the criterion contributes the count up to its end.
    """
    m_decay = math.exp(-1.0 / tau)
    m_incr  = 1.0 - m_decay
    T       = len(c)

    def _cc(t):
        cc = _correct_choice(int(B[t]), PR, PL)
        return cc if cc is not None else 0

    results, ema, blockR, currentT = [], 0.5, False, 0
    for t in range(T):
        if t > 0 and B[t - 1] != B[t]:
            blockR = False
        cc = _cc(t)
        if cc != 0 and tt[t] == 1 and not blockR:
            ema = m_decay * ema + m_incr * int(c[t] == cc)
            if ema > criterion:
                results.append(currentT)
                currentT = 0
                if t < T - 1 and _cc(t + 1) != 0:
                    ema = 1.0 - ema
                else:
                    ema = 0.5
                blockR = True
        if cc != 0 and not blockR and ema <= criterion and tt[t] == 1:
            currentT += 1
        elif cc == 0:
            currentT = 0
            ema = 0.5
    if incomplete_fallback and not results:
        results.append(currentT)
    return results


def ttc_vectorized(c, tt, B, PR, PL, incomplete_fallback=False,
                   tau=EMA_TAU, criterion=EMA_CRITERION):
    """:func:`trials_to_criterion` for n simulated agents (c, B: n x T).

    Returns (agent_idx, ttc), one pair per reversal reached.
    """
    n, T = c.shape
    m_decay = math.exp(-1.0 / tau)
    m_incr  = 1.0 - m_decay
    cc_up, cc_down = _correct_choice(1, PR, PL), _correct_choice(0, PR, PL)
    CC = np.where(B == 1, cc_up, np.where(B == 0, cc_down, 0))   # n x T, 0 = neutral

    ema      = np.full(n, 0.5)
    blockR   = np.zeros(n, dtype=bool)
    currentT = np.zeros(n, dtype=int)
    reached  = np.zeros(n, dtype=bool)
    idx_out, val_out = [], []

    for t in range(T):
        if t > 0:
            blockR &= (B[:, t - 1] == B[:, t])
        cc = CC[:, t]
        if tt[t] == 1:
            m = (cc != 0) & ~blockR
            ema = np.where(m, m_decay * ema + m_incr * (c[:, t] == cc), ema)
            hit = m & (ema > criterion)
            if hit.any():
                idx_out.append(np.nonzero(hit)[0]); val_out.append(currentT[hit])
                currentT[hit] = 0
                reached |= hit
                nxt = (CC[:, t + 1] != 0) if t < T - 1 else np.zeros(n, dtype=bool)
                ema = np.where(hit, np.where(nxt, 1.0 - ema, 0.5), ema)
                blockR |= hit
            currentT += (cc != 0) & ~blockR & (ema <= criterion)
        neutral = cc == 0
        currentT[neutral] = 0
        ema[neutral] = 0.5

    if incomplete_fallback and (~reached).any():
        idx_out.append(np.nonzero(~reached)[0]); val_out.append(currentT[~reached])
    if not idx_out:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.concatenate(idx_out), np.concatenate(val_out)


def correct_counts(c, tt, B, PR, PL):
    """Correct-choice counts per row: (n_correct, n_eligible).

    Eligible = free-choice trials in non-neutral blocks (the trials the task EMA uses).
    """
    c, B = np.atleast_2d(c), np.atleast_2d(B)
    cc_up, cc_down = _correct_choice(1, PR, PL), _correct_choice(0, PR, PL)
    CC = np.where(B == 1, cc_up, cc_down)
    elig = (B != 2) & (np.asarray(tt) == 1)[None, :]
    return ((c == CC) & elig).sum(axis=1), elig.sum(axis=1)


STAY_CONDS = ['rew_com', 'rew_rare', 'unrew_com', 'unrew_rare']


def stay_counts(c, ss, r, tt, PL):
    """Stay counts per row and condition: (n_stay, n_pair), each 4 x n.

    Adjacent free -> free choice pairs only; condition = 2 * unrewarded + rare,
    in the order of STAY_CONDS.
    """
    c, ss, r = np.atleast_2d(c), np.atleast_2d(ss), np.atleast_2d(r)
    tt = np.asarray(tt)
    pair = (tt[:-1] == 1) & (tt[1:] == 1)
    c0, ss0, r0 = c[:, :-1], ss[:, :-1], r[:, :-1]
    common = (c0 == ss0) if PL[0] > 0.5 else (c0 != ss0)
    cond = 2 * (r0 != 1) + (~common)
    stay = c[:, 1:] == c0
    n_stay = np.array([(stay & (cond == k) & pair).sum(axis=1) for k in range(4)])
    n_pair = np.array([((cond == k) & pair).sum(axis=1) for k in range(4)])
    return n_stay, n_pair


def mouse_measures(stage_sessions, stage):
    """Mouse TTC, correct-choice rate and stay probability of one stage.

    Returns dicts keyed by subject and 'all':
      ttc[s]  TTC values pooled over sessions ('all': pooled over mice)
      acc[s]  correct-choice rate pooled over sessions ('all': pooled over mice)
      stay[s] stay probability (4, STAY_CONDS order) pooled over sessions
              ('all': mean over mice)
    """
    fb = stage != '4.8'
    ttc, acc_cnt, stay_cnt = {}, {}, {}
    for subject, _, _, (T, c, ss, tt, r, PR, PL, B) in stage_sessions:
        ttc.setdefault(subject, []).extend(
            trials_to_criterion(c, tt, B, PR, PL, incomplete_fallback=fb))
        k, e = correct_counts(c, tt, B, PR, PL)
        acc_cnt[subject] = acc_cnt.get(subject, np.zeros(2)) + (k[0], e[0])
        ks, ps = stay_counts(c, ss, r, tt, PL)
        stay_cnt[subject] = stay_cnt.get(subject, np.zeros((2, 4))) + (ks[:, 0], ps[:, 0])
    subjects = list(ttc)
    ttc = {s: np.array(v) for s, v in ttc.items()}
    ttc['all'] = np.concatenate([ttc[s] for s in subjects])
    acc = {s: v[0] / v[1] for s, v in acc_cnt.items()}
    tot = sum(acc_cnt.values())
    acc['all'] = tot[0] / tot[1]
    with np.errstate(invalid='ignore', divide='ignore'):
        stay = {s: v[0] / v[1] for s, v in stay_cnt.items()}
    stay['all'] = np.nanmean([stay[s] for s in subjects], axis=0)
    return ttc, acc, stay


# ── Random generating parameters for the recovery analyses (S4 Fig) ──────────
RANGE_STAGES = ['4.6', '4.7', '4.8']


def param_ranges(model, q=(0.025, 0.975)):
    """Sampling ranges from the per-session posterior means, pooled over RANGE_STAGES.

    Returns {name: (lo, hi)}; for hyb_p the weights are given as 'Wtot' (= Wmf + Wmb)
    instead of Wmf / Wmb (the MB share is drawn from U(0, 1)). P is symmetric:
    (-a, a) with a = q[1] quantile of |P|.
    """
    import pandas as pd
    d = pd.concat([pd.read_csv(config.posterior_csv(model, s)) for s in RANGE_STAGES],
                  ignore_index=True)
    out = {}
    for p in PARAM_NAMES[model]:
        x = d[f'{p}_mean']
        if p == 'P':
            a = float(np.abs(x).quantile(q[1]))
            out[p] = (-a, a)
        elif model == 'hyb_p' and p in ('Wmf', 'Wmb'):
            continue
        else:
            out[p] = (float(x.quantile(q[0])), float(x.quantile(q[1])))
    if model == 'hyb_p':
        W = d['Wmf_mean'] + d['Wmb_mean']
        out['Wtot'] = (float(W.quantile(q[0])), float(W.quantile(q[1])))
    return out


COMMON_MODELS = ('mf_p', 'mb_p', 'hyb_p')


def common_ranges(model):
    """The same sampling ranges for every model.

    Each parameter's range is the union of the per-model ranges (param_ranges) over
    COMMON_MODELS; the value weight of mf_p / mb_p and the total weight Wtot of hyb_p
    share one range (union of Wmf in mf_p and Wmb in mb_p).
    """
    per = {m: param_ranges(m) for m in COMMON_MODELS}

    def union(keys):
        lo = [per[m][k][0] for m in COMMON_MODELS for k in keys if k in per[m]]
        hi = [per[m][k][1] for m in COMMON_MODELS for k in keys if k in per[m]]
        return (min(lo), max(hi))
    W = (min(per['mf_p']['Wmf'][0], per['mb_p']['Wmb'][0]),
         max(per['mf_p']['Wmf'][1], per['mb_p']['Wmb'][1]))
    out = {}
    for p in PARAM_NAMES[model]:
        if p in ('Wmf', 'Wmb'):
            if model != 'hyb_p':
                out[p] = W
        else:
            out[p] = union([p])
    if model == 'hyb_p':
        out['Wtot'] = W
    return out


def sample_params(model, ranges, n, rng):
    """n independent parameter sets: rates and P uniform, weights log-uniform;
    hyb_p: Wtot log-uniform, wmb ~ U(0, 1), Wmb = wmb Wtot, Wmf = (1 - wmb) Wtot.
    Returns {name: array (n,)} with exactly PARAM_NAMES[model] as keys."""
    out = {}
    for p, (lo, hi) in ranges.items():
        if p in ('Wmf', 'Wmb', 'Wtot'):
            if not 0 < lo < hi:
                raise ValueError(f'{model}: log-uniform weight {p} needs 0 < lo < hi, got ({lo}, {hi})')
            out[p] = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        else:
            out[p] = rng.uniform(lo, hi, n)
    if model == 'hyb_p':
        wmb = rng.uniform(0.0, 1.0, n)
        W = out.pop('Wtot')
        out['Wmb'] = wmb * W
        out['Wmf'] = (1.0 - wmb) * W
    return {p: out[p] for p in PARAM_NAMES[model]}
