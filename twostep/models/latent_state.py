"""
Latent-state family of RL models for the two-step task.

The agent tracks p_1: the Bayesian probability that the world is in state 1,
updated via Bayes' rule on each (second_state, reward) observation plus a
fixed block-reversal hazard rate p_r.  Action values are computed from the
state-value estimate and the known transition probabilities (softmax choice).

Variants  (matching notebook naming convention)
--------
ls_asym        : Latent State Assymetry          — p_r, i_temp
ls_asym_p      : Latent State Assymetry + P      — p_r, i_temp, P
ls_asym_pmulti : Latent State Assymetry + P multi — p_r, i_temp, P, alpha_c
ls             : Binary latent state (Akam 2015) — p_r, eps (ε-greedy)
ls_p           : ls + perseveration               — p_r, eps, P
                 (logit p(left) = logit p_ls(left) + P*prev_c; P = 0 gives ls)

In the paper, ls_asym* is "Asymmetric inference" and ls* is "Binary latent state".
"""
import numpy as np
from . import Model, register

# ---------------------------------------------------------------------------
# Shared reward-likelihood matrices (fixed task structure)
#   p_o_1[state, outcome]  state 0-indexed, outcome: 0=unrewarded, 1=rewarded
# ---------------------------------------------------------------------------
_REW_GOOD = 0.4
_REW_BAD  = 0.1
_NON_REW  = 0.5

_P_O_1 = np.array([[_NON_REW, _REW_BAD ],   # state=0 (up),   out=0/1
                    [_NON_REW, _REW_GOOD]])   # state=1 (down), out=0/1

_P_O_0 = np.array([[_NON_REW, _REW_GOOD],
                    [_NON_REW, _REW_BAD ]])


# ---------------------------------------------------------------------------
# Shared Bayesian state-update step
# ---------------------------------------------------------------------------
def _bayes_update(p1_t, s_int, o_int, p_r):
    p1 = (_P_O_1[s_int, o_int] * p1_t /
          (_P_O_1[s_int, o_int] * p1_t + _P_O_0[s_int, o_int] * (1.0 - p1_t)))
    return (1.0 - p_r) * p1 + p_r * (1.0 - p1)


# ---------------------------------------------------------------------------
# Python log-likelihood functions
# ---------------------------------------------------------------------------

def _ll_ls_asym(param, c, ss, tt, r, PR, PL, n_trial):
    """Latent State Assymetry — no perseveration (ls_asym)."""
    eps    = 1e-16
    p_r    = param['p_r']
    i_temp = param['i_temp']

    c  = c[:n_trial].astype(int)
    ss = ss[:n_trial].astype(int)
    tt = tt[:n_trial].astype(int)
    r  = r[:n_trial].astype(int)
    n_fc = int(np.sum(tt == 1))

    Q  = np.zeros((2, n_trial))
    p1 = np.zeros(n_trial)
    p1[0] = 0.5

    ll = 0.0
    for t in range(n_trial):
        a_prob = 1.0 / (1.0 + np.exp(-(Q[0, t] - Q[1, t])))
        if tt[t] == 1:
            ll += np.log(a_prob + eps) if (c[t] - 1) == 0 else np.log(1.0 - a_prob + eps)

        if t < n_trial - 1:
            s_int = int(ss[t]) - 1
            o_int = int(r[t])

            p1[t + 1] = _bayes_update(p1[t], s_int, o_int, p_r)

            V1 = 0.8 * p1[t + 1] + 0.2 * (1.0 - p1[t + 1])
            V0 = 1.0 - V1

            Q[0, t + 1] = i_temp * (PL[0] * V0 + PL[1] * V1)
            Q[1, t + 1] = i_temp * (PR[0] * V0 + PR[1] * V1)

    return ll, n_fc


def _ll_ls_asym_p(param, c, ss, tt, r, PR, PL, n_trial):
    """Latent State Assymetry + P — single perseveration (ls_asym_p)."""
    eps    = 1e-16
    p_r    = param['p_r']
    i_temp = param['i_temp']
    P      = param['P']

    c  = c[:n_trial].astype(int)
    ss = ss[:n_trial].astype(int)
    tt = tt[:n_trial].astype(int)
    r  = r[:n_trial].astype(int)
    n_fc = int(np.sum(tt == 1))

    Q  = np.zeros((2, n_trial))
    p1 = np.zeros(n_trial)
    p1[0] = 0.5

    ll = 0.0
    for t in range(n_trial):
        a_prob = 1.0 / (1.0 + np.exp(-(Q[0, t] - Q[1, t])))
        if tt[t] == 1:
            ll += np.log(a_prob + eps) if (c[t] - 1) == 0 else np.log(1.0 - a_prob + eps)

        if t < n_trial - 1:
            s_int  = int(ss[t]) - 1
            o_int  = int(r[t])
            prev_c = 0.5 if c[t] == 1 else -0.5

            p1[t + 1] = _bayes_update(p1[t], s_int, o_int, p_r)

            V1 = 0.8 * p1[t + 1] + 0.2 * (1.0 - p1[t + 1])
            V0 = 1.0 - V1

            Q[0, t + 1] = i_temp * (PL[0] * V0 + PL[1] * V1) + P * prev_c
            Q[1, t + 1] = i_temp * (PR[0] * V0 + PR[1] * V1)

    return ll, n_fc


def _ll_ls_asym_pmulti(param, c, ss, tt, r, PR, PL, n_trial):
    """Latent State Assymetry + P multi — EMA perseveration (ls_asym_pmulti)."""
    eps     = 1e-16
    p_r     = param['p_r']
    i_temp  = param['i_temp']
    P       = param['P']
    alpha_c = param['alpha_c']

    c  = c[:n_trial].astype(int)
    ss = ss[:n_trial].astype(int)
    tt = tt[:n_trial].astype(int)
    r  = r[:n_trial].astype(int)
    n_fc = int(np.sum(tt == 1))

    Q  = np.zeros((2, n_trial))
    p1 = np.zeros(n_trial)
    p1[0] = 0.5
    ema_c = 0.5

    ll = 0.0
    for t in range(n_trial):
        a_prob = 1.0 / (1.0 + np.exp(-(Q[0, t] - Q[1, t])))
        if tt[t] == 1:
            ll += np.log(a_prob + eps) if (c[t] - 1) == 0 else np.log(1.0 - a_prob + eps)

        if t < n_trial - 1:
            s_int = int(ss[t]) - 1
            o_int = int(r[t])

            ema_c = ((1.0 - alpha_c) * ema_c + alpha_c * 0.5  if c[t] == 1 else
                     (1.0 - alpha_c) * ema_c + alpha_c * (-0.5))

            p1[t + 1] = _bayes_update(p1[t], s_int, o_int, p_r)

            V1 = 0.8 * p1[t + 1] + 0.2 * (1.0 - p1[t + 1])
            V0 = 1.0 - V1

            Q[0, t + 1] = i_temp * (PL[0] * V0 + PL[1] * V1) + P * ema_c
            Q[1, t + 1] = i_temp * (PR[0] * V0 + PR[1] * V1)

    return ll, n_fc


def _ll_ls(param, c, ss, tt, r, PR, PL, n_trial):
    """Latent State (Akam 2015, reduced task) — rewritten 2026-04-17,
    smoothed 2026-04-18 for gradient-based MAP fitting.

    Agent maintains posterior p1 = P(world state = S1) where:
      - S1: reward probs (Pgood=0.8, Pbad=0.2) at second states (ss=1, ss=2)
      - S2: reward probs (Pbad, Pgood) — swapped
    Bayesian update uses reward probabilities (NOT transition probs).
    Volatility update: p1 ← (1-p_r)*p1 + p_r*(1-p1).

    Choice rule (smoothed ε-greedy, marginalised over latent state):
      p_agree = P(chosen action is best in the true state)
              = p1[t]       if c == best_a_S1
              = 1 - p1[t]   if c == best_a_S2
      p_c    = p_agree * (1 - eps) + (1 - p_agree) * eps.
    Equivalent to drawing the latent state from its posterior and then
    acting ε-greedily in the sampled state (probability-matching). Smooth
    in p_r, unlike the hard-MAP rule `1{p_1 > 0.5}`.

    Parameters: p_r (ω, reversal prob), eps (ε for ε-greedy).
    """
    log_eps = 1e-16
    p_r = param['p_r']
    e   = param['eps'] if 'eps' in param else param['beta']  # accept old name

    PGOOD, PBAD = 0.8, 0.2

    c  = c[:n_trial].astype(int)
    ss = ss[:n_trial].astype(int)
    tt = tt[:n_trial].astype(int)
    r  = r[:n_trial].astype(int)
    n_freechoice = int(np.sum(tt == 1))

    # Best action in each state: action maximising P(reach good ss | action)
    # In S1, ss=1 is good → best action maximises P(ss=1 | a) = PL[0] vs PR[0]
    best_a_S1 = 1 if PL[0] > PR[0] else 2
    best_a_S2 = 3 - best_a_S1

    p1 = np.zeros(n_trial)
    p1[0] = 0.5

    log_likelihood = 0.0
    for t in range(n_trial):
        if tt[t] == 1:
            p_agree = p1[t] if (c[t] == best_a_S1) else (1.0 - p1[t])
            p_c = p_agree * (1.0 - e) + (1.0 - p_agree) * e
            log_likelihood += np.log(p_c + log_eps)

        if t < n_trial - 1:
            # Bayesian update using reward-probability likelihood
            if   ss[t] == 1 and r[t] == 1: lik_S1, lik_S2 = PGOOD, PBAD
            elif ss[t] == 2 and r[t] == 1: lik_S1, lik_S2 = PBAD,  PGOOD
            elif ss[t] == 1 and r[t] == 0: lik_S1, lik_S2 = 1-PGOOD, 1-PBAD
            else:                          lik_S1, lik_S2 = 1-PBAD,  1-PGOOD

            post = lik_S1 * p1[t] / (lik_S1 * p1[t] + lik_S2 * (1.0 - p1[t]))
            p1[t+1] = (1.0 - p_r) * post + p_r * (1.0 - post)

    return log_likelihood, n_freechoice


def _ll_ls_p(param, c, ss, tt, r, PR, PL, n_trial):
    """Latent State (Akam 2015) + single perseveration — rewritten 2026-11-09.

    Belief update identical to `_ll_ls` (Bayes on reward probabilities
    Pgood=0.8 / Pbad=0.2, then volatility mixing with p_r). Choice starts from
    the smoothed ε-greedy probability of `_ll_ls`, and perseveration is added
    in logit space:
        p_left = inv_logit( logit(p_left_ls) + P*prev_c )
    prev_c = +0.5 if the previous trial's choice was left, -0.5 if right,
    0 on the first trial (same convention as mf_p / mb_p / ls_softmax_p).
    With P = 0 this reduces exactly to `ls`.

    Parameters: p_r (ω, reversal prob), eps (ε for ε-greedy), P.
    """
    log_eps = 1e-16
    clip    = 1e-9
    p_r = param['p_r']
    e   = param['eps']
    P   = param['P']

    PGOOD, PBAD = 0.8, 0.2

    c  = c[:n_trial].astype(int)
    ss = ss[:n_trial].astype(int)
    tt = tt[:n_trial].astype(int)
    r  = r[:n_trial].astype(int)
    n_freechoice = int(np.sum(tt == 1))

    best_a_S1 = 1 if PL[0] > PR[0] else 2

    p1 = 0.5
    prev_c = 0.0

    log_likelihood = 0.0
    for t in range(n_trial):
        if tt[t] == 1:
            # P(left) under the ε-greedy rule of `ls`
            p_agree_left = p1 if best_a_S1 == 1 else (1.0 - p1)
            p_left_ls = p_agree_left * (1.0 - e) + (1.0 - p_agree_left) * e
            p_left_ls = min(max(p_left_ls, clip), 1.0 - clip)
            logit_left = np.log(p_left_ls) - np.log1p(-p_left_ls) + P * prev_c
            p_left = 1.0 / (1.0 + np.exp(-logit_left))
            p_c = p_left if c[t] == 1 else 1.0 - p_left
            log_likelihood += np.log(p_c + log_eps)

        if t < n_trial - 1:
            if   ss[t] == 1 and r[t] == 1: lik_S1, lik_S2 = PGOOD, PBAD
            elif ss[t] == 2 and r[t] == 1: lik_S1, lik_S2 = PBAD,  PGOOD
            elif ss[t] == 1 and r[t] == 0: lik_S1, lik_S2 = 1-PGOOD, 1-PBAD
            else:                          lik_S1, lik_S2 = 1-PBAD,  1-PGOOD

            post = lik_S1 * p1 / (lik_S1 * p1 + lik_S2 * (1.0 - p1))
            p1 = (1.0 - p_r) * post + p_r * (1.0 - post)
            prev_c = 0.5 if c[t] == 1 else -0.5

    return log_likelihood, n_freechoice


# ---------------------------------------------------------------------------
# Stan code
# ---------------------------------------------------------------------------

_STAN_ASYM = """
data {
  int<lower=1> S;
  int<lower=1> T_max;
  int T[S];
  real PR[2,S];
  real PL[2,S];
  int<lower=0,upper=2> c[S, T_max];
  int<lower=0,upper=2> ss[S, T_max];
  int<lower=0,upper=2> tt[S, T_max];
  int r[S, T_max];
}
parameters {
  real<lower=0, upper=1> p_r;
  real<lower=0> i_temp;
}
model {
  p_r    ~ beta(1.2, 1.2);
  i_temp ~ gamma(2, 0.4);

  for (i in 1:S) {
    matrix[2, T[i]] V;
    matrix[2, T[i]] Qmb;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T[i]];
    int  s_int;
    int  o_int;
    real V1;

    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;

    V[1,1] = 0.5; V[2,1] = 0.5;
    Qmb[1,1] = 0.5; Qmb[2,1] = 0.5;
    p_1[1] = 0.5;

    for (t in 1:T[i]) {
      if (tt[i,t] == 1) {
        target += log(1.0 / (1.0 + exp(-(Qmb[c[i,t],t] - Qmb[3-c[i,t],t]))));
      }
      if (t < T[i]) {
        s_int = ss[i,t];
        o_int = r[i,t] + 1;

        p_1[t+1] = p_o_1[s_int,o_int] * p_1[t] /
                   (p_o_1[s_int,o_int] * p_1[t] + p_o_0[s_int,o_int] * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * p_1[t+1] + p_r * (1 - p_1[t+1]);

        V1 = 0.8 * p_1[t+1] + 0.2 * (1 - p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;

        Qmb[1,t+1] = i_temp * (PL[1,i]*V[1,t+1] + PL[2,i]*V[2,t+1]);
        Qmb[2,t+1] = i_temp * (PR[1,i]*V[1,t+1] + PR[2,i]*V[2,t+1]);
      }
    }
  }
}
"""

_STAN_ASYM_P = """
data {
  int<lower=1> S;
  int<lower=1> T_max;
  int T[S];
  real PR[2,S];
  real PL[2,S];
  int<lower=0,upper=2> c[S, T_max];
  int<lower=0,upper=2> ss[S, T_max];
  int<lower=0,upper=2> tt[S, T_max];
  int r[S, T_max];
}
parameters {
  real<lower=0, upper=1> p_r;
  real<lower=0> i_temp;
  real P;
}
model {
  p_r    ~ beta(1.2, 1.2);
  i_temp ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);

  for (i in 1:S) {
    matrix[2, T[i]] V;
    matrix[2, T[i]] Qmb;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T[i]];
    int  s_int;
    int  o_int;
    real V1;
    real prev_c;

    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;

    V[1,1] = 0.5; V[2,1] = 0.5;
    Qmb[1,1] = 0.5; Qmb[2,1] = 0.5;
    p_1[1] = 0.5;

    for (t in 1:T[i]) {
      if (tt[i,t] == 1) {
        target += log(1.0 / (1.0 + exp(-(Qmb[c[i,t],t] - Qmb[3-c[i,t],t]))));
      }
      if (t < T[i]) {
        s_int  = ss[i,t];
        o_int  = r[i,t] + 1;
        prev_c = (c[i,t] == 1) ? 0.5 : -0.5;

        p_1[t+1] = p_o_1[s_int,o_int] * p_1[t] /
                   (p_o_1[s_int,o_int] * p_1[t] + p_o_0[s_int,o_int] * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * p_1[t+1] + p_r * (1 - p_1[t+1]);

        V1 = 0.8 * p_1[t+1] + 0.2 * (1 - p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;

        Qmb[1,t+1] = i_temp * (PL[1,i]*V[1,t+1] + PL[2,i]*V[2,t+1]) + P * prev_c;
        Qmb[2,t+1] = i_temp * (PR[1,i]*V[1,t+1] + PR[2,i]*V[2,t+1]);
      }
    }
  }
}
"""

_STAN_ASYM_PMULTI = """
data {
  int<lower=1> S;
  int<lower=1> T_max;
  int T[S];
  real PR[2,S];
  real PL[2,S];
  int<lower=0,upper=2> c[S, T_max];
  int<lower=0,upper=2> ss[S, T_max];
  int<lower=0,upper=2> tt[S, T_max];
  int r[S, T_max];
}
parameters {
  real<lower=0, upper=1> p_r;
  real<lower=0> i_temp;
  real P;
  real<lower=0, upper=1> alpha_c;
}
model {
  p_r     ~ beta(1.2, 1.2);
  i_temp  ~ gamma(2, 0.4);
  P       ~ student_t(4, 0, 2.5);
  alpha_c ~ beta(2, 2);

  for (i in 1:S) {
    matrix[2, T[i]] V;
    matrix[2, T[i]] Qmb;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T[i]];
    int  s_int;
    int  o_int;
    real V1;
    real ema_c;

    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;

    V[1,1] = 0.5; V[2,1] = 0.5;
    Qmb[1,1] = 0.5; Qmb[2,1] = 0.5;
    p_1[1] = 0.5;

    ema_c = 0.5;
    for (t in 1:T[i]) {
      if (tt[i,t] == 1) {
        target += log(1.0 / (1.0 + exp(-(Qmb[c[i,t],t] - Qmb[3-c[i,t],t]))));
      }
      if (t < T[i]) {
        s_int = ss[i,t];
        o_int = r[i,t] + 1;

        if (c[i,t] == 1) {
          ema_c = (1 - alpha_c) * ema_c + alpha_c * 0.5;
        } else if (c[i,t] == 2) {
          ema_c = (1 - alpha_c) * ema_c + alpha_c * (-0.5);
        }

        p_1[t+1] = p_o_1[s_int,o_int] * p_1[t] /
                   (p_o_1[s_int,o_int] * p_1[t] + p_o_0[s_int,o_int] * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * p_1[t+1] + p_r * (1 - p_1[t+1]);

        V1 = 0.8 * p_1[t+1] + 0.2 * (1 - p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;

        Qmb[1,t+1] = i_temp * (PL[1,i]*V[1,t+1] + PL[2,i]*V[2,t+1]) + P * ema_c;
        Qmb[2,t+1] = i_temp * (PR[1,i]*V[1,t+1] + PR[2,i]*V[2,t+1]);
      }
    }
  }
}
"""

_STAN_LS = """
data {
  int<lower=1> S;
  int<lower=1> T_max;
  int T[S];
  real PR[2,S];
  real PL[2,S];
  int<lower=0,upper=2> c[S, T_max];
  int<lower=0,upper=2> ss[S, T_max];
  int<lower=0,upper=2> tt[S, T_max];
  real r[S, T_max];
}
transformed data {
  real PGOOD = 0.8;
  real PBAD  = 0.2;
  int best_a_S1[S];  // best action in S1 (max P(ss=1|a))
  int best_a_S2[S];  // best action in S2 (= 3 - best_a_S1)
  for (i in 1:S) {
    if (PL[1,i] > PR[1,i]) { best_a_S1[i] = 1; best_a_S2[i] = 2; }
    else                   { best_a_S1[i] = 2; best_a_S2[i] = 1; }
  }
}
parameters {
  real<lower=0, upper=1>   p_r;  // block reversal probability (ω)
  real<lower=0, upper=0.5> eps;  // ε for ε-greedy
}
model {
  p_r ~ beta(2, 2);
  eps ~ beta(1.2, 1.2);

  for (i in 1:S) {
    real p_1[T[i]];
    real lik_S1;
    real lik_S2;
    real post;
    real p_c;
    real p_agree;

    p_1[1] = 0.5;

    for (t in 1:T[i]) {
      if (tt[i,t] == 1) {
        if (c[i,t] == best_a_S1[i]) p_agree = p_1[t];
        else                        p_agree = 1 - p_1[t];
        p_c = p_agree * (1 - eps) + (1 - p_agree) * eps;
        target += log(p_c + 1e-16);
      }
      if (t < T[i]) {
        if      (ss[i,t]==1 && r[i,t]==1) { lik_S1 = PGOOD;   lik_S2 = PBAD;   }
        else if (ss[i,t]==2 && r[i,t]==1) { lik_S1 = PBAD;    lik_S2 = PGOOD;  }
        else if (ss[i,t]==1 && r[i,t]==0) { lik_S1 = 1-PGOOD; lik_S2 = 1-PBAD; }
        else                              { lik_S1 = 1-PBAD;  lik_S2 = 1-PGOOD;}
        post = lik_S1 * p_1[t] / (lik_S1 * p_1[t] + lik_S2 * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * post + p_r * (1 - post);
      }
    }
  }
}
"""


# ls + single perseveration: epsilon-greedy P(left) from _STAN_LS, then
# logit(left) += P*prev_c. P = 0 reduces exactly to ls.
_STAN_LS_P = """
data {
  int<lower=1> S;
  int<lower=1> T_max;
  int T[S];
  real PR[2,S];
  real PL[2,S];
  int<lower=0,upper=2> c[S, T_max];
  int<lower=0,upper=2> ss[S, T_max];
  int<lower=0,upper=2> tt[S, T_max];
  real r[S, T_max];
}
transformed data {
  real PGOOD = 0.8;
  real PBAD  = 0.2;
  real CLIP  = 1e-9;
  int best_a_S1[S];  // best action in S1 (max P(ss=1|a))
  for (i in 1:S) {
    if (PL[1,i] > PR[1,i]) best_a_S1[i] = 1;
    else                   best_a_S1[i] = 2;
  }
}
parameters {
  real<lower=0, upper=1>   p_r;  // block reversal probability (ω)
  real<lower=0, upper=0.5> eps;  // ε for ε-greedy
  real                     P;    // perseveration
}
model {
  p_r ~ beta(2, 2);
  eps ~ beta(1.2, 1.2);
  P   ~ student_t(4, 0, 2.5);

  for (i in 1:S) {
    real p_1;
    real lik_S1;
    real lik_S2;
    real post;
    real p_agree_left;
    real p_left_ls;
    real eta;
    real prev_c;

    p_1 = 0.5;
    prev_c = 0.0;

    for (t in 1:T[i]) {
      if (tt[i,t] == 1) {
        if (best_a_S1[i] == 1) p_agree_left = p_1;
        else                   p_agree_left = 1 - p_1;
        p_left_ls = p_agree_left * (1 - eps) + (1 - p_agree_left) * eps;
        p_left_ls = fmin(fmax(p_left_ls, CLIP), 1 - CLIP);
        eta = logit(p_left_ls) + P * prev_c;
        if (c[i,t] == 1) target += log_inv_logit( eta);
        else             target += log_inv_logit(-eta);
      }
      if (t < T[i]) {
        if      (ss[i,t]==1 && r[i,t]==1) { lik_S1 = PGOOD;   lik_S2 = PBAD;   }
        else if (ss[i,t]==2 && r[i,t]==1) { lik_S1 = PBAD;    lik_S2 = PGOOD;  }
        else if (ss[i,t]==1 && r[i,t]==0) { lik_S1 = 1-PGOOD; lik_S2 = 1-PBAD; }
        else                              { lik_S1 = 1-PBAD;  lik_S2 = 1-PGOOD;}
        post = lik_S1 * p_1 / (lik_S1 * p_1 + lik_S2 * (1 - p_1));
        p_1 = (1 - p_r) * post + p_r * (1 - post);
        prev_c = (c[i,t] == 1) ? 0.5 : -0.5;
      }
    }
  }
}
"""


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

register(Model(
    name           = 'ls_asym',
    family         = 'Latent State',
    description    = 'Latent State Assymetry (no perseveration)',
    stan_code      = _STAN_ASYM,
    log_likelihood = _ll_ls_asym,
    param_names    = ['p_r', 'i_temp'],
    r_is_int       = True,
))

register(Model(
    name           = 'ls_asym_p',
    family         = 'Latent State',
    description    = 'Latent State Assymetry + P (single perseveration)',
    stan_code      = _STAN_ASYM_P,
    log_likelihood = _ll_ls_asym_p,
    param_names    = ['p_r', 'i_temp', 'P'],
    r_is_int       = True,
))

register(Model(
    name           = 'ls_asym_pmulti',
    family         = 'Latent State',
    description    = 'Latent State Assymetry + P multi (EMA perseveration)',
    stan_code      = _STAN_ASYM_PMULTI,
    log_likelihood = _ll_ls_asym_pmulti,
    param_names    = ['p_r', 'i_temp', 'P', 'alpha_c'],
    r_is_int       = True,
))


register(Model(
    name           = 'ls',
    family         = 'Latent State',
    description    = 'Latent State (Akam 2015, reduced task) — Bayes + posterior-weighted ε-greedy',
    stan_code      = _STAN_LS,
    log_likelihood = _ll_ls,
    param_names    = ['p_r', 'eps'],
    r_is_int       = False,
))


register(Model(
    name           = 'ls_p',
    family         = 'Latent State',
    description    = 'Latent State (Akam 2015, ε-greedy) + perseveration (logit-space)',
    stan_code      = _STAN_LS_P,
    log_likelihood = _ll_ls_p,
    param_names    = ['p_r', 'eps', 'P'],
    r_is_int       = False,
))

