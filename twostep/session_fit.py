"""Per-session Bayesian fits: WBIC (S2 Table) and the ordinary posterior (beta = 1).

Each model is fitted to one session at a time.

WBIC: the posterior is tempered with beta = 1 / log(T) (T = trials in the session)
and WBIC = -E_beta[log p(y | theta)] (Watanabe 2013), the log-likelihood summing over
free-choice trials. The paper reports WBIC / n_free per session, averaged per mouse.

Posterior (beta = 1): the same Stan code with beta fixed to 1, sampled with NUTS.
Its per-session posterior means are the simulation parameters (Fig. 4, Fig. 5),
the parameter tables (S3-S5 Tables), the session-wise hybrid weights (S2 Fig) and
the recovery fits (S4 Fig).

Models (key: parameters)
  mf_p      : alpha, forget, lambda, Wmf, P
  mb_p      : alpha, forget, Wmb, P
  hyb_p     : alpha, forget, lambda, Wmf, Wmb, P
  p_only    : P
  rac_p     : alpha, tmp, P                 (reward as cue)
  ls        : p_r, eps                      (binary latent state)
  ls_asym_p : p_r, i_temp, P                (asymmetric inference)
  hyb_inf   : alpha, forget, lambda, Wmf, Winf, P, p_r

Usage
    from twostep.session_fit import WBIC_MODELS, compile_wbic_models, fit_wbic_session
    T, c, ss, tt, r, PR, PL = twostep.io.session_arrays(trials)
    sm = compile_wbic_models(['mf_p'])['mf_p']
    result = fit_wbic_session(sm, WBIC_MODELS['mf_p'], T, c, ss, tt, r, PR, PL)
"""
from collections import namedtuple
import numpy as np

WBICModel = namedtuple('WBICModel', ['stan_code', 'param_names', 'r_is_int'])


# ============================================================================
# Per-session WBIC Stan codes
# Each model block is duplicated in generated quantities to compute log_lik.
# Differences from the multi-session registry Stan codes:
#   - Single-session data block (T, c[T], ss[T], tt[T], r[T], PR[2], PL[2])
#   - transformed data: watanabe_beta = 1.0 / log(T)
#   - target += watanabe_beta * log(p_t)   (tempered likelihood in model block)
#   - generated quantities: log_lik = sum(log p_t)  (untempered; WBIC = -mean(log_lik))
# ============================================================================

# ----------------------------------------------------------------------------
# 1. mf_p  —  Model-free + single perseveration
# ----------------------------------------------------------------------------
_STAN_WBIC_MF_P = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  real r[T];
}
transformed data {
  real<lower=0, upper=1> watanabe_beta; // WBIC parameter
  watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0, upper=1> forget;
  real<lower=0, upper=1> lambda;
  real<lower=0> Wmf;
  real P;
}
model {
  alpha  ~ beta(1.2, 1.2);
  forget ~ beta(1.2, 1.2);
  lambda ~ beta(1.2, 1.2);
  Wmf    ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);
  {
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    real prev_c = 0.0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t]   + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        V[ss[t],    t+1] = (1-alpha)*V[ss[t],t]    + alpha*r[t];
        V[3-ss[t],  t+1] = (1-forget)*V[3-ss[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qnet[1, t+1] = Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmf*Qmf[2,t+1];
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    real prev_c = 0.0;
    real ll = 0.0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t]   + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        V[ss[t],    t+1] = (1-alpha)*V[ss[t],t]    + alpha*r[t];
        V[3-ss[t],  t+1] = (1-forget)*V[3-ss[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qnet[1, t+1] = Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmf*Qmf[2,t+1];
      }
    }
    log_lik = ll;
  }
}
"""

# ----------------------------------------------------------------------------
# 2. rac_p  —  Reward-as-cue + single perseveration
# ----------------------------------------------------------------------------
_STAN_WBIC_RAC_P = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  int r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0> tmp;
  real P;
}
model {
  alpha ~ beta(1.2, 1.2);
  tmp   ~ gamma(2, 0.4);
  P     ~ student_t(4, 0, 2.5);
  {
    vector[2] Q;
    real Q_td[2, 2, 2];
    real prev_c = 0.0;
    int  ps;
    int  po;
    int  c_int;
    Q[1] = 0.5; Q[2] = 0.5;
    for (a in 1:2) for (s in 1:2) for (o in 1:2) Q_td[a,s,o] = 0.5;
    ps = 1; po = 1;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Q[c[t]] - Q[3-c[t]]))));
      if (t < T) {
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        c_int  = c[t];
        Q_td[c_int, ps, po] = (1.0 - alpha) * Q_td[c_int, ps, po] + alpha * r[t];
        ps = ss[t];
        po = r[t] + 1;
        Q[1] = tmp * Q_td[1, ps, po] + P * prev_c;   // P outside tmp (as MF/MB)
        Q[2] = tmp * Q_td[2, ps, po];
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    vector[2] Q;
    real Q_td[2, 2, 2];
    real prev_c = 0.0;
    int  ps;
    int  po;
    int  c_int;
    real ll = 0.0;
    Q[1] = 0.5; Q[2] = 0.5;
    for (a in 1:2) for (s in 1:2) for (o in 1:2) Q_td[a,s,o] = 0.5;
    ps = 1; po = 1;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Q[c[t]] - Q[3-c[t]]))));
      if (t < T) {
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        c_int  = c[t];
        Q_td[c_int, ps, po] = (1.0 - alpha) * Q_td[c_int, ps, po] + alpha * r[t];
        ps = ss[t];
        po = r[t] + 1;
        Q[1] = tmp * Q_td[1, ps, po] + P * prev_c;   // P outside tmp (as MF/MB)
        Q[2] = tmp * Q_td[2, ps, po];
      }
    }
    log_lik = ll;
  }
}
"""


# ----------------------------------------------------------------------------
# 3. hyb_p  —  Hybrid (MF + MB) + single perseveration
# ----------------------------------------------------------------------------
_STAN_WBIC_HYB_P = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  real r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0, upper=1> forget;
  real<lower=0, upper=1> lambda;
  real<lower=0> Wmf;
  real<lower=0> Wmb;
  real P;
}
model {
  alpha  ~ beta(1.2, 1.2);
  forget ~ beta(1.2, 1.2);
  lambda ~ beta(1.2, 1.2);
  Wmf    ~ gamma(2, 0.4);
  Wmb    ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);
  {
    matrix[2,T] Qmb;
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    real prev_c = 0.0;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t]   + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        V[ss[t],    t+1] = (1-alpha)*V[ss[t],t]    + alpha*r[t];
        V[3-ss[t],  t+1] = (1-forget)*V[3-ss[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qmb[1, t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2, t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        Qnet[1, t+1] = Wmb*Qmb[1,t+1] + Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmb*Qmb[2,t+1] + Wmf*Qmf[2,t+1];
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] Qmb;
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    real prev_c = 0.0;
    real ll = 0.0;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t]   + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        V[ss[t],    t+1] = (1-alpha)*V[ss[t],t]    + alpha*r[t];
        V[3-ss[t],  t+1] = (1-forget)*V[3-ss[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qmb[1, t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2, t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        Qnet[1, t+1] = Wmb*Qmb[1,t+1] + Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmb*Qmb[2,t+1] + Wmf*Qmf[2,t+1];
      }
    }
    log_lik = ll;
  }
}
"""

# ----------------------------------------------------------------------------
# 4. mb_p  —  Model-based + single perseveration
# ----------------------------------------------------------------------------
_STAN_WBIC_MB_P = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  real r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0, upper=1> forget;
  real<lower=0> Wmb;
  real P;
}
model {
  alpha  ~ beta(1.2, 1.2);
  forget ~ beta(1.2, 1.2);
  Wmb    ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);
  {
    matrix[2,T] V;
    matrix[2,T] Qmb;
    matrix[2,T] Qnet;
    real prev_c = 0.0;
    V[1,1]    = 0; V[2,1]    = 0;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        V[ss[t],   t+1] = (1-alpha)*V[ss[t],t]   + alpha*r[t];
        V[3-ss[t], t+1] = (1-forget)*V[3-ss[t],t];
        Qmb[1, t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2, t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qnet[1, t+1] = Wmb*Qmb[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmb*Qmb[2,t+1];
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] V;
    matrix[2,T] Qmb;
    matrix[2,T] Qnet;
    real prev_c = 0.0;
    real ll = 0.0;
    V[1,1]    = 0; V[2,1]    = 0;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        V[ss[t],   t+1] = (1-alpha)*V[ss[t],t]   + alpha*r[t];
        V[3-ss[t], t+1] = (1-forget)*V[3-ss[t],t];
        Qmb[1, t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2, t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        Qnet[1, t+1] = Wmb*Qmb[1,t+1] + P*prev_c;
        Qnet[2, t+1] = Wmb*Qmb[2,t+1];
      }
    }
    log_lik = ll;
  }
}
"""

# ----------------------------------------------------------------------------
# 5. ls  —  Latent State (Akam 2015)
# Akam 2015 (reduced task) — rewritten 2026-04-17, smoothed 2026-04-18.
# Bayesian inference on (ss, r) using reward probabilities Pgood=0.8, Pbad=0.2.
# Choice rule: posterior-weighted ε-greedy (probability-matching over latent
# state) — p_agree = p_1 if c == best_a_S1 else (1 - p_1), then
# p_c = p_agree*(1-eps) + (1-p_agree)*eps. Matches latent_state._STAN_LS.
_STAN_WBIC_LS = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  real r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
  real PGOOD = 0.8;
  real PBAD  = 0.2;
  int best_a_S1;  // best action in S1 (max P(ss=1 | a))
  int best_a_S2;
  if (PL[1] > PR[1]) { best_a_S1 = 1; best_a_S2 = 2; }
  else               { best_a_S1 = 2; best_a_S2 = 1; }
}
parameters {
  real<lower=0, upper=1>   p_r;  // block reversal probability
  real<lower=0, upper=0.5> eps;  // ε for ε-greedy
}
model {
  p_r ~ beta(2, 2);
  eps ~ beta(1.2, 1.2);
  {
    real p_1[T];
    real lik_S1;
    real lik_S2;
    real post;
    real p_c;
    real p_agree;
    p_1[1] = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1) {
        if (c[t] == best_a_S1) p_agree = p_1[t];
        else                   p_agree = 1 - p_1[t];
        p_c = p_agree * (1 - eps) + (1 - p_agree) * eps;
        target += watanabe_beta * log(p_c + 1e-16);
      }
      if (t < T) {
        if      (ss[t]==1 && r[t]==1) { lik_S1 = PGOOD;   lik_S2 = PBAD;   }
        else if (ss[t]==2 && r[t]==1) { lik_S1 = PBAD;    lik_S2 = PGOOD;  }
        else if (ss[t]==1 && r[t]==0) { lik_S1 = 1-PGOOD; lik_S2 = 1-PBAD; }
        else                          { lik_S1 = 1-PBAD;  lik_S2 = 1-PGOOD;}
        post = lik_S1 * p_1[t] / (lik_S1 * p_1[t] + lik_S2 * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * post + p_r * (1 - post);
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    real p_1[T];
    real lik_S1;
    real lik_S2;
    real post;
    real p_c;
    real p_agree;
    real ll = 0.0;
    p_1[1] = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1) {
        if (c[t] == best_a_S1) p_agree = p_1[t];
        else                   p_agree = 1 - p_1[t];
        p_c = p_agree * (1 - eps) + (1 - p_agree) * eps;
        ll += log(p_c + 1e-16);
      }
      if (t < T) {
        if      (ss[t]==1 && r[t]==1) { lik_S1 = PGOOD;   lik_S2 = PBAD;   }
        else if (ss[t]==2 && r[t]==1) { lik_S1 = PBAD;    lik_S2 = PGOOD;  }
        else if (ss[t]==1 && r[t]==0) { lik_S1 = 1-PGOOD; lik_S2 = 1-PBAD; }
        else                          { lik_S1 = 1-PBAD;  lik_S2 = 1-PGOOD;}
        post = lik_S1 * p_1[t] / (lik_S1 * p_1[t] + lik_S2 * (1 - p_1[t]));
        p_1[t+1] = (1 - p_r) * post + p_r * (1 - post);
      }
    }
    log_lik = ll;
  }
}
"""


# ----------------------------------------------------------------------------
# 5. ls_asym_p  —  Latent State Asymmetric + single perseveration
# Note: fixes typo 'fs_int' → 's_int' in the multi-session Stan code.
# ----------------------------------------------------------------------------
_STAN_WBIC_LS_ASYM_P = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  int r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> p_r;
  real<lower=0>          i_temp;
  real                   P;
}
model {
  p_r    ~ beta(1.2, 1.2);
  i_temp ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);
  {
    matrix[2,T] V;
    matrix[2,T] Qmb;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T];
    int  s_int;
    int  o_int;
    real V1;
    real prev_c = 0.0;
    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;
    V[1,1] = 0.5; V[2,1] = 0.5;
    Qmb[1,1] = 0.5; Qmb[2,1] = 0.5;
    p_1[1] = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Qmb[c[t],t] - Qmb[3-c[t],t]))));
      if (t < T) {
        s_int  = ss[t];
        o_int  = r[t] + 1;
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        p_1[t+1] = p_o_1[s_int,o_int] * p_1[t] /
                   (p_o_1[s_int,o_int] * p_1[t] + p_o_0[s_int,o_int] * (1 - p_1[t]));
        p_1[t+1] = (1-p_r)*p_1[t+1] + p_r*(1-p_1[t+1]);
        V1 = 0.8*p_1[t+1] + 0.2*(1-p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;
        Qmb[1,t+1] = i_temp*(PL[1]*V[1,t+1] + PL[2]*V[2,t+1]) + P*prev_c;
        Qmb[2,t+1] = i_temp*(PR[1]*V[1,t+1] + PR[2]*V[2,t+1]);
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] V;
    matrix[2,T] Qmb;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T];
    int  s_int;
    int  o_int;
    real V1;
    real prev_c = 0.0;
    real ll = 0.0;
    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;
    V[1,1] = 0.5; V[2,1] = 0.5;
    Qmb[1,1] = 0.5; Qmb[2,1] = 0.5;
    p_1[1] = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Qmb[c[t],t] - Qmb[3-c[t],t]))));
      if (t < T) {
        s_int  = ss[t];
        o_int  = r[t] + 1;
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        p_1[t+1] = p_o_1[s_int,o_int] * p_1[t] /
                   (p_o_1[s_int,o_int] * p_1[t] + p_o_0[s_int,o_int] * (1 - p_1[t]));
        p_1[t+1] = (1-p_r)*p_1[t+1] + p_r*(1-p_1[t+1]);
        V1 = 0.8*p_1[t+1] + 0.2*(1-p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;
        Qmb[1,t+1] = i_temp*(PL[1]*V[1,t+1] + PL[2]*V[2,t+1]) + P*prev_c;
        Qmb[2,t+1] = i_temp*(PR[1]*V[1,t+1] + PR[2]*V[2,t+1]);
      }
    }
    log_lik = ll;
  }
}
"""

# ----------------------------------------------------------------------------
# 6. hyb_inf  —  Hybrid (Asymmetric Inference + MF) + single perseveration
# Note: uses 'Winf' consistently (matching param_names), fixing the Wmb/Winf
#       naming inconsistency in the original STAN_HYB_INF.
# ----------------------------------------------------------------------------
_STAN_WBIC_HYB_INF = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  int r[T];
}
transformed data {
  real watanabe_beta = 1.0 / log(T);
}
parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0, upper=1> forget;
  real<lower=0, upper=1> lambda;
  real<lower=0>          Wmf;
  real<lower=0>          Winf;
  real<lower=0>          P;
  real<lower=0, upper=1> p_r;
}
model {
  alpha  ~ beta(1.2, 1.2);
  forget ~ beta(1.2, 1.2);
  lambda ~ beta(1.2, 1.2);
  Wmf    ~ gamma(2, 0.4);
  Winf   ~ gamma(2, 0.4);
  P      ~ student_t(4, 0, 2.5);
  p_r    ~ beta(1.2, 1.2);
  {
    matrix[2,T] Qmb;
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T];
    int  s_int;
    int  o_int;
    real V1;
    real prev_c = 0.0;
    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    p_1[1]    = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1)
        target += watanabe_beta * log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t] + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        s_int = ss[t];
        o_int = r[t] + 1;
        p_1[t+1] = p_o_1[s_int,o_int]*p_1[t] /
                   (p_o_1[s_int,o_int]*p_1[t] + p_o_0[s_int,o_int]*(1-p_1[t]));
        p_1[t+1] = (1-p_r)*p_1[t+1] + p_r*(1-p_1[t+1]);
        V1 = 0.8*p_1[t+1] + 0.2*(1-p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;
        Qmb[1,t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2,t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        Qnet[1,t+1] = Winf*Qmb[1,t+1] + Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2,t+1] = Winf*Qmb[2,t+1] + Wmf*Qmf[2,t+1];
      }
    }
  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] Qmb;
    matrix[2,T] Qmf;
    matrix[2,T] Qnet;
    matrix[2,T] V;
    matrix[2,2] p_o_1;
    matrix[2,2] p_o_0;
    real p_1[T];
    int  s_int;
    int  o_int;
    real V1;
    real prev_c = 0.0;
    real ll = 0.0;
    p_o_1[1,1] = 0.5; p_o_1[1,2] = 0.1;
    p_o_1[2,1] = 0.5; p_o_1[2,2] = 0.4;
    p_o_0[1,1] = 0.5; p_o_0[1,2] = 0.4;
    p_o_0[2,1] = 0.5; p_o_0[2,2] = 0.1;
    Qmb[1,1]  = 0; Qmb[2,1]  = 0;
    Qmf[1,1]  = 0; Qmf[2,1]  = 0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
    V[1,1]    = 0; V[2,1]    = 0;
    p_1[1]    = 0.5;
    for (t in 1:T) {
      if (tt[t] == 1)
        ll += log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qmf[c[t],   t+1] = (1-alpha)*Qmf[c[t],t] + alpha*(lambda*r[t] + (1-lambda)*V[ss[t],t]);
        Qmf[3-c[t], t+1] = (1-forget)*Qmf[3-c[t],t];
        prev_c = (c[t] == 1) ? 0.5 : -0.5;
        s_int = ss[t];
        o_int = r[t] + 1;
        p_1[t+1] = p_o_1[s_int,o_int]*p_1[t] /
                   (p_o_1[s_int,o_int]*p_1[t] + p_o_0[s_int,o_int]*(1-p_1[t]));
        p_1[t+1] = (1-p_r)*p_1[t+1] + p_r*(1-p_1[t+1]);
        V1 = 0.8*p_1[t+1] + 0.2*(1-p_1[t+1]);
        V[1,t+1] = 1 - V1;
        V[2,t+1] = V1;
        Qmb[1,t+1] = PL[1]*V[1,t+1] + PL[2]*V[2,t+1];
        Qmb[2,t+1] = PR[1]*V[1,t+1] + PR[2]*V[2,t+1];
        Qnet[1,t+1] = Winf*Qmb[1,t+1] + Wmf*Qmf[1,t+1] + P*prev_c;
        Qnet[2,t+1] = Winf*Qmb[2,t+1] + Wmf*Qmf[2,t+1];
      }
    }
    log_lik = ll;
  }
}
"""


# ----------------------------------------------------------------------------
# p_only  —  perseveration only, no learning (single session; = models.p_only)
#   Qnet[left] = P*prev_c, Qnet[right] = 0, prev_c = ±0.5 (0 on trial 1)
# ----------------------------------------------------------------------------
_P_ONLY_LOOP = """
    for (t in 1:T) {
      if (tt[t] == 1)
        LL_TERM log(1.0 / (1.0 + exp(-(Qnet[c[t],t] - Qnet[3-c[t],t]))));
      if (t < T) {
        Qnet[1, t+1] = P * ((c[t] == 1) ? 0.5 : -0.5);
        Qnet[2, t+1] = 0;
      }
    }
"""
_STAN_WBIC_P_ONLY = """
data {
  int<lower=1> T;
  real PR[2];
  real PL[2];
  int<lower=0,upper=2> c[T];
  int<lower=0,upper=2> ss[T];
  int<lower=0,upper=2> tt[T];
  real r[T];
}
transformed data {
  real<lower=0, upper=1> watanabe_beta; // WBIC parameter
  watanabe_beta = 1.0 / log(T);
}
parameters {
  real P;
}
model {
  P ~ student_t(4, 0, 2.5);
  {
    matrix[2,T] Qnet;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
""" + _P_ONLY_LOOP.replace('LL_TERM', 'target += watanabe_beta *') + """  }
}
generated quantities {
  real log_lik;
  {
    matrix[2,T] Qnet;
    real ll = 0.0;
    Qnet[1,1] = 0; Qnet[2,1] = 0;
""" + _P_ONLY_LOOP.replace('LL_TERM', 'll +=') + """    log_lik = ll;
  }
}
"""


# ============================================================================
# Model registry
# ============================================================================

WBIC_MODELS = {
    'mf_p':      WBICModel(stan_code=_STAN_WBIC_MF_P,      param_names=['alpha', 'forget', 'lambda', 'Wmf', 'P'],                   r_is_int=False),
    'rac_p':     WBICModel(stan_code=_STAN_WBIC_RAC_P,     param_names=['alpha', 'tmp', 'P'],                                        r_is_int=True),
    'hyb_p':     WBICModel(stan_code=_STAN_WBIC_HYB_P,     param_names=['alpha', 'forget', 'lambda', 'Wmf', 'Wmb', 'P'],            r_is_int=False),
    'mb_p':      WBICModel(stan_code=_STAN_WBIC_MB_P,      param_names=['alpha', 'forget', 'Wmb', 'P'],                             r_is_int=False),
    'p_only':    WBICModel(stan_code=_STAN_WBIC_P_ONLY,    param_names=['P'],                                                       r_is_int=False),
    'ls':        WBICModel(stan_code=_STAN_WBIC_LS,        param_names=['p_r', 'eps'],                                              r_is_int=False),
    'ls_asym_p': WBICModel(stan_code=_STAN_WBIC_LS_ASYM_P, param_names=['p_r', 'i_temp', 'P'],                                      r_is_int=True),
    'hyb_inf':   WBICModel(stan_code=_STAN_WBIC_HYB_INF,   param_names=['alpha', 'forget', 'lambda', 'Wmf', 'Winf', 'P', 'p_r'],   r_is_int=True),
}


# ============================================================================
# Compilation helper
# ============================================================================

def compile_wbic_models(model_keys):
    """Compile Stan models for the requested WBIC models.

    Returns a dict {model_key: compiled StanModel}.
    Compilation is slow (~30 s per model); call this once per session.
    """
    import pystan
    compiled = {}
    for key in model_keys:
        if key not in WBIC_MODELS:
            raise ValueError(f"Unknown WBIC model: '{key}'. Available: {list(WBIC_MODELS)}")
        print(f"Compiling Stan model: {key} ...", flush=True)
        compiled[key] = pystan.StanModel(model_code=WBIC_MODELS[key].stan_code)
        print(f"  done.", flush=True)
    return compiled


# ============================================================================
# Per-session fitting
# ============================================================================

def fit_wbic_session(sm, model_info, T, c, ss, tt, r, PR, PL,
                     n_iter=5000, n_warmup=750, n_chains=4, seed=123):
    """Fit a single session and return WBIC + mean posterior parameter estimates.

    Parameters
    ----------
    sm         : compiled pystan.StanModel (from compile_wbic_models)
    model_info : WBICModel namedtuple (from WBIC_MODELS)
    T, c, ss, tt, r, PR, PL : outputs of twostep.io.session_arrays()
    n_iter, n_warmup, n_chains, seed : Stan sampling settings

    Returns
    -------
    dict with keys:
        'WBIC'      : float — Watanabe BIC for this session
        'n_trials'  : int   — number of trials (= T)
        'n_fc'      : int   — number of free-choice trials (tt == 1); the
                              log-likelihood sums over these trials only
        <param_name>: float — posterior mean for each model parameter
    """
    r_data = r.astype(int) if model_info.r_is_int else r.astype(float)

    stan_data = {
        'T':  int(T),
        'PR': PR.astype(float),
        'PL': PL.astype(float),
        'c':  c.astype(int),
        'ss': ss.astype(int),
        'tt': tt.astype(int),
        'r':  r_data,
    }

    fit = sm.sampling(data=stan_data, iter=n_iter, warmup=n_warmup,
                      chains=n_chains, seed=seed, verbose=False)

    samples = fit.extract(permuted=True)
    log_lik = samples['log_lik']   # shape: (n_samples,)
    wbic    = float(-1.0 * np.mean(log_lik))

    result = {'WBIC': wbic, 'n_trials': int(T), 'n_fc': int(np.sum(tt == 1))}
    for p in model_info.param_names:
        result[p] = float(np.mean(samples[p]))

    return result


# ============================================================================
# Ordinary posterior (β = 1)
# ============================================================================
# fit_wbic_session returns the mean of the β-tempered posterior (β = 1/log T),
# which is pulled toward the prior. The ordinary posterior uses the same Stan
# code with watanabe_beta = 1.0.

def posterior_stan_code(model_key):
    """Return the WBIC Stan code for model_key with β fixed to 1."""
    code = WBIC_MODELS[model_key].stan_code.replace('1.0 / log(T)', '1.0')
    if '1.0 / log(T)' in code or 'watanabe_beta' not in code:
        raise ValueError(f"Could not set β = 1 in Stan code for '{model_key}'")
    return code


def compile_posterior_models(model_keys):
    """Compile β = 1 Stan models. Returns {model_key: StanModel}."""
    import pystan
    compiled = {}
    for key in model_keys:
        if key not in WBIC_MODELS:
            raise ValueError(f"Unknown WBIC model: '{key}'. Available: {list(WBIC_MODELS)}")
        print(f"Compiling β = 1 Stan model: {key} ...", flush=True)
        compiled[key] = pystan.StanModel(model_code=posterior_stan_code(key))
        print(f"  done.", flush=True)
    return compiled


# ============================================================================
# Full posterior sampling (β = 1, i.e. the ordinary posterior)
# ============================================================================
# Stan code from compile_posterior_models, sampled with NUTS.

def fit_posterior_session(sm, model_info, T, c, ss, tt, r, PR, PL,
                          n_iter=2000, n_warmup=1000, n_chains=4, seed=123):
    """Sample the ordinary (β = 1) posterior for a single session.

    Parameters
    ----------
    sm         : compiled β = 1 StanModel (from compile_posterior_models)
    model_info : WBICModel namedtuple (from WBIC_MODELS)
    n_iter, n_warmup, n_chains, seed : Stan sampling settings
        (post-warmup draws = n_chains * (n_iter - n_warmup))

    Returns
    -------
    draws : float array, shape (n_draws, n_params), columns in
            model_info.param_names order (chains concatenated)
    diag  : dict with per-parameter 'rhat_{p}' and 'ess_{p}', plus
            'n_divergent' (post-warmup divergent transitions) and 'n_trials'
    """
    r_data = r.astype(int) if model_info.r_is_int else r.astype(float)
    stan_data = {
        'T':  int(T),
        'PR': PR.astype(float),
        'PL': PL.astype(float),
        'c':  c.astype(int),
        'ss': ss.astype(int),
        'tt': tt.astype(int),
        'r':  r_data,
    }
    params = model_info.param_names

    fit = sm.sampling(data=stan_data, iter=n_iter, warmup=n_warmup,
                      chains=n_chains, seed=seed, pars=params, verbose=False)

    samples = fit.extract(pars=params, permuted=True)
    draws = np.column_stack([np.asarray(samples[p], dtype=float) for p in params])

    s = fit.summary(pars=params)
    cols = list(s['summary_colnames'])
    rows = list(s['summary_rownames'])
    diag = {'n_trials': int(T), 'n_fc': int(np.sum(tt == 1))}
    for p in params:
        i = rows.index(p)
        diag[f'rhat_{p}'] = float(s['summary'][i, cols.index('Rhat')])
        diag[f'ess_{p}']  = float(s['summary'][i, cols.index('n_eff')])
    diag['n_divergent'] = int(sum(sp['divergent__'].sum()
                                  for sp in fit.get_sampler_params(inc_warmup=False)))
    return draws, diag
