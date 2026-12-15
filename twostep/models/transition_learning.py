"""
MB and Hybrid variants that LEARN the first-step transition matrix.

The fixed-transition models (mb_p, hyb_p) give the agent the true
PL/PR = 0.8/0.2 for each session. Here the agent instead starts every
session at 0.5 and learns the transitions with a delta rule (rate alpha_T),
updating on every trial (free and forced choice, since the second-step
state is observed on both).

Variants (paper labels in brackets):
  mb_p_tlc   - MB  + P, single mirrored estimate m = P(left->up) = P(right->down);
               pL = m, pR = 1 - m. Every trial updates m. Does not use the
               session's A/B label (direction of the common transition is learned).
               m is reset to 0.5 every session  [TL (reset/session)]
  mb_p_tlc_inherit  - mb_p_tlc with m carried across sessions, reset at the
               start of each stage  [TL (reset/stage)]
  hyb_p_tlc, hyb_p_tlc_inherit - Hybrid + P, as the MB versions
  hyb_p_tlc_chain   - hyb_p_tlc_inherit, m also carried across stages
               4.6 -> 4.7 -> 4.8  [TL (no reset)]

PL/PR are still passed (same data block as other models) but are NOT used
by the likelihood; they are only used downstream to express the learned
estimate as P(common transition) for plotting.

With alpha_T = 0 and pL/pR replaced by the true values the likelihood
reduces exactly to mb_p / hyb_p.
"""
import numpy as np
from . import Model, register

_DATA_BLOCK = """
data {
      int<lower=1> S;
      int<lower=1> T_max;
      int T[S];
      real PR[2,S];
      real PL[2,S];
      int<lower=0,upper=2> c[S, T_max];
      int<lower=0,upper=2> ss[S, T_max];
      int<lower=0, upper=2> tt[S,T_max];
      real r[S, T_max];
    }
"""

# ---------------------------------------------------------------------------
# Stan model code (multi-session, for LOO CV)
# ---------------------------------------------------------------------------
# Transition-update snippets; spliced into the templates below.
_TRANS_DECL = {
    False: "    real pL = 0.5;\n    real pR = 0.5;",
    True:  "    real m = 0.5;\n    real pL = 0.5;\n    real pR = 0.5;",
}
_TRANS_UPDATE = {
    False: """
        if (c[i,t] == 1){ pL += alpha_T * ((ss[i,t] == 1) - pL); }
        else            { pR += alpha_T * ((ss[i,t] == 1) - pR); }""",
    True: """
        if (c[i,t] == 1){ m += alpha_T * ((ss[i,t] == 1) - m); }
        else            { m += alpha_T * ((ss[i,t] == 2) - m); }
        pL = m;  pR = 1 - m;""",
}

_STAN_MB_P_TL_TEMPLATE = _DATA_BLOCK + """
parameters {
   real<lower=0, upper=1> alpha;
   real<lower=0, upper=1> forget;
   real<lower=0> Wmb;
   real P;
   real<lower=0, upper=1> alpha_T;
}
model {
  alpha ~ beta(1.2,1.2);
  forget ~ beta(1.2,1.2);
  Wmb ~ gamma(2,0.4);
  P ~ student_t(4,0,2.5);
  alpha_T ~ beta(1.2,1.2);

  for ( i in 1:S ) {
    vector[2] V = rep_vector(0, 2);
    vector[2] Qnet = rep_vector(0, 2);
    real prev_c;
__DECL__

    for ( t in 1:T[i] ) {
      if (tt[i, t] == 1){
        target += log(1.0/(1.0 + exp(-(Qnet[c[i,t]] - Qnet[3-c[i,t]]))));
      }
      if (t < T[i]){
        V[ss[i,t]] = (1 - alpha) * V[ss[i,t]] + alpha * r[i,t];
        V[3-ss[i,t]] = (1 - forget) * V[3-ss[i,t]];
__UPDATE__

        if (c[i,t] == 1){ prev_c = 0.5; }
        else if (c[i,t] == 2){ prev_c = -0.5; }

        Qnet[1] = Wmb*(pL * V[1] + (1 - pL) * V[2]) + P*prev_c;
        Qnet[2] = Wmb*(pR * V[1] + (1 - pR) * V[2]);
      }
    }
  }
}
"""

_STAN_HYB_P_TL_TEMPLATE = _DATA_BLOCK + """
parameters {
   real<lower=0, upper=1> alpha;
   real<lower=0, upper=1> forget;
   real<lower=0, upper=1> lambda;
   real<lower=0> Wmf;
   real<lower=0> Wmb;
   real P;
   real<lower=0, upper=1> alpha_T;
}
model {
  alpha ~ beta(1.2,1.2);
  forget ~ beta(1.2,1.2);
  lambda ~ beta(1.2, 1.2);
  Wmf ~ gamma(2,0.4);
  Wmb ~ gamma(2,0.4);
  P ~ student_t(4,0,2.5);
  alpha_T ~ beta(1.2,1.2);

  for ( i in 1:S ) {
    vector[2] V = rep_vector(0, 2);
    vector[2] Qmf = rep_vector(0, 2);
    vector[2] Qnet = rep_vector(0, 2);
    real prev_c;
__DECL__

    for ( t in 1:T[i] ) {
      if (tt[i, t] == 1){
        target += log(1.0/(1.0 + exp(-(Qnet[c[i,t]] - Qnet[3-c[i,t]]))));
      }
      if (t < T[i]){
        // Qmf uses V before this trial's update (same order as hyb_p)
        Qmf[c[i,t]] = (1 - alpha) * Qmf[c[i,t]] + alpha * (lambda * r[i,t] + (1 - lambda) * V[ss[i,t]]);
        Qmf[3-c[i,t]] = (1 - forget) * Qmf[3-c[i,t]];
        V[ss[i,t]] = (1 - alpha) * V[ss[i,t]] + alpha * r[i,t];
        V[3-ss[i,t]] = (1 - forget) * V[3-ss[i,t]];
__UPDATE__

        if (c[i,t] == 1){ prev_c = 0.5; }
        else if (c[i,t] == 2){ prev_c = -0.5; }

        Qnet[1] = Wmb*(pL * V[1] + (1 - pL) * V[2]) + Wmf*Qmf[1] + P*prev_c;
        Qnet[2] = Wmb*(pR * V[1] + (1 - pR) * V[2]) + Wmf*Qmf[2];
      }
    }
  }
}
"""


def _fill(template, mirrored):
    return (template.replace("__DECL__", _TRANS_DECL[mirrored])
                    .replace("__UPDATE__", _TRANS_UPDATE[mirrored]))


STAN_MB_P_TLC  = _fill(_STAN_MB_P_TL_TEMPLATE, mirrored=True)
STAN_HYB_P_TLC = _fill(_STAN_HYB_P_TL_TEMPLATE, mirrored=True)


def _replace_once(stan_code, old, new):
    if stan_code.count(old) != 1:
        raise ValueError(f"expected exactly one '{old}' in Stan code")
    return stan_code.replace(old, new)


def _to_inherit(stan_code):
    """Mirrored model -> m carried across sessions (sessions must be in date
    order). m starts at 0.5 in the first session only; each session starts
    from the previous session's m after it has also learned from its last trial.
    Valid because each mouse keeps the same transition type (A/B) throughout."""
    stan_code = _replace_once(stan_code, "model {\n",
                              "model {\n  real m_last = 0.5;   // carried across sessions\n")
    stan_code = _replace_once(stan_code, _TRANS_DECL[True],
                              "    real m = m_last;\n    real pL = m_last;\n    real pR = 1 - m_last;")
    head, tail = stan_code.rsplit("      }\n    }\n  }\n}\n", 1)
    assert tail.strip() == ""
    return head + """      }
    }
    // learn from the last trial too, then carry m into the next session
    if (c[i,T[i]] == 1){ m += alpha_T * ((ss[i,T[i]] == 1) - m); }
    else               { m += alpha_T * ((ss[i,T[i]] == 2) - m); }
    m_last = m;
  }
}
"""


STAN_MB_P_TLC_INHERIT = _to_inherit(STAN_MB_P_TLC)
STAN_HYB_P_TLC_INHERIT = _to_inherit(STAN_HYB_P_TLC)


def _to_chain(stan_code):
    """Inherit model whose first session starts from data m0 (the m reached at
    the end of the previous training stage) instead of 0.5. LOO supplies m0
    via fitting.chain_start_state."""
    stan_code = _replace_once(stan_code, "      real r[S, T_max];\n",
                              "      real r[S, T_max];\n"
                              "      real<lower=0, upper=1> m0;   // m at the start of the stage\n")
    return _replace_once(stan_code, "real m_last = 0.5;", "real m_last = m0;")


STAN_HYB_P_TLC_CHAIN = _to_chain(STAN_HYB_P_TLC_INHERIT)


# ---------------------------------------------------------------------------
# Python forward pass / log-likelihood functions
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward_tl(param, c, ss, tt, r, PR, PL, n_trial, hybrid, mirrored, trans_init=None):
    """Forward pass shared by all transition-learning models.

    Mirrors the Stan code above exactly. PR/PL are accepted for interface
    compatibility but ignored by the likelihood.

    Args:
        trans_init: (pL, pR) at the start of the session; None = (0.5, 0.5).
                    For mirrored models pL is the mirrored estimate m and
                    pR must equal 1 - pL.

    Returns:
        (log_lik, n_freechoice, traj) where traj is a dict of per-trial
        arrays (values in effect when trial t's choice is made):
          'pL', 'pR'    : learned P(up | left), P(up | right)
          'Qmb', 'Qmf'  : (2, n_trial) action values (Qmf zeros for MB)
          'Qnet'        : (2, n_trial) net values entering the softmax
          'p_choice'    : model probability of the observed choice
        and 'trans_final': (pL, pR) after also learning from the last trial,
        i.e. the state to carry into the next session (inherit models).
    """
    eps = 1e-16
    alpha = param['alpha']
    forget = param['forget']
    Wmb = param['Wmb']
    P = param['P']
    alpha_T = param['alpha_T']
    if hybrid:
        lamda = param['lambda']
        Wmf = param['Wmf']

    c = c[:n_trial]; ss = ss[:n_trial]; tt = tt[:n_trial]; r = r[:n_trial]
    n_freechoice = int(np.sum(tt == 1))

    V = np.zeros(2)
    Qmf = np.zeros(2)
    Qnet = np.zeros(2)
    pL, pR = (0.5, 0.5) if trans_init is None else trans_init
    m = pL
    prev_c = 0

    def learn_transition(pL, pR, m, c_t, ss_t):
        if mirrored:
            obs = float(ss_t == 1) if c_t == 1 else float(ss_t == 2)
            m += alpha_T * (obs - m)
            return m, 1.0 - m, m
        if c_t == 1:
            return pL + alpha_T * (float(ss_t == 1) - pL), pR, m
        return pL, pR + alpha_T * (float(ss_t == 1) - pR), m

    traj = {
        'pL': np.zeros(n_trial), 'pR': np.zeros(n_trial),
        'Qmb': np.zeros((2, n_trial)), 'Qmf': np.zeros((2, n_trial)),
        'Qnet': np.zeros((2, n_trial)), 'p_choice': np.zeros(n_trial),
    }

    log_lik = 0.0
    for t in range(n_trial):
        traj['pL'][t] = pL; traj['pR'][t] = pR
        traj['Qmb'][0, t] = pL*V[0] + (1-pL)*V[1]
        traj['Qmb'][1, t] = pR*V[0] + (1-pR)*V[1]
        traj['Qmf'][:, t] = Qmf
        traj['Qnet'][:, t] = Qnet

        a_prob = _sigmoid(Qnet[0] - Qnet[1])
        traj['p_choice'][t] = a_prob if (c[t]-1) == 0 else 1.0 - a_prob
        if tt[t] == 1:
            log_lik += np.log(a_prob + eps) if (c[t]-1) == 0 else np.log(1.0 - a_prob + eps)

        if t < n_trial - 1:
            if hybrid:
                Qmf[c[t]-1] = (1-alpha)*Qmf[c[t]-1] + alpha*(lamda*r[t] + (1-lamda)*V[ss[t]-1])
                Qmf[2-c[t]] = (1-forget)*Qmf[2-c[t]]
            V[ss[t]-1] = (1-alpha)*V[ss[t]-1] + alpha*r[t]
            V[2-ss[t]] = (1-forget)*V[2-ss[t]]

            pL, pR, m = learn_transition(pL, pR, m, c[t], ss[t])

            prev_c = 0.5 if (c[t]-1) == 0 else -0.5

            Qmb0 = pL*V[0] + (1-pL)*V[1]
            Qmb1 = pR*V[0] + (1-pR)*V[1]
            Qnet[0] = Wmb*Qmb0 + P*prev_c
            Qnet[1] = Wmb*Qmb1
            if hybrid:
                Qnet[0] += Wmf*Qmf[0]
                Qnet[1] += Wmf*Qmf[1]

    # The loop above does not learn from the last trial (it only affects the
    # next trial's values); include it in the state carried to the next session.
    traj['trans_final'] = learn_transition(pL, pR, m, c[n_trial-1], ss[n_trial-1])[:2]
    return log_lik, n_freechoice, traj


def p_common(traj, PL):
    """Express learned transitions as P(common transition) per trial.

    Common = left->up for type-A sessions (PL[0] > 0.5), left->down for B.
    Averages the two actions' estimates of their own common transition.
    """
    if PL[0] > 0.5:
        return 0.5 * (traj['pL'] + (1 - traj['pR']))
    return 0.5 * ((1 - traj['pL']) + traj['pR'])


def ll_mb_p_tlc(param, c, ss, tt, r, PR, PL, n_trial):
    ll, n_fc, _ = forward_tl(param, c, ss, tt, r, PR, PL, n_trial, hybrid=False, mirrored=True)
    return ll, n_fc


def ll_hyb_p_tlc(param, c, ss, tt, r, PR, PL, n_trial):
    ll, n_fc, _ = forward_tl(param, c, ss, tt, r, PR, PL, n_trial, hybrid=True, mirrored=True)
    return ll, n_fc


def ll_mb_p_tlc_inherit(param, c, ss, tt, r, PR, PL, n_trial, state_init=None):
    """state_init = (pL, pR) carried from the previous session; None = (0.5, 0.5),
    the first-session start used in Stan. LOO obtains it via carry_mb_p_tlc_inherit."""
    ll, n_fc, _ = forward_tl(param, c, ss, tt, r, PR, PL, n_trial,
                             hybrid=False, mirrored=True, trans_init=state_init)
    return ll, n_fc


def carry_mb_p_tlc_inherit(param, c, ss, tt, r, PR, PL, n_trial, state_init=None):
    """Run one session and return the (pL, pR) to start the next session with."""
    _, _, traj = forward_tl(param, c, ss, tt, r, PR, PL, n_trial,
                            hybrid=False, mirrored=True, trans_init=state_init)
    return traj['trans_final']


def ll_hyb_p_tlc_inherit(param, c, ss, tt, r, PR, PL, n_trial, state_init=None):
    """state_init = (pL, pR) carried from the previous session; None = (0.5, 0.5),
    the first-session start used in Stan. LOO obtains it via carry_hyb_p_tlc_inherit."""
    ll, n_fc, _ = forward_tl(param, c, ss, tt, r, PR, PL, n_trial,
                             hybrid=True, mirrored=True, trans_init=state_init)
    return ll, n_fc


def carry_hyb_p_tlc_inherit(param, c, ss, tt, r, PR, PL, n_trial, state_init=None):
    """Run one session and return the (pL, pR) to start the next session with."""
    _, _, traj = forward_tl(param, c, ss, tt, r, PR, PL, n_trial,
                            hybrid=True, mirrored=True, trans_init=state_init)
    return traj['trans_final']


# ---------------------------------------------------------------------------
# Register all variants
# ---------------------------------------------------------------------------


register(Model(
    name="mb_p_tlc",
    family="model_based",
    description="Model-based + P, learned transitions (single mirrored estimate)",
    stan_code=STAN_MB_P_TLC,
    log_likelihood=ll_mb_p_tlc,
    param_names=["alpha", "forget", "Wmb", "P", "alpha_T"],
))


register(Model(
    name="hyb_p_tlc",
    family="hybrid",
    description="Hybrid + P, learned transitions (single mirrored estimate)",
    stan_code=STAN_HYB_P_TLC,
    log_likelihood=ll_hyb_p_tlc,
    param_names=["alpha", "forget", "lambda", "Wmf", "Wmb", "P", "alpha_T"],
))

register(Model(
    name="mb_p_tlc_inherit",
    family="model_based",
    description="Model-based + P, learned mirrored transition carried across sessions",
    stan_code=STAN_MB_P_TLC_INHERIT,
    log_likelihood=ll_mb_p_tlc_inherit,
    param_names=["alpha", "forget", "Wmb", "P", "alpha_T"],
    carry_state=carry_mb_p_tlc_inherit,
))

register(Model(
    name="hyb_p_tlc_inherit",
    family="hybrid",
    description="Hybrid + P, learned mirrored transition carried across sessions",
    stan_code=STAN_HYB_P_TLC_INHERIT,
    log_likelihood=ll_hyb_p_tlc_inherit,
    param_names=["alpha", "forget", "lambda", "Wmf", "Wmb", "P", "alpha_T"],
    carry_state=carry_hyb_p_tlc_inherit,
))

register(Model(
    name="hyb_p_tlc_chain",
    family="hybrid",
    description="Hybrid + P, learned mirrored transition carried across sessions and stages",
    stan_code=STAN_HYB_P_TLC_CHAIN,
    log_likelihood=ll_hyb_p_tlc_inherit,
    param_names=["alpha", "forget", "lambda", "Wmf", "Wmb", "P", "alpha_T"],
    carry_state=carry_hyb_p_tlc_inherit,
    init_from_previous_stage=True,
))
