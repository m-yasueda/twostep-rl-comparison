"""RL models compared by leave-one-session-out cross-validation (Fig. 3, S1 Fig, S3 Fig).

Each model has a multi-session Stan program (fitted to the training sessions of a
fold) and a Python log-likelihood (evaluated on the held-out session).

    from twostep.models import get_model, MODEL_LABELS
    model = get_model('hyb_p')
    model.stan_code, model.param_names
    ll, n_free = model.log_likelihood(param, c, ss, tt, r, PR, PL, n_trial)

Data encoding (see ``twostep.io.to_model_arrays``): c 1=left/2=right, ss 1=up/2=down,
tt 1=free/2=forced, r 0/1 (-1 padding). The log-likelihood sums over free-choice
trials only.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class Model:
    name: str
    family: str
    description: str
    stan_code: str
    log_likelihood: Callable
    param_names: List[str] = field(default_factory=list)
    r_is_int: bool = False  # True if the Stan program declares r as int
    # Models whose state carries across sessions: carry_state(param, c, ss, tt, r,
    # PR, PL, n_trial, state_init) -> state for the next session; log_likelihood
    # accepts state_init=. LOO replays the earlier sessions with it.
    carry_state: Optional[Callable] = None
    # True if the carried state also continues across training stages: the Stan
    # data block has `m0` (state at the start of the stage), taken from the end of
    # the previous stage (twostep.cv.chain_start_state).
    init_from_previous_stage: bool = False


_REGISTRY = {}


def register(model):
    _REGISTRY[model.name] = model
    return model


def get_model(name):
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name]


def list_models():
    return list(MODEL_LABELS)


from . import model_free, model_based, hybrid, latent_state, reward_as_cue, transition_learning  # noqa: E402,F401

# Model key -> label used in the paper (S1 Fig). Order = order in S1 Fig legend families.
MODEL_LABELS = {
    'mf_p':              'MF+P',
    'mf_pmulti':         'MF+Pmulti',
    'mf_p_asym':         'MF+P+AsymLR',
    'mb':                'MB',
    'mb_p':              'MB+P',
    'mb_pmulti':         'MB+Pmulti',
    'mb_p_asym':         'MB+P+AsymLR',
    'mb_p_vinherit':     'MB+P (V carried over)',
    'mb_p_tlc':          'MB+P+TL (reset/session)',
    'mb_p_tlc_inherit':  'MB+P+TL (reset/stage)',
    'hyb':               'Hybrid (MF+MB)',
    'hyb_p':             'Hybrid (MF+MB)+P',
    'hyb_pmulti':        'Hybrid+Pmulti',
    'hyb_p_asym':        'Hybrid+P+AsymLR',
    'hyb_p_tlc':         'Hybrid+P+TL (reset/session)',
    'hyb_p_tlc_inherit': 'Hybrid+P+TL (reset/stage)',
    'hyb_p_tlc_chain':   'Hybrid+P+TL (no reset)',
    'hyb_inf':           'Hybrid (MF+ AsymInf)',
    'ls_asym':           'Asym Inference',
    'ls_asym_p':         'Asym Inference+P',
    'ls_asym_pmulti':    'Asym Inference+Pmulti',
    'ls':                'LS',
    'ls_p':              'LS+P',
    'rac_p':             'RAC+P',
    'rac_p_f0':          'RAC+P (+f)',
    'p_only':            'P only',
}

assert set(MODEL_LABELS) == set(_REGISTRY), set(MODEL_LABELS) ^ set(_REGISTRY)
