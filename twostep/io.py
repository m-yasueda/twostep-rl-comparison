"""Load pyControl sessions and convert them to per-trial arrays.

This module is the single place where raw pyControl print lines are parsed.
Every analysis (behavior, model fitting, simulation) starts from
:func:`load_trials`, so all of them see the same trials in the same order.

Fields of a pyControl print line used here (space-separated)::

    d[4]  'C:1' left  / 'C:0' right         first-step choice
    d[5]  'S:1' up    / 'S:0' down          second-step state
    d[6]  'O:1' rewarded / 'O:0'            outcome
    d[8]  d[8][2] block: 'U' up-rewarded, 'D' down-rewarded, 'N' neutral
          d[8][3] transition type: 'A' (left->up common) or 'B' (left->down common)
    d[9]  'CT:FC' free choice, 'CT:L' / 'CT:R' forced left / right
"""
import os
from dataclasses import dataclass

import numpy as np

from . import config
from .pycontrol import Experiment

BLOCK_CODE = {'D': 0, 'U': 1}  # anything else (neutral) -> 2
P_COMMON, P_RARE = 0.8, 0.2


@dataclass
class Trials:
    """Trial data of one session.

    Arrays have length ``n_trials``. Encodings:
      choice       1 = left,  0 = right
      second_step  1 = up,    0 = down
      outcome      1 = rewarded, 0 = not
      free_choice  True for free-choice trials
      forced_side  'L' / 'R' on forced trials, '' on free-choice trials
      block        0 = down rewarded, 1 = up rewarded, 2 = neutral
    """
    subject: str
    stage: str
    session_idx: int
    date: str
    file_name: str
    trans_type: str  # 'A' or 'B'
    choice: np.ndarray
    second_step: np.ndarray
    outcome: np.ndarray
    free_choice: np.ndarray
    forced_side: np.ndarray
    block: np.ndarray

    @property
    def n_trials(self):
        return len(self.choice)

    @property
    def common(self):
        """True where the transition on that trial was common."""
        same = self.choice == self.second_step
        return same if self.trans_type == 'A' else ~same

    @property
    def p_left_to_up(self):
        return P_COMMON if self.trans_type == 'A' else P_RARE


def load_sessions(subject, stage, data_dir=None):
    """pyControl sessions for one subject and analysis stage, sorted by start time.

    stage '4.8'       : every session in ``{subject}/``
    stage '4.2'-'4.7' : sessions in ``{subject}_Training/`` whose header
                        reports that training stage
    """
    data_dir = data_dir or config.DATA_DIR
    training = stage != '4.8'
    folder = os.path.join(data_dir, subject + ('_Training' if training else ''))
    if not os.path.isdir(folder):
        return []
    sessions = Experiment(folder).sessions
    if training:
        sessions = [s for s in sessions if s.training_stage == stage]
    unique, seen = [], set()
    for s in sorted(sessions, key=lambda s: s.datetime_string):
        if s.file_name not in seen:
            seen.add(s.file_name)
            unique.append(s)
    return unique


def parse_session(session, subject='', stage='', session_idx=0):
    """Convert one pyControl session into :class:`Trials`."""
    fields = [line.split(' ') for line in session.print_lines]
    return Trials(
        subject=subject,
        stage=stage,
        session_idx=session_idx,
        date=session.datetime_string,
        file_name=session.file_name,
        trans_type=fields[0][8][3],
        choice=np.array([d[4] != 'C:0' for d in fields], dtype=int),
        second_step=np.array([d[5] != 'S:0' for d in fields], dtype=int),
        outcome=np.array([d[6] == 'O:1' for d in fields], dtype=int),
        free_choice=np.array([d[9] == 'CT:FC' for d in fields]),
        forced_side=np.array(['' if d[9] == 'CT:FC' else d[9][3:] for d in fields]),
        block=np.array([BLOCK_CODE.get(d[8][2], 2) for d in fields], dtype=int),
    )


def load_trials(subject, stage, data_dir=None):
    """List of :class:`Trials`, one per session, for one subject and stage."""
    return [parse_session(s, subject, stage, i)
            for i, s in enumerate(load_sessions(subject, stage, data_dir))]


def session_arrays(tr):
    """One session in the encoding of the single-session Stan models.

    Returns ``T, c, ss, tt, r, PR, PL`` (c: 1=left/2=right, ss: 1=up/2=down,
    tt: 1=free/2=forced, r: 0./1.; PL / PR = P(up), P(down) after left / right).
    """
    a = tr.trans_type == 'A'
    PL = np.array([P_COMMON, P_RARE] if a else [P_RARE, P_COMMON])
    PR = np.array([P_RARE, P_COMMON] if a else [P_COMMON, P_RARE])
    return (tr.n_trials, 2 - tr.choice, 2 - tr.second_step,
            np.where(tr.free_choice, 1, 2), tr.outcome.astype(float), PR, PL)


def to_model_arrays(trials_list, pad_to=600):
    """Stack sessions into the arrays expected by the Stan models.

    Returns ``S, T, c, ss, tt, r, PR, PL`` with the Stan encoding
    (c: 1=left/2=right, ss: 1=up/2=down, tt: 1=free/2=forced, r: 0/1 with
    -1 padding). ``PL[:, i]`` / ``PR[:, i]`` are P(up), P(down) after a
    left / right choice in session i.
    """
    S = len(trials_list)
    T = np.array([tr.n_trials for tr in trials_list])
    PL, PR = np.zeros((2, S)), np.zeros((2, S))
    c, ss, tt = (np.zeros((S, pad_to)) for _ in range(3))
    r = np.zeros((S, pad_to)) - 1
    for i, tr in enumerate(trials_list):
        a = tr.trans_type == 'A'
        PL[:, i] = [P_COMMON, P_RARE] if a else [P_RARE, P_COMMON]
        PR[:, i] = [P_RARE, P_COMMON] if a else [P_COMMON, P_RARE]
        n = tr.n_trials
        c[i, :n] = 2 - tr.choice
        ss[i, :n] = 2 - tr.second_step
        tt[i, :n] = np.where(tr.free_choice, 1, 2)
        r[i, :n] = tr.outcome
    t_max = T.max()
    return S, T, c[:, :t_max], ss[:, :t_max], tt[:, :t_max], r[:, :t_max], PR, PL
