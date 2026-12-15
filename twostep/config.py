"""Paths and study constants.

The raw pyControl data are not distributed with this repository. Point the
code at your copy with the ``TWOSTEP_DATA_DIR`` environment variable, or place
the data in ``<repo>/data/raw``. Expected layout::

    <TWOSTEP_DATA_DIR>/
        WT1/            # experimental sessions  (analysis label: stage 4.8)
        WT1_Training/   # training sessions      (stages 4.2-4.7, from file header)
        ...
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.environ.get('TWOSTEP_DATA_DIR', os.path.join(REPO_ROOT, 'data', 'raw'))
RESULTS_DIR = os.environ.get('TWOSTEP_RESULTS_DIR', os.path.join(REPO_ROOT, 'results'))
FIGURES_DIR = os.environ.get('TWOSTEP_FIGURES_DIR', os.path.join(REPO_ROOT, 'figures'))

SUBJECTS = ['WT1', 'WT2', 'WT3', 'WT4', 'WT5', 'WT6']

# Analysis stages. '4.8' is an analysis label for the experimental sessions
# (their files report training_stage 4.7); see twostep.io.load_sessions.
ALL_STAGES = ['4.2', '4.3', '4.4', '4.5', '4.6', '4.7', '4.8']
STAGES = ['4.6', '4.7', '4.8']
STAGE_LABELS = {'4.6': 'Early', '4.7': 'Intermediate', '4.8': 'Late'}


def results_path(*parts, makedirs=True):
    """Path under results/, creating the parent directory."""
    p = os.path.join(RESULTS_DIR, *parts)
    if makedirs:
        os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def figure_path(name, makedirs=True):
    """Path under figures/, creating the directory."""
    if makedirs:
        os.makedirs(FIGURES_DIR, exist_ok=True)
    return os.path.join(FIGURES_DIR, name)


# ── Model-fitting outputs (written by scripts/, read by notebooks/) ───────────

def cv_csv(model, stage):
    """Per-subject PM-CV result: Subject, 'Cross validation', fold-mean parameters."""
    return results_path('cv', f'CV_{model}_{stage}.csv')


def cv_folds_csv(model, stage):
    """Per-fold PM-CV result (one row per held-out session), with sampler diagnostics."""
    return results_path('cv', f'CV_{model}_{stage}_folds.csv')


def wbic_csv(model, stage):
    """Per-session WBIC."""
    return results_path('wbic', f'WBIC_{model}_{stage}.csv')


def posterior_npz(model, stage):
    """Per-session posterior draws (beta = 1)."""
    return results_path('posterior', f'posterior_{model}_{stage}.npz')


def posterior_csv(model, stage):
    """Per-session posterior summary (mean, sd, quantiles, R-hat, ESS)."""
    return results_path('posterior', f'posterior_summary_{model}_{stage}.csv')


def simulation_path(kind, model, stage, ext):
    """Closed-loop simulation outputs (kind: wasserstein | ttc_example)."""
    return results_path('simulation', f'closedloop_{kind}_{model}_{stage}.{ext}')


def recovery_path(*parts):
    return results_path('recovery', *parts)
