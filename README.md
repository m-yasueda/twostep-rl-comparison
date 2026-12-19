# Two-step task in mice: reinforcement-learning strategies across training

Analysis code for https://www.biorxiv.org/content/10.64898/2026.08.13.744631v1

Six wild-type mice were trained on a two-step task through progressive stages
(Early = 4.6, Intermediate = 4.7, Late = 4.8). We describe their behavior
with model-free measures, compare reinforcement-learning models with
posterior-mean leave-one-out cross-validation and WBIC, and test the models
with closed-loop simulations.

## Data availability

The raw behavioral data are not publicly distributed. They are available
from the corresponding author on reasonable request. All code needed to
reproduce the analyses from the raw data is provided here.

## Setup

PyStan 2.19 needs Python 3.8 and a C++ compiler (`g++` ≥ 8).

```bash
conda env create -f environment.yml
conda activate twostep
export TWOSTEP_DATA_DIR=/path/to/data   # folders WT1/, WT1_Training/, ...
```

Without `TWOSTEP_DATA_DIR`, the code looks in `data/raw/`.

## Repository layout

```
twostep/              Python package
  io.py               pyControl parsing -> per-trial arrays (single entry point)
  pycontrol.py        pyControl file reader (adapted from pyControl)
  behavior.py         stay probability, better-choice rate
  models/             RL models: Stan code + Python log-likelihood (26 models, S1 Fig)
  cv.py               posterior-mean leave-one-session-out cross-validation
  session_fit.py      per-session fits: WBIC and the beta = 1 posterior
  simulate.py         closed-loop task + agent simulator, trials to criterion
  recovery.py         synthetic data and summaries for parameter / model recovery
  stats.py            repeated-measures ANOVA, post-hoc tests, BH correction
  plotting.py         shared figure style (Fig 1-2); cvplot.py: Fig 3, S1, S3
  config.py           paths, subjects, stages, result file names
scripts/              model fitting and simulation (command line; Slurm: scripts/slurm/)
notebooks/            one notebook per figure / table; reads results/, writes figures/
  src/                cell sources of the Fig 3-5 / S1-S5 notebooks
                      (python scripts/build_notebooks.py regenerates the .ipynb)
results/              generated results (not tracked)
figures/              generated figures (not tracked)
```

## Reproducing the paper

Run from the repository root. Every script is resumable and skips finished work.

| Step | Command | Output (`results/`) |
|---|---|---|
| 1. PM-CV, 26 models | `python scripts/fit_cv.py --all` (or one model per job) | `cv/` |
| 2. WBIC, 7 models | `python scripts/fit_wbic.py --all` | `wbic/` |
| 3. Per-session posterior | `python scripts/fit_posterior.py --all` | `posterior/` |
| 4. Closed-loop simulation (after 3) | `python scripts/simulate_closed_loop.py` | `simulation/` |
| 5. Recovery: synthetic data (after 3) | `python scripts/recovery_simulate.py` | `recovery/synth/` |
| 6. Parameter recovery | `python scripts/recovery_fit_params.py MODEL` (mf_p, mb_p, hyb_p, p_only) | `recovery/` |
| 7. Model recovery | `python scripts/recovery_fit_models.py GEN FIT --method cv\|wbic` (all 4 x 4) | `recovery/model_recovery/` |

Settings (fixed in the code): PM-CV 4 chains x 1000 iterations (500 warm-up), seed 123;
folds with R-hat > 1.05 refitted once with 4000 iterations (2000 warm-up), adapt_delta 0.95.
WBIC 4 chains x 5000 (750 warm-up). Per-session posterior 4 chains x 2000 (1000 warm-up),
seed 123 + session index. Simulation 10,000 repeats, seed 21.

## Figures and tables

| Item | Notebook | Needs |
|---|---|---|
| Table 1 | `Table1_trial_counts.ipynb` | raw data |
| Fig 1C | `Fig1_example_session.ipynb` | raw data |
| Fig 2A, C, D | `Fig2_behavior.ipynb` | raw data |
| Fig 3A-D | `Fig3_cross_validation.ipynb` | step 1 |
| S1 Fig, S3 Fig | `FigS1_S3_model_variants.ipynb` | step 1 |
| S2 Fig, S2-S5 Tables | `FigS2_Tables_S2-S5_session_fits.ipynb` | steps 1-3 |
| Fig 4, Fig 5, S5 Fig | `Fig4_Fig5_FigS5_simulation.ipynb` | step 4 |
| S4 Fig | `FigS4_recovery.ipynb` | steps 5-7 |

| S6 Fig, S7 Fig | `ClosedLoop_Simulation_Regression.m` (MATLAB) | step 4 |

Fig 2E (logistic regression of mouse behavior, MATLAB) is not part of this repository.
Panel letters, titles and legends were added when the figures were assembled.

## Stage labels

`'4.8'` is an analysis label. Experimental sessions (folder `WT*/`) report
training stage 4.7 in their file header; training sessions (folder
`WT*_Training/`) are selected by the stage in their header. See
`twostep.io.load_sessions`.

## Citation

[citation / DOI]
