#!/bin/bash
# Run one script of scripts/ on a Slurm cluster (adapt partition / module lines).
#
#   cd <repository root>; mkdir -p logs
#   for m in mf_p mb_p hyb_p ...; do sbatch --job-name=cv_$m scripts/slurm/run.sbatch fit_cv.py $m; done
#   sbatch --job-name=wbic_mf_p   scripts/slurm/run.sbatch fit_wbic.py mf_p
#   sbatch --job-name=posterior   scripts/slurm/run.sbatch fit_posterior.py --all
#   sbatch --job-name=sim         scripts/slurm/run.sbatch simulate_closed_loop.py
#   sbatch --job-name=rec_sim     scripts/slurm/run.sbatch recovery_simulate.py
#   for m in mf_p mb_p hyb_p p_only; do
#       sbatch --job-name=prec_$m scripts/slurm/run.sbatch recovery_fit_params.py $m
#       for f in mf_p mb_p hyb_p p_only; do
#           sbatch --job-name=mrec_cv_${m}_$f   scripts/slurm/run.sbatch recovery_fit_models.py $m $f --method cv
#           sbatch --job-name=mrec_wbic_${m}_$f scripts/slurm/run.sbatch recovery_fit_models.py $m $f --method wbic
#       done
#   done
#
# All scripts are resumable: a resubmitted job skips finished work.
#SBATCH --partition=day
#SBATCH --cpus-per-task=4          # one per NUTS chain
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.%j.log

set -eo pipefail   # no -u: conda activate reads unset variables

module purge
module load miniconda
source activate twostep

cd "${SLURM_SUBMIT_DIR:-.}"
script=$1; shift
python -u "scripts/$script" "$@"
