#!/bin/bash
#SBATCH -A youlab
#SBATCH -J QMugs-CheckRegraph
#SBATCH -o slurm_output/dataload/check-regraph-job-%j.out
#SBATCH -e slurm_output/dataload/check-regraph-job-%j.out
#SBATCH -t 08:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=32G

# Runs utils/check_regraph.py on a dataset preprocessed again (QMugs or MD17), against the stored one;
# in mode nearest also utils/check_neighbour_cap.py of examples/md17_densmat on 50 test samples of the new
# dataset. Read-only on the datasets. Output: logs/neighbour-cap/check-<job id>/; exit status 1 if a check fails.
# Submit from examples/qmugs, for example:
#   CHECK_MODE=nearest CHECK_OLD=/work/$USER/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle \
#   CHECK_NEW=/work/$USER/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap_nearest7.pickle \
#   sbatch scripts/dcc/qmugs_check_regraph_dcc.sh
# CHECK_ARGS passes more arguments, for example CHECK_ARGS=--subset for a small preprocessing run.

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
CHECK_MODE=${CHECK_MODE:?set CHECK_MODE to nearest or identical}
CHECK_OLD=${CHECK_OLD:?set CHECK_OLD to the stored pickle dataset}
CHECK_NEW=${CHECK_NEW:?set CHECK_NEW to the new pickle dataset}
CHECK_ARGS=${CHECK_ARGS:-}

source "$HYDRAGNN_ROOT/installation_other/module_loads_dcc.sh"
load_dcc_modules 12.8
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$VENV_PATH"
if [[ "$(command -v python)" != "$VENV_PATH"/* ]]; then
    echo "ERROR: conda activate did not take effect"
    exit 1
fi

export PYTHONPATH=$HYDRAGNN_ROOT:$PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1

LOG_DIR="$HYDRAGNN_ROOT/logs/neighbour-cap/check-$SLURM_JOB_ID"
cd "$HYDRAGNN_ROOT" || exit 1
python -u examples/qmugs/utils/check_regraph.py --mode "$CHECK_MODE" --old "$CHECK_OLD" --new "$CHECK_NEW" \
    --log_dir "$LOG_DIR" $CHECK_ARGS
status=$?
if [ "$CHECK_MODE" = "nearest" ]; then
    python -u examples/md17_densmat/utils/check_neighbour_cap.py --basedir "$CHECK_NEW" --log_dir "$LOG_DIR" || status=1
fi
exit $status
