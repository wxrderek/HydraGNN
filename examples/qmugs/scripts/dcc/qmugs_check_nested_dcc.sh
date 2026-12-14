#!/bin/bash
#SBATCH -A youlab
#SBATCH -J QMugs-CheckNested
#SBATCH -o slurm_output/dataload/check-nested-job-%j.out
#SBATCH -e slurm_output/dataload/check-nested-job-%j.out
#SBATCH -t 08:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=64G

# Runs utils/check_nested_split.py on every nested dataset that exists under /work/$USER/qmugs:
# split record against its definition, every sample against the record, electron counts on a
# few samples, nesting and labels across datasets. Read-only on the datasets.
# Output: logs/nested-check-<job id>/ (check.log, summary.json); exit status 1 if a check fails.
# Submit from examples/qmugs: sbatch scripts/dcc/qmugs_check_nested_dcc.sh
# Check only some datasets: CHECK_NAMES="QMugs001_max500_delta_uptr_nested" sbatch scripts/dcc/qmugs_check_nested_dcc.sh

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
CHECK_NAMES=${CHECK_NAMES:-}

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
# one thread per worker process; the workers are what run in parallel
export OMP_NUM_THREADS=1

NAMES_ARGS=()
if [ -n "$CHECK_NAMES" ]; then
    NAMES_ARGS=(--names $CHECK_NAMES)
fi

cd "$HYDRAGNN_ROOT/examples/qmugs" || exit 1
python -u -m utils.check_nested_split \
    --log_dir "$HYDRAGNN_ROOT/logs/nested-check-$SLURM_JOB_ID" \
    --num_workers "$SLURM_CPUS_PER_TASK" \
    "${NAMES_ARGS[@]}"
