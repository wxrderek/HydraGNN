#!/bin/bash
#SBATCH -A youlab
#SBATCH -J QMugs-PhiSNetTest
#SBATCH -o slurm_output/phisnet/phisnet-test-job-%j.out
#SBATCH -e slurm_output/phisnet/phisnet-test-job-%j.out
#SBATCH -t 03:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 8
#SBATCH --mem=32G

# Runs phisnet_test.py, the CPU float64 checks of the PhiSNet backbone and matrix head, then the two
# existing CPU tests (composite_loss_test.py, schur_trace_test.py) to confirm they are unchanged.
# Submit from examples/qmugs: sbatch scripts/dcc/qmugs_phisnet_test_dcc.sh

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}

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
export OMP_NUM_THREADS=8

cd "$HYDRAGNN_ROOT/examples/qmugs" || exit 1
status=0
python -u phisnet_test.py || status=1
python -u composite_loss_test.py || status=1
python -u schur_trace_test.py || status=1
echo "exit status $status"
exit $status
