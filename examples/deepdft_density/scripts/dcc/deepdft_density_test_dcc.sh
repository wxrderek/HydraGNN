#!/bin/bash
#SBATCH -A youlab
#SBATCH -J DeepDFT-Test
#SBATCH -o slurm_output/test/deepdft-density-test-job-%j.out
#SBATCH -e slurm_output/test/deepdft-density-test-job-%j.out
#SBATCH -t 04:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=32G

# Checks T1 to T6 of the DeepDFT density model (deepdft_density_test.py), CPU float64. Results in
# logs/deepdft-density/test-<job id>/. DEEPDFT_CHECKS selects the checks, default all.
#
# Submit from examples/deepdft_density:
#   sbatch scripts/dcc/deepdft_density_test_dcc.sh
#   DEEPDFT_CHECKS="T4 T5" sbatch scripts/dcc/deepdft_density_test_dcc.sh

set -o pipefail
HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
DEEPDFT_CHECKS=${DEEPDFT_CHECKS:-T1 T2 T3 T4 T5 T6}

source "$HYDRAGNN_ROOT/installation_other/module_loads_dcc.sh"
load_dcc_modules 12.8
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER
CONDA_BASE=$(conda info --base 2>/dev/null)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$VENV_PATH"
if [[ "$(command -v python)" != "$VENV_PATH"/* ]]; then
    echo "ERROR: conda activate did not take effect, python is $(command -v python)"
    exit 1
fi
export PYTHONPATH=$HYDRAGNN_ROOT:$PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=""
# psi4 scratch files on the node-local disk, removed at the end
export PSI_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/deepdft-psi4-XXXXXX")

cd "$HYDRAGNN_ROOT/examples/deepdft_density" || exit 1
python -u deepdft_density_test.py --log_dir "$HYDRAGNN_ROOT/logs/deepdft-density/test-$SLURM_JOB_ID" --checks $DEEPDFT_CHECKS
STATUS=$?
rm -rf "$PSI_SCRATCH"
exit $STATUS
