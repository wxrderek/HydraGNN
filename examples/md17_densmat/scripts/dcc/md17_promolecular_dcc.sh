#!/bin/bash
#SBATCH -A youlab
#SBATCH -J MD17-Promolecular
#SBATCH -o slurm_output/check/md17-promolecular-job-%j.out
#SBATCH -e slurm_output/check/md17-promolecular-job-%j.out
#SBATCH -t 04:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=32G

# Promolecular (SAD) baseline of the MD17 ethanol test set (NOT QMugs), examples/qmugs/promolecular_baseline.py:
# matrix metrics on the full test set, then electron density and dipole on the 10 % subset used by
# the inference runs. Outputs in logs/md17-promolecular-<job id>/{full,downstream}/.
#
# Submit from examples/md17_densmat:
#   MD17_MODEL_CONFIG=<run dir>/config.json sbatch scripts/dcc/md17_promolecular_dcc.sh

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/md17_densmat"
LOG_DIR="$HYDRAGNN_ROOT/logs/md17-promolecular-$SLURM_JOB_ID"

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
export OMP_NUM_THREADS=4
export PSI_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/md17-psi4-XXXXXX")

cd "$EXAMPLE_DIR" || exit 1
python -u ../qmugs/promolecular_baseline.py --model_config "$MD17_MODEL_CONFIG" --log_dir "$LOG_DIR/full" || exit 1
python -u ../qmugs/promolecular_baseline.py --model_config "$MD17_MODEL_CONFIG" --log_dir "$LOG_DIR/downstream" \
    --perc_downsample 0.1 --run_downstream
STATUS=$?
rm -rf "$PSI_SCRATCH"
exit $STATUS
