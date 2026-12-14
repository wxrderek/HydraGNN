#!/bin/bash
#SBATCH -A youlab
#SBATCH -J DeepDFT-Figs
#SBATCH -o slurm_output/figs/deepdft-density-figs-job-%j.out
#SBATCH -e slurm_output/figs/deepdft-density-figs-job-%j.out
#SBATCH -t 02:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 2
#SBATCH --mem=16G

# Figures of one evaluated DeepDFT run (deepdft_density_figs.py), CPU only, from the saved inference data.
#   DEEPDFT_RUN_DIR, DEEPDFT_FULL_DIR, DEEPDFT_SUBSET_DIR, DEEPDFT_DATASET, DEEPDFT_BEST_EPOCH
# Submitted by deepdft_density_eval_after_dcc.sh with afterok on both inference jobs.

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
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
export MPLBACKEND=Agg
python -u "$HYDRAGNN_ROOT/examples/deepdft_density/deepdft_density_figs.py" \
    --run_dir "$DEEPDFT_RUN_DIR" --full_dir "$DEEPDFT_FULL_DIR" --subset_dir "$DEEPDFT_SUBSET_DIR" \
    --dataset "$DEEPDFT_DATASET" --best_epoch "$DEEPDFT_BEST_EPOCH"
