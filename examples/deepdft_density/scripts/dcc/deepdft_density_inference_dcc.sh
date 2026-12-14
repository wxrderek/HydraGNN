#!/bin/bash
#SBATCH -A youlab
#SBATCH -J DeepDFT-Inference
#SBATCH -o slurm_output/inference/deepdft-density-inference-job-%j.out
#SBATCH -e slurm_output/inference/deepdft-density-inference-job-%j.out
#SBATCH -t 24:00:00
#SBATCH -p youlab-gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G

# Full-grid evaluation of a trained DeepDFT density model (deepdft_density_inference.py), one GPU.
# Results in logs/deepdft-<dataset>-inference-<job id>-<label>/.
#
#   DEEPDFT_MODEL_DIR       training run directory under logs/
#   DEEPDFT_CHECKPOINT      checkpoint file in that directory
#   DEEPDFT_DATASET         md17 or qmugs
#   DEEPDFT_PERC_DOWNSAMPLE 1 for the full test set, 0.1 for the subset of the 1-RDM downstream runs
#   DEEPDFT_REFERENCE_CONFORMERS  optional json list the subset must equal
#   DEEPDFT_MAX_CONFORMERS  optional, first conformers only, for smoke tests
#   DEEPDFT_LABEL           appended to the run name
#
# Submit from examples/deepdft_density:
#   DEEPDFT_MODEL_DIR=... DEEPDFT_CHECKPOINT=... DEEPDFT_DATASET=md17 DEEPDFT_PERC_DOWNSAMPLE=0.1 \
#       sbatch scripts/dcc/deepdft_density_inference_dcc.sh

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/deepdft_density"
DEEPDFT_MODEL_DIR=${DEEPDFT_MODEL_DIR:?set DEEPDFT_MODEL_DIR}
DEEPDFT_CHECKPOINT=${DEEPDFT_CHECKPOINT:?set DEEPDFT_CHECKPOINT}
DEEPDFT_DATASET=${DEEPDFT_DATASET:?set DEEPDFT_DATASET to md17 or qmugs}
DEEPDFT_PERC_DOWNSAMPLE=${DEEPDFT_PERC_DOWNSAMPLE:-1.0}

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
cd "$HYDRAGNN_ROOT" || exit 1
export PYTHONPATH=$PWD:$PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
nvidia-smi -L
# a GPU that fails CUDA initialization makes torch fall back to the CPU (seen on aa25-19, 2026-11-20); stop instead
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: CUDA is not available on $(hostname); not running on the CPU"
    exit 1
fi

EXTRA_ARGS=()
[ -n "${DEEPDFT_REFERENCE_CONFORMERS:-}" ] && EXTRA_ARGS+=(--reference_conformers "$DEEPDFT_REFERENCE_CONFORMERS")
[ -n "${DEEPDFT_MAX_CONFORMERS:-}" ] && EXTRA_ARGS+=(--max_conformers "$DEEPDFT_MAX_CONFORMERS")
LOG_DIR="$HYDRAGNN_ROOT/logs/deepdft-$DEEPDFT_DATASET-inference-$SLURM_JOB_ID${DEEPDFT_LABEL:-}"
python -u "$EXAMPLE_DIR/deepdft_density_inference.py" \
    --model_dir "$DEEPDFT_MODEL_DIR" \
    --checkpoint "$DEEPDFT_CHECKPOINT" \
    --dataset "$DEEPDFT_DATASET" \
    --perc_downsample "$DEEPDFT_PERC_DOWNSAMPLE" \
    --log_dir "$LOG_DIR" \
    "${EXTRA_ARGS[@]}"
