#!/bin/bash
#SBATCH -A youlab
#SBATCH -J MD17-PhiSNetTrain
#SBATCH -o slurm_output/phisnet_train/md17-phisnet-train-job-%j.out
#SBATCH -e slurm_output/phisnet_train/md17-phisnet-train-job-%j.out
#SBATCH -t 48:00:00
#SBATCH -p youlab-gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH -c 12
#SBATCH --mem=48G

# aa25-19 has a faulty GPU 3, as noted in md17_schur_dcc.sh

#SBATCH --exclude=dcc-youlab-gpu-ferc-s-aa25-19

# MD17 ethanol (NOT QMugs) training with the PhiSNet backbone and its block-wise matrix head.
# This is md17_schur_dcc.sh without the Schur decoder arguments: the config md17_phisnet.json has an
# enabled PhiSNetMatrixHead block, the variables are prefixed PHISNET_, the run name starts with
# md17-phisnet-train-. Submit from examples/md17_densmat:
#
#   sbatch scripts/dcc/md17_phisnet_dcc.sh
#   PHISNET_NUM_EPOCH=1 HYDRAGNN_MAX_NUM_BATCH=20 sbatch scripts/dcc/md17_phisnet_dcc.sh    (smoke test)

function cmd() {
    echo "$@"
    time "$@"
}

# --- Paths (override with environment variables if needed) ---
HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
echo "HydraGNN root: $HYDRAGNN_ROOT"

# The environment lives OUTSIDE the repository. The VAST filesystem backing /work
# rejects filenames containing * ? : |, and psi4's libint ships basis sets such as
# 6-31g**.g94, so it cannot be installed under /work.
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/qmugs"
MD17_DIR="$HYDRAGNN_ROOT/examples/md17_densmat"

# --- DCC module + conda setup ---

# load_dcc_modules begins with 'module purge' and then loads CUDA, OpenMPI, cmake and
# Anaconda3. It MUST run before any conda activation: the purge unloads Anaconda3 and
# tears down the conda shell function, which would silently leave us on system Python.
source "$HYDRAGNN_ROOT/installation_other/module_loads_dcc.sh"
load_dcc_modules 12.8

# Clear any conda state inherited from the calling shell. If the caller already had
# an environment active, CONDA_PREFIX/CONDA_SHLVL are inherited here, but the
# 'module purge' above tore down the conda that set them. 'conda activate' would then
# see CONDA_PREFIX already equal to the target, treat it as a no-op reactivation, and
# leave the module Anaconda3 python first on PATH -- every import fails while the
# script still reports success.
unset CONDA_SHLVL CONDA_PREFIX CONDA_PREFIX_1 CONDA_PREFIX_2 CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda command not found."
    exit 1
fi

CONDA_BASE=$(conda info --base 2>/dev/null)
if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
else
    eval "$($CONDA_BASE/bin/conda shell.bash hook)"
fi

if [ ! -d "$VENV_PATH" ]; then
    echo "ERROR: VENV_PATH does not exist: $VENV_PATH"
    echo "Set VENV_PATH to your DCC HydraGNN conda env path."
    exit 1
fi

echo "Virtual environment path: $VENV_PATH"
conda activate "$VENV_PATH"

# Assert the activation actually took effect (see the CONDA_* note above).
if [[ "$(command -v python)" != "$VENV_PATH"/* ]]; then
    echo "ERROR: conda activate did not take effect."
    echo "       python resolves to: $(command -v python)"
    echo "       expected it under:  $VENV_PATH"
    exit 1
fi

cd "$HYDRAGNN_ROOT" || exit 1
export PYTHONPATH=$PWD:$PYTHONPATH

echo "===== Module List ====="
module list

echo "===== Check ====="
which python
# ADIOS2 is deliberately NOT installed on DCC; qmugs always uses pickle datasets and
# hydragnn guards the adios2 import. Report its absence instead of failing.
python -c "import adios2; print(adios2.__version__, adios2.__file__)" 2>/dev/null \
    || echo "adios2: NOT INSTALLED (expected on DCC; qmugs uses pickle datasets)"
python -c "import torch; print(torch.__version__, torch.__file__)"
python -c "import psi4; print(psi4.__version__)"
python -c "import hydragnn"
python -c "from hydragnn.decoders import PhiSNetMatrixModel; print('PhiSNet matrix head importable')"

echo "===== GPUs ====="
nvidia-smi -L

echo "===== LD_LIBRARY_PATH ====="
echo "$LD_LIBRARY_PATH" | tr ':' '\n'

# --- MPI/runtime envs ---
# The MPICH_* variables are Cray MPICH settings and are inert under DCC's OpenMPI.
# They are kept so the two scripts stay line-for-line comparable. Note in particular
# that MPI on DCC is NOT CUDA-aware: the CUDA-aware OpenMPI module is broken (missing
# UCX libraries), so mpi4py transfers stage through host memory. HydraGNN moves
# gradients over torch.distributed/NCCL, so this affects throughput, not correctness.
export MPICH_ENV_DISPLAY=0
export MPICH_VERSION_DISPLAY=0
export MPICH_GPU_SUPPORT_ENABLED=1
export PYTHONNOUSERSITE=1

# A5000s have no NVLink on these nodes. If NCCL stalls during rendezvous, uncomment:
# export NCCL_P2P_DISABLE=1

export OMP_NUM_THREADS=8
export HYDRAGNN_NUM_WORKERS=1
export HYDRAGNN_USE_VARIABLE_GRAPH_SIZE=1
export HYDRAGNN_AGGR_BACKEND=mpi
export HYDRAGNN_VALTEST=1

export HYDRAGNN_TRACE_LEVEL=0
# overridable here, unlike in qmugs_schur_dcc.sh, so a smoke test can run a few batches only
export HYDRAGNN_MAX_NUM_BATCH=${HYDRAGNN_MAX_NUM_BATCH:-1000}
export HYDRAGNN_TASK_PARALLEL_PROPORTIONAL_SPLIT=0

export HYDRAGNN_DDSTORE_METHOD=1
export HYDRAGNN_CUSTOM_DATALOADER=0

# Distributed rendezvous for torch/c10d
MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_IP=$(getent ahostsv4 "$MASTER_HOST" | awk 'NR==1 {print $1}')
if [ -z "$MASTER_IP" ]; then
    MASTER_IP="$MASTER_HOST"
fi
export MASTER_ADDR="$MASTER_IP"
export MASTER_PORT=${MASTER_PORT:-29501}
export HYDRAGNN_MASTER_ADDR=$MASTER_ADDR
export HYDRAGNN_MASTER_PORT=$MASTER_PORT

# The decoder is a wrapper composed around the backbone and has only been run under DDP.
# Its unused Base heads are frozen so DDP with find_unused_parameters=False accepts them;
# FSDP sharding of the wrapper is untested. Leave this at 0 until a DDP run is healthy.
export HYDRAGNN_USE_FSDP=0
export HYDRAGNN_FSDP_VERSION=2
export HYDRAGNN_FSDP_STRATEGY=FULL_SHARD

# NaN guard, read at hydragnn/train/train_validate_test.py:689-690. Both default to off, so
# leaving them alone reproduces the unguarded runs exactly. Set them on the sbatch command
# line, e.g.
#
#   HYDRAGNN_SKIP_NONFINITE_STEP=1 sbatch scripts/dcc/qmugs_schur_dcc.sh
#
# HYDRAGNN_SKIP_NONFINITE_STEP=1 takes the gradient norm before every optimizer step, and if
# it is not finite it logs the epoch, batch, rank, grad_norm, loss and the batch's ChEMBL ids,
# then skips the step instead of writing NaN into the weights. All ranks agree on the verdict
# through an MPI allreduce, so no rank steps while another skips.
#
# HYDRAGNN_CLIP_GRAD_NORM=<x> additionally rescales the gradient to norm x. Leave it at 0
# while measuring: clipping changes what the run learns, and the first question is only
# whether grad_norm reads inf (a magnitude overflowed) or nan (a 0/0 in some backward).
#
# HYDRAGNN_GRAD_NORM_STRIDE=<n> logs the gradient norm every n batches even when it is finite.
# A norm that creeps up over epochs means a slow blow-up; one that is flat and then jumps in a
# single step means one bad batch. The loss shows neither.
export HYDRAGNN_SKIP_NONFINITE_STEP=${HYDRAGNN_SKIP_NONFINITE_STEP:-0}
export HYDRAGNN_CLIP_GRAD_NORM=${HYDRAGNN_CLIP_GRAD_NORM:-0}
export HYDRAGNN_GRAD_NORM_STRIDE=${HYDRAGNN_GRAD_NORM_STRIDE:-0}

# ----------------------------------------------------------------------------------------------------
# SET THESE
#
# PHISNET_MODELNAME is the MD17 dataset shared with the dense head and the Schur decoder, so the routes
# differ only in the model. PHISNET_BATCH_SIZE is per rank; 32 per rank needs 11.4 GB per A5000 at the
# paper's size (examples/qmugs/phisnet/REPORT-2026-11-20.md, profile P).

PHISNET_MODELNAME=${PHISNET_MODELNAME:-MD17ethanol_pbe_def2svp_delta_uptr_overlap}
PHISNET_MAX_DENSITY_MATRIX_SIZE=${PHISNET_MAX_DENSITY_MATRIX_SIZE:-72}
PHISNET_UPDATE_MAX_PADDED_DIMENSION=${PHISNET_UPDATE_MAX_PADDED_DIMENSION:-1}
PHISNET_PERC_LOAD=${PHISNET_PERC_LOAD:-1.0}
PHISNET_PERC_TRAIN=${PHISNET_PERC_TRAIN:-0.8}
PHISNET_BATCH_SIZE=${PHISNET_BATCH_SIZE:-32}
PHISNET_NUM_EPOCH=${PHISNET_NUM_EPOCH:-50}
PHISNET_PRECISION=${PHISNET_PRECISION:-fp32}

PHISNET_SIZE_AWARE_ARGS=()
if [ -n "${PHISNET_MAX_DENSITY_MATRIX_SIZE:-}" ]; then
    PHISNET_SIZE_AWARE_ARGS+=(--max_density_matrix_size="$PHISNET_MAX_DENSITY_MATRIX_SIZE")
fi
if [ "$PHISNET_UPDATE_MAX_PADDED_DIMENSION" = "1" ]; then
    PHISNET_SIZE_AWARE_ARGS+=(--update_max_padded_dimension)
fi

# optional, as in md17_schur_dcc.sh: learning rate to use after loading a checkpoint
PHISNET_EXTRA_ARGS=()
if [ -n "${PHISNET_LEARNING_RATE_OVERRIDE:-}" ]; then
    PHISNET_EXTRA_ARGS+=(--learning_rate_override="$PHISNET_LEARNING_RATE_OVERRIDE")
fi

PHISNET_RUN_NAME=md17-phisnet-train-$SLURM_JOB_ID-NN$SLURM_JOB_NUM_NODES-DCC${MD17_RUN_LABEL:-}

# launched with mpirun as in md17_schur_dcc.sh, see the notes there
cmd mpirun -np $((SLURM_JOB_NUM_NODES*4)) --map-by ppr:4:node --bind-to none \
    "$EXAMPLE_DIR/scripts/dcc/mpi_rank_env.sh" \
    python -u "$EXAMPLE_DIR/qmugs_densmat_train.py" \
    --log="$PHISNET_RUN_NAME" --everyone \
    --inputfile="${PHISNET_INPUTFILE:-$MD17_DIR/md17_phisnet.json}" \
    --download_config="$MD17_DIR/utils/md17_data.json" \
    --batch_size=$PHISNET_BATCH_SIZE --num_epoch=$PHISNET_NUM_EPOCH \
    --precision=$PHISNET_PRECISION \
    --pickle \
    --perc_load=$PHISNET_PERC_LOAD \
    --perc_train=$PHISNET_PERC_TRAIN \
    "${PHISNET_SIZE_AWARE_ARGS[@]}" \
    "${PHISNET_EXTRA_ARGS[@]}" \
    --modelname="$PHISNET_MODELNAME"
