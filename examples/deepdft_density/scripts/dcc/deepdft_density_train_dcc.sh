#!/bin/bash
#SBATCH -A youlab
#SBATCH -J DeepDFT-Train
#SBATCH -o slurm_output/train/deepdft-density-train-job-%j.out
#SBATCH -e slurm_output/train/deepdft-density-train-job-%j.out
#SBATCH -t 48:00:00
#SBATCH -p youlab-gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G

# Training of the DeepDFT density model (deepdft_density_train.py). One GPU and 2 molecules per step,
# as in the reference; DEEPDFT_GPUS sets more ranks on one node (submit with a matching --gres and
# --ntasks-per-node), each with DEEPDFT_BATCH_SIZE molecules.
#
#   DEEPDFT_CONFIG    config file in this directory, e.g. deepdft_painn.json
#   DEEPDFT_DATASET   md17 or qmugs
#   DEEPDFT_NUM_EPOCH, DEEPDFT_BATCH_SIZE, DEEPDFT_RUN_LABEL (appended to the run name)
#   HYDRAGNN_MAX_NUM_BATCH is not set unless given, so an epoch is a full pass over the training set
#
# Submit from examples/deepdft_density:
#   DEEPDFT_CONFIG=deepdft_painn.json DEEPDFT_DATASET=md17 DEEPDFT_NUM_EPOCH=1 HYDRAGNN_MAX_NUM_BATCH=5 \
#       sbatch scripts/dcc/deepdft_density_train_dcc.sh

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/deepdft_density"
DEEPDFT_CONFIG=${DEEPDFT_CONFIG:?set DEEPDFT_CONFIG}
DEEPDFT_DATASET=${DEEPDFT_DATASET:?set DEEPDFT_DATASET to md17 or qmugs}
DEEPDFT_GPUS=${DEEPDFT_GPUS:-1}
DEEPDFT_BATCH_SIZE=${DEEPDFT_BATCH_SIZE:-2}
DEEPDFT_NUM_EPOCH=${DEEPDFT_NUM_EPOCH:-10}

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
nvidia-smi -L
# a GPU that fails CUDA initialization makes torch fall back to the CPU (seen on aa25-19, 2026-11-20); stop instead
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "ERROR: CUDA is not available on $(hostname); not running on the CPU"
    exit 1
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export HYDRAGNN_NUM_WORKERS=1
export HYDRAGNN_USE_VARIABLE_GRAPH_SIZE=1
export HYDRAGNN_AGGR_BACKEND=mpi
export HYDRAGNN_VALTEST=1
export HYDRAGNN_TRACE_LEVEL=0
export HYDRAGNN_USE_FSDP=0
MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_IP=$(getent ahostsv4 "$MASTER_HOST" | awk 'NR==1 {print $1}')
export MASTER_ADDR=${MASTER_IP:-$MASTER_HOST}
# a port per job, since several one-GPU jobs can share a node
export MASTER_PORT=${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}
export HYDRAGNN_MASTER_ADDR=$MASTER_ADDR
export HYDRAGNN_MASTER_PORT=$MASTER_PORT

RUN_NAME=deepdft-$DEEPDFT_DATASET-train-$SLURM_JOB_ID-$(basename "$DEEPDFT_CONFIG" .json)${DEEPDFT_RUN_LABEL:-}
echo "run name: $RUN_NAME, config $DEEPDFT_CONFIG, dataset $DEEPDFT_DATASET, $DEEPDFT_GPUS GPUs, batch size $DEEPDFT_BATCH_SIZE per rank, $DEEPDFT_NUM_EPOCH epochs, HYDRAGNN_MAX_NUM_BATCH=${HYDRAGNN_MAX_NUM_BATCH:-unset}"
# DEEPDFT_GPU_SAMPLES=1 records the GPU memory once per second, for profiling
if [ "${DEEPDFT_GPU_SAMPLES:-0}" = "1" ]; then
    nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv -l 1 \
        > "$HYDRAGNN_ROOT/logs/deepdft-density/gpu_$SLURM_JOB_ID.csv" 2>&1 &
fi
mpirun -np "$DEEPDFT_GPUS" --map-by ppr:"$DEEPDFT_GPUS":node --bind-to none \
    "$HYDRAGNN_ROOT/examples/qmugs/scripts/dcc/mpi_rank_env.sh" \
    python -u "$EXAMPLE_DIR/deepdft_density_train.py" \
    --inputfile="$EXAMPLE_DIR/$DEEPDFT_CONFIG" \
    --dataset="$DEEPDFT_DATASET" \
    --log="$RUN_NAME" \
    --batch_size="$DEEPDFT_BATCH_SIZE" \
    --num_epoch="$DEEPDFT_NUM_EPOCH"
