#!/bin/bash
#SBATCH -A youlab
#SBATCH -J MD17-SchurDataLoad
#SBATCH -o slurm_output/dataload/md17-schur-dataload-job-%j.out
#SBATCH -e slurm_output/dataload/md17-schur-dataload-job-%j.out
#SBATCH -t 12:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH -c 12
#SBATCH --mem=128G

# Preprocessing of the MD17 ethanol dataset (NOT QMugs) for the sequential Schur decoder.
# It runs examples/qmugs/qmugs_densmat_train.py unchanged, with the options of
# examples/qmugs/scripts/dcc/qmugs_schur_pre_dcc.sh, except:
#   - --download_config points at examples/md17_densmat/utils/md17_data.json, so the raw files
#     come from /work/$USER/md17 (QMugs layout, written by the build stage of md17_data.py), the pickle is
#     written there too, the sizes file is /work/$USER/md17/densmat_sizes.json, and every
#     sample carries dataset_name "md17"
#   - --inputfile is md17_schur.json, identical to qmugs_schur.json except max_basis_dim 72
#   - the padded dimension is 72, the number of def2-SVP basis functions of ethanol, read from
#     densmat_sizes.json; every snapshot has this size
#   - perc_load is 1.0, all 30,000 snapshots, split 80/10/10 by QMugsDataset._train_val_test_ids
#     with the fixed seed of qmugs_densmat_train.py
#   - the overlap matrix and the number of electrons are always stored
# Each snapshot is one "molecule" with one conformer, conformer_id 00.
#
# Submit from examples/md17_densmat, after the finalize stage of md17_data.py has passed:
#   sbatch scripts/dcc/md17_schur_pre_dcc.sh

function cmd() {
    echo "$@"
    time "$@"
}

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
QMUGS_DIR="$HYDRAGNN_ROOT/examples/qmugs"
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/md17_densmat"
CONFIG="$EXAMPLE_DIR/utils/md17_data.json"

# --- DCC module + conda setup, as in examples/qmugs/scripts/dcc/qmugs_schur_pre_dcc.sh ---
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

# --- runtime environment of qmugs_schur_pre_dcc.sh ---
export MPICH_ENV_DISPLAY=0
export MPICH_VERSION_DISPLAY=0
export MPICH_GPU_SUPPORT_ENABLED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export HYDRAGNN_NUM_WORKERS=1
export HYDRAGNN_USE_VARIABLE_GRAPH_SIZE=1
export HYDRAGNN_AGGR_BACKEND=mpi
export HYDRAGNN_VALTEST=1
export HYDRAGNN_TRACE_LEVEL=0
export HYDRAGNN_MAX_NUM_BATCH=1000
export HYDRAGNN_TASK_PARALLEL_PROPORTIONAL_SPLIT=0
export HYDRAGNN_DDSTORE_METHOD=1
export HYDRAGNN_CUSTOM_DATALOADER=0
MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_IP=$(getent ahostsv4 "$MASTER_HOST" | awk 'NR==1 {print $1}')
export MASTER_ADDR=${MASTER_IP:-$MASTER_HOST}
export MASTER_PORT=${MASTER_PORT:-29501}
export HYDRAGNN_MASTER_ADDR=$MASTER_ADDR
export HYDRAGNN_MASTER_PORT=$MASTER_PORT
export HYDRAGNN_USE_FSDP=0
export HYDRAGNN_FSDP_VERSION=2
export HYDRAGNN_FSDP_STRATEGY=SHARD_GRAD_OP

# ----------------------------------------------------------------------------------------------------
# SET THESE
MD17_MODELNAME=${MD17_MODELNAME:-MD17ethanol_pbe_def2svp_delta_uptr_overlap}
MD17_MAX_DENSITY_MATRIX_SIZE=${MD17_MAX_DENSITY_MATRIX_SIZE:-72}
MD17_PERC_LOAD=${MD17_PERC_LOAD:-1.0}
MD17_PERC_TRAIN=${MD17_PERC_TRAIN:-0.8}
# only used to size the dataloaders during preprocessing; training reads its own
MD17_BATCH_SIZE=${MD17_BATCH_SIZE:-8}
MD17_NUM_EPOCH=${MD17_NUM_EPOCH:-5}
MD17_ARTIFACTS_DIR=${MD17_ARTIFACTS_DIR:-/work/$USER/artifacts/DCC_MODEL-${MD17_MODELNAME}_DATA-${MD17_MODELNAME}}
# 1 builds each graph from the nearest max_neighbours atoms within the radius (--nearest_neighbours)
MD17_NEAREST_NEIGHBOURS=${MD17_NEAREST_NEIGHBOURS:-0}
MD17_GRAPH_ARGS=()
if [ "$MD17_NEAREST_NEIGHBOURS" = "1" ]; then
    MD17_GRAPH_ARGS+=(--nearest_neighbours)
fi

cmd mpirun -np $((SLURM_JOB_NUM_NODES*4)) --map-by ppr:4:node --bind-to none \
    "$QMUGS_DIR/scripts/dcc/mpi_rank_env.sh" \
    python -u "$QMUGS_DIR/qmugs_densmat_train.py" \
    --log=md17-schur-pre-$SLURM_JOB_ID-NN$SLURM_JOB_NUM_NODES-DCC --everyone \
    --inputfile="$EXAMPLE_DIR/md17_schur.json" \
    --download_config="$CONFIG" \
    --artifacts_dir="$MD17_ARTIFACTS_DIR" \
    --batch_size=$MD17_BATCH_SIZE --num_epoch=$MD17_NUM_EPOCH \
    --precision=fp32 \
    --pickle \
    --perc_load=$MD17_PERC_LOAD \
    --perc_train=$MD17_PERC_TRAIN \
    --max_density_matrix_size=$MD17_MAX_DENSITY_MATRIX_SIZE \
    --update_max_padded_dimension \
    --store_overlap_matrix \
    "${MD17_GRAPH_ARGS[@]}" \
    --preonly \
    --streaming_preonly \
    --modelname="$MD17_MODELNAME"
