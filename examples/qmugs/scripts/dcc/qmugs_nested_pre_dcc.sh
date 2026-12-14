#!/bin/bash
#SBATCH -A youlab
#SBATCH -J QMugs-NestedDataLoad
#SBATCH -o slurm_output/dataload/nested-dataload-job-%A_%a.out
#SBATCH -e slurm_output/dataload/nested-dataload-job-%A_%a.out
#SBATCH -t 24:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH -c 12
#SBATCH --mem=256G
#SBATCH --array=0-6%2

# Preprocessing of the seven nested datasets, one per array index. This is a copy of
# scripts/dcc/qmugs_schur_pre_dcc.sh with two differences:
#   - --nested_split, so molecules are selected by QMugsDataset._nested_train_val_test_ids
#     instead of the default random.sample draw
#   - the dataset name, fraction and size cap come from the array index (table below)
# The default preprocessing scripts and their single-dataset behaviour are unchanged.
#
# The nested split gives each molecule a fixed position in one seeded shuffle of all
# molecule IDs, and a fixed train, validation or test label from that position. A dataset
# is the molecules whose position is below the fraction times the number of molecules and
# whose density matrix size is at most the cap. Datasets are therefore nested in both the
# fraction and the cap, and a test molecule is a test molecule in every one of them.
# These datasets are NOT nested with the existing QMugs001_max800_delta_uptr_decodercmp_overlap,
# which was drawn with the default split.
#
#   index  dataset name                          fraction  cap
#   0      QMugs001_max500_delta_uptr_nested     0.01      500
#   1      QMugs005_max500_delta_uptr_nested     0.05      500
#   2      QMugs01_max500_delta_uptr_nested      0.10      500
#   3      QMugs001_max800_delta_uptr_nested     0.01      800
#   4      QMugs005_max800_delta_uptr_nested     0.05      800
#   5      QMugs01_max800_delta_uptr_nested      0.10      800
#   6      QMugs001_max1600_delta_uptr_nested    0.01      1600
#
# Every dataset stores the overlap matrix and the number of electrons (--store_overlap_matrix)
# and pads to its cap (--update_max_padded_dimension). Each one is written to
# /work/$USER/qmugs/<name>.pickle, with nested_split.json (the selected molecules, their
# positions and labels) inside it, and its promolecular matrices to
# /work/$USER/artifacts/DCC_MODEL-<name>_DATA-<name>.
#
# Submit from examples/qmugs:
#   sbatch --array=0 scripts/dcc/qmugs_nested_pre_dcc.sh          # one dataset
#   sbatch --array=1-6%2 scripts/dcc/qmugs_nested_pre_dcc.sh      # the rest, two at a time
# Afterwards check them with scripts/dcc/qmugs_check_nested_dcc.sh.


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

echo "===== LD_LIBRARY_PATH ====="
echo "$LD_LIBRARY_PATH" | tr ':' '\n'

# --- MPI/runtime envs ---
# The MPICH_* variables are Cray MPICH settings and are inert under DCC's OpenMPI.
# They are kept so the two scripts stay line-for-line comparable.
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

# Nothing is trained here, so FSDP is irrelevant; it is set only because the log name
# below records it and the two preprocessing scripts stay comparable.
export HYDRAGNN_USE_FSDP=0
export HYDRAGNN_FSDP_VERSION=2
export HYDRAGNN_FSDP_STRATEGY=SHARD_GRAD_OP

# array tasks that share a node must not share a rendezvous port
export MASTER_PORT=$((29501 + ${SLURM_ARRAY_TASK_ID:-0}))
export HYDRAGNN_MASTER_PORT=$MASTER_PORT

# ----------------------------------------------------------------------------------------------------
# Dataset of this array index

NESTED_NAMES=(
    QMugs001_max500_delta_uptr_nested
    QMugs005_max500_delta_uptr_nested
    QMugs01_max500_delta_uptr_nested
    QMugs001_max800_delta_uptr_nested
    QMugs005_max800_delta_uptr_nested
    QMugs01_max800_delta_uptr_nested
    QMugs001_max1600_delta_uptr_nested
)
NESTED_PERC_LOADS=(0.01 0.05 0.10 0.01 0.05 0.10 0.01)
NESTED_CAPS=(500 500 500 800 800 800 1600)

NESTED_INDEX=${NESTED_INDEX:-$SLURM_ARRAY_TASK_ID}
if [ -z "$NESTED_INDEX" ] || [ "$NESTED_INDEX" -lt 0 ] || [ "$NESTED_INDEX" -ge ${#NESTED_NAMES[@]} ]; then
    echo "ERROR: array index '$NESTED_INDEX' is not in 0..$((${#NESTED_NAMES[@]} - 1))"
    exit 1
fi

NESTED_MODELNAME=${NESTED_NAMES[$NESTED_INDEX]}
NESTED_PERC_LOAD=${NESTED_PERC_LOADS[$NESTED_INDEX]}
NESTED_MAX_DENSITY_MATRIX_SIZE=${NESTED_CAPS[$NESTED_INDEX]}
# 80/10/10 is fixed by the nested split labels; the Python stops on any other value
NESTED_PERC_TRAIN=0.8
# only used to size the dataloaders during preprocessing; training reads its own
NESTED_BATCH_SIZE=${NESTED_BATCH_SIZE:-8}
NESTED_NUM_EPOCH=${NESTED_NUM_EPOCH:-5}

# Same convention as qmugs_schur_pre_dcc.sh: one artifacts directory per dataset
NESTED_ARTIFACTS_DIR=/work/$USER/artifacts/DCC_MODEL-${NESTED_MODELNAME}_DATA-${NESTED_MODELNAME}
NESTED_DATASET_DIR=/work/$USER/qmugs/${NESTED_MODELNAME}.pickle

echo "===== Nested dataset ====="
echo "Array index: $NESTED_INDEX"
echo "Dataset: $NESTED_MODELNAME"
echo "Fraction: $NESTED_PERC_LOAD"
echo "Size cap and padding: $NESTED_MAX_DENSITY_MATRIX_SIZE"
echo "Dataset directory: $NESTED_DATASET_DIR"
echo "Artifacts directory: $NESTED_ARTIFACTS_DIR"

# a partial dataset from a failed run must be removed by hand before rerunning
if [ -e "$NESTED_DATASET_DIR" ]; then
    echo "ERROR: $NESTED_DATASET_DIR already exists; remove it before rerunning this index"
    exit 1
fi

cmd mpirun -np $((SLURM_JOB_NUM_NODES*4)) --map-by ppr:4:node --bind-to none \
    "$EXAMPLE_DIR/scripts/dcc/mpi_rank_env.sh" \
    python -u "$EXAMPLE_DIR/qmugs_densmat_train.py" \
    --log=qmugs-nested-pre-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-NN$SLURM_JOB_NUM_NODES-DCC --everyone \
    --inputfile="$EXAMPLE_DIR/qmugs_schur.json" \
    --artifacts_dir="$NESTED_ARTIFACTS_DIR" \
    --batch_size=$NESTED_BATCH_SIZE --num_epoch=$NESTED_NUM_EPOCH \
    --precision=fp32 \
    --pickle \
    --perc_load=$NESTED_PERC_LOAD \
    --perc_train=$NESTED_PERC_TRAIN \
    --max_density_matrix_size=$NESTED_MAX_DENSITY_MATRIX_SIZE \
    --update_max_padded_dimension \
    --store_overlap_matrix \
    --nested_split \
    --preonly \
    --streaming_preonly \
    --modelname="$NESTED_MODELNAME"
EXIT_STATUS=$?

echo "===== Sizes ====="
du -sb "$NESTED_DATASET_DIR" "$NESTED_ARTIFACTS_DIR" 2>/dev/null
exit $EXIT_STATUS
