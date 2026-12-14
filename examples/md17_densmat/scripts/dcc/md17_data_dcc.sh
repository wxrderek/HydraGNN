#!/bin/bash
#SBATCH -A youlab
#SBATCH -J MD17-Data
#SBATCH -o slurm_output/data/md17-data-job-%j.out
#SBATCH -e slurm_output/data/md17-data-job-%j.out
#SBATCH -t 12:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 2
#SBATCH --mem=8G

# Data pipeline of the MD17 ethanol dataset (NOT QMugs), md17_data.py, one stage per job:
#   MD17_STAGE=download: download the SchNOrb archive to /work/$USER/md17/raw, check its sha256
#       against the stored record (or write the record if none exists), extract it, then run the
#       inspect stage. tar -m gives the extracted files the current time, since the archive times
#       are from 2020 and the /work purge removes files by modification time
#   MD17_STAGE=build: psi4 wavefunctions and SDF files, array task k builds snapshots
#       [MD17_START + k * MD17_PER_TASK, min(MD17_START + (k + 1) * MD17_PER_TASK, MD17_STOP)),
#       checks to logs/md17-build-<array job id>/
#   MD17_STAGE=finalize: checks of the build in MD17_BUILD_LOG_DIR, then tarball_assignment.csv and
#       densmat_sizes.json; MD17_OUTPUT_DIR writes them elsewhere instead
#   MD17_STAGE=check: checks of the pickle MD17_PICKLE and its split record, in logs/md17-check-<job id>/
# Preprocessing into the pickle is a separate step, scripts/dcc/md17_schur_pre_dcc.sh.
#
# Submit from examples/md17_densmat:
#   MD17_STAGE=download sbatch --mem=16G -t 02:00:00 scripts/dcc/md17_data_dcc.sh
#   MD17_STAGE=build MD17_STOP=20 MD17_PER_TASK=20 MD17_UNROUNDED_CHECK=1 sbatch --array=0 scripts/dcc/md17_data_dcc.sh
#   MD17_STAGE=build MD17_PER_TASK=300 sbatch --array=0-99 scripts/dcc/md17_data_dcc.sh
#   MD17_STAGE=finalize MD17_BUILD_LOG_DIR=/work/$USER/HydraGNN/logs/md17-build-<array job id> sbatch -c 4 --mem=32G scripts/dcc/md17_data_dcc.sh
#   MD17_STAGE=check sbatch -c 4 --mem=32G -t 04:00:00 scripts/dcc/md17_data_dcc.sh

set -o pipefail

HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
VENV_PATH=${VENV_PATH:-/hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/md17_densmat"
CONFIG=${MD17_DATA_CONFIG:-$EXAMPLE_DIR/utils/md17_data.json}
MD17_STAGE=${MD17_STAGE:-}
MD17_PICKLE=${MD17_PICKLE:-/work/$USER/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle}

echo "Stage: $MD17_STAGE, config $CONFIG, started $(date --iso-8601=seconds)"

# --- download: plain shell, before the environment is loaded ---
if [ "$MD17_STAGE" = "download" ]; then
    URL=$(python3 -c "import json; print(json.load(open('$CONFIG'))['url'])")
    RAW_DIR=$(python3 -c "import json; print(json.load(open('$CONFIG'))['raw_dir'])")
    ARCHIVE="$RAW_DIR/$(basename "$URL")"
    mkdir -p "$RAW_DIR" || exit 1
    cd "$RAW_DIR" || exit 1
    echo "URL: $URL"
    if [ ! -f "$ARCHIVE" ]; then
        wget --no-verbose -O "$ARCHIVE.part" "$URL" || exit 1
        mv "$ARCHIVE.part" "$ARCHIVE"
    fi
    ls -l "$ARCHIVE"
    # no checksum is published, so the first download records one and later downloads must match it
    if [ -f "$ARCHIVE.sha256" ]; then
        sha256sum -c "$ARCHIVE.sha256" || { echo "ERROR: sha256 differs from the stored record"; exit 1; }
    else
        sha256sum "$(basename "$ARCHIVE")" | tee "$ARCHIVE.sha256"
    fi
    tar -tzvf "$ARCHIVE" || exit 1
    tar -xmzf "$ARCHIVE" || exit 1
    ls -l "$RAW_DIR"
fi

# --- DCC module + conda setup, as in examples/qmugs/scripts/dcc ---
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
# psi4 scratch files on the node-local disk, removed at the end
export PSI_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/md17-psi4-XXXXXX")

cd "$EXAMPLE_DIR" || exit 1
if [ "$MD17_STAGE" = "download" ]; then
    python -u md17_data.py --stage inspect --config "$CONFIG"
elif [ "$MD17_STAGE" = "build" ]; then
    MD17_START=${MD17_START:-0}
    MD17_STOP=${MD17_STOP:-30000}
    MD17_PER_TASK=${MD17_PER_TASK:-300}
    MD17_UNROUNDED_CHECK=${MD17_UNROUNDED_CHECK:-0}
    MD17_THREADS=${MD17_THREADS:-$SLURM_CPUS_PER_TASK}
    export OMP_NUM_THREADS=$MD17_THREADS
    TASK=${SLURM_ARRAY_TASK_ID:-0}
    START=$((MD17_START + TASK * MD17_PER_TASK))
    STOP=$((START + MD17_PER_TASK))
    if [ "$STOP" -gt "$MD17_STOP" ]; then
        STOP=$MD17_STOP
    fi
    if [ "$START" -ge "$STOP" ]; then
        echo "task $TASK has no snapshots, range [$START, $STOP)"
        rm -rf "$PSI_SCRATCH"
        exit 0
    fi
    LOG_DIR=${MD17_BUILD_LOG_DIR:-$HYDRAGNN_ROOT/logs/md17-build-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}
    mkdir -p "$LOG_DIR"
    echo "array job ${SLURM_ARRAY_JOB_ID:-none}, task $TASK, snapshots [$START, $STOP), log dir $LOG_DIR"
    EXTRA_ARGS=()
    if [ "$MD17_UNROUNDED_CHECK" = "1" ]; then
        EXTRA_ARGS+=(--unrounded_check --psi4_output "$LOG_DIR/psi4_${START}_${STOP}.out")
    fi
    time python -u md17_data.py --stage build --config "$CONFIG" --start "$START" --stop "$STOP" \
        --log_dir "$LOG_DIR" --threads "$MD17_THREADS" "${EXTRA_ARGS[@]}"
elif [ "$MD17_STAGE" = "finalize" ]; then
    OUTPUT_ARGS=()
    [ -n "${MD17_OUTPUT_DIR:-}" ] && OUTPUT_ARGS+=(--output_dir "$MD17_OUTPUT_DIR")
    python -u md17_data.py --stage finalize --config "$CONFIG" --log_dir "$MD17_BUILD_LOG_DIR" "${OUTPUT_ARGS[@]}"
elif [ "$MD17_STAGE" = "check" ]; then
    python -u md17_data.py --stage check --config "$CONFIG" --basedir "$MD17_PICKLE" --log_dir "$HYDRAGNN_ROOT/logs/md17-check-$SLURM_JOB_ID"
else
    echo "ERROR: set MD17_STAGE to download, build, finalize or check"
    rm -rf "$PSI_SCRATCH"
    exit 1
fi
STATUS=$?
rm -rf "$PSI_SCRATCH"
echo "Finished $(date --iso-8601=seconds), exit status $STATUS"
exit $STATUS
