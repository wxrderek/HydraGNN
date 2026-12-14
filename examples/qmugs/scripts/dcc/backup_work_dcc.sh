#!/bin/bash
#SBATCH -A youlab
#SBATCH -J QMugs-Backup
#SBATCH -o slurm_output/backup/backup-job-%j.out
#SBATCH -e slurm_output/backup/backup-job-%j.out
#SBATCH -t 12:00:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=8G

# Backup of everything on /work/$USER that cannot be regenerated quickly, to the persistent
# group storage. /work is purged after 75 days by modification time; /hpc/group is not purged
# and has a 7-day snapshot.
#
# The backup mirrors /work/$USER: /work/$USER/<path> is copied to $BACKUP_ROOT/<path>, with no
# renaming. The pickle dataset stores absolute paths to its promolecular matrices under
# /work/$USER/artifacts, so a restore must go back to the same paths. Restore instructions are
# in $BACKUP_ROOT/README.md.
#
# What is copied (BACKUP_ITEMS below):
#   - the repository, including .git, logs/ and the git-ignored folders
#   - the archive
#   - the one preprocessed dataset the baselines were evaluated on, and its promolecular matrices
#   - all of /work/$USER/md17 (MD17 ethanol, not QMugs: SchNOrb database, psi4 wavefunctions, pickle)
#     and its promolecular matrices, added 2026-11-19; rebuilding its wavefunctions takes about
#     100 tasks of 50 minutes
# What is NOT copied: the raw QMugs data (wfns/, structures/, the csv files) and any other
# preprocessed QMugs dataset or artifacts directory, since those can be rebuilt from the raw data.
#
# rsync runs without --delete, so a file deleted on /work stays in the backup. The check at the
# end requires every source file to exist in the backup with the same size. Files modified after
# the backup started are reported but do not fail the job; any other difference does.
#
# LAST_BACKUP.txt is written only when the check passes. The SessionStart hook
# ~/.claude/hooks/work_backup_age.sh reads it to report the age of the last backup.
#
# Submit from examples/qmugs:
#   sbatch scripts/dcc/backup_work_dcc.sh

set -o pipefail

SOURCE_ROOT=${SOURCE_ROOT:-/work/$USER}
BACKUP_ROOT=${BACKUP_ROOT:-/hpc/group/youlab/$USER/work_backup}
HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-$SOURCE_ROOT/HydraGNN}

# paths relative to SOURCE_ROOT
BACKUP_ITEMS=(
    "HydraGNN"
    "HydraGNN_archive"
    "qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle"
    "artifacts/DCC_MODEL-QMugs001_max800_delta_uptr_decodercmp_DATA-QMugs001_max800_delta_uptr_decodercmp"
    "md17"
    "artifacts/DCC_MODEL-MD17ethanol_pbe_def2svp_delta_uptr_overlap_DATA-MD17ethanol_pbe_def2svp_delta_uptr_overlap"
)

# required free space as a multiple of the bytes still to be copied
SPACE_MARGIN=1.2

# this job's own log keeps growing during the check, so it is left out of the comparison
OWN_LOG="HydraGNN/examples/qmugs/slurm_output/backup/backup-job-${SLURM_JOB_ID}.out"

START_EPOCH=$(date +%s)
echo "Backup started: $(date --iso-8601=seconds)"
echo "Source root: $SOURCE_ROOT"
echo "Backup root: $BACKUP_ROOT"
echo "Job ID: ${SLURM_JOB_ID:-none}"

cd "$SOURCE_ROOT" || exit 1

# --- every item must exist ---
for item in "${BACKUP_ITEMS[@]}"; do
    if [ ! -e "$item" ]; then
        echo "ERROR: backup item does not exist: $SOURCE_ROOT/$item"
        exit 1
    fi
done

# --- free space check ---
mkdir -p "$BACKUP_ROOT" || exit 1
SOURCE_BYTES=$(du -sb "${BACKUP_ITEMS[@]}" | awk '{s += $1} END {print s}')
BACKUP_BYTES=$(du -sb "$BACKUP_ROOT" | awk '{print $1}')
FREE_BYTES=$(df -B1 --output=avail "$BACKUP_ROOT" | tail -1 | tr -d ' ')
# bytes already in the backup are not copied again, so only the difference needs space
NEEDED_BYTES=$(awk -v s="$SOURCE_BYTES" -v b="$BACKUP_BYTES" -v m="$SPACE_MARGIN" \
    'BEGIN {d = s - b; if (d < 0) d = 0; printf "%.0f", m * d}')
echo "Source bytes: $SOURCE_BYTES"
echo "Bytes already in backup: $BACKUP_BYTES"
echo "Free bytes on backup filesystem: $FREE_BYTES"
echo "Required free bytes ($SPACE_MARGIN times the difference): $NEEDED_BYTES"
if [ "$FREE_BYTES" -lt "$NEEDED_BYTES" ]; then
    echo "ERROR: not enough free space on $BACKUP_ROOT"
    exit 1
fi

# --- copy ---
# --relative keeps each item's path below SOURCE_ROOT, so the backup mirrors /work/$USER
# --no-group because /hpc/group/youlab forces the group youlab and refuses the /work group dukeusers
echo "===== rsync ====="
rsync -a --no-group --relative --stats "${BACKUP_ITEMS[@]}" "$BACKUP_ROOT/"
RSYNC_STATUS=$?
if [ "$RSYNC_STATUS" -ne 0 ] && [ "$RSYNC_STATUS" -ne 24 ]; then
    # exit status 24 means some source files vanished during the copy, which the check below reports
    echo "ERROR: rsync exited with status $RSYNC_STATUS"
    exit 1
fi

# --- check ---
echo "===== check ====="
SUMMARY_FILE=$(mktemp)
CHECK_FAILED=0
printf "item\tsource_files\tsource_bytes\tbackup_files\tbackup_bytes\tbackup_only_files\tchanged_during_backup\n" > "$SUMMARY_FILE"

for item in "${BACKUP_ITEMS[@]}"; do
    SOURCE_LIST=$(mktemp)
    BACKUP_LIST=$(mktemp)

    # one line per regular file or symlink: relative path, then size in bytes
    (cd "$SOURCE_ROOT" && find "$item" \( -type f -o -type l \) -printf '%p\t%s\n') \
        | awk -F'\t' -v own="$OWN_LOG" '$1 != own' | LC_ALL=C sort > "$SOURCE_LIST"
    (cd "$BACKUP_ROOT" && find "$item" \( -type f -o -type l \) -printf '%p\t%s\n') \
        | awk -F'\t' -v own="$OWN_LOG" '$1 != own' | LC_ALL=C sort > "$BACKUP_LIST"

    # source entries with no identical path and size in the backup
    MISSING=$(LC_ALL=C comm -23 "$SOURCE_LIST" "$BACKUP_LIST")
    BACKUP_ONLY_COUNT=$(LC_ALL=C comm -13 <(cut -f1 "$SOURCE_LIST" | LC_ALL=C sort) <(cut -f1 "$BACKUP_LIST" | LC_ALL=C sort) | wc -l)

    CHANGED_COUNT=0
    if [ -n "$MISSING" ]; then
        while IFS=$'\t' read -r path size; do
            mtime=$(stat -c %Y "$SOURCE_ROOT/$path" 2>/dev/null || echo 0)
            if [ "$mtime" -ge "$START_EPOCH" ]; then
                echo "CHANGED DURING BACKUP: $path"
                CHANGED_COUNT=$((CHANGED_COUNT + 1))
            else
                echo "MISSING OR DIFFERENT IN BACKUP: $path ($size bytes)"
                CHECK_FAILED=1
            fi
        done <<< "$MISSING"
    fi

    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$item" \
        "$(wc -l < "$SOURCE_LIST")" \
        "$(awk -F'\t' '{s += $2} END {printf "%.0f", s}' "$SOURCE_LIST")" \
        "$(wc -l < "$BACKUP_LIST")" \
        "$(awk -F'\t' '{s += $2} END {printf "%.0f", s}' "$BACKUP_LIST")" \
        "$BACKUP_ONLY_COUNT" \
        "$CHANGED_COUNT" >> "$SUMMARY_FILE"

    rm -f "$SOURCE_LIST" "$BACKUP_LIST"
done

column -t -s $'\t' "$SUMMARY_FILE"

if [ "$CHECK_FAILED" -ne 0 ]; then
    echo "ERROR: the backup does not contain every source file; LAST_BACKUP.txt not updated"
    rm -f "$SUMMARY_FILE"
    exit 1
fi

# --- record ---
END_EPOCH=$(date +%s)
{
    echo "backup_completed_epoch=$END_EPOCH"
    echo "backup_completed=$(date -d "@$END_EPOCH" --iso-8601=seconds)"
    echo "backup_started=$(date -d "@$START_EPOCH" --iso-8601=seconds)"
    echo "job_id=${SLURM_JOB_ID:-none}"
    echo "source_root=$SOURCE_ROOT"
    echo "git_branch=$(git -C "$HYDRAGNN_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)"
    echo "git_commit=$(git -C "$HYDRAGNN_ROOT" rev-parse HEAD 2>/dev/null)"
    echo "git_uncommitted_paths=$(git -C "$HYDRAGNN_ROOT" status --porcelain 2>/dev/null | wc -l)"
    echo ""
    cat "$SUMMARY_FILE"
} > "$BACKUP_ROOT/LAST_BACKUP.txt"
rm -f "$SUMMARY_FILE"

# one line per completed backup, so the history is kept
head -4 "$BACKUP_ROOT/LAST_BACKUP.txt" | paste -sd ' ' >> "$BACKUP_ROOT/backup_history.txt"

echo "Backup finished: $(date --iso-8601=seconds)"
echo "Wrote $BACKUP_ROOT/LAST_BACKUP.txt"
