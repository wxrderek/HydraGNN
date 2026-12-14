#!/bin/bash
#SBATCH -A youlab
#SBATCH -J DeepDFT-EvalAfter
#SBATCH -o slurm_output/eval/deepdft-density-eval-after-job-%j.out
#SBATCH -e slurm_output/eval/deepdft-density-eval-after-job-%j.out
#SBATCH -t 00:30:00
#SBATCH -p youlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=2G

# Evaluation chain of one DeepDFT training run, submitted with --dependency=afterany:<training job>, so it
# runs when training ends for any reason. It
#   1. picks the epoch with the lowest finite validation loss in the run's run.log that has a checkpoint
#   2. submits whole-grid inference on the full test set, which also saves the figure data
#   3. submits whole-grid inference on the 300-conformer downstream subset, checked against the MD17 1-RDM list
#   4. submits the figures, afterok on both inference jobs
# Every job is appended to logs/deepdft-density/jobs.tsv; logs/deepdft-density/eval_<run>_submitted marks the
# run as evaluated, so it is evaluated once.
#
#   DEEPDFT_RUN      training run name under logs/
#   DEEPDFT_DATASET  md17 or qmugs
#
# Submit from examples/deepdft_density:
#   DEEPDFT_RUN=<run> DEEPDFT_DATASET=md17 sbatch --dependency=afterany:<training job> scripts/dcc/deepdft_density_eval_after_dcc.sh

set -u
HYDRAGNN_ROOT=${HYDRAGNN_ROOT:-/work/$USER/HydraGNN}
EXAMPLE_DIR="$HYDRAGNN_ROOT/examples/deepdft_density"
LOGS="$HYDRAGNN_ROOT/logs"
RUN_DIR="$LOGS/$DEEPDFT_RUN"
JOBS="$LOGS/deepdft-density/jobs.tsv"
MARKER="$LOGS/deepdft-density/eval_${DEEPDFT_RUN}_submitted"
# faulty GPU, seen 2026-11-20
EXCLUDE=${DEEPDFT_EXCLUDE:---exclude=dcc-youlab-gpu-ferc-s-aa25-19}
case "$DEEPDFT_DATASET" in
    md17) REFERENCE="$LOGS/md17-promolecular-61230363/downstream/conformers.json" ;;
    qmugs) REFERENCE="$LOGS/deepdft-density/reference_conformers_qmugs_59411997.json" ;;
    *) echo "ERROR: DEEPDFT_DATASET must be md17 or qmugs"; exit 1 ;;
esac

if [ -f "$MARKER" ]; then
    echo "already evaluated: $(cat "$MARKER")"
    exit 0
fi
if [ ! -f "$RUN_DIR/run.log" ]; then
    echo "ERROR: no run.log in $RUN_DIR"
    exit 1
fi

# lowest finite validation loss with a checkpoint; a nan or inf validation loss does not match the number pattern
BEST=$(grep -a "Epoch: [0-9]*, Train Loss" "$RUN_DIR/run.log" \
    | sed -n 's/.*Epoch: \([0-9]*\),.*Val Loss: \([0-9][0-9.eE+-]*\),.*/\2 \1/p' \
    | while read -r VAL EPOCH; do
        [ -f "$RUN_DIR/${DEEPDFT_RUN}_epoch_$((10#$EPOCH)).pk" ] && echo "$VAL $((10#$EPOCH))"
    done | sort -g | head -1)
if [ -z "$BEST" ]; then
    echo "ERROR: no finite validation loss with a checkpoint in $RUN_DIR/run.log"
    exit 1
fi
read -r VAL EPOCH <<< "$BEST"
CKPT="$RUN_DIR/${DEEPDFT_RUN}_epoch_$EPOCH.pk"
LAST=$(grep -a "Epoch: [0-9]*, Train Loss" "$RUN_DIR/run.log" | tail -1 | sed -n 's/.*Epoch: \([0-9]*\),.*/\1/p')
echo "best epoch $EPOCH of $DEEPDFT_RUN, validation loss $VAL, last logged epoch $LAST, checkpoint $CKPT"

cd "$EXAMPLE_DIR" || exit 1
SHORT=${DEEPDFT_RUN#deepdft-$DEEPDFT_DATASET-train-}
FULL=$(DEEPDFT_MODEL_DIR="$RUN_DIR" DEEPDFT_CHECKPOINT="$CKPT" DEEPDFT_DATASET="$DEEPDFT_DATASET" DEEPDFT_PERC_DOWNSAMPLE=1.0 \
    DEEPDFT_LABEL="-$SHORT-e$EPOCH-full" sbatch --parsable --nice=500 $EXCLUDE scripts/dcc/deepdft_density_inference_dcc.sh) || exit 1
SUBSET=$(DEEPDFT_MODEL_DIR="$RUN_DIR" DEEPDFT_CHECKPOINT="$CKPT" DEEPDFT_DATASET="$DEEPDFT_DATASET" DEEPDFT_PERC_DOWNSAMPLE=0.1 \
    DEEPDFT_REFERENCE_CONFORMERS="$REFERENCE" DEEPDFT_LABEL="-$SHORT-e$EPOCH-ds" \
    sbatch --parsable --nice=500 $EXCLUDE scripts/dcc/deepdft_density_inference_dcc.sh) || exit 1
FULL_DIR="$LOGS/deepdft-$DEEPDFT_DATASET-inference-$FULL-$SHORT-e$EPOCH-full"
SUBSET_DIR="$LOGS/deepdft-$DEEPDFT_DATASET-inference-$SUBSET-$SHORT-e$EPOCH-ds"
FIGS=$(DEEPDFT_RUN_DIR="$RUN_DIR" DEEPDFT_FULL_DIR="$FULL_DIR" DEEPDFT_SUBSET_DIR="$SUBSET_DIR" DEEPDFT_DATASET="$DEEPDFT_DATASET" \
    DEEPDFT_BEST_EPOCH="$EPOCH" sbatch --parsable --nice=500 $EXCLUDE --dependency=afterok:$FULL:$SUBSET \
    scripts/dcc/deepdft_density_figs_dcc.sh) || exit 1

echo "$FULL $SUBSET $FIGS $DEEPDFT_RUN epoch $EPOCH val $VAL" > "$MARKER"
printf "eval-full-%s\t%s\tbest val %s at epoch %s of %s (last logged epoch %s); inference on the full test set, output %s\n" \
    "$SHORT" "$FULL" "$VAL" "$EPOCH" "$DEEPDFT_RUN" "$LAST" "$FULL_DIR" >> "$JOBS"
printf "eval-ds-%s\t%s\tsame checkpoint; 10 %% downstream subset checked against %s, output %s\n" \
    "$SHORT" "$SUBSET" "$REFERENCE" "$SUBSET_DIR" >> "$JOBS"
printf "figs-%s\t%s\tfigures, afterok on %s and %s, output %s/figs\n" "$SHORT" "$FIGS" "$FULL" "$SUBSET" "$FULL_DIR" >> "$JOBS"
echo "submitted full-test inference $FULL, subset inference $SUBSET, figures $FIGS"
