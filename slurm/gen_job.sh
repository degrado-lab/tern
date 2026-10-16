#!/bin/bash
# ===========================================================================
# gen_job.sh — run ONE generation of the iterative design pipeline, then
# submit the next generation as a separate dependent job.
#
# Not launched directly. Use submit_campaign.sh, which validates the
# environment and exports the variables this script expects.
#
# Phase layout (all on one GPU node, sibling containers, never nested):
#     1  designpipe.sif   prep-design      seeds -> B-factor-marked PDBs
#     2  mpnn image --nv  LASErMPNN        sequence design
#     3  designpipe.sif   post-design      design_manifest.csv
#     4  designpipe.sif   prep-predict     predictor input files
#     5  predictor --nv   boltz / esmfold2 structure prediction
#     6  designpipe.sif   post-predict     verify all predictions landed
#     7  designpipe.sif   score-advance    metrics, filter, select, next seeds
#     8  sbatch           chain to gen N+1
#
# Phases 2 and 5 run whatever command the orchestrator emitted into
# $GEN_DIR/_cmds/{mpnn,predict}.sh — including that command's own
# `apptainer exec` invocation and binds. Which image each one names is a
# config question (runtime.containers), not a question for this script.
#
# Each phase is idempotent: a requeued job resumes rather than restarting.
#
# The #SBATCH lines below are fallback defaults only. Every real submission
# — the first, from submit_campaign.sh, and every chained one, from this
# script's own resubmission further down — passes --partition/--gres/
# --cpus-per-task/--mem/--time explicitly, which always takes precedence
# over these pragmas. They only apply if this script is somehow queued
# directly, which isn't a supported way to run it.
# ===========================================================================

#SBATCH --job-name=design_gen
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

set -euo pipefail

# --------------------------------------------------------------------------
# Inputs (exported by submit_campaign.sh)
# --------------------------------------------------------------------------
CAMPAIGN="${CAMPAIGN:?CAMPAIGN not set — launch via submit_campaign.sh}"
PIPE_SIF="${PIPE_SIF:?PIPE_SIF not set}"

# Same formula submit_campaign.sh used for its own job-name and double-submit
# guard — recomputed here (not passed via --export) since it's a pure
# function of $CAMPAIGN and both scripts already have that. Needed so this
# script's own chained resubmission below names generation N+1 the same way
# generation 0 was named, keeping the whole chain identifiable as one
# campaign — see submit_campaign.sh for why that distinction matters.
CAMPAIGN_ID=$(printf '%s' "$CAMPAIGN" | sha256sum | cut -c1-10)
# SLURM does not expose the path of the submitted script, and $0 inside a
# batch job points at a spooled copy that is deleted when the job ends.
# submit_campaign.sh exports the real path so each generation can resubmit.
GEN_JOB_SCRIPT="${GEN_JOB_SCRIPT:?GEN_JOB_SCRIPT not set — launch via submit_campaign.sh}"
PIPELINE_SRC="${PIPELINE_SRC:-}"          # optional dev override
MAX_CHAIN="${MAX_CHAIN:-0}"               # 0 = no cap, chain until complete
EXTRA_BINDS="${EXTRA_BINDS:-}"            # comma-separated Apptainer bind specs
SLURM_MODULES="${SLURM_MODULES:-}"        # space-separated `module load` names

# Resolved by submit_campaign.sh from config.yaml's runtime.slurm block (or
# a CLI override) and passed through via --export. Re-read here — not just
# used by the #SBATCH pragmas above — because the self-chaining sbatch call
# below must pass these explicitly: a chained job does NOT inherit the
# #SBATCH pragma header's values, only whatever this script's own sbatch
# invocation specifies. Without this, generation 1 onward would silently
# fall back to the pragma header's defaults (no --gres line at all, i.e.
# no GPU request) rather than what config.yaml actually asked for.
PARTITION="${PARTITION:-gpu}"
GRES="${GRES:-gpu:1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-96G}"
WALLTIME="${WALLTIME:-12:00:00}"
ACCOUNT="${ACCOUNT:-}"

LOGDIR="$CAMPAIGN/logs"
mkdir -p "$LOGDIR"

log() { echo "[$(date '+%F %T')] [gen_job:$SLURM_JOB_ID] $*"; }

# --------------------------------------------------------------------------
# Preemption / walltime handling
#
# SLURM sends SIGUSR1 120 s before the walltime limit (--signal above), and
# SIGTERM on preemption. Neither is a failure: every phase resumes, so the
# right response is to requeue and let the next allocation pick up where this
# one stopped. The trap exists mainly to leave a breadcrumb in the log —
# --requeue does the actual work.
# --------------------------------------------------------------------------
on_interrupt() {
    log "WARNING: received termination signal; job will requeue."
    log "         state.json writes are atomic, so the campaign is consistent."
    exit 0
}
trap on_interrupt USR1 TERM

# --------------------------------------------------------------------------
# Environment
#
# Site module loads are opt-in via SLURM_MODULES, because module names are
# site-specific and a hard-coded list is either wrong or noisy everywhere
# else. A failed load is logged and tolerated: Apptainer supplies the GPU
# stack via --nv, so these are usually a convenience rather than a
# requirement.
# --------------------------------------------------------------------------
if [[ -n "$SLURM_MODULES" ]]; then
    for m in $SLURM_MODULES; do
        module load "$m" || log "NOTE: 'module load $m' failed, continuing"
    done
fi

# Apptainer auto-binds $HOME, /tmp and CWD only. The campaign directory is
# bound by its own path so paths inside the container match paths outside;
# anything else the site needs (a shared scratch mount) comes from
# EXTRA_BINDS.
BINDS=(--bind "$CAMPAIGN:$CAMPAIGN")
if [[ -n "$EXTRA_BINDS" ]]; then
    IFS=',' read -r -a _extra <<< "$EXTRA_BINDS"
    for b in "${_extra[@]}"; do
        [[ -n "$b" ]] && BINDS+=(--bind "$b")
    done
fi

# Node-local scratch for churn, when the site provides it. Cleaned up on exit.
NODE_SCRATCH_ROOT="${NODE_SCRATCH_ROOT:-${TMPDIR:-/tmp}}"
NODE_TMP="$NODE_SCRATCH_ROOT/designpipe_$USER/job_${SLURM_JOB_ID:-$$}"
if mkdir -p "$NODE_TMP" 2>/dev/null; then
    BINDS+=(--bind "$NODE_TMP:/localtmp")
    trap 'rm -rf "$NODE_TMP"' EXIT
else
    log "NOTE: node-local scratch at $NODE_SCRATCH_ROOT unavailable, using shared storage only"
fi

# Optional: run against a working copy instead of the baked-in package.
PIPE_ENV=()
if [[ -n "$PIPELINE_SRC" ]]; then
    log "dev override: PYTHONPATH -> $PIPELINE_SRC"
    BINDS+=(--bind "$PIPELINE_SRC:/src")
    PIPE_ENV=(--env PYTHONPATH=/src)
fi

run_pipe() {
    srun -u apptainer exec "${BINDS[@]}" "${PIPE_ENV[@]}" "$PIPE_SIF" \
        python -m pipeline.phase "$@"
}

# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------
log "campaign : $CAMPAIGN"
log "node     : $(hostname)"
log "gpu      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"

GEN=$(run_pipe current-generation "$CAMPAIGN" 2>/dev/null | tail -1)
log "generation: $GEN"

# design.prep()/predict.prep() write _cmds/mpnn.sh and _cmds/predict.sh under
# the PER-GENERATION directory (campaign_dir/gen{N:02d}/_cmds/...), not the
# campaign root — genNN changes every generation, so this can't be computed
# until GEN is known. printf's %02d must match Python's f"gen{n:02d}" exactly.
GEN_DIR="$CAMPAIGN/$(printf 'gen%02d' "$GEN")"

# --------------------------------------------------------------------------
# Phases
#
# _cmds/mpnn.sh and _cmds/predict.sh live under $GEN_DIR (this generation's
# directory), not $CAMPAIGN — see GEN_DIR above. They carry their own
# `apptainer exec --nv <image> ...` invocation, including (for Boltz) the
# launcher bind and the persistent JIT kernel-cache bind, already fully
# resolved at prep() time — nothing below needs to export path variables
# for them to pick up.
# --------------------------------------------------------------------------

log "--- PHASE 1/7: prep-design ---"
run_pipe prep-design "$CAMPAIGN"

log "--- PHASE 2/7: LASErMPNN ---"
srun -u bash "$GEN_DIR/_cmds/mpnn.sh"

log "--- PHASE 3/7: post-design ---"
run_pipe post-design "$CAMPAIGN"

log "--- PHASE 4/7: prep-predict ---"
run_pipe prep-predict "$CAMPAIGN"

log "--- PHASE 5/7: structure prediction ---"
srun -u bash "$GEN_DIR/_cmds/predict.sh"

log "--- PHASE 6/7: post-predict ---"
run_pipe post-predict "$CAMPAIGN"

log "--- PHASE 7/7: score-advance ---"
run_pipe score-advance "$CAMPAIGN"

# --------------------------------------------------------------------------
# Chain to the next generation
#
# `should-continue` exits 0 to continue, 3 when generation >= max_generations.
# Any other non-zero exit is a real error and must not silently stop the
# campaign, so it is distinguished here.
# --------------------------------------------------------------------------
set +e
run_pipe should-continue "$CAMPAIGN"
CONTINUE_RC=$?
set -e

case "$CONTINUE_RC" in
    0)
        NEXT_CHAIN=$(( ${CHAIN_DEPTH:-0} + 1 ))
        if [[ "$MAX_CHAIN" -gt 0 && "$NEXT_CHAIN" -ge "$MAX_CHAIN" ]]; then
            log "chain depth cap ($MAX_CHAIN) reached; stopping."
            log "resume with: bash submit_campaign.sh --resume $CAMPAIGN"
            exit 0
        fi
        log "submitting generation $((GEN + 1)) as a dependent job"
        ACCOUNT_ARG=()
        [[ -n "$ACCOUNT" ]] && ACCOUNT_ARG=(--account="$ACCOUNT")
        sbatch \
            --dependency="afterok:$SLURM_JOB_ID" \
            --job-name="design_gen-$CAMPAIGN_ID-g$((GEN + 1))" \
            --partition="$PARTITION" \
            --gres="$GRES" \
            --cpus-per-task="$CPUS" \
            --mem="$MEM" \
            --time="$WALLTIME" \
            "${ACCOUNT_ARG[@]}" \
            --output="$LOGDIR/gen%j.out" \
            --error="$LOGDIR/gen%j.err" \
            --export="ALL,CHAIN_DEPTH=$NEXT_CHAIN,PARTITION=$PARTITION,GRES=$GRES,CPUS=$CPUS,MEM=$MEM,WALLTIME=$WALLTIME,ACCOUNT=$ACCOUNT,EXTRA_BINDS=$EXTRA_BINDS,SLURM_MODULES=$SLURM_MODULES" \
            "$GEN_JOB_SCRIPT"
        ;;
    3)
        log "campaign complete (reached max_generations)."
        run_pipe finalize "$CAMPAIGN" || log "NOTE: finalize step failed"
        ;;
    *)
        log "ERROR: should-continue exited $CONTINUE_RC — chain halted."
        log "       Inspect: apptainer exec $PIPE_SIF python -m pipeline.orchestrate status $CAMPAIGN"
        exit "$CONTINUE_RC"
        ;;
esac

log "done."
