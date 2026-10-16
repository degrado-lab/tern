#!/bin/bash
# ===========================================================================
# submit_campaign.sh — launch or resume an iterative design campaign on a
# SLURM cluster.
#
# Validates the environment, initialises the campaign if needed, then submits
# generation 0. Each generation runs as its own SLURM job and submits the
# next one on success (see gen_job.sh), so this script returns immediately
# after the first submission.
#
# Usage:
#     ./submit_campaign.sh --config  path/to/config.yaml
#     ./submit_campaign.sh --resume  path/to/campaign_dir
#     ./submit_campaign.sh --config  config.yaml --dry-run
#
# SLURM resources (partition, gres, cpus_per_task, mem, time, account) are
# read from the campaign's own config.yaml — the runtime.slurm block that
# pipeline.config already validates — NOT from flags on this command line.
# Confirm your gres string against `sinfo -o "%P %G"` and set it in
# config.yaml; get this wrong and the job either pends forever (unmatched
# gres) or lands on whatever GPU a generic request happens to satisfy.
#
# Options:
#     --config    FILE    initialise a new campaign from this config
#     --resume    DIR     resume an existing campaign directory
#     --pipe-sif  FILE    orchestrator image (default: $CONTAINERS/designpipe.sif)
#     --bind      SPEC    extra Apptainer bind, repeatable (e.g. /scratch:/scratch)
#     --partition NAME    override config.yaml's runtime.slurm.partition
#     --gres      STRING  override config.yaml's runtime.slurm.gres
#     --cpus      N       override config.yaml's runtime.slurm.cpus_per_task
#     --mem       SIZE    override config.yaml's runtime.slurm.mem
#     --time      HH:MM:SS  override config.yaml's runtime.slurm.time
#     --account   NAME    override config.yaml's runtime.slurm.account
#     --max-chain N       stop after N chained generations (default: 0 = no cap)
#     --dev       DIR     run against a source tree instead of the baked package
#     --dry-run           validate and print the sbatch command, submit nothing
#
# Environment overrides:
#     CONTAINERS      directory holding designpipe.sif  (default: ./containers)
#     DESIGNPIPE_SIF  full path to the orchestrator image (overrides CONTAINERS)
#     EXTRA_BINDS     colon-and-comma Apptainer bind list, same syntax as
#                     --bind, applied to every container invocation. Set this
#                     when your site needs a filesystem that Apptainer does
#                     not auto-bind ($HOME, /tmp and CWD are automatic; a
#                     shared scratch mount usually is not).
#     SLURM_MODULES   space-separated `module load` names to run inside each
#                     job before any container (default: none)
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN_JOB_SCRIPT="$SCRIPT_DIR/gen_job.sh"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CONTAINERS="${CONTAINERS:-$REPO_ROOT/containers}"
PIPE_SIF="${DESIGNPIPE_SIF:-$CONTAINERS/designpipe.sif}"

CONFIG=""
CAMPAIGN=""
PARTITION_OVERRIDE=""
GRES_OVERRIDE=""
CPUS_OVERRIDE=""
MEM_OVERRIDE=""
TIME_OVERRIDE=""
ACCOUNT_OVERRIDE=""
MAX_CHAIN=0
PIPELINE_SRC=""
DRY_RUN=0
EXTRA_BIND_ARGS=()

die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "[submit] $*"; }

# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)    CONFIG="$2";            shift 2 ;;
        --resume)    CAMPAIGN="$2";          shift 2 ;;
        --pipe-sif)  PIPE_SIF="$2";          shift 2 ;;
        --bind)      EXTRA_BIND_ARGS+=("$2"); shift 2 ;;
        --partition) PARTITION_OVERRIDE="$2"; shift 2 ;;
        --gres)      GRES_OVERRIDE="$2";     shift 2 ;;
        --cpus)      CPUS_OVERRIDE="$2";     shift 2 ;;
        --mem)       MEM_OVERRIDE="$2";      shift 2 ;;
        --time)      TIME_OVERRIDE="$2";     shift 2 ;;
        --account)   ACCOUNT_OVERRIDE="$2";  shift 2 ;;
        --max-chain) MAX_CHAIN="$2";         shift 2 ;;
        --dev)       PIPELINE_SRC="$2";      shift 2 ;;
        --dry-run)   DRY_RUN=1;              shift   ;;
        -h|--help)   sed -n '2,47p' "$0"; exit 0 ;;
        *)           die "unknown option: $1" ;;
    esac
done

[[ -n "$CONFIG" || -n "$CAMPAIGN" ]] || die "need --config or --resume (see --help)"
[[ -z "$CONFIG" || -z "$CAMPAIGN" ]] || die "--config and --resume are mutually exclusive"

# Assemble the bind list used for every orchestrator invocation below, and
# passed through to gen_job.sh. Apptainer auto-binds only $HOME, /tmp and
# CWD; a campaign on a shared scratch filesystem needs that mount named
# explicitly, which is what EXTRA_BINDS / --bind are for. The campaign
# directory itself is bound separately once it is known.
BINDS=()
if [[ -n "${EXTRA_BINDS:-}" ]]; then
    IFS=',' read -r -a _env_binds <<< "$EXTRA_BINDS"
    for b in "${_env_binds[@]}"; do
        [[ -n "$b" ]] && BINDS+=(--bind "$b")
    done
fi
for b in "${EXTRA_BIND_ARGS[@]}"; do
    BINDS+=(--bind "$b")
done
# Re-exported to gen_job.sh in the same comma-separated form it arrived in.
EXTRA_BINDS_OUT="${EXTRA_BINDS:-}"
for b in "${EXTRA_BIND_ARGS[@]}"; do
    EXTRA_BINDS_OUT="${EXTRA_BINDS_OUT:+$EXTRA_BINDS_OUT,}$b"
done

# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------
info "preflight checks"

command -v apptainer >/dev/null || die "apptainer not found — check your PATH, or load your site's apptainer/singularity module first"
command -v sbatch    >/dev/null || die "sbatch not found — are you on a login node?"

[[ -f "$PIPE_SIF" ]] || die "orchestrator image missing: $PIPE_SIF
  Build it from the repository root with:
      apptainer build --fakeroot designpipe.sif container/designpipe.def
  then either move it to \$CONTAINERS or pass --pipe-sif /path/to/designpipe.sif"
[[ -x "$GEN_JOB_SCRIPT" ]] || die "gen_job.sh not found or not executable: $GEN_JOB_SCRIPT"

apptainer exec "$PIPE_SIF" python -c "import pipeline" >/dev/null 2>&1 \
    || die "designpipe.sif cannot import the pipeline package — rebuild it"

info "  apptainer   $(apptainer --version)"
info "  designpipe  $PIPE_SIF"

# --------------------------------------------------------------------------
# Initialise or resume
# --------------------------------------------------------------------------
if [[ -n "$CONFIG" ]]; then
    [[ -f "$CONFIG" ]] || die "config not found: $CONFIG"
    CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

    info "initialising campaign from $CONFIG"
    # The config's own directory must be visible to the orchestrator before
    # the campaign root is known — bind it explicitly for these two calls.
    CONFIG_DIR="$(dirname "$CONFIG")"
    # No --submit: the in-process launcher belongs to the local backend.
    apptainer exec "${BINDS[@]}" --bind "$CONFIG_DIR:$CONFIG_DIR" "$PIPE_SIF" \
        python -m pipeline.orchestrate init "$CONFIG"

    CAMPAIGN=$(apptainer exec "${BINDS[@]}" --bind "$CONFIG_DIR:$CONFIG_DIR" "$PIPE_SIF" \
        python -m pipeline.phase campaign-root "$CONFIG" | tail -1)
else
    [[ -d "$CAMPAIGN" ]] || die "campaign directory not found: $CAMPAIGN"
fi

CAMPAIGN="$(cd "$CAMPAIGN" && pwd)"
[[ -f "$CAMPAIGN/config.yaml" ]] || die "no config.yaml in $CAMPAIGN"
[[ -f "$CAMPAIGN/state.json"  ]] || die "no state.json in $CAMPAIGN — initialise with --config first"

# Everything from here reads and writes inside the campaign directory, so
# bind it by the same path inside and out.
BINDS+=(--bind "$CAMPAIGN:$CAMPAIGN")

# A short, stable ID derived from the campaign's absolute path. Job names
# for THIS campaign's chain are design_gen-$CAMPAIGN_ID-g<N> — distinct
# from any other campaign the same user is running, so the double-submit
# guard below and the "stop the chain" command it's paired with only ever
# see this campaign's own jobs. (Before this, every campaign's generation-0
# job was literally named "design_gen", so running two campaigns at once
# always tripped the guard on each other, and "stop the chain" would have
# stopped the wrong one.)
CAMPAIGN_ID=$(printf '%s' "$CAMPAIGN" | sha256sum | cut -c1-10)

case "$CAMPAIGN" in
    "$HOME"/*) info "WARNING: campaign is under \$HOME. Structure prediction output is"
               info "         bulky and home directories are often quota-limited and"
               info "         slow; a scratch or project filesystem is usually better." ;;
    *) : ;;
esac

# --------------------------------------------------------------------------
# SLURM resources — read from config.yaml's runtime.slurm block
#
# config.yaml (the same block pipeline.config validates) is the single
# source of truth for partition/gres/cpus_per_task/mem/time/account. Flags
# on this command line are overrides for a one-off resubmit, not the
# primary way to set these — editing config.yaml is.
# --------------------------------------------------------------------------
# NOTE: one field per line (not tab-joined) is deliberate — see mapfile below.
mapfile -t _CFG_FIELDS < <(
    apptainer exec "${BINDS[@]}" "$PIPE_SIF" python -c '
import sys
from pipeline.config import load_config
config = load_config(sys.argv[1])
runtime = config.raw.get("runtime", {}) or {}
slurm = runtime.get("slurm", {}) or {}
containers = runtime.get("containers", {}) or {}
predictor = runtime.get("predictor", "boltz")
fields = [
    str(slurm.get("partition", "gpu")),
    str(slurm.get("gres", "gpu:1")),
    str(slurm.get("cpus_per_task", 8)),
    str(slurm.get("mem", "96G")),
    str(slurm.get("time", "12:00:00")),
    str(slurm.get("account") or ""),
    str(predictor),
    str(containers.get("mpnn") or ""),
    str(containers.get("esmfold2") or ""),
    str(containers.get("boltz") or ""),
]
for f in fields:
    print(f)
' "$CAMPAIGN/config.yaml"
) || die "could not read the runtime block from $CAMPAIGN/config.yaml"

# Bash's `read -r` with a single-character IFS (e.g. IFS=$'\t') silently
# collapses empty fields, because tab/space/newline are always treated as
# "IFS whitespace" no matter what IFS is set to — consecutive delimiters
# merge and leading/trailing empties vanish. Any campaign with no `account:`
# set (the default in every example config) would see its empty account
# field absorbed, shifting every later field left by one slot and (for a
# default boltz campaign) turning the literal word "boltz" into a bogus
# --account=boltz on sbatch. `mapfile` reads line-by-line instead and
# does not collapse empty lines, so an empty field stays its own element.
[[ "${#_CFG_FIELDS[@]}" -eq 10 ]] || die "internal error: expected 10 fields from the runtime block, got ${#_CFG_FIELDS[@]}"

CFG_PARTITION="${_CFG_FIELDS[0]}"
CFG_GRES="${_CFG_FIELDS[1]}"
CFG_CPUS="${_CFG_FIELDS[2]}"
CFG_MEM="${_CFG_FIELDS[3]}"
CFG_TIME="${_CFG_FIELDS[4]}"
CFG_ACCOUNT="${_CFG_FIELDS[5]}"
CFG_PREDICTOR="${_CFG_FIELDS[6]}"
CFG_MPNN_SIF="${_CFG_FIELDS[7]}"
CFG_ESMFOLD2_SIF="${_CFG_FIELDS[8]}"
CFG_BOLTZ_SIF="${_CFG_FIELDS[9]}"

PARTITION="${PARTITION_OVERRIDE:-$CFG_PARTITION}"
GRES="${GRES_OVERRIDE:-$CFG_GRES}"
CPUS="${CPUS_OVERRIDE:-$CFG_CPUS}"
MEM="${MEM_OVERRIDE:-$CFG_MEM}"
WALLTIME="${TIME_OVERRIDE:-$CFG_TIME}"
ACCOUNT="${ACCOUNT_OVERRIDE:-$CFG_ACCOUNT}"

if [[ "$GRES" == "gpu:1" ]]; then
    info "WARNING: no runtime.slurm.gres set — requesting generic 'gpu:1',"
    info "         which can land on any GPU type the partition offers."
    info "         Set it explicitly in config.yaml, e.g.:"
    info "           gres: gpu:<gpu_type>:1"
    info "         (confirm the exact name via: sinfo -o \"%P %G\")"
fi

# Container images are named in config.yaml rather than discovered, so check
# them here — otherwise a wrong or missing path only surfaces mid-generation,
# after LASErMPNN has already burned GPU time.
[[ -n "$CFG_MPNN_SIF" ]] || die "runtime.containers.mpnn is unset in $CAMPAIGN/config.yaml"
[[ -f "$CFG_MPNN_SIF" ]] || die "sequence-design image not found: $CFG_MPNN_SIF
  Correct runtime.containers.mpnn in $CAMPAIGN/config.yaml"
info "  mpnn        $CFG_MPNN_SIF"

info "  predictor   $CFG_PREDICTOR"
if [[ "$CFG_PREDICTOR" == "esmfold2" ]]; then
    [[ -n "$CFG_ESMFOLD2_SIF" ]] || die "runtime.predictor is 'esmfold2' but runtime.containers.esmfold2 is unset in $CAMPAIGN/config.yaml"
    [[ -f "$CFG_ESMFOLD2_SIF" ]] || die "esmfold2 image not found: $CFG_ESMFOLD2_SIF
  Build it per github.com/magnusbauer/esmfold2-apptainer, or correct
  runtime.containers.esmfold2 in $CAMPAIGN/config.yaml"
    info "  esmfold2    $CFG_ESMFOLD2_SIF"
elif [[ -n "$CFG_BOLTZ_SIF" ]]; then
    [[ -f "$CFG_BOLTZ_SIF" ]] || die "boltz image not found: $CFG_BOLTZ_SIF
  Correct runtime.containers.boltz in $CAMPAIGN/config.yaml, or remove the
  key to run Boltz from the mpnn image."
    info "  boltz       $CFG_BOLTZ_SIF"
fi

info "  partition   $PARTITION"
info "  gres        $GRES"
info "  cpus/mem    $CPUS / $MEM"
info "  time        $WALLTIME"
[[ -n "$ACCOUNT" ]] && info "  account     $ACCOUNT"

info "campaign: $CAMPAIGN"
apptainer exec "${BINDS[@]}" "$PIPE_SIF" \
    python -m pipeline.orchestrate status "$CAMPAIGN" || true

# Refuse to double-submit: a second chain on THIS campaign will race on
# state.json and corrupt the generation counter. Scoped to design_gen-
# $CAMPAIGN_ID- specifically — a chain running for a different campaign
# must not trip this.
RUNNING=$(squeue -u "$USER" -h -o "%j" | grep -c "^design_gen-$CAMPAIGN_ID-" || true)
if [[ "$RUNNING" -gt 0 ]]; then
    info "WARNING: $RUNNING job(s) for THIS campaign are already queued or running:"
    info "         $CAMPAIGN"
    info "         Two chains on the same campaign will corrupt state.json."
    read -r -p "         Submit anyway? [y/N] " ans
    [[ "$ans" == "y" ]] || die "aborted"
fi

# --------------------------------------------------------------------------
# Submit generation 0
# --------------------------------------------------------------------------
mkdir -p "$CAMPAIGN/logs"

SBATCH_ARGS=(
    --job-name="design_gen-$CAMPAIGN_ID-g0"
    --partition="$PARTITION"
    --gres="$GRES"
    --time="$WALLTIME"
    --cpus-per-task="$CPUS"
    --mem="$MEM"
    --requeue
    --output="$CAMPAIGN/logs/gen%j.out"
    --error="$CAMPAIGN/logs/gen%j.err"
    --export="ALL,CAMPAIGN=$CAMPAIGN,PIPE_SIF=$PIPE_SIF,EXTRA_BINDS=$EXTRA_BINDS_OUT,SLURM_MODULES=${SLURM_MODULES:-},PIPELINE_SRC=$PIPELINE_SRC,MAX_CHAIN=$MAX_CHAIN,GEN_JOB_SCRIPT=$GEN_JOB_SCRIPT,CHAIN_DEPTH=0,PARTITION=$PARTITION,GRES=$GRES,CPUS=$CPUS,MEM=$MEM,WALLTIME=$WALLTIME,ACCOUNT=$ACCOUNT"
)

[[ -n "$ACCOUNT" ]] && SBATCH_ARGS+=(--account="$ACCOUNT")

if [[ "$DRY_RUN" -eq 1 ]]; then
    info "dry run — would submit:"
    printf '  sbatch'
    printf ' %q' "${SBATCH_ARGS[@]}" "$GEN_JOB_SCRIPT"
    printf '\n'
    exit 0
fi

JOBID=$(sbatch --parsable "${SBATCH_ARGS[@]}" "$GEN_JOB_SCRIPT")

info "submitted job $JOBID"
info ""
info "Each generation submits the next on success. To follow along:"
info "    squeue -u $USER"
info "    tail -f $CAMPAIGN/logs/gen$JOBID.out"
info "    apptainer exec $PIPE_SIF python -m pipeline.orchestrate status $CAMPAIGN"
info ""
info "To stop the chain (only this campaign's jobs — scancel --name matches"
info "exactly, so a bare 'design_gen' name wouldn't catch later generations"
info "anyway; this greps by campaign ID instead):"
info "    squeue -u $USER -h -o '%i %j' | awk '\$2 ~ /^design_gen-$CAMPAIGN_ID-/ {print \$1}' | xargs -r scancel"
