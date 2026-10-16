#!/bin/bash
# ============================================================================
# run_node.sh — convenience: bootstrap (if needed), init a campaign, launch.
#
# Usage:
#     bash run_node.sh <config.yaml>
#
# Assumes:
#   - This script lives at $PIPELINE_ROOT/pipeline/node/run_node.sh
#   - config.yaml has runtime.backend: local
# ============================================================================

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config.yaml>"
    exit 2
fi
CONFIG="$1"

PIPELINE_ROOT="${PIPELINE_ROOT:-$HOME/designpipe}"
SENTINEL="$HOME/.designpipe_bootstrapped"

# Bootstrap if not already done
if [ ! -f "$SENTINEL" ]; then
    bash "$PIPELINE_ROOT/pipeline/node/bootstrap_node.sh"
fi

# Source conda (works whether or not this is an interactive shell)
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate designpipe

# Init + submit (orchestrate handles the nohup spawn for backend: local)
python -m pipeline.orchestrate init "$CONFIG" --submit

echo
echo "Campaign launched. Useful follow-ups:"
echo "    python -m pipeline.orchestrate status <campaign_dir>"
echo "    tail -f <campaign_dir>/logs/campaign.log"
