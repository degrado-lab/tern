#!/bin/bash
# ============================================================================
# bootstrap_node.sh — provision a single GPU machine to run the iterative
# design pipeline under runtime.backend: local.
#
# Idempotent: re-running is safe; already-complete steps are skipped.
# Writes a sentinel file at $HOME/.designpipe_bootstrapped on success.
#
# Usage:
#     bash bootstrap_node.sh
#
# Assumes:
#   - Debian/Ubuntu with an NVIDIA driver and CUDA already installed. Most
#     rented GPU instances ship a PyTorch image that satisfies this; on a
#     lab workstation, install the driver first and check `nvidia-smi`.
#   - passwordless sudo (for apt and the Apptainer .deb)
#   - This repository unpacked at $HOME/designpipe, or PIPELINE_ROOT set
#
# What this installs:
#   1. System packages (git, tmux, curl, fuse2fs for Apptainer)
#   2. Apptainer (from the official GitHub release .deb)
#   3. The sequence-design image (several GB; skipped if already present)
#   4. Miniforge + the pipeline Python package (pandas/numpy/pyyaml/biopython)
#   5. Smoke test (LASErMPNN import inside the image; no GPU required)
#
# Environment overrides:
#     PIPELINE_ROOT        repository location      (default: $HOME/designpipe)
#     MPNN_SIF             where to put the image   (default: $HOME/mpnn.sif)
#     MPNN_SIF_URL         image download URL       (default: see below)
#     MPNN_PYTHON          interpreter inside the image, if LASErMPNN lives in
#                          a virtual environment rather than on PATH
#     APPTAINER_VERSION    Apptainer release to install
#     HF_TOKEN             bearer token, if the image repo is gated
#
# This only provisions the sequence-design side. Running predictor: esmfold2
# additionally needs an ESMFold2 image — see
# github.com/magnusbauer/esmfold2-apptainer — named in your config under
# runtime.containers.esmfold2. Boltz is assumed to ship in the same image as
# LASErMPNN; if yours does not, build or pull it separately and name it under
# runtime.containers.boltz.
# ============================================================================

set -euo pipefail

log() { echo "[$(date +%H:%M:%S)] $*"; }

PIPELINE_ROOT="${PIPELINE_ROOT:-$HOME/designpipe}"
MPNN_SIF="${MPNN_SIF:-$HOME/mpnn.sif}"
SENTINEL="$HOME/.designpipe_bootstrapped"

# Apptainer release to install — update as needed
APPTAINER_VERSION="${APPTAINER_VERSION:-1.3.6}"
APPTAINER_DEB="apptainer_${APPTAINER_VERSION}_amd64.deb"
APPTAINER_URL="https://github.com/apptainer/apptainer/releases/download/v${APPTAINER_VERSION}/${APPTAINER_DEB}"

# A prebuilt LASErMPNN image. Override MPNN_SIF_URL to use your own.
MPNN_SIF_URL="${MPNN_SIF_URL:-https://huggingface.co/benf549/NISE/resolve/main/nise.sif}"

# Interpreter used to launch LASErMPNN inside the image. Leave unset if the
# image puts it on PATH; set it when LASErMPNN is installed into a venv.
MPNN_PYTHON="${MPNN_PYTHON:-}"

if [ -f "$SENTINEL" ]; then
    log "Sentinel $SENTINEL exists; bootstrap already complete. Re-running to update."
fi

# ----------------------------------------------------------------------------
# 1. System packages
# ----------------------------------------------------------------------------
log "Step 1/4: system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq \
    git tmux unzip curl ca-certificates \
    fuse2fs libfuse2   # required by Apptainer's fakeroot/overlay support

# ----------------------------------------------------------------------------
# 2. Apptainer
# ----------------------------------------------------------------------------
log "Step 2/4: Apptainer"
if ! command -v apptainer >/dev/null 2>&1; then
    log "  downloading Apptainer ${APPTAINER_VERSION}..."
    curl -fsSL "$APPTAINER_URL" -o "/tmp/$APPTAINER_DEB"
    sudo dpkg -i "/tmp/$APPTAINER_DEB"
    rm "/tmp/$APPTAINER_DEB"
else
    log "  apptainer $(apptainer --version) already installed"
fi

# ----------------------------------------------------------------------------
# 3. Sequence-design image
# ----------------------------------------------------------------------------
log "Step 3/4: sequence-design image"
if [ -f "$MPNN_SIF" ]; then
    log "  $MPNN_SIF already present ($(du -sh "$MPNN_SIF" | cut -f1))"
else
    log "  downloading $MPNN_SIF_URL (this may take several minutes)..."

    # Set HF_TOKEN before running this script if the repo is gated or
    # private. A token does NOT increase download speed — HuggingFace serves
    # files through a CDN regardless of authentication.
    #     HF_TOKEN=hf_xxxx bash bootstrap_node.sh
    CURL_AUTH_ARGS=()
    if [ -n "${HF_TOKEN:-}" ]; then
        log "  HF_TOKEN is set; adding Authorization header"
        CURL_AUTH_ARGS=(-H "Authorization: Bearer $HF_TOKEN")
    else
        log "  HF_TOKEN not set; attempting unauthenticated download (fine for public repos)"
    fi

    # -C - resumes a partial download if the file already exists but is incomplete
    curl -fSL --progress-bar -C - "${CURL_AUTH_ARGS[@]}" "$MPNN_SIF_URL" -o "$MPNN_SIF"

    # If the server returned an error page instead of the binary, the file will
    # be tiny. Abort early with a useful message rather than a cryptic
    # Apptainer failure later.
    SIF_BYTES=$(wc -c < "$MPNN_SIF")
    if [ "$SIF_BYTES" -lt 1000000 ]; then
        log "  ERROR: downloaded file is only ${SIF_BYTES} bytes — likely an auth error."
        log "  If the repo is gated, re-run with HF_TOKEN=hf_xxxx bash bootstrap_node.sh"
        rm -f "$MPNN_SIF"
        exit 1
    fi

    log "  downloaded $(du -sh "$MPNN_SIF" | cut -f1)"
fi

# Verify the container is valid and locate the LASErMPNN interpreter.
log "  verifying $MPNN_SIF..."
apptainer exec "$MPNN_SIF" true
log "  image OK"

if [ -n "$MPNN_PYTHON" ]; then
    log "  checking the interpreter you specified: $MPNN_PYTHON"
    if ! apptainer exec "$MPNN_SIF" test -x "$MPNN_PYTHON"; then
        log "  ERROR: $MPNN_PYTHON not found inside $MPNN_SIF"
        exit 1
    fi
else
    # Probe for a venv interpreter; fall back to PATH python, which is what
    # the pipeline defaults to when mpnn.mpnn_python is unset.
    log "  locating the LASErMPNN interpreter..."
    MPNN_PYTHON=$(apptainer exec "$MPNN_SIF" \
        find / -maxdepth 6 -name python -path '*/.venv/*' -type f 2>/dev/null \
        | head -1 || true)
    if [ -n "$MPNN_PYTHON" ]; then
        log "  found a virtual environment: $MPNN_PYTHON"
        log "  set mpnn.mpnn_python to this path in your config.yaml"
    else
        MPNN_PYTHON="python"
        log "  no venv found; using 'python' from the image PATH (the default)"
    fi
fi

# ----------------------------------------------------------------------------
# 4. Pipeline Python package
# ----------------------------------------------------------------------------
log "Step 4/4: pipeline Python package"
CONDA_DIR="$HOME/miniforge3"
if [ ! -d "$CONDA_DIR" ]; then
    log "  installing Miniforge..."
    INSTALLER="/tmp/Miniforge3-$(uname)-$(uname -m).sh"
    curl -fsSL \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" \
        -o "$INSTALLER"
    bash "$INSTALLER" -b -p "$CONDA_DIR"
    rm "$INSTALLER"
fi

# Make conda available in this script and all future interactive shells
"$CONDA_DIR/bin/conda" init bash >/dev/null 2>&1 || true
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

# Install the pipeline into its own small env (no PyTorch needed here;
# all heavy compute runs inside the GPU images)
if ! conda env list | awk '{print $1}' | grep -qx "designpipe"; then
    conda create -y -n designpipe python=3.11 \
        numpy pandas pyyaml biopython pip -c conda-forge -q
fi
conda run --no-capture-output -n designpipe \
    pip install --quiet -e "$PIPELINE_ROOT"

# Smoke test: pipeline imports + LASErMPNN import inside the container
log "Smoke test: pipeline imports..."
conda run --no-capture-output -n designpipe python -c "
from pipeline import config, selectors, metric_handlers, score, runners
print('pipeline imports OK')
"

log "Smoke test: LASErMPNN import inside $MPNN_SIF..."
apptainer exec --nv "$MPNN_SIF" "$MPNN_PYTHON" -c "import LASErMPNN; print('LASErMPNN import OK')"

log ""
log "=== Bootstrap complete. ==="
log ""
log "Sequence-design image: $MPNN_SIF"
log "LASErMPNN interpreter: $MPNN_PYTHON (inside the image)"
log ""
log "Use this runtime block in your config.yaml:"
log "    runtime:"
log "      backend: local"
log "      predictor: boltz        # or esmfold2, with containers.esmfold2 set"
log "      containers:"
log "        mpnn: $MPNN_SIF"
log "      local:"
log "        max_wall_hours: 24"
log "        auto_shutdown: false"
if [ "$MPNN_PYTHON" != "python" ]; then
log ""
log "    mpnn:"
log "      mpnn_python: $MPNN_PYTHON"
fi
log ""
log "IMPORTANT: open a new terminal (or run 'source ~/.bashrc') before"
log "using 'conda activate' interactively."
log ""
log "To run a campaign:"
log "    source ~/.bashrc && conda activate designpipe"
log "    python -m pipeline.orchestrate init <config.yaml> --submit"

touch "$SENTINEL"
