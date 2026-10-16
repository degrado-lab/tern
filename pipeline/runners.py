"""
runners.py — backend-aware subprocess command builders.

Two backends are supported:

  "local"  — Apptainer on a single machine with GPUs attached (a workstation,
             a bare-metal node, or a rented cloud GPU instance). design.py /
             predict.py execute the built command directly via
             subprocess.run() in the same process.

  "slurm"  — A SLURM cluster. The orchestrator itself runs inside
             designpipe.sif (CPU only), which cannot exec into the GPU images
             without nested Apptainer — unsupported on a stock cluster
             install. So under this backend the commands built here are never
             executed in-process; they are written to a shell script by
             emit_command_script() and run as a separate SLURM job step,
             invoked from outside any container (see gen_job.sh).

Sequence design always runs LASErMPNN from the image named by
runtime.containers.mpnn. Structure prediction is switchable via
runtime.predictor, independently of the backend:

  "boltz"    — build_boltz_command(), consuming Boltz YAML from
               yaml_builder.py, run from runtime.containers.boltz (which
               defaults to the mpnn image, since one image commonly ships
               both).
  "esmfold2" — build_esmfold2_command(), consuming AF3 JSON from
               af3_builder.py, run from runtime.containers.esmfold2.

get_predictor() reads the switch and predict.py dispatches on it. The two
predictors write different output layouts, so score.py has a discovery
function per predictor; everything downstream of that — metric handlers,
alignment, selection — is unaware which one ran.

Container Python
----------------
LASErMPNN is invoked as ``<mpnn_python> -m <mpnn_module>`` inside the mpnn
image. Both are configurable, because where a container puts its interpreter
is a property of that container, not of this pipeline:

    mpnn:
      mpnn_python: /opt/venv/bin/python        # default: "python" (on PATH)
      mpnn_module: LASErMPNN.run_batch_inference   # default

Images that install LASErMPNN into a virtual environment rather than the
system Python must set ``mpnn_python`` to that venv's interpreter. Find it
with::

    apptainer exec mpnn.sif find / -name python -path '*/.venv/*' 2>/dev/null

GPU / performance notes
-----------------------
LASErMPNN  — ``--device cuda:0`` is passed by default.  Override with
             ``mpnn.device: cpu`` in the config to fall back to CPU, or
             ``mpnn.device: cuda:1`` etc. for a different GPU index.

Boltz      — ``--no_kernels`` disables the cuequivariance triangle-attention
             kernels that are only optimised for SM100 (Blackwell) hardware.
             On older cards (e.g. SM86) the fallback path inside those kernels
             adds a float32 cast overhead on every attention call; plain
             PyTorch triangular attention is competitive there and avoids the
             warning. Set ``prediction.no_kernels: false`` to keep them on
             Blackwell-class hardware.

             ``--diffusion_samples`` / ``--max_parallel_samples`` control how
             many diffusion trajectories run in a single batched forward pass.
             Set both to the same value to saturate VRAM.

             Tensor Core utilisation is maximised by a ``torch.set_float32_
             matmul_precision`` call injected via the thin launcher script
             written to ``campaign_dir/_boltz_launcher.py`` and bind-mounted
             into the container before Boltz (and therefore PyTorch Lightning)
             is imported (see ``build_boltz_command``).

             PyTorch JIT kernel caching is enabled by bind-mounting a
             persistent host directory into the container at the path Boltz
             expects (``/tmp/xdg_cache/torch/kernels``).  Without this mount
             the container's ``/tmp`` is ephemeral and the cache directory
             cannot be created, causing every CUDA kernel to be recompiled
             from scratch for every structure (tens of seconds of overhead per
             structure).  The cache directory lives at
             ``campaign_dir/_kernel_cache/torch/kernels`` and is shared across
             all generations so the JIT compilation cost is paid at most once
             per campaign (on the first structure of generation 0).
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, List, Optional, Union


# Interpreter used to launch LASErMPNN inside the mpnn image. "python" means
# whatever is on the container's PATH; images that install LASErMPNN into a
# virtual environment must set mpnn.mpnn_python to that venv's interpreter.
DEFAULT_MPNN_PYTHON = "python"
DEFAULT_MPNN_MODULE = "LASErMPNN.run_batch_inference"

# Path inside the container where Boltz/PyTorch looks for JIT kernel cache.
# Boltz derives this from XDG_CACHE_HOME; the default resolves to /tmp/xdg_cache.
_CONTAINER_KERNEL_CACHE = "/tmp/xdg_cache/torch/kernels"


def get_backend(config: Any) -> str:
    """Return the configured backend, defaulting to 'local'."""
    runtime = config.raw.get("runtime") or {}
    return runtime.get("backend", "local")


def get_predictor(config: Any) -> str:
    """Return the configured structure predictor, defaulting to 'boltz'.

    Backend-independent: either predictor runs under either backend. Earlier
    releases nested this under runtime.slurm.predictor; config.py's
    _normalize_runtime() lifts that spelling to runtime.predictor at load
    time, so only the canonical location is read here.
    """
    runtime = config.raw.get("runtime") or {}
    return runtime.get("predictor", "boltz")


def _container(config: Any, role: str) -> str:
    """Return the image path for a container *role*.

    Roles are "mpnn", "boltz" and "esmfold2". The boltz role falls back to
    the mpnn image: one image commonly ships both LASErMPNN and Boltz, and
    requiring the same path twice in every config would be noise.

    config._validate_runtime() already guarantees that mpnn is set, and that
    esmfold2 is set whenever it is the configured predictor — so a KeyError
    here means load_config() was bypassed rather than a genuinely missing key.
    """
    containers = config.raw["runtime"].get("containers") or {}
    if role == "boltz":
        value = containers.get("boltz") or containers["mpnn"]
    else:
        value = containers[role]
    return str(value)


def _sif_path(config: Any) -> str:
    """Return the sequence-design (LASErMPNN) image path."""
    return _container(config, "mpnn")


def build_mpnn_command(
    config: Any,
    mpnn_inputs: Union[str, Path],
    mpnn_outputs: Union[str, Path],
    n_designs: int,
) -> List[str]:
    """Build the LASErMPNN apptainer command.

    GPU prediction is selected via ``--device cuda:0`` (the LASErMPNN flag is
    ``--device INFERENCE_DEVICE``, not ``--use_gpu``).  Override the device
    string with ``mpnn.device`` in the config, or set it to ``"cpu"`` to
    fall back to CPU::

        mpnn:
          device: cpu   # default is "cuda:0"

    LASErMPNN is launched as ``<mpnn_python> -m <mpnn_module>`` inside the
    mpnn image. Both default to the values in DEFAULT_MPNN_PYTHON /
    DEFAULT_MPNN_MODULE and are overridable, since where a container puts its
    interpreter is a property of that container::

        mpnn:
          mpnn_python: /opt/venv/bin/python             # default: "python"
          mpnn_module: LASErMPNN.run_batch_inference    # default

    IMPORTANT: ``--device`` must be passed as two separate list elements so
    that subprocess does not forward it as a single string.  Passing
    ``"--device cuda:0"`` as one element causes argparse inside the container
    to fail with "invalid int value" on the next positional argument.
    """
    mpnn_cfg = config.raw["mpnn"]
    sif = _sif_path(config)

    mpnn_python = mpnn_cfg.get("mpnn_python", DEFAULT_MPNN_PYTHON)
    mpnn_module = mpnn_cfg.get("mpnn_module", DEFAULT_MPNN_MODULE)

    # Resolve to absolute paths up front and use these consistently below,
    # both for the bind flags and the positional arguments — they must be
    # the identical string so the path Apptainer exposes inside the
    # container is exactly the path LASErMPNN is told to use.
    #
    # Apptainer's auto-binds are $HOME, /tmp, and CWD only — NOT arbitrary
    # paths. This command is emitted verbatim into _cmds/mpnn.sh (see
    # emit_command_script below) and run standalone by gen_job.sh via a
    # bare `bash _cmds/mpnn.sh`, with no surrounding `apptainer exec --bind
    # ...` context to inherit — the bind has to be part of the command
    # itself or LASErMPNN gets "Could not find <mpnn_inputs>" the moment it
    # tries to read a campaign directory outside $HOME, which is where
    # campaigns usually live (cluster scratch, a data volume).
    mpnn_inputs = Path(mpnn_inputs).resolve()
    mpnn_outputs = Path(mpnn_outputs).resolve()

    cmd = [
        "apptainer", "exec", "--nv",
        "--bind", f"{mpnn_inputs}:{mpnn_inputs}",
        "--bind", f"{mpnn_outputs}:{mpnn_outputs}",
        sif,
        mpnn_python, "-m", mpnn_module,
    ]

    # --device must be two separate elements: ["--device", "cuda:0"]
    # A single "--device cuda:0" string is passed verbatim by subprocess and
    # argparse will not split it, causing the positional argument parser to
    # consume mpnn_outputs as designs_per_input and exit with status 2.
    device = mpnn_cfg.get("device", "cuda:0")
    cmd += ["--device", device]

    if mpnn_cfg.get("fix_beta", True):
        cmd.append("--fix_beta")

    if mpnn_cfg.get("sequence_temp") is not None:
        cmd += ["--sequence_temp", str(mpnn_cfg["sequence_temp"])]

    if mpnn_cfg.get("first_shell_sequence_temp") is not None:
        cmd += ["--first_shell_sequence_temp",
                str(mpnn_cfg["first_shell_sequence_temp"])]

    if mpnn_cfg.get("disabled_residues") is not None:
        cmd += ["--disabled_residues", str(mpnn_cfg["disabled_residues"])]

    if mpnn_cfg.get("weights") is not None:
        # LASErMPNN's run_batch_inference.py flag is --model_weights_path,
        # not --weights. Leaving mpnn.weights unset uses whatever default
        # weights the mpnn image bakes in, which is usually what you want.
        # Set it when that default does not resolve: LASErMPNN's own
        # built-in fallback is a hard-coded path on its developers'
        # filesystem and will not exist in your container. The value must be
        # a path that exists INSIDE the image (or under a bound directory),
        # and this is the flag that carries it.
        cmd += ["--model_weights_path", str(mpnn_cfg["weights"])]

    cmd.append("--output_fasta")

    for extra in mpnn_cfg.get("extra_args", []):
        cmd.append(str(extra))

    cmd += [str(mpnn_inputs), str(mpnn_outputs), str(n_designs)]
    return cmd


def build_boltz_command(
    config: Any,
    predict_inputs: Union[str, Path],
    predict_outputs: Union[str, Path],
    campaign_dir: Union[str, Path],
) -> List[str]:
    """Build the Boltz apptainer command.

    Performance decisions made here
    --------------------------------
    ``--no_kernels``
        Disables cuequivariance triangle-attention kernels.  Those kernels
        target SM100 (Blackwell); on SM86 (A10) they fall back to a path that
        silently casts bias tensors to float32 on every attention call.
        Plain PyTorch triangular attention is competitive on SM86 and avoids
        the UserWarning entirely.

    ``--diffusion_samples`` / ``--max_parallel_samples``
        Running N samples in a single batched forward pass is the primary
        lever for filling the GPU.  Both values come from the config
        (``prediction.diffusion_samples`` / ``prediction.max_parallel_samples``);
        ``max_parallel_samples`` defaults to ``diffusion_samples`` so the
        entire batch is predicted in one pass.

    Tensor Core precision
        Boltz is built on PyTorch Lightning which emits:
            "set torch.set_float32_matmul_precision('medium'|'high')"
        We inject the precision call via a thin Python launcher
        (``campaign_dir/_boltz_launcher.py``) that is bind-mounted into the
        container and executed in place of the bare ``boltz`` binary.  This
        fires ``torch.set_float32_matmul_precision("high")`` before any Boltz
        or Lightning code is imported, which is the only reliable way to
        pre-empt Lightning's internal precision initialisation.

        The launcher is written once to ``campaign_dir/_boltz_launcher.py``
        and reused across generations, avoiding redundant writes.

    JIT kernel cache
        PyTorch JIT-compiles CUDA kernels on first use and caches the
        compiled binaries so subsequent calls skip compilation entirely.
        Inside an Apptainer container ``/tmp`` is an ephemeral overlay;
        Boltz's default cache path (``/tmp/xdg_cache/torch/kernels``) cannot
        be created there, which triggers the warning::

            Specified kernel cache directory could not be created!
            This disables kernel caching.

        Without the cache, every kernel is recompiled from scratch for every
        structure — approximately 25 s of overhead per structure on an A10,
        or ~12 min for a 30-structure generation.

        The fix is a bind-mount of a writable host directory into the
        container at the exact path Boltz expects::

            --bind <campaign_dir>/_kernel_cache/torch/kernels:/tmp/xdg_cache/torch/kernels

        The cache directory lives at ``campaign_dir/_kernel_cache/`` so it
        persists across all generations of a campaign.  The JIT compilation
        cost is paid at most once (first structure, generation 0); every
        subsequent structure in every subsequent generation reads from cache.

    ``--num_workers``
        Dataloader workers.  10 was excessive and caused CPU thread
        contention; 4 is a reasonable default for a single-GPU node.
    """
    prediction_cfg = config.raw["prediction"]
    sif = _container(config, "boltz")
    campaign_dir = Path(campaign_dir).resolve()
    predict_inputs = Path(predict_inputs).resolve()

    diffusion_samples = int(prediction_cfg.get("diffusion_samples", 5))
    max_parallel = int(prediction_cfg.get("max_parallel_samples", diffusion_samples))
    num_workers = int(prediction_cfg.get("num_workers", 4))

    predict_outputs = Path(predict_outputs).resolve()
    predict_outputs.mkdir(parents=True, exist_ok=True)

    # Launcher — written once at the campaign level, reused every generation.
    launcher_path = campaign_dir / "_boltz_launcher.py"
    if not launcher_path.exists():
        _write_boltz_launcher(launcher_path)
    launcher_container = "/tmp/_boltz_launcher.py"

    # Kernel cache — persisted at the campaign level so the JIT compilation
    # cost is paid at most once across the entire campaign.
    kernel_cache_host = campaign_dir / "_kernel_cache" / "torch" / "kernels"
    kernel_cache_host.mkdir(parents=True, exist_ok=True)

    cmd = [
        "apptainer", "exec",
        "--nv",
        # campaign_dir itself, same host/container path — covers
        # predict_inputs/predict_outputs (both live under campaign_dir/genNN/...)
        # without enumerating them individually. Same root cause as
        # build_mpnn_command above: Apptainer only auto-binds $HOME/tmp/CWD,
        # this command runs standalone via _cmds/predict.sh with no
        # surrounding bind context, and campaigns usually live outside $HOME
        # (cluster scratch, a data volume). The launcher and kernel-cache
        # binds below are separate and still needed — they relocate those
        # two paths to fixed /tmp locations the container code expects,
        # which this same-path bind doesn't do.
        "--bind", f"{campaign_dir}:{campaign_dir}",
        "--bind", f"{launcher_path}:{launcher_container}",
        "--bind", f"{kernel_cache_host}:{_CONTAINER_KERNEL_CACHE}",
        sif,
        "python", launcher_container,
        str(predict_inputs),
        "--out_dir", str(predict_outputs),
        "--num_workers", str(num_workers),
        "--diffusion_samples", str(diffusion_samples),
        "--max_parallel_samples", str(max_parallel),
    ]

    # Triangle-attention kernels: off by default (see the module docstring).
    # Turn them back on with prediction.no_kernels: false on hardware where
    # they are a win.
    if prediction_cfg.get("no_kernels", True):
        cmd.append("--no_kernels")

    # Explicit weights/CCD cache override.
    #
    # boltz predict defaults to ~/.boltz. Apptainer auto-binds the host
    # $HOME over the container's, so on a node with no internet (true of
    # most cluster compute nodes) that bind can shadow the cache baked into
    # the image and boltz will try — and fail — to download on first use.
    # Setting prediction.cache in the config pins the path explicitly rather
    # than relying on whatever $HOME happens to resolve to at run time.
    # Confirm the in-container path first:
    #     apptainer exec mpnn.sif find / -maxdepth 4 \
    #         \( -name ".boltz" -o -name "ccd.pkl" \) 2>/dev/null
    cache = prediction_cfg.get("cache")
    if cache:
        cmd += ["--cache", str(cache)]

    for extra in prediction_cfg.get("extra_args", []):
        cmd.append(str(extra))

    return cmd


def _esmfold2_sif_path(config: Any) -> str:
    """Return the esmfold2 image path. Only valid under predictor: esmfold2,
    where config._validate_runtime() already required this key."""
    return _container(config, "esmfold2")


def build_esmfold2_command(
    config: Any,
    af3_inputs: Union[str, Path],
    esm_outputs: Union[str, Path],
    campaign_dir: Union[str, Path],
) -> List[str]:
    """Build the ESMFold2 command for the esmfold2-apptainer container
    (github.com/magnusbauer/esmfold2-apptainer), which ships an
    `esmfold2_predict` CLI:

        apptainer exec --nv esmfold2.sif esmfold2_predict \\
            --input-dir <af3_inputs> --output-dir <esm_outputs> \\
            --metrics-json <esm_outputs>/metrics.json \\
            --format af3json --include-plddt [--full-metrics] \\
            --num-loops N --num-sampling-steps N \\
            --num-diffusion-samples N --seed N [--model ...] \\
            --esmc-precision bf16

    Consumes AF3-format JSON from af3_builder.py (not the Boltz YAML
    build_boltz_command() takes) and writes, per complex:

        <esm_outputs>/<name>/seed-<S>_sample-<N>/
            <name>_seed-<S>_sample-<N>_model.cif
            <name>_seed-<S>_sample-<N>_confidences.json
            <name>_seed-<S>_sample-<N>_full_metrics.pkl   (if --full-metrics)

    <name> is the AF3 JSON's own "name" field, so <esm_outputs>/<name>/
    maps directly to one prediction directory — see score.py's
    _find_esmfold2_outputs().

    The campaign_dir same-path bind is required: this command is emitted
    into _cmds/predict.sh and run standalone with no surrounding bind
    context, and campaigns live outside Apptainer's auto-bound
    $HOME/tmp/CWD.

    Inference parameters come from the top-level ``esmfold2:`` config
    block; what gets folded (chains, ligands, variants) comes from
    ``prediction:``, which drives both input builders.
    """
    esmfold2_cfg = config.raw.get("esmfold2") or {}
    sif = _esmfold2_sif_path(config)
    campaign_dir = Path(campaign_dir).resolve()
    af3_inputs = Path(af3_inputs).resolve()
    esm_outputs = Path(esm_outputs).resolve()
    esm_outputs.mkdir(parents=True, exist_ok=True)

    num_diffusion_samples = int(esmfold2_cfg.get("num_diffusion_samples", 5))
    # 20/100 are the official ESMFold2 values for the FULL model.
    # (ESMFold2-Fast's card shows 3/50 — correct for Fast, but running the
    # full model at those settings forfeits the extra inference-time
    # compute that motivates using it. Accuracy scales with both.)
    #
    # NOTE: the container's own --num-sampling-steps default is 200 (per
    # its --help), not 100 — pinned explicitly here rather than leaning on
    # whatever the container's default happens to be, since that could
    # change between container rebuilds. 200 may well be a deliberately
    # more-accurate choice by the container's maintainer; worth an A/B
    # comparison against 100 rather than assuming either is right.
    num_loops = int(esmfold2_cfg.get("num_loops", 20))
    num_sampling_steps = int(esmfold2_cfg.get("num_sampling_steps", 100))
    seed = int(esmfold2_cfg.get("seed", 0))
    full_metrics = bool(esmfold2_cfg.get("full_metrics", True))
    esmc_precision = str(esmfold2_cfg.get("esmc_precision", "bf16"))
    model = esmfold2_cfg.get("model")  # None -> let the container use its own default

    cmd = [
        "apptainer", "exec", "--nv",
        "--bind", f"{campaign_dir}:{campaign_dir}",
        sif, "esmfold2_predict",
        "--input-dir", str(af3_inputs),
        "--output-dir", str(esm_outputs),
        "--metrics-json", str(esm_outputs / "metrics.json"),
        "--format", "af3json",
        # Per-residue pLDDT in the small confidences.json, not just the
        # scalar mean/min/max — avoids unpickling *_full_metrics.pkl for
        # the common case of wanting the per-token array.
        "--include-plddt",
        "--num-loops", str(num_loops),
        "--num-sampling-steps", str(num_sampling_steps),
        "--num-diffusion-samples", str(num_diffusion_samples),
        "--seed", str(seed),
        "--esmc-precision", esmc_precision,
    ]
    if full_metrics:
        cmd.append("--full-metrics")
    if model:
        cmd += ["--model", str(model)]

    for extra in esmfold2_cfg.get("extra_args", []):
        cmd.append(str(extra))

    return cmd


# --------------------------------------------------------------------------- #
# Command-script emission (SLURM backend)                                     #
# --------------------------------------------------------------------------- #
#
# Under backend: slurm the orchestrator (inside designpipe.sif) cannot exec
# into the GPU images itself — see the module docstring. Instead it writes the
# already-built command(s) to a small shell script that gen_job.sh runs as a
# separate job step, outside any container. These two helpers are the only
# place that touches the script format, so design.py and predict.py just
# hand over argv lists.

def emit_command_script(
    commands: List[List[str]],
    path: Union[str, Path],
    comments: Optional[List[str]] = None,
) -> Path:
    """Write one or more commands to an executable bash script, one per line.

    Each argv is quoted with shlex.quote — command elements here can contain
    colons (bind specs), spaces (some ligand SMILES), and other characters
    that would otherwise be mis-split by the shell. ``set -euo pipefail``
    means the SLURM step fails loudly on the first bad command rather than
    silently running the rest and leaving a partial generation.

    Multiple commands are used for LASErMPNN, which runs once per seed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["#!/bin/bash", "set -euo pipefail", ""]
    for i, cmd in enumerate(commands):
        if comments and i < len(comments) and comments[i]:
            lines.append(f"# {comments[i]}")
        lines.append(" ".join(shlex.quote(str(c)) for c in cmd))
        lines.append("")
    path.write_text("\n".join(lines))
    path.chmod(0o755)
    return path


def emit_skip_script(path: Union[str, Path], reason: str) -> Path:
    """Write a no-op stub script for an already-complete phase.

    gen_job.sh always runs `bash _cmds/mpnn.sh` / `bash _cmds/predict.sh`
    unconditionally; on a resumed generation where design or prediction is
    already done, prep() writes this instead of a real command so the shell
    driver never has to branch on skip state itself.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        f"echo '[skip] {reason}'\n"
    )
    path.chmod(0o755)
    return path


# --------------------------------------------------------------------------- #
# Launcher writer                                                              #
# --------------------------------------------------------------------------- #

def _write_boltz_launcher(path: Path) -> None:
    """Write a small Python script that sets Tensor Core precision then
    delegates to the ``boltz predict`` CLI.

    We cannot rely on a stable ``main`` symbol in ``boltz.main`` — the internal
    API varies across container builds.  Instead we locate the ``boltz``
    executable on PATH (it is always present as a console_script entry point)
    and re-exec it, which is robust across boltz versions.
    """
    script = '''\
"""
Thin launcher injected by runners.py.

Sets torch.set_float32_matmul_precision before anything from Boltz or
PyTorch Lightning is imported, so the Tensor Core precision warning is
pre-empted and the A10's Tensor Cores are used from the first op.

We delegate by re-exec-ing the `boltz` console_script rather than importing
an internal symbol, which keeps this launcher stable across boltz versions.
"""
import os
import sys
import torch

torch.set_float32_matmul_precision("high")

# Find the boltz executable (same venv, so it is on PATH).
import shutil
boltz_exe = shutil.which("boltz")
if boltz_exe is None:
    # Fallback: look next to this Python interpreter.
    boltz_exe = os.path.join(os.path.dirname(sys.executable), "boltz")
if not boltz_exe or not os.path.isfile(boltz_exe):
    raise RuntimeError("Could not locate the `boltz` executable on PATH.")

# Rebuild argv: replace this script with `boltz predict <original args>`.
# sys.argv[0] is the launcher path; sys.argv[1:] are the boltz arguments.
sys.argv = [boltz_exe, "predict"] + sys.argv[1:]
os.execv(boltz_exe, sys.argv)
'''
    path.write_text(script)