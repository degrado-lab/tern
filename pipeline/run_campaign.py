"""
run_campaign.py — inline foreground loop driver (local backend only).

For backends that don't have an external job queue — runtime.backend ==
'local' — this script loops over generations in a single foreground
process, calling run_one_generation() with submit_next=False.

Under backend: slurm there is no foreground loop: gen_job.sh chains one
SLURM job per generation via `sbatch --dependency=afterok`, and
write_completion_tarball() below is called from pipeline/phase.py's
'finalize' subcommand once the chain reaches max_generations, instead of
from this module's run_campaign().

Resume is automatic: the script re-reads state.json before each iteration, so
ctrl-C + re-launch picks up where it left off. design.run / predict.run /
score.run all skip work that has already completed.

Usage:
    python -m pipeline.run_campaign <campaign_dir>

Optional flags:
    --max-wall-hours N         abort cleanly if total wall time exceeds N hours
                               (config.runtime.local.max_wall_hours overrides this default)
    --dry-run                  pass through to run_one_generation (skip subprocess calls)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Optional

from .config import load_config
from .run_generation import run_one_generation
from .state import read_state


def run_campaign(
    campaign_dir: Path,
    max_wall_hours: Optional[float] = None,
    dry_run: bool = False,
    _clock=None,          # injectable for testing; default: time.monotonic
) -> None:
    if _clock is None:
        _clock = time.monotonic
    campaign_dir = Path(campaign_dir).resolve()
    config_path = campaign_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")

    config = load_config(config_path)

    runtime = config.raw.get("runtime") or {}
    backend = runtime.get("backend", "local")
    if backend != "local":
        raise RuntimeError(
            f"run_campaign.py is the local in-process foreground loop; this "
            f"campaign's runtime.backend is {backend!r}. Under the SLURM "
            f"backend, generations are driven by gen_job.sh via "
            f"'python -m pipeline.phase <subcommand>', not this module."
        )

    # Resolve max_wall_hours: CLI > config > default(24h)
    lam = runtime.get("local") or {}
    if max_wall_hours is None:
        max_wall_hours = float(lam.get("max_wall_hours", 24.0))
    auto_shutdown = bool(lam.get("auto_shutdown", False))

    start = _clock()
    max_seconds = max_wall_hours * 3600

    print(f"[run_campaign] starting loop in {campaign_dir}")
    print(f"[run_campaign] max_wall_hours = {max_wall_hours}")
    print(f"[run_campaign] auto_shutdown  = {auto_shutdown}")

    while True:
        state = read_state(campaign_dir)
        gen = int(state["generation"])

        if gen >= config.max_generations:
            print(
                f"[run_campaign] reached max_generations "
                f"({config.max_generations}); campaign complete."
            )
            break

        elapsed = _clock() - start
        if elapsed >= max_seconds:
            print(
                f"[run_campaign] reached max_wall_hours ({max_wall_hours}h); "
                f"stopping before gen {gen}. Resume by re-running this command."
            )
            break

        print(
            f"\n[run_campaign] --- starting gen {gen} "
            f"(elapsed: {elapsed/3600:.2f}h / {max_wall_hours}h) ---"
        )
        run_one_generation(campaign_dir, dry_run=dry_run)

    # Completion artefacts
    write_completion_tarball(campaign_dir)

    if auto_shutdown and not dry_run:
        print("[run_campaign] auto_shutdown enabled; scheduling 'sudo shutdown -h +5'.")
        try:
            subprocess.run(["sudo", "shutdown", "-h", "+5"], check=False)
        except Exception as e:
            print(f"[run_campaign] WARNING: auto-shutdown failed: {e}")


def write_completion_tarball(campaign_dir: Path) -> None:
    """
    Bundle the small, essential outputs (ledger, state, winners, metrics csv,
    aligned PDBs) into COMPLETE.tar.gz for easy scp.  Excludes the bulky
    mpnn_outputs/ and predict_outputs/ subdirs.

    Public: called both from run_campaign() (local) and from
    pipeline/phase.py's 'finalize' subcommand (SLURM).
    """
    target = campaign_dir / "COMPLETE.tar.gz"
    if target.exists():
        target.unlink()

    def keep(path: Path) -> bool:
        # Exclude heavy intermediate outputs; keep aligned/, metrics.csv, etc.
        for skip in ("mpnn_outputs", "predict_outputs", "mpnn_inputs", "predict_inputs"):
            if skip in path.parts:
                return False
        if path.suffix == ".tar.gz":
            return False  # don't recursively include ourselves
        return True

    with tarfile.open(target, "w:gz") as tar:
        for p in sorted(campaign_dir.rglob("*")):
            if not p.is_file():
                continue
            if not keep(p):
                continue
            tar.add(p, arcname=str(p.relative_to(campaign_dir.parent)))

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"[run_campaign] wrote {target} ({size_mb:.1f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run a full iterative-design campaign in the foreground."
    )
    ap.add_argument("campaign_dir", help="path to the campaign root directory")
    ap.add_argument(
        "--max-wall-hours", type=float, default=None,
        help="abort cleanly after this many hours (default: config or 24h)"
    )
    ap.add_argument("--dry-run", action="store_true",
                    help="pass through to run_one_generation")
    args = ap.parse_args(argv)
    run_campaign(
        Path(args.campaign_dir),
        max_wall_hours=args.max_wall_hours,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
