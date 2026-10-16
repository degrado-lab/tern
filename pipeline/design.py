"""
design.py — Phase 1: design sequences with LASErMPNN.

Split into two halves so the SLURM backend can run them as separate job
steps around the GPU work, which happens in a sibling container (the
image named by runtime.containers.mpnn)
rather than in-process (see runners.py's module docstring for why):

    prep(gen_dir, config)   Mark seeds' B-factors, write mpnn_inputs/, build
                            the LASErMPNN command(s), emit them to
                            gen_dir/_cmds/mpnn.sh (one line per seed).
    collect(gen_dir)        Walk mpnn_outputs/ recursively, assign flat
                            design_NNNN IDs, write design_manifest.csv.

    run(gen_dir, config)    local backend only: prep(), execute each
                            command in-process via subprocess.run(), then
                            collect(). Behaviour is identical to the
                            pre-refactor single-function version.

Both prep() and collect() are independently idempotent, mirroring the
original resume check (manifest exists AND mpnn_outputs contains a PDB):
prep() skips input-writing and emits a no-op stub script; collect() returns
the existing manifest without re-walking. A requeued SLURM job that already
finished this phase re-invokes both halves and does nothing.
"""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .pdb_utils import mark_designable_bfactors
from .runners import build_mpnn_command, emit_command_script, emit_skip_script


CMDS_SUBDIR = "_cmds"
MPNN_SCRIPT_NAME = "mpnn.sh"


# --------------------------------------------------------------------------- #
# Seed discovery                                                              #
# --------------------------------------------------------------------------- #

def _seed_stem_to_parent(stem: str) -> Optional[str]:
    """
    Extract the parent design_id from a seed filename stem.

    Seeds are named seed_K_<parent_design_id> (e.g. seed_0_design_0042).
    Falls back to None for legacy single-seed files named just 'seed'.
    """
    parts = stem.split("_", 2)          # ["seed", "0", "design_0042"]
    if len(parts) == 3 and parts[0] == "seed":
        return parts[2]
    return None


def _list_seeds(gen_dir: Path) -> List[Path]:
    """
    Return an ordered list of seed PDB paths for this generation.

    New layout:  gen_dir/seeds/seed_K_<parent_design_id>.pdb   (sorted by K)
    Legacy:      gen_dir/seed.pdb                               (single seed)
    """
    seeds_dir = gen_dir / "seeds"
    if seeds_dir.is_dir():
        seeds = sorted(seeds_dir.glob("seed_*.pdb"), key=lambda p: p.stem)
        if seeds:
            return seeds
    legacy = gen_dir / "seed.pdb"
    if legacy.exists():
        return [legacy]
    return []


def _resume_ready(gen_dir: Path) -> bool:
    """True if this generation's design phase already has usable output."""
    manifest_path = gen_dir / "design_manifest.csv"
    mpnn_outputs = gen_dir / "mpnn_outputs"
    return manifest_path.exists() and any(mpnn_outputs.rglob("*.pdb"))


# --------------------------------------------------------------------------- #
# prep()                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class DesignPrep:
    skipped: bool
    commands: List[List[str]] = field(default_factory=list)
    cmds_script: Optional[Path] = None


def prep(gen_dir: Path, config: Any) -> DesignPrep:
    """Phase 1a: mark seeds' B-factors and build the LASErMPNN command(s).

    Writes gen_dir/_cmds/mpnn.sh — one apptainer invocation per seed — for a
    separate job step to execute. If this generation's design output is
    already complete, writes a no-op stub script instead and does not touch
    mpnn_inputs/.
    """
    gen_dir = Path(gen_dir)
    mpnn_inputs = gen_dir / "mpnn_inputs"
    mpnn_outputs = gen_dir / "mpnn_outputs"
    cmds_script = gen_dir / CMDS_SUBDIR / MPNN_SCRIPT_NAME

    if _resume_ready(gen_dir):
        print("[design] mpnn outputs already present, skipping prep.")
        emit_skip_script(cmds_script, "design already complete")
        return DesignPrep(skipped=True, cmds_script=cmds_script)

    mpnn_inputs.mkdir(parents=True, exist_ok=True)
    mpnn_outputs.mkdir(parents=True, exist_ok=True)

    seeds = _list_seeds(gen_dir)
    if not seeds:
        raise FileNotFoundError(
            f"[design] No seed PDB found in {gen_dir}/seeds/ or {gen_dir}/seed.pdb"
        )

    n_seeds = len(seeds)
    total = config.designs_per_generation
    base_per_seed = total // n_seeds

    mpnn_cfg = config.raw["mpnn"]
    designable = mpnn_cfg.get("designable_residues", "")

    print(f"[design] {n_seeds} seed(s) -> {total} total designs "
          f"({base_per_seed}/seed + remainder on last seed)")

    commands: List[List[str]] = []
    comments: List[str] = []
    for k, seed_path in enumerate(seeds):
        # Designs for this seed: last seed absorbs any remainder
        n_this_seed = base_per_seed + (total - base_per_seed * n_seeds if k == n_seeds - 1 else 0)
        stem = seed_path.stem   # e.g. "seed_0_design_0042" or "seed"

        # Mark B-factors and write to mpnn_inputs/<stem>.pdb
        mpnn_input_pdb = mpnn_inputs / f"{stem}.pdb"
        mark_designable_bfactors(seed_path, mpnn_input_pdb, designable)
        print(f"[design] B-factor marked: {mpnn_input_pdb}")

        # LASErMPNN writes into mpnn_outputs/<input_stem>/ automatically.
        cmd = build_mpnn_command(config, mpnn_inputs, mpnn_outputs, n_this_seed)
        print(f"[design] LASErMPNN command (seed {k}, {n_this_seed} designs):\n  {' '.join(cmd)}")
        commands.append(cmd)
        comments.append(f"seed {k}: {stem} -> {n_this_seed} designs")

    emit_command_script(commands, cmds_script, comments=comments)
    return DesignPrep(skipped=False, commands=commands, cmds_script=cmds_script)


# --------------------------------------------------------------------------- #
# collect()                                                                    #
# --------------------------------------------------------------------------- #

def collect(gen_dir: Path) -> List[Dict[str, str]]:
    """Phase 1b: walk mpnn_outputs/, assign design IDs, write manifest.csv.

    Idempotent: if design_manifest.csv already exists and mpnn_outputs/
    contains PDBs, returns the existing manifest without re-walking (the
    same resume condition prep() uses to decide whether to skip).
    """
    gen_dir = Path(gen_dir)
    manifest_path = gen_dir / "design_manifest.csv"
    mpnn_outputs = gen_dir / "mpnn_outputs"

    if _resume_ready(gen_dir):
        print(f"[design] manifest already present, skipping collect. ({manifest_path})")
        return _read_manifest(manifest_path)

    seeds = _list_seeds(gen_dir)
    manifest = _collect_manifest(mpnn_outputs, seeds, manifest_path)
    print(f"[design] collected {len(manifest)} designs -> {manifest_path}")
    return manifest


# --------------------------------------------------------------------------- #
# run() — local backend: prep, execute in-process, collect                   #
# --------------------------------------------------------------------------- #

def run(gen_dir: Path, config: Any, dry_run: bool = False) -> List[Dict[str, str]]:
    """
    Run phase 1 for the generation whose working directory is *gen_dir*.

    Local-backend entry point only. Behaviour matches the pre-refactor
    version exactly: prep() writes inputs and commands, each command runs
    via subprocess.run() in this process (or is skipped under --dry-run),
    then collect() builds the manifest. Under --dry-run with no prior
    output, collect() will raise — same as before the split — since
    mpnn_outputs/ has no PDBs to walk.

    Returns the design manifest as a list of dicts.
    """
    gen_dir = Path(gen_dir)
    prep_result = prep(gen_dir, config)
    if not prep_result.skipped:
        for k, cmd in enumerate(prep_result.commands):
            if dry_run:
                print(f"[design] dry-run: skipping subprocess for seed {k}")
            else:
                subprocess.run(cmd, check=True)
    return collect(gen_dir)


# --------------------------------------------------------------------------- #
# Manifest helpers                                                             #
# --------------------------------------------------------------------------- #

def _collect_manifest(
    mpnn_outputs: Path,
    seeds: List[Path],
    manifest_path: Path,
) -> List[Dict[str, str]]:
    """
    Walk mpnn_outputs/ recursively, assign sequential design_NNNN IDs,
    write manifest.csv with parent_design_id column.

    LASErMPNN places outputs in a subdirectory named after the input PDB stem.
    For multi-seed runs the layout is:
        mpnn_outputs/seed_0_design_0042/design_0.pdb
        mpnn_outputs/seed_1_design_0017/design_0.pdb
        ...
    For single-seed (legacy):
        mpnn_outputs/seed/design_0.pdb

    Parent design_id is derived from the subdirectory name using
    _seed_stem_to_parent(). Designs from legacy single-seed runs get
    parent_design_id = None (written as "" in the CSV).
    """
    # Build a map: seed_stem -> parent_design_id
    seed_to_parent: Dict[str, Optional[str]] = {}
    for seed_path in seeds:
        seed_to_parent[seed_path.stem] = _seed_stem_to_parent(seed_path.stem)

    pdb_files = sorted(mpnn_outputs.rglob("*.pdb"))
    if not pdb_files:
        raise RuntimeError(
            f"[design] LASErMPNN produced no PDB files under {mpnn_outputs}. "
            "Check the job log for errors."
        )

    manifest = []
    for i, pdb_path in enumerate(pdb_files):
        design_id = f"design_{i:04d}"
        fasta_path = pdb_path.with_suffix(".fasta")

        # The parent_design_id is encoded in the immediate parent directory
        # name (the subdirectory LASErMPNN created from the input seed stem).
        subdir_stem = pdb_path.parent.name   # e.g. "seed_0_design_0042"
        parent_design_id = seed_to_parent.get(subdir_stem)
        if parent_design_id is None:
            parent_design_id = _seed_stem_to_parent(subdir_stem)

        entry = {
            "design_id": design_id,
            "mpnn_pdb": str(pdb_path),
            "mpnn_fasta": str(fasta_path) if fasta_path.exists() else "",
            "parent_design_id": parent_design_id or "",
        }
        manifest.append(entry)

    fieldnames = ["design_id", "mpnn_pdb", "mpnn_fasta", "parent_design_id"]
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)

    return manifest


def _read_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    with open(manifest_path, newline="") as f:
        return list(csv.DictReader(f))
