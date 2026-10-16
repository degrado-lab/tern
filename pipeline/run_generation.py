"""
run_generation.py — per-generation driver (local backend only).

Called by run_campaign.py as part of the inline foreground loop on a local
instance.  Can also be invoked standalone for debugging:

    python -m pipeline.run_generation <campaign_dir> [--dry-run]

Reads state.json to find the current generation and seeds, then runs:
    design.run()  ->  predict.run()  ->  score.run()

Under backend: slurm, generations are driven externally by gen_job.sh, which
calls the individual phase subcommands in pipeline/phase.py rather than this
module. The seed-staging step (_stage_seeds) and the scoring/state-advance
tail (advance_after_score) are factored out below and shared by both: they
are called directly from run_one_generation() here, and imported by
phase.py's prep-design and score-advance subcommands respectively. This
keeps the two backends' behaviour identical rather than two independent
implementations that could drift apart.

Multi-seed support
------------------
When ``campaign.winners_per_generation > 1``, multiple seeds are used for the
next generation.  Seeds are placed in::

    gen(N+1)/seeds/seed_0_gen03_design_0042.pdb
    gen(N+1)/seeds/seed_1_gen05_design_0011.pdb
    ...

The generation and design_id encoded in each seed filename let design.py
record an unambiguous parent_design_id in the manifest for every MPNN output.

Global winner selection
-----------------------
Seeds for generation N+1 are chosen from the *global* pool of all designs
that have ever passed the filter across all generations, not just the most
recent generation.  ``state["winners_global"]`` accumulates passing designs;
the top ``winners_per_generation`` entries (sorted by select.sort_by /
select.direction at selection time) supply the seeds.

Sort direction
--------------
winners_global is stored in insertion order.  Sorting happens here, not in
advance_state(), so that the direction always comes from the config that is
active at selection time.  This eliminates the previous desync where the list
was pre-sorted descending in advance_state() and then conditionally reversed
here, which broke silently on mid-campaign config edits.

Fallback
--------
If no design has ever passed the filter (winners_global is empty and the
current generation also produced none), the current generation's seeds are
carried forward unchanged.

Relative paths
--------------
winners_global entries store aligned_pdb as a path relative to campaign_dir.
_write_seeds() resolves and copies these files, and raises FileNotFoundError
explicitly if a winner's PDB is missing.  Previously the copy was silent on
failure, allowing a stale seed to be carried forward unnoticed.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from . import design, predict, score
from .config import load_config, load_resolved_atoms
from .state import read_state, write_state, advance_state, state_path_for


def _gen_dir(campaign_dir: Path, generation: int) -> Path:
    return campaign_dir / f"gen{generation:02d}"


def _seeds_dir(gen_dir: Path) -> Path:
    return gen_dir / "seeds"


def _write_seeds(
    campaign_dir: Path,
    gen_dir: Path,
    winner_records: List[Dict[str, Any]],
) -> List[str]:
    """Copy each winner's aligned PDB into gen_dir/seeds/ and return relative paths.

    Seed filename format: seed_{k}_gen{NN}_{design_id}.pdb

    Including the generation in the seed filename makes parent tracking
    unambiguous: design_ids are reused across generations (design_0000 exists
    in every generation), so a bare design_id in the filename does not
    uniquely identify the parent.

    Raises FileNotFoundError if any winner's aligned_pdb (resolved relative to
    campaign_dir) does not exist.  This makes a missing-file failure loud and
    immediate rather than silently falling back to a stale seed.
    """
    seeds_dir = _seeds_dir(gen_dir)
    seeds_dir.mkdir(parents=True, exist_ok=True)

    rel_paths: List[str] = []
    for k, winner in enumerate(winner_records):
        design_id = winner["design_id"]
        generation = winner["generation"]
        aligned_pdb_rel = winner["aligned_pdb"]

        # aligned_pdb is stored relative to campaign_dir in v2 state.
        aligned_pdb_abs = (campaign_dir / aligned_pdb_rel).resolve()
        if not aligned_pdb_abs.exists():
            raise FileNotFoundError(
                f"Winner aligned PDB for gen{generation:02d}/{design_id} not found: "
                f"{aligned_pdb_abs}\n"
                f"  (stored as '{aligned_pdb_rel}' relative to {campaign_dir})\n"
                f"  Run 'orchestrate.py rebuild-winners' if the campaign was moved."
            )

        dest = seeds_dir / f"seed_{k}_gen{generation:02d}_{design_id}.pdb"
        shutil.copy2(aligned_pdb_abs, dest)
        rel_paths.append(str(dest.relative_to(campaign_dir)))

    return rel_paths


def _fallback_seeds(
    campaign_dir: Path,
    current_seed_pdbs: List[str],
    next_gen_dir: Path,
) -> List[str]:
    """Carry current seeds forward into next_gen_dir/seeds/ unchanged."""
    seeds_dir = _seeds_dir(next_gen_dir)
    seeds_dir.mkdir(parents=True, exist_ok=True)

    rel_paths: List[str] = []
    for k, rel in enumerate(current_seed_pdbs):
        src = campaign_dir / rel
        dest = seeds_dir / src.name
        shutil.copy2(src, dest)
        rel_paths.append(str(dest.relative_to(campaign_dir)))

    return rel_paths


def _build_global_winner_records(
    campaign_dir: Path,
    gen_dir: Path,
    generation: int,
    metrics_df: pd.DataFrame,
    sort_by: str,
) -> List[Dict[str, Any]]:
    """Build winner records from designs that passed the filter in this generation.

    aligned_pdb is stored as a path relative to campaign_dir.
    Only designs with an existing aligned_pdb and a non-NaN sort_by value
    are included.
    """
    passed = metrics_df[metrics_df["passed_filter"] == True].copy()
    if passed.empty:
        return []

    records = []
    for _, row in passed.iterrows():
        aligned_abs = row.get("aligned_pdb", "")
        if not aligned_abs:
            continue
        aligned_path = Path(aligned_abs)
        if not aligned_path.exists():
            print(
                f"  [run_generation] WARNING: aligned_pdb missing for "
                f"{row['design_id']}: {aligned_abs} — skipping from winners_global"
            )
            continue
        sort_val = row.get(sort_by)
        if sort_val is None or (isinstance(sort_val, float) and math.isnan(sort_val)):
            continue

        # Store path relative to campaign_dir so the record is portable.
        try:
            aligned_rel = str(aligned_path.resolve().relative_to(campaign_dir.resolve()))
        except ValueError:
            # Path is outside campaign_dir — store absolute as fallback, but warn.
            print(
                f"  [run_generation] WARNING: aligned_pdb for {row['design_id']} is "
                f"outside campaign_dir ({campaign_dir}); storing absolute path. "
                f"Consider moving the campaign root."
            )
            aligned_rel = str(aligned_path.resolve())

        records.append({
            "generation": generation,
            "design_id": str(row["design_id"]),
            "aligned_pdb": aligned_rel,
            sort_by: float(sort_val),
        })

    return records


def _select_top_winners(
    global_winners: List[Dict[str, Any]],
    sort_by: str,
    ascending: bool,
    n: int,
) -> List[Dict[str, Any]]:
    """Sort global_winners by sort_by and return the top n.

    Sorting happens here (at selection time) using the direction from the
    current config.  winners_global in state.json is not pre-sorted, so this
    is the single authoritative place where direction is applied.
    """
    if not global_winners:
        return []
    sorted_winners = sorted(
        global_winners,
        key=lambda w: float(w.get(sort_by, float("inf") if ascending else float("-inf"))),
        reverse=not ascending,
    )
    return sorted_winners[:n]


def _stage_seeds(
    campaign_dir: Path,
    gen_dir: Path,
    seed_pdbs: List[str],
) -> None:
    """Copy each configured seed PDB into gen_dir/seeds/, if not already there.

    Shared by the local in-process loop (run_one_generation, below) and the
    SLURM prep-design phase command (pipeline/phase.py), so seed staging is
    identical under both backends rather than two copies that could drift.
    """
    seeds_dir = _seeds_dir(gen_dir)
    if seeds_dir.exists() and any(seeds_dir.glob("*.pdb")):
        return
    seeds_dir.mkdir(parents=True, exist_ok=True)
    for rel in seed_pdbs:
        src = campaign_dir / rel
        dest = seeds_dir / src.name
        if not dest.exists():
            shutil.copy2(src, dest)


def advance_after_score(
    campaign_dir: Path,
    gen_dir: Path,
    generation: int,
    winner_ids: List[str],
    seed_pdbs: List[str],
    config: Any,
) -> Dict[str, Any]:
    """Shared tail: build winner records, advance state, write next-gen seeds.

    Everything from "read the metrics score.run() just wrote" through
    "state.json reflects the next generation's seeds" lives here so the
    local in-process loop (run_one_generation) and the SLURM score-advance
    phase command (pipeline/phase.py) apply identical selection and
    state-advance logic — this is the part of the pipeline where a
    behavioural difference between backends would be easy to introduce by
    accident and hard to notice until winners_global disagreed with the
    ledger.

    Returns the final state dict, as advance_state()/write_state() leave it.
    """
    metrics_csv = gen_dir / "metrics.csv"
    metrics_df = pd.read_csv(metrics_csv) if metrics_csv.exists() else pd.DataFrame()

    # Selection config — read once, used consistently.
    select_cfg = config.raw["select"]
    sort_by = select_cfg["sort_by"]
    ascending = select_cfg.get("direction", "desc") == "asc"
    winners_per_gen = config.winners_per_generation

    # Build winner records for designs that passed the filter this generation.
    new_winners = _build_global_winner_records(
        campaign_dir, gen_dir, generation, metrics_df, sort_by
    )

    # Merge into state (composite-key de-dup happens inside advance_state).
    next_generation = generation + 1
    next_gen_dir = _gen_dir(campaign_dir, next_generation)
    next_gen_dir.mkdir(exist_ok=True)

    updated_state = advance_state(
        campaign_dir,
        completed_generation=generation,
        winner_ids=winner_ids,
        next_seed_pdbs_relative=[],  # filled in below
        new_global_winners=new_winners,
        fallback=False,
    )

    # Select top winners from the full global pool, sorted at selection time.
    global_winners = updated_state.get("winners_global", [])
    top_winners = _select_top_winners(global_winners, sort_by, ascending, winners_per_gen)

    if top_winners:
        next_seed_rels = _write_seeds(campaign_dir, next_gen_dir, top_winners)
        fallback = False
        print(
            f"[run_generation] global top-{len(top_winners)} seed(s) for "
            f"gen {next_generation}: "
            + ", ".join(
                f"gen{w['generation']:02d}/{w['design_id']}" for w in top_winners
            )
        )
    else:
        print(
            f"[run_generation] No passing designs globally. "
            f"Carrying current seeds forward."
        )
        next_seed_rels = _fallback_seeds(campaign_dir, seed_pdbs, next_gen_dir)
        fallback = True

    # Write the final seed paths and fallback flag back to state.
    updated_state = read_state(campaign_dir)
    updated_state["seed_pdbs"] = next_seed_rels
    if fallback:
        updated_state["history"][-1]["fallback"] = True
    write_state(campaign_dir, updated_state)

    if next_generation >= config.max_generations:
        print(
            f"[run_generation] Reached max_generations ({config.max_generations}). "
            "Campaign complete."
        )
    else:
        print(
            f"[run_generation] Generation {generation} complete. "
            f"Next seeds: {next_seed_rels}"
        )

    return updated_state


def run_one_generation(
    campaign_dir: Path,
    dry_run: bool = False,
) -> None:
    """Local-backend entry point: run one generation start to finish.

    Under backend: slurm this function is not used; gen_job.sh instead calls
    the individual phase subcommands in pipeline/phase.py as separate job
    steps, sharing _stage_seeds() and advance_after_score() with this
    function so behaviour is identical either way.
    """
    campaign_dir = Path(campaign_dir).resolve()
    state = read_state(campaign_dir)
    generation = int(state["generation"])
    parent_generation = state.get("parent_generation")

    if state.get("schema_version", 1) < 2:
        print(
            f"[run_generation] WARNING: state.json is schema v1. "
            f"Run 'orchestrate.py rebuild-winners {campaign_dir}' to migrate "
            f"winners_global before continuing."
        )

    print(f"\n{'='*60}")
    print(f"[run_generation] campaign: {campaign_dir}")
    print(f"[run_generation] generation: {generation}")
    print(f"[run_generation] seeds: {state['seed_pdbs']}")
    print(f"{'='*60}\n")

    config_path = campaign_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")

    config = load_config(config_path)
    load_resolved_atoms(config, state)

    gen_dir = _gen_dir(campaign_dir, generation)
    gen_dir.mkdir(exist_ok=True)

    seed_pdbs = state["seed_pdbs"]
    if not seed_pdbs:
        raise ValueError(
            f"[run_generation] state.seed_pdbs is empty for generation {generation}"
        )

    _stage_seeds(campaign_dir, gen_dir, seed_pdbs)

    # Phase 1: design
    print("[run_generation] --- PHASE 1: DESIGN ---")
    design.run(gen_dir, config, dry_run=dry_run)

    # Phase 2: predict
    print("[run_generation] --- PHASE 2: PREDICT ---")
    predict.run(gen_dir, config, dry_run=dry_run)

    # Phase 3: score
    print("[run_generation] --- PHASE 3: SCORE ---")
    winner_ids, _ = score.run(
        gen_dir, config,
        generation=generation,
        parent_generation=parent_generation,
        parent_design_id=None,
    )

    advance_after_score(campaign_dir, gen_dir, generation, winner_ids, seed_pdbs, config)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run one generation of the iterative design pipeline."
    )
    ap.add_argument("campaign_dir", help="path to the campaign root directory")
    ap.add_argument(
        "--dry-run", action="store_true",
        help="skip subprocess calls (design/predict); run scoring logic only",
    )
    args = ap.parse_args(argv)
    run_one_generation(Path(args.campaign_dir), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
