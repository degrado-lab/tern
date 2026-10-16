"""
Campaign state — a small JSON file at <campaign_dir>/state.json.

Schema (v2):
{
    "schema_version":    2,
    "generation":        int,
    "parent_generation": int | null,
    "seed_pdbs":         [str, ...],   # relative paths, one per active seed
    "resolved_atoms":    {...},
    "winners_global": [
        {
            "generation":   int,
            "design_id":    str,
            "aligned_pdb":  str,       # RELATIVE path from campaign_dir
            "<sort_by>":    float
        },
        ...
    ],
    "history": [
        {
            "generation":      int,
            "winners":         [str, ...],
            "next_seeds":      [str, ...]
        },
        ...
    ]
}

Changes from v1
---------------
* winners_global entries are de-duplicated by (generation, design_id), not
  design_id alone.  In v1, the first entry with a given design_id blocked all
  later entries with the same id from different generations, meaning a low-
  scoring gen-0 design could permanently shadow a high-scoring gen-3 winner
  that happened to share its id.

* winners_global is stored in insertion order and is NOT pre-sorted.  Sorting
  happens at read time in run_generation.py, immediately before top-N
  selection, using the direction currently in config.  The old approach of
  sorting on write (always descending) and then reversing on read when
  direction == "asc" was fragile: the sort direction was applied in two
  different places and a mid-campaign config edit could cause the pipeline to
  seed from the worst passing designs instead of the best.

* aligned_pdb is stored as a path relative to campaign_dir.  Absolute paths
  break on resume when the campaign is moved or re-launched on a different
  machine.  _write_seeds() in run_generation.py now raises
  FileNotFoundError explicitly if the path is missing, rather than silently
  carrying the previous seed forward.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = 2


def state_path_for(campaign_dir: Path) -> Path:
    return Path(campaign_dir) / "state.json"


def init_state(
    campaign_dir: Path,
    starting_pdb_relative: str,
    resolved_atoms: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a fresh state.json for generation 0."""
    state: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generation": 0,
        "parent_generation": None,
        "seed_pdbs": [starting_pdb_relative],
        "resolved_atoms": resolved_atoms or {},
        "winners_global": [],
        "history": [],
    }
    write_state(campaign_dir, state)
    return state


def read_state(campaign_dir: Path) -> Dict[str, Any]:
    path = state_path_for(campaign_dir)
    with open(path) as f:
        state = json.load(f)

    # ------------------------------------------------------------------ #
    # Back-compat: v1 states lack schema_version.  Normalise in-memory    #
    # only — we do not auto-rewrite the file on read.  Use               #
    # orchestrate.py rebuild-winners to fully migrate a live campaign.    #
    # ------------------------------------------------------------------ #
    if "schema_version" not in state:
        state["schema_version"] = 1  # mark as old so callers can warn

    # Normalise singular "seed_pdb" → list "seed_pdbs" (v1 single-seed)
    if "seed_pdb" in state and "seed_pdbs" not in state:
        state["seed_pdbs"] = [state["seed_pdb"]]
    if "seed_pdbs" not in state:
        state["seed_pdbs"] = []
    if "winners_global" not in state:
        state["winners_global"] = []

    return state


def write_state(campaign_dir: Path, state: Dict[str, Any]) -> None:
    """Write state.json atomically.

    A job killed mid-write — a walltime cap, or preemption on scavenged
    condo cycles under the SLURM backend — must never leave a truncated
    state.json; that file is the entire campaign's lineage. Write to a
    process-unique temp file in the same directory, fsync it, then
    os.replace() so the path visible to every other reader is always either
    the previous complete file or the new complete one, never a partial
    write caught mid-flight.

    The temp filename includes the PID so two writers (which should never
    happen — submit_campaign.sh refuses to double-submit a chain — cannot
    collide on the same temp path even if that guard is ever bypassed).
    """
    path = state_path_for(campaign_dir)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w") as f:
        json.dump(state, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def advance_state(
    campaign_dir: Path,
    completed_generation: int,
    winner_ids: List[str],
    next_seed_pdbs_relative: List[str],
    new_global_winners: Optional[List[Dict[str, Any]]] = None,
    fallback: bool = False,
) -> Dict[str, Any]:
    """Append a history entry, merge new global winners, increment the counter.

    *new_global_winners* is a list of dicts with keys:
        generation, design_id, aligned_pdb (relative), <select.sort_by metric>

    De-duplication uses the composite key (generation, design_id).  Two
    records that share a design_id but come from different generations are
    treated as distinct entries — which they are.

    The list is stored in insertion order.  Do NOT sort here.  Sorting
    happens at selection time in run_generation.py so that the sort
    direction comes from the config that is active at selection time.

    When *fallback* is True the generation produced no passing designs;
    seeds carry forward unchanged.
    """
    state = read_state(campaign_dir)

    history_entry: Dict[str, Any] = {
        "generation": completed_generation,
        "winners": winner_ids,
        "next_seeds": next_seed_pdbs_relative,
    }
    if fallback:
        history_entry["fallback"] = True
    state["history"].append(history_entry)

    # Merge new winners — composite key prevents same-id cross-gen collisions.
    if new_global_winners:
        existing_keys = {
            (w["generation"], w["design_id"]) for w in state["winners_global"]
        }
        for w in new_global_winners:
            key = (w["generation"], w["design_id"])
            if key not in existing_keys:
                state["winners_global"].append(w)
                existing_keys.add(key)

    state["schema_version"] = SCHEMA_VERSION
    state["parent_generation"] = completed_generation
    state["generation"] = completed_generation + 1
    state["seed_pdbs"] = next_seed_pdbs_relative
    write_state(campaign_dir, state)
    return state


def top_global_winners(
    campaign_dir: Path,
    sort_by: str,
    ascending: bool,
    n: int = 10,
) -> List[Dict[str, Any]]:
    """Return the top-N global winners sorted by *sort_by*.

    Unlike the v1 implementation this function requires the caller to supply
    *sort_by* and *ascending* explicitly, because those values must come from
    the config that is active at call time — not from the order in which
    entries happen to be stored in state.json.
    """
    state = read_state(campaign_dir)
    winners = state["winners_global"]
    if not winners:
        return []
    sorted_winners = sorted(
        winners,
        key=lambda w: float(w.get(sort_by, float("inf") if ascending else float("-inf"))),
        reverse=not ascending,
    )
    return sorted_winners[:n]
