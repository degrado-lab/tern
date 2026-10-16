"""
Metric handlers — the SOURCE_HANDLERS registry.

Each handler has signature:

    handle_xxx(
        prediction: Bio.PDB.Structure,
        seed: Bio.PDB.Structure,
        metric: dict,           # the raw metric config dict (already resolved)
        ctx: MetricContext,
    ) -> float

MetricContext caches Kabsch superpositions so the same align_on spec (e.g.
"protein Cα") is computed only once per design even if multiple metrics use it.
It also holds a snapshot of the original (pre-alignment) coordinates so that
align_on specs from different metrics don't interfere with each other.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .selectors import (
    CompiledSelection,
    compile_selection,
    select_atoms_from_structure,
    select_atoms_with_keys,
)


# --------------------------------------------------------------------------- #
# MetricContext                                                               #
# --------------------------------------------------------------------------- #

class MetricContext:
    """
    Per-design state that persists across metric evaluations.

    Caches:
        - Kabsch transforms keyed by a hashable representation of align_on
        - The original (unrotated) atom coordinates so each alignment starts from
          the same reference frame
    """

    def __init__(self, prediction, seed):
        self.prediction = prediction        # Bio.PDB.Structure — will be modified
        self.seed = seed                    # Bio.PDB.Structure — never modified
        # {align_key -> (R, t)} where R is 3×3 rotation, t is translation vector
        self._transforms: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        # snapshot of original coords: atom_id -> coord
        self._original_coords: Dict[int, np.ndarray] = {}
        self._snapshot_taken = False

    def _take_snapshot(self):
        """Save original coordinates of every atom in prediction."""
        if self._snapshot_taken:
            return
        for atom in _iter_all_atoms(self.prediction):
            self._original_coords[id(atom)] = np.array(atom.coord, dtype=float)
        self._snapshot_taken = True

    def _restore_snapshot(self):
        for atom in _iter_all_atoms(self.prediction):
            orig = self._original_coords.get(id(atom))
            if orig is not None:
                atom.coord = orig.copy()

    def get_or_compute_transform(
        self,
        align_on: dict,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute and cache the Kabsch superposition of prediction onto seed
        using the *align_on* selection.

        Returns (R, t) such that:  aligned_coord = R @ original_coord + t
        """
        self._take_snapshot()
        key = _sel_key(align_on)
        if key in self._transforms:
            return self._transforms[key]

        # Use original coords for this computation
        self._restore_snapshot()
        sel = compile_selection(align_on)
        pred_atoms = select_atoms_from_structure(self.prediction, sel)
        seed_atoms = select_atoms_from_structure(self.seed, sel)

        if not pred_atoms or not seed_atoms:
            raise ValueError(
                f"align_on selection yielded 0 atoms in prediction ({len(pred_atoms)}) "
                f"or seed ({len(seed_atoms)}). Selection: {align_on}"
            )

        # Match by order (for align_on, the same backbone topology is assumed)
        n = min(len(pred_atoms), len(seed_atoms))
        if n < 3:
            raise ValueError(
                f"align_on selection yielded fewer than 3 atoms ({n}). "
                "Use a broader selection for alignment."
            )
        P = np.array([atom.coord for atom in pred_atoms[:n]], dtype=float)
        Q = np.array([atom.coord for atom in seed_atoms[:n]], dtype=float)

        R, t = _kabsch(P, Q)
        self._transforms[key] = (R, t)
        return R, t

    def get_aligned_coords(
        self,
        align_on: dict,
        measure_on: dict,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (pred_coords_aligned, seed_coords) for the *measure_on* selection,
        where prediction has been superposed onto seed using *align_on*.

        Prediction coordinates come from the original snapshot (not modified in place).
        """
        R, t = self.get_or_compute_transform(align_on)
        self._restore_snapshot()

        sel_m = compile_selection(measure_on)
        pred_atoms = select_atoms_from_structure(self.prediction, sel_m)
        seed_atoms = select_atoms_from_structure(self.seed, sel_m)

        if not pred_atoms:
            raise ValueError(f"measure_on selection yielded 0 atoms in prediction. {measure_on}")
        if not seed_atoms:
            raise ValueError(f"measure_on selection yielded 0 atoms in seed. {measure_on}")

        pred_coords = np.array([atom.coord for atom in pred_atoms], dtype=float)
        seed_coords = np.array([atom.coord for atom in seed_atoms], dtype=float)

        # Apply cached transform to prediction coords
        pred_aligned = (R @ pred_coords.T).T + t
        return pred_aligned, seed_coords, pred_atoms, seed_atoms

    def apply_primary_alignment(self, align_on: dict) -> None:
        """
        Permanently apply the *align_on* transform to all atoms in prediction.
        Called once after all metrics are computed, to produce the aligned PDB
        that will seed the next generation.
        """
        R, t = self.get_or_compute_transform(align_on)
        self._restore_snapshot()
        for atom in _iter_all_atoms(self.prediction):
            v = np.array(atom.coord, dtype=float)
            atom.coord = (R @ v) + t


# --------------------------------------------------------------------------- #
# Kabsch superposition                                                        #
# --------------------------------------------------------------------------- #

def _kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Kabsch algorithm: return (R, t) that minimises RMSD(R @ P.T + t - Q.T).

    P: moving coordinates (N×3)
    Q: fixed  coordinates (N×3)
    Returns R (3×3 rotation matrix), t (3,) translation vector.
    """
    p_cent = P.mean(axis=0)
    q_cent = Q.mean(axis=0)
    P0 = P - p_cent
    Q0 = Q - q_cent
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    # Correct for reflection
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = q_cent - R @ p_cent
    return R, t


def _rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """RMSD between two equal-sized coordinate arrays (N×3)."""
    n = min(len(P), len(Q))
    diff = P[:n] - Q[:n]
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))


# --------------------------------------------------------------------------- #
# Utilities                                                                   #
# --------------------------------------------------------------------------- #

def _sel_key(sel_dict: dict) -> str:
    """Stable string key for caching a selection dict."""
    import json
    return json.dumps(sel_dict, sort_keys=True)


def _iter_all_atoms(structure):
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    yield atom


def _get_single_atom(structure, sel: dict, label: str):
    """
    Return exactly one atom matching *sel* from *structure*.
    Raises ValueError if 0 or >1 atoms match.
    """
    compiled = compile_selection(sel, allow_pair_extras=True)
    atoms = select_atoms_from_structure(structure, compiled)
    if len(atoms) == 0:
        raise ValueError(f"{label}: selection yielded 0 atoms. Selection: {sel}")
    if len(atoms) > 1:
        raise ValueError(
            f"{label}: selection yielded {len(atoms)} atoms (expected exactly 1). "
            f"Add more specific keys (chain, resnum, name). Selection: {sel}"
        )
    return atoms[0]


def _match_by_atom_name(
    pred_keyed: List[Tuple[Tuple, object]],
    seed_keyed: List[Tuple[Tuple, object]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match atoms by (chain, resnum, atom_name) key; return paired coordinate arrays.
    Only atoms present in BOTH sets (with the same key) are included.
    """
    seed_map = {key: atom for key, atom in seed_keyed}
    paired_pred = []
    paired_seed = []
    for key, atom in pred_keyed:
        if key in seed_map:
            paired_pred.append(atom.coord)
            paired_seed.append(seed_map[key].coord)
    if not paired_pred:
        raise ValueError(
            "by_atom_name matching: no atoms in common between prediction and seed. "
            f"Prediction had {len(pred_keyed)} atoms, seed had {len(seed_keyed)}."
        )
    return (
        np.array(paired_pred, dtype=float),
        np.array(paired_seed, dtype=float),
    )


def _match_by_centroid(
    pred_coords: np.ndarray,
    seed_coords: np.ndarray,
) -> float:
    """Distance between centroids (scalar)."""
    pred_cent = pred_coords.mean(axis=0)
    seed_cent = seed_coords.mean(axis=0)
    return float(np.linalg.norm(pred_cent - seed_cent))


def _match_by_order(
    pred_coords: np.ndarray,
    seed_coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pair by file order (positional)."""
    n = min(len(pred_coords), len(seed_coords))
    return pred_coords[:n], seed_coords[:n]


# --------------------------------------------------------------------------- #
# Handlers                                                                    #
# --------------------------------------------------------------------------- #

def handle_confidence_json(prediction, seed, metric: dict, ctx: MetricContext) -> float:
    """
    Pull a value from the structure predictor's confidence JSON.

    Predictor-agnostic: the JSON path is given by `key`, dot-separated for
    nested access, with integer components indexing into lists — e.g.
    "chain_ptm.0" or "chain_pair_iptm.0.1" for ESMFold2's per-chain and
    per-chain-pair arrays. ctx must have ctx.confidence_json loaded.
    """
    if not hasattr(ctx, "confidence_json") or ctx.confidence_json is None:
        raise ValueError("handle_confidence_json: ctx.confidence_json is not set")
    key = metric["key"]
    val = ctx.confidence_json
    for part in key.split("."):
        if isinstance(val, dict):
            val = val[part]
        elif isinstance(val, (list, tuple)):
            val = val[int(part)]
        else:
            raise KeyError(f"Cannot traverse key '{key}' at segment '{part}'")
    return float(val)


def handle_alignment_rmsd(prediction, seed, metric: dict, ctx: MetricContext) -> float:
    """
    Kabsch-superpose *prediction* onto *seed* using *align_on*, then return the
    RMSD over *measure_on* (after applying that same superposition).

    Both *align_on* and *measure_on* are required.
    """
    align_on = metric["align_on"]
    measure_on = metric["measure_on"]
    pred_aligned, seed_coords, _, _ = ctx.get_aligned_coords(align_on, measure_on)
    return _rmsd(pred_aligned, seed_coords)


def handle_postalign_atom_rmsd(prediction, seed, metric: dict, ctx: MetricContext) -> float:
    """
    Superpose *prediction* onto *seed* using *align_on*, then compute the RMSD
    of *measure_on* atoms after applying that superposition.

    Matching strategy (metric["matching"]):
        by_atom_name  (default) — pair by (chain, resnum, atom_name); only common atoms
        by_centroid             — distance between centroids (scalar, returns that distance)
        by_order                — pair by positional order (truncate to shorter side)
    """
    align_on = metric["align_on"]
    measure_on = metric["measure_on"]
    matching = metric.get("matching", "by_atom_name")

    R, t = ctx.get_or_compute_transform(align_on)
    ctx._restore_snapshot()

    sel_m = compile_selection(measure_on)

    if matching == "by_atom_name":
        pred_keyed = select_atoms_with_keys(prediction, sel_m)
        seed_keyed = select_atoms_with_keys(seed, sel_m)
        pred_coords, seed_coords = _match_by_atom_name(pred_keyed, seed_keyed)
        pred_aligned = (R @ pred_coords.T).T + t
        return _rmsd(pred_aligned, seed_coords)

    elif matching == "by_centroid":
        pred_atoms = select_atoms_from_structure(prediction, sel_m)
        seed_atoms = select_atoms_from_structure(seed, sel_m)
        if not pred_atoms or not seed_atoms:
            raise ValueError(f"measure_on yielded 0 atoms in prediction or seed. {measure_on}")
        pred_coords = np.array([a.coord for a in pred_atoms], dtype=float)
        seed_coords = np.array([a.coord for a in seed_atoms], dtype=float)
        pred_aligned = (R @ pred_coords.T).T + t
        return _match_by_centroid(pred_aligned, seed_coords)

    elif matching == "by_order":
        pred_atoms = select_atoms_from_structure(prediction, sel_m)
        seed_atoms = select_atoms_from_structure(seed, sel_m)
        pred_coords = np.array([a.coord for a in pred_atoms], dtype=float)
        seed_coords = np.array([a.coord for a in seed_atoms], dtype=float)
        pred_aligned = (R @ pred_coords.T).T + t
        pc, sc = _match_by_order(pred_aligned, seed_coords)
        return _rmsd(pc, sc)

    else:
        raise ValueError(
            f"Unknown matching strategy '{matching}'. "
            "Valid: by_atom_name, by_centroid, by_order"
        )


# atom_set_displacement is an alias for postalign_atom_rmsd
handle_atom_set_displacement = handle_postalign_atom_rmsd


def handle_atom_pair_distance(prediction, seed, metric: dict, ctx: MetricContext) -> float:
    """
    Euclidean distance between two single atoms in the *prediction* structure.

    atom_a and atom_b are selection dicts (with `name` for the single-atom
    specifier).  Both must resolve to exactly one atom each.

    resolve_from_template sub-blocks must already be resolved to concrete resnums
    before this handler is called (config.resolve_template_references() handles that).
    """
    atom_a = _get_single_atom(prediction, metric["atom_a"], label="atom_a")
    atom_b = _get_single_atom(prediction, metric["atom_b"], label="atom_b")
    d = np.linalg.norm(
        np.array(atom_a.coord, dtype=float) - np.array(atom_b.coord, dtype=float)
    )
    return float(d)


def handle_centroid_distance(prediction, seed, metric: dict, ctx: MetricContext) -> float:
    """
    Euclidean distance between the centroids of two atom groups in the prediction.
    """
    sel_a = compile_selection(metric["group_a"])
    sel_b = compile_selection(metric["group_b"])
    atoms_a = select_atoms_from_structure(prediction, sel_a)
    atoms_b = select_atoms_from_structure(prediction, sel_b)
    if not atoms_a:
        raise ValueError(f"group_a selection yielded 0 atoms. {metric['group_a']}")
    if not atoms_b:
        raise ValueError(f"group_b selection yielded 0 atoms. {metric['group_b']}")
    cent_a = np.array([a.coord for a in atoms_a], dtype=float).mean(axis=0)
    cent_b = np.array([a.coord for a in atoms_b], dtype=float).mean(axis=0)
    return float(np.linalg.norm(cent_a - cent_b))


# --------------------------------------------------------------------------- #
# Registry                                                                    #
# --------------------------------------------------------------------------- #

SOURCE_HANDLERS = {
    "confidence_json":      handle_confidence_json,
    # Deprecated alias, kept so configs written before the predictor became
    # switchable keep working. New configs should use "confidence_json".
    "boltz_json":           handle_confidence_json,
    "alignment_rmsd":       handle_alignment_rmsd,
    "postalign_atom_rmsd":  handle_postalign_atom_rmsd,
    "atom_set_displacement":handle_atom_set_displacement,
    "atom_pair_distance":   handle_atom_pair_distance,
    "centroid_distance":    handle_centroid_distance,
}


def compute_metrics(
    prediction,
    seed,
    metrics: list,
    confidence_json: Optional[dict] = None,
) -> Dict[str, float]:
    """
    Compute all metrics for one design.

    Returns a dict {metric_name: value}.  If a metric fails, its value is NaN
    and the error is printed to stderr.

    *confidence_json* should be the parsed confidence JSON dict from
    whichever predictor ran (or None if no confidence_json metrics are
    configured).
    """
    import sys

    ctx = MetricContext(prediction, seed)
    ctx.confidence_json = confidence_json

    results: Dict[str, float] = {}
    for m in metrics:
        name = m["name"]
        source = m["source"]
        handler = SOURCE_HANDLERS.get(source)
        if handler is None:
            raise ValueError(f"Unknown metric source '{source}'")
        try:
            results[name] = handler(prediction, seed, m, ctx)
        except Exception as e:
            print(f"  WARNING: metric '{name}' failed: {e}", file=sys.stderr)
            results[name] = float("nan")

    return results, ctx
