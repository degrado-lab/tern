"""
score.py — Phase 3: score all designs, filter, select winners, write ledger.

With prediction.variants configured, each design has been predicted N times (once
per variant).  For each design we:

  1. For every variant, find that variant's prediction model + confidence JSON.
  2. Compute every per_variant metric against each variant, producing one ledger
     column per (metric, variant) — e.g. iptm__agonist, iptm__antagonist.
  3. Compute every non-per_variant metric against its assigned variant (either
     explicitly set by `variant: <name>`, or the first variant by default).
     These produce a single column per metric.
  4. Evaluate `derived` metrics, which are Python expressions over the
     already-computed columns (e.g. "iptm__agonist - iptm__antagonist").
  5. The "primary" variant for next-gen alignment is the variant used by the
     first non-confidence_json, non-derived, non-per_variant metric (default: the
     first variant).  We align the prediction from THAT variant onto the seed
     and write it to aligned/<design_id>.pdb.
  6. Apply the filter clauses (which may reference per-variant columns or
     derived metrics).
  7. Sort survivors by select.sort_by / direction; mark top N.

The single-variant code path is preserved exactly: when no variants block is
configured, variant names are None and ledger columns use bare metric names,
matching the pre-variants schema.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .metric_handlers import SOURCE_HANDLERS, MetricContext, compute_metrics
from .pdb_utils import load_structure, save_structure, get_chain_sequence
from .runners import get_predictor
from .variants import (
    get_variants,
    variant_subdir_name,
    per_variant_column_name,
    eval_derived,
)


# --------------------------------------------------------------------------- #
# Main entry point                                                             #
# --------------------------------------------------------------------------- #

def run(
    gen_dir: Path,
    config: Any,
    generation: int,
    parent_generation: Optional[int],
    parent_design_id: Optional[str],
) -> Tuple[List[str], Optional[str]]:
    """
    Score all designs in *gen_dir*.

    Returns (winner_design_ids, primary_aligned_pdb_path).
    """
    gen_dir = Path(gen_dir)
    # Seed discovery: prefer first file in seeds/ (new layout), fall back to
    # legacy gen_dir/seed.pdb so the function works for old-style campaigns.
    seeds_dir = gen_dir / "seeds"
    if seeds_dir.is_dir():
        seed_candidates = sorted(seeds_dir.glob("seed_*.pdb"))
        seed_pdb = seed_candidates[0] if seed_candidates else gen_dir / "seed.pdb"
    else:
        seed_pdb = gen_dir / "seed.pdb"
    predict_outputs = gen_dir / "predict_outputs"
    aligned_dir = gen_dir / "aligned"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = gen_dir / "design_manifest.csv"
    manifest = _read_manifest(manifest_path)

    seed_structure = load_structure(seed_pdb)
    metrics_cfg = config.raw["metrics"]
    filter_cfg = config.raw["filter"]
    select_cfg = config.raw["select"]
    prediction_chains = config.raw["prediction"].get("chains_to_predict", [])

    variants = get_variants(config)
    variant_names = [v.get("name") for v in variants]
    predictor = get_predictor(config)

    # Pre-split metrics into per-variant, single-variant, and derived passes.
    # The order in metrics_cfg is preserved within each pass; derived metrics
    # always run last so they can reference the others.
    per_variant_metrics = [m for m in metrics_cfg if m.get("per_variant") and m["source"] != "derived"]
    single_metrics = [m for m in metrics_cfg if not m.get("per_variant") and m["source"] != "derived"]
    derived_metrics = [m for m in metrics_cfg if m["source"] == "derived"]

    # Primary alignment: the first non-confidence_json, non-derived, non-per_variant
    # metric that has an align_on.  Falls back to the first variant if no such
    # metric exists.
    primary_align_on, primary_variant_name = _find_primary_alignment(
        single_metrics, variant_names
    )

    rows = []
    for entry in manifest:
        design_id = entry["design_id"]
        print(f"  [score] {design_id}", end=" ... ", flush=True)
        row = _score_one(
            design_id=design_id,
            entry=entry,
            generation=generation,
            parent_generation=parent_generation,
            parent_design_id=parent_design_id,
            gen_dir=gen_dir,
            predict_outputs=predict_outputs,
            aligned_dir=aligned_dir,
            seed_structure=seed_structure,
            variants=variants,
            per_variant_metrics=per_variant_metrics,
            single_metrics=single_metrics,
            derived_metrics=derived_metrics,
            prediction_chains=prediction_chains,
            primary_align_on=primary_align_on,
            primary_variant_name=primary_variant_name,
            predictor=predictor,
        )
        rows.append(row)
        print(_row_status(row, per_variant_metrics, single_metrics, variant_names))

    df = _build_dataframe(
        rows, per_variant_metrics, single_metrics, derived_metrics,
        variant_names, prediction_chains,
    )

    df = _apply_filter(df, filter_cfg)
    df = _select_top(df, select_cfg, config.winners_per_generation)

    metrics_csv = gen_dir / "metrics.csv"
    df.to_csv(metrics_csv, index=False)
    print(f"[score] wrote {metrics_csv}")

    _append_to_ledger(df, gen_dir.parent)

    winner_rows = df[df["selected_for_next_round"] == True]
    winner_ids = winner_rows["design_id"].tolist()
    winners_json = gen_dir / "winners.json"
    with open(winners_json, "w") as f:
        json.dump({"generation": generation, "winners": winner_ids}, f, indent=2)
    print(f"[score] winners: {winner_ids}")

    if not winner_ids:
        return [], None

    top_winner_id = winner_ids[0]
    aligned_pdb = aligned_dir / f"{top_winner_id}.pdb"
    return winner_ids, str(aligned_pdb) if aligned_pdb.exists() else None


# --------------------------------------------------------------------------- #
# Per-design scoring                                                          #
# --------------------------------------------------------------------------- #

def _score_one(
    design_id: str,
    entry: dict,
    generation: int,
    parent_generation: Optional[int],
    parent_design_id: Optional[str],
    gen_dir: Path,
    predict_outputs: Path,
    aligned_dir: Path,
    seed_structure,
    variants: List[Dict[str, Any]],
    per_variant_metrics: List[Dict[str, Any]],
    single_metrics: List[Dict[str, Any]],
    derived_metrics: List[Dict[str, Any]],
    prediction_chains: list,
    primary_align_on: Optional[dict],
    primary_variant_name: Optional[str],
    predictor: str = "boltz",
) -> dict:
    """Score one design across all variants. Returns a flat dict of row fields."""
    # parent_design_id is stored per-row in the manifest (multi-seed campaigns).
    # Fall back to the generation-level argument for manifests that predate this.
    manifest_parent = entry.get("parent_design_id") or ""
    effective_parent_design_id = manifest_parent if manifest_parent else parent_design_id

    if predictor == "esmfold2":
        output_dir_field = str(predict_outputs / design_id)
    else:
        output_dir_field = str(_find_prediction_dir(predict_outputs, design_id) or (predict_outputs / design_id))

    row: dict = {
        "generation": generation,
        "design_id": design_id,
        "parent_generation": parent_generation,
        "parent_design_id": effective_parent_design_id,
        "mpnn_output_pdb": entry.get("mpnn_pdb", ""),
        "prediction_dir": output_dir_field,
        "aligned_pdb": "",
        "notes": "",
    }

    # Sequences from the MPNN PDB
    mpnn_pdb_path = Path(entry.get("mpnn_pdb", ""))
    if mpnn_pdb_path.exists():
        mpnn_struct = load_structure(mpnn_pdb_path, name=design_id)
        for chain_id in prediction_chains:
            row[f"seq_chain_{chain_id}"] = get_chain_sequence(mpnn_struct, chain_id)
    else:
        for chain_id in prediction_chains:
            row[f"seq_chain_{chain_id}"] = ""

    # Load all diffusion samples for each variant.
    # variant_state[vname] is a dict with:
    #   "samples": list of {pred_structure, confidence_json, ctx} dicts (one per sample)
    #   "load_error": str | None
    variant_state: Dict[Optional[str], Dict[str, Any]] = {}
    notes_parts: List[str] = []

    for v in variants:
        vname = v.get("name")
        subdir_name = variant_subdir_name(design_id, vname)
        pred_dir = predict_outputs / subdir_name
        if predictor == "esmfold2":
            sample_files = _find_esmfold2_outputs(pred_dir)
        else:
            sample_files = _find_predict_outputs(pred_dir)  # list of (model_path, json_path)

        state: Dict[str, Any] = {
            "variant_name": vname,
            "pred_dir": pred_dir,
            "samples": [],
            "load_error": None,
        }

        if not sample_files:
            state["load_error"] = f"no prediction in {pred_dir}"
        else:
            for s_idx, (model_path, json_path) in enumerate(sample_files):
                sample: Dict[str, Any] = {
                    "model_path": model_path,
                    "json_path": json_path,
                    "pred_structure": None,
                    "confidence_json": None,
                    "ctx": None,
                }
                try:
                    sample["pred_structure"] = load_structure(
                        model_path, name=f"{design_id}__{vname}_s{s_idx}"
                    )
                except Exception as e:
                    notes_parts.append(
                        f"{vname or 'default'} sample {s_idx}: load failed: {e}"
                    )
                    state["samples"].append(sample)
                    continue

                if json_path is not None:
                    try:
                        with open(json_path) as f:
                            sample["confidence_json"] = json.load(f)
                    except Exception:
                        pass  # JSON optional; confidence_json metrics will NaN

                ctx = MetricContext(sample["pred_structure"], seed_structure)
                ctx.confidence_json = sample["confidence_json"]
                sample["ctx"] = ctx
                state["samples"].append(sample)

        if state["load_error"]:
            notes_parts.append(f"{vname or 'default'}: {state['load_error']}")

        variant_state[vname] = state

    # Pass 1: per-variant metrics → one column per (metric, variant)
    for m in per_variant_metrics:
        for v in variants:
            vname = v.get("name")
            col = per_variant_column_name(m["name"], vname)
            state = variant_state[vname]
            row[col] = _eval_one_metric(m, state)

    # Pass 2: single-variant metrics → one column per metric
    for m in single_metrics:
        target_vname = m.get("variant")
        if target_vname is None and len(variants) > 0:
            target_vname = variants[0].get("name")
        state = variant_state.get(target_vname)
        if state is None:
            row[m["name"]] = float("nan")
            notes_parts.append(f"{m['name']}: unknown variant {target_vname!r}")
            continue
        row[m["name"]] = _eval_one_metric(m, state)

    # Pass 3: derived metrics — evaluate over already-computed row values.
    # Allowed names: every per_variant column + every single-variant metric name.
    allowed_names: set = set()
    variant_names_iter = [v.get("name") for v in variants]
    for m in per_variant_metrics:
        for vn in variant_names_iter:
            allowed_names.add(per_variant_column_name(m["name"], vn))
    for m in single_metrics:
        allowed_names.add(m["name"])

    for m in derived_metrics:
        try:
            row[m["name"]] = eval_derived(m["expression"], row, allowed_names)
        except Exception as e:
            print(f"  WARNING: derived metric '{m['name']}' failed: {e}", file=sys.stderr)
            row[m["name"]] = float("nan")
            notes_parts.append(f"{m['name']}: {e}")

    # Write aligned PDB from sample 0 of the primary variant.
    # When diffusion_samples > 1, we use sample 0 as the representative
    # structure — do not try to average structures.
    if primary_align_on is not None and primary_variant_name in variant_state:
        primary_samples = variant_state[primary_variant_name].get("samples", [])
        primary_sample = next(
            (s for s in primary_samples if s.get("ctx") is not None), None
        )
        if primary_sample is not None:
            try:
                primary_sample["ctx"].apply_primary_alignment(primary_align_on)
                aligned_path = aligned_dir / f"{design_id}.pdb"
                save_structure(primary_sample["pred_structure"], aligned_path)
                row["aligned_pdb"] = str(aligned_path)
            except Exception as e:
                notes_parts.append(f"alignment failed: {e}")

    if notes_parts:
        row["notes"] = "; ".join(notes_parts)

    return row


def _eval_one_metric(metric: Dict[str, Any], variant_state: Dict[str, Any]) -> float:
    """Compute one metric against all diffusion samples for one variant.

    If diffusion_samples > 1 (i.e. multiple samples were loaded), computes the
    metric per sample and returns the mean over valid (non-NaN) samples.
    If all samples fail, returns NaN.
    """
    samples = variant_state.get("samples", [])
    valid_samples = [s for s in samples if s.get("ctx") is not None]
    if not valid_samples:
        return float("nan")

    source = metric["source"]
    handler = SOURCE_HANDLERS.get(source)
    if handler is None:
        print(f"  WARNING: unknown metric source '{source}'", file=sys.stderr)
        return float("nan")

    per_sample_values: List[float] = []
    for s in valid_samples:
        try:
            val = handler(
                s["pred_structure"],
                s["ctx"].seed,
                metric,
                s["ctx"],
            )
            if not math.isnan(val):
                per_sample_values.append(val)
        except Exception as e:
            print(
                f"  WARNING: metric '{metric['name']}' failed on variant "
                f"{variant_state['variant_name']!r} sample: {e}",
                file=sys.stderr,
            )

    if not per_sample_values:
        return float("nan")
    return float(sum(per_sample_values) / len(per_sample_values))


def _row_status(row: dict, per_variant_metrics, single_metrics, variant_names) -> str:
    """Short status string printed after each design: 'ok' / 'partial' / 'failed'."""
    sample_cols = []
    for m in per_variant_metrics:
        for vn in variant_names:
            sample_cols.append(per_variant_column_name(m["name"], vn))
    for m in single_metrics:
        sample_cols.append(m["name"])

    if not sample_cols:
        return "ok"

    def _is_nan(v):
        return v is None or (isinstance(v, float) and math.isnan(v))

    nan_count = sum(1 for c in sample_cols if c in row and _is_nan(row[c]))
    if nan_count == len(sample_cols):
        return "failed"
    if nan_count > 0:
        return "partial"
    return "ok"


# --------------------------------------------------------------------------- #
# Boltz output discovery (unchanged from single-variant pipeline)             #
# --------------------------------------------------------------------------- #

def _find_predict_outputs(pred_dir: Path) -> List[Tuple[Optional[Path], Optional[Path]]]:
    """
    Return a list of (model_path, confidence_json_path) — one per diffusion sample.

    Boltz writes all samples for a design into the same directory:

        predict_outputs/boltz_results_predict_inputs/predictions/<design_id>/
            <design_id>_model_0.cif
            <design_id>_model_1.cif
            ...
            confidence_<design_id>_model_0.json
            confidence_<design_id>_model_1.json
            ...

    Returns an empty list when no prediction directory exists.
    Returns a list of (model_path, json_path) pairs sorted by sample index.
    json_path may be None for samples that have a model file but no JSON.
    """
    design_id = pred_dir.name
    predict_outputs = pred_dir.parent

    if not predict_outputs.exists():
        return []

    actual_pred_dir = _find_prediction_dir(predict_outputs, design_id)
    if actual_pred_dir is None:
        return []

    # Collect model files for all samples, sorted by sample index.
    # Boltz names them <design_id>_model_N.{cif,pdb}.
    samples: List[Tuple[Optional[Path], Optional[Path]]] = []
    for suffix in (".cif", ".pdb"):
        model_files = sorted(
            actual_pred_dir.glob(f"*model_*{suffix}"),
            key=_sample_index,
        )
        if model_files:
            for model_path in model_files:
                idx = _sample_index(model_path)
                # Match confidence JSON by the same index
                json_candidates = sorted(
                    actual_pred_dir.glob(f"confidence_*model_{idx}.json")
                )
                json_path = json_candidates[0] if json_candidates else None
                samples.append((model_path, json_path))
            break   # found models in preferred suffix; stop

    return samples


def _sample_index(path: Path) -> int:
    """Extract the integer N from a filename like design_0000_model_N.cif."""
    stem = path.stem   # e.g. "design_0000_model_3"
    parts = stem.rsplit("_", 1)
    try:
        return int(parts[-1])
    except (ValueError, IndexError):
        return 0


def _find_esmfold2_outputs(pred_dir: Path) -> List[Tuple[Optional[Path], Optional[Path]]]:
    """
    Return a list of (model_path, confidence_json_path) — one per (seed, sample),
    for the PREBUILT esmfold2-apptainer container's `esmfold2_predict` CLI.

    For an AF3 JSON input named <name> (== variant_subdir_name(design_id, variant_name) — see
    af3_builder.build_af3_json and predict.py), the container writes:

        <predict_outputs>/<name>/
            <name>_model.cif                (container's own top-ranked pick)
            <name>_confidences.json         (ditto)
            <name>_ranking_scores.csv
            seed-<S>_sample-<N>/
                <name>_seed-<S>_sample-<N>_model.cif
                <name>_seed-<S>_sample-<N>_confidences.json
                <name>_seed-<S>_sample-<N>_full_metrics.pkl   (if --full-metrics)

    Unlike Boltz, *pred_dir* (== predict_outputs / name) IS the prediction
    directory directly — no _find_prediction_dir()-style glob is needed,
    because --output-dir plus the AF3 JSON's own "name" maps unambiguously
    to <output_dir>/<name>/.

    We deliberately enumerate every seed-*/sample-* subdirectory rather than
    using the container's own top-level <name>_model.cif (its own ranked
    pick): the pipeline ranks by its own configured select.sort_by across
    all variants, which is a different criterion than the container's
    internal ranking_score, so it needs every sample rather than one
    predetermined favourite. The container's own pick and
    ranking_scores.csv remain on disk and available for comparison, just
    not consulted here.

    Returns an empty list when no prediction directory exists.
    Returns a list of (model_path, json_path) sorted by (seed, sample).
    json_path may be None for a sample dir with a model file but no JSON
    (shouldn't happen in practice, but handled the same way
    _find_predict_outputs does).
    """
    if not pred_dir.is_dir():
        return []

    sample_dirs = sorted(
        (d for d in pred_dir.iterdir() if d.is_dir() and d.name.startswith("seed-")),
        key=_seed_sample_index,
    )

    samples: List[Tuple[Optional[Path], Optional[Path]]] = []
    for sample_dir in sample_dirs:
        model_files = sorted(sample_dir.glob("*_model.cif"))
        if not model_files:
            continue
        model_path = model_files[0]
        json_candidates = sorted(sample_dir.glob("*_confidences.json"))
        json_path = json_candidates[0] if json_candidates else None
        samples.append((model_path, json_path))

    return samples


def _seed_sample_index(path: Path) -> Tuple[int, int]:
    """Extract (seed, sample) ints from a directory named seed-S_sample-N.
    Malformed names sort first (0, 0) rather than raising, matching
    _sample_index's forgiving-parse convention for the Boltz side."""
    m = re.match(r"seed-(\d+)_sample-(\d+)$", path.name)
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2)))


def _find_prediction_dir(predict_outputs: Path, design_id: str) -> Optional[Path]:
    """
    Locate the per-design prediction directory inside Boltz's output tree.

    Boltz creates:
        <predict_outputs>/boltz_results_<input_stem>/predictions/<design_id>/

    Boltz only. The esmfold2 predictor writes a flat layout with no
    nested results directory — see _find_esmfold2_outputs() below.
    """
    candidates = sorted(
        predict_outputs.glob(f"*_results_*/predictions/{design_id}")
    )
    if candidates:
        return candidates[0]
    return None
    candidates = sorted(
        predict_outputs.glob(f"*_results_*/predictions/{design_id}")
    )
    if candidates:
        return candidates[0]
    return None


# --------------------------------------------------------------------------- #
# DataFrame building, filter, select                                          #
# --------------------------------------------------------------------------- #

_HEAD_COLS = [
    "generation", "design_id", "parent_generation", "parent_design_id",
    "mpnn_output_pdb", "prediction_dir", "aligned_pdb",
]
_TAIL_COLS = ["passed_filter", "selected_for_next_round", "notes"]


def _build_dataframe(
    rows: list,
    per_variant_metrics: list,
    single_metrics: list,
    derived_metrics: list,
    variant_names: List[Optional[str]],
    prediction_chains: list,
) -> pd.DataFrame:
    seq_cols = [f"seq_chain_{c}" for c in prediction_chains]
    metric_cols: List[str] = []
    for m in per_variant_metrics:
        for vn in variant_names:
            metric_cols.append(per_variant_column_name(m["name"], vn))
    for m in single_metrics:
        metric_cols.append(m["name"])
    for m in derived_metrics:
        metric_cols.append(m["name"])

    all_cols = _HEAD_COLS + seq_cols + metric_cols + _TAIL_COLS

    df = pd.DataFrame(rows)
    for col in all_cols:
        if col not in df.columns:
            df[col] = None
    extra_cols = [c for c in df.columns if c not in all_cols]
    df = df[all_cols + extra_cols]
    df["passed_filter"] = False
    df["selected_for_next_round"] = False
    return df


def _apply_filter(df: pd.DataFrame, filter_cfg: list) -> pd.DataFrame:
    OPS = {
        ">":  lambda a, b: a > b,
        ">=": lambda a, b: a >= b,
        "<":  lambda a, b: a < b,
        "<=": lambda a, b: a <= b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
    }
    mask = pd.Series([True] * len(df), index=df.index)
    for clause in filter_cfg:
        metric = clause["metric"]
        op = clause["op"]
        value = float(clause["value"])
        col = df[metric].astype(float)
        mask = mask & col.notna() & OPS[op](col, value)
    df.loc[mask, "passed_filter"] = True
    return df


def _select_top(df: pd.DataFrame, select_cfg: dict, top_n: int) -> pd.DataFrame:
    sort_by = select_cfg["sort_by"]
    direction = select_cfg.get("direction", "desc")
    ascending = direction == "asc"

    passed = df[df["passed_filter"] == True].copy()
    if passed.empty:
        return df

    passed_sorted = passed.sort_values(sort_by, ascending=ascending)
    top_ids = passed_sorted.iloc[:top_n]["design_id"].tolist()
    df.loc[df["design_id"].isin(top_ids), "selected_for_next_round"] = True
    return df


# --------------------------------------------------------------------------- #
# Ledger                                                                      #
# --------------------------------------------------------------------------- #

def _append_to_ledger(df: pd.DataFrame, campaign_dir: Path) -> None:
    ledger = campaign_dir / "ledger.csv"
    if ledger.exists():
        # NB: column-set drift across generations is possible if the user edits
        # config.yaml mid-campaign.  pandas handles this by writing the
        # existing-column subset.  Use orchestrate.py rebuild-ledger to
        # re-derive ledger.csv from per-gen metrics.csv files after such edits.
        df.to_csv(ledger, mode="a", header=False, index=False)
    else:
        df.to_csv(ledger, index=False)


# --------------------------------------------------------------------------- #
# Primary alignment selection                                                 #
# --------------------------------------------------------------------------- #

def _find_primary_alignment(
    single_metrics: list,
    variant_names: List[Optional[str]],
) -> Tuple[Optional[dict], Optional[str]]:
    """
    Return (align_on, variant_name) for the metric that determines the
    next-gen seed.  The first single-variant metric with an align_on and a
    non-confidence_json source wins.  Variant defaults to the first variant.
    """
    default_vname = variant_names[0] if variant_names else None
    for m in single_metrics:
        if m.get("source") in ("confidence_json", "boltz_json"):
            continue
        if "align_on" not in m:
            continue
        return m["align_on"], m.get("variant", default_vname)
    return None, default_vname


def _read_manifest(manifest_path: Path) -> list:
    with open(manifest_path, newline="") as f:
        return list(csv.DictReader(f))
