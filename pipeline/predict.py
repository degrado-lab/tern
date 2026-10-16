"""
predict.py — Phase 2: build structure-prediction inputs and run
the configured predictor (Boltz or ESMFold2 — see runtime.slurm.predictor).

Split into two halves so the SLURM backend can run them as separate job
steps around the GPU work (see runners.py's module docstring):

    prep(gen_dir, config)    Determine variants, write one input file per
                             (design, variant) — Boltz-format YAML or
                             AF3-format JSON depending on the configured
                             predictor (yaml_builder.py / af3_builder.py) —
                             dispatch to build_boltz_command() or
                             build_esmfold2_command() per
                             runners.get_predictor(config), emit the result
                             to gen_dir/_cmds/predict.sh.
    collect(gen_dir, config) Verify every (design, variant) prediction
                             landed. Raises loudly, listing what's missing,
                             rather than letting score.py silently treat a
                             missing prediction as a filtered-out design.

    run(gen_dir, config)     local backend only: prep(), execute the
                             command in-process, then collect() to verify.

The two predictors differ in input format and output layout:

    boltz     Boltz YAML in, `boltz_results_*/predictions/<id>/` out.
    esmfold2  AF3 JSON in (esmfold2-apptainer's `esmfold2_predict` CLI),
              flat `<predict_outputs>/<name>/seed-<S>_sample-<N>/` out.

Both input builders are called with the same `variants.YamlSpec` (msa,
ligands, modifications, cyclic_chains, constraints, templates,
properties); only the serialization target differs.
"""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .af3_builder import build_af3_json
from .yaml_builder import build_boltz_yaml
from .runners import (
    build_boltz_command,
    build_esmfold2_command,
    emit_command_script,
    emit_skip_script,
    get_predictor,
)
from .variants import get_variants, resolve_variant_yaml_spec, variant_subdir_name


CMDS_SUBDIR = "_cmds"
PREDICT_SCRIPT_NAME = "predict.sh"


# --------------------------------------------------------------------------- #
# prep()                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class PredictPrep:
    skipped: bool
    command: Optional[List[str]] = None
    cmds_script: Optional[Path] = None


def prep(gen_dir: Path, config: Any) -> PredictPrep:
    """Phase 2a: build structure-prediction inputs and the predict command.

    Writes gen_dir/_cmds/predict.sh for a separate job step to execute. If
    every (design, variant) prediction already exists, writes a no-op stub
    script instead and does not touch predict_inputs/.

    predict_inputs/ and predict_outputs/ keep those names regardless of which
    predictor is configured — pure naming legacy at this point (under
    predictor: esmfold2, predict_inputs/ actually holds AF3 JSON, not Boltz
    YAML), kept deliberately so nothing else (gen_job.sh, the resume-skip
    logic, other path references) needs to change for a predictor switch.
    """
    gen_dir = Path(gen_dir)
    manifest_path = gen_dir / "design_manifest.csv"
    predict_inputs = gen_dir / "predict_inputs"
    predict_outputs = gen_dir / "predict_outputs"
    cmds_script = gen_dir / CMDS_SUBDIR / PREDICT_SCRIPT_NAME

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"[predict] design_manifest.csv not found at {manifest_path}. "
            "Run the design phase first."
        )
    manifest = _read_manifest(manifest_path)

    variants = get_variants(config)
    chains = config.raw["prediction"].get("chains_to_predict", [])
    predictor = get_predictor(config)

    if _all_predictions_exist(predict_outputs, manifest, variants, predictor):
        print(f"[predict] all {predictor} predictions already present, skipping prep.")
        emit_skip_script(cmds_script, "predictions already complete")
        return PredictPrep(skipped=True, cmds_script=cmds_script)

    predict_inputs.mkdir(parents=True, exist_ok=True)
    predict_outputs.mkdir(parents=True, exist_ok=True)

    # --- build inputs (one per design × variant) ---
    seed = int((config.raw.get("esmfold2") or {}).get("seed", 0))
    n_inputs = 0
    for entry in manifest:
        design_id = entry["design_id"]
        mpnn_pdb = Path(entry["mpnn_pdb"])
        for v in variants:
            vname = v.get("name")
            subdir_name = variant_subdir_name(design_id, vname)
            spec = resolve_variant_yaml_spec(config, v)

            if predictor == "esmfold2":
                out_input = predict_inputs / f"{subdir_name}.json"
                if out_input.exists():
                    continue
                build_af3_json(
                    mpnn_pdb,
                    out_input,
                    chains,
                    name=subdir_name,
                    seed=seed,
                    msa=spec.msa,
                    ligands=spec.ligands,
                    extra_sequences=spec.extra_sequences,
                    modifications=spec.modifications,
                    cyclic_chains=spec.cyclic_chains,
                    constraints=spec.constraints,
                    templates=spec.templates,
                    properties=spec.properties,
                )
            else:
                out_input = predict_inputs / f"{subdir_name}.yaml"
                if out_input.exists():
                    continue
                build_boltz_yaml(
                    mpnn_pdb,
                    out_input,
                    chains,
                    msa=spec.msa,
                    ligands=spec.ligands,
                    extra_sequences=spec.extra_sequences,
                    modifications=spec.modifications,
                    cyclic_chains=spec.cyclic_chains,
                    constraints=spec.constraints,
                    templates=spec.templates,
                    properties=spec.properties,
                )
            n_inputs += 1

    total_inputs = len(manifest) * len(variants)
    print(
        f"[predict] built {n_inputs} new {predictor} input(s) in {predict_inputs} "
        f"({len(manifest)} designs × {len(variants)} variants = "
        f"{total_inputs} total inputs for this batch)"
    )

    if predictor == "esmfold2":
        cmd = build_esmfold2_command(config, predict_inputs, predict_outputs, gen_dir.parent)
    else:
        cmd = build_boltz_command(config, predict_inputs, predict_outputs, gen_dir.parent)
    print(f"[predict] {predictor} command (batching {total_inputs} inputs):\n  {' '.join(cmd)}")
    emit_command_script(
        [cmd], cmds_script, comments=[f"{predictor} predict over {total_inputs} input(s)"]
    )
    return PredictPrep(skipped=False, command=cmd, cmds_script=cmds_script)


# --------------------------------------------------------------------------- #
# collect()                                                                    #
# --------------------------------------------------------------------------- #

def collect(gen_dir: Path, config: Any) -> None:
    """Phase 2b: verify every (design, variant) prediction landed.

    Raises RuntimeError listing what's missing rather than letting a
    partially-failed run silently pass through to scoring, where a
    missing prediction would otherwise just look like a design that failed
    its filter.
    """
    gen_dir = Path(gen_dir)
    manifest_path = gen_dir / "design_manifest.csv"
    predict_outputs = gen_dir / "predict_outputs"

    manifest = _read_manifest(manifest_path)
    variants = get_variants(config)
    predictor = get_predictor(config)

    missing = _missing_predictions(predict_outputs, manifest, variants, predictor)
    if missing:
        preview = ", ".join(missing[:10])
        more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise RuntimeError(
            f"[predict] {len(missing)} of {len(manifest) * len(variants)} "
            f"{predictor} prediction(s) missing under {predict_outputs}: "
            f"{preview}{more}. Check the {predictor} job log."
        )

    print(
        f"[predict] all {len(manifest) * len(variants)} predictions "
        f"verified in {predict_outputs}"
    )


# --------------------------------------------------------------------------- #
# run() — local backend: prep, execute in-process, collect (verify)          #
# --------------------------------------------------------------------------- #

def run(gen_dir: Path, config: Any, dry_run: bool = False) -> None:
    """Run phase 2 for the generation whose working directory is *gen_dir*."""
    gen_dir = Path(gen_dir)
    prep_result = prep(gen_dir, config)
    if not prep_result.skipped:
        if dry_run:
            print("[predict] dry-run: skipping subprocess")
        else:
            subprocess.run(prep_result.command, check=True)

    if not dry_run:
        collect(gen_dir, config)

    print(f"[predict] predictions written to {gen_dir / 'predict_outputs'}")


# --------------------------------------------------------------------------- #
# Existence checks                                                            #
# --------------------------------------------------------------------------- #

def _all_predictions_exist(
    predict_outputs: Path,
    manifest: List[Dict[str, str]],
    variants: List[Dict[str, Any]],
    predictor: str,
) -> bool:
    if not predict_outputs.exists():
        return False
    for entry in manifest:
        design_id = entry["design_id"]
        for v in variants:
            subdir = variant_subdir_name(design_id, v.get("name"))
            if not _prediction_dir_exists(predict_outputs, subdir, predictor):
                return False
    return True


def _missing_predictions(
    predict_outputs: Path,
    manifest: List[Dict[str, str]],
    variants: List[Dict[str, Any]],
    predictor: str,
) -> List[str]:
    """Return ["design_id__variant", ...] for every prediction not found."""
    missing = []
    for entry in manifest:
        design_id = entry["design_id"]
        for v in variants:
            subdir = variant_subdir_name(design_id, v.get("name"))
            if not _prediction_dir_exists(predict_outputs, subdir, predictor):
                missing.append(subdir)
    return missing


def _prediction_dir_exists(predict_outputs: Path, design_id: str, predictor: str) -> bool:
    """Predictor-specific existence check, kept in lockstep with score.py's
    own discovery functions deliberately — score.py owns the authoritative
    definition of "does a prediction exist" for each predictor
    (_find_prediction_dir for Boltz, _find_esmfold2_outputs for esmfold2).
    If these two ever diverge, the resume-skip check here and the actual
    discovery in score.py disagree on whether a prediction exists, which
    either re-runs already-complete work or lets scoring silently treat a
    real prediction as missing.

    esmfold2 (the prebuilt esmfold2-apptainer container): flat
    `<predict_outputs>/<design_id>/` — the AF3 JSON's own "name" field maps
    directly to this directory, no results-dir glob. A prediction exists
    if at least one `seed-*_sample-*/*_model.cif` is present underneath.

    boltz: same widened glob as score.py's _find_prediction_dir().
    """
    if predictor == "esmfold2":
        pred_dir = predict_outputs / design_id
        if not pred_dir.is_dir():
            return False
        return any(pred_dir.glob("seed-*_sample-*/*_model.cif"))
    return bool(list(predict_outputs.glob(
        f"*_results_*/predictions/{design_id}"
    )))


def _read_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    with open(manifest_path, newline="") as f:
        return list(csv.DictReader(f))
