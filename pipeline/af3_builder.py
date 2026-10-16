"""
af3_builder.py — Build AlphaFold3-style input JSON for the esmfold2-apptainer
container's `esmfold2_predict` CLI (github.com/magnusbauer/esmfold2-apptainer).

AF3 JSON schema — fields written by this module
----------------------------------------------------------------------------
This dialect reports version 4, which does not match public AlphaFold3
(1-3), so the container's own example inputs are authoritative here rather
than the published AF3 spec.

    {
      "name": "design_0000__bound",      # -> <output-dir>/<name>/ directly;
                                          # no nested results-dir glob needed,
                                          # unlike Boltz's boltz_results_*/
      "modelSeeds": [0],
      "sequences": [
        {"protein": {"id": "A", "sequence": "...",
                     "modifications": [{"modificationType": "SEP",
                                        "basePosition": 32}]}},
        {"ligand":  {"id": "B", "ccdCodes": ["ITN"]}},
        {"ligand":  {"id": "C", "smiles": "CCO"}}
      ],
      "dialect": "alphafold3",
      "version": 4
    }

Note "ccdCodes" (plural, list) — not "ccd" as in the Boltz YAML schema — and
"modificationType"/"basePosition" — not "ccd"/"position". These are the AF3
JSON field names; this module translates from the pipeline's internal
Boltz-shaped spec to them, it does not use the Boltz names directly.

Deliberately NOT implemented — unsupported by this dialect, or not needed:
    constraints, templates, properties   (Boltz-specific: bond/pocket/contact
                                          constraints, structural templates,
                                          binding-affinity properties)
    msa                                  (no msa field in this dialect;
                                          the pipeline folds single-sequence)
    DNA/RNA chains                       (supported by the container, but
                                          LASErMPNN only designs protein,
                                          so out of scope here)
A variant/config that sets constraints/templates/properties raises rather
than silently dropping them — a config written for Boltz shouldn't lose
behavior it explicitly asked for just because the predictor switched.

Chain order in the emitted "sequences" list
--------------------------------------------
Same contract as yaml_builder.py: chains_to_predict first (in order), then
extra_sequences (in order), then ligands. Confidence metrics address chains by
POSITION — `chain_pair_iptm.0.1` is "entry 0 vs entry 1" — so adding a literal
chain shifts every ligand index after it. Re-check positional metric keys when
you add one.

Config keys that drive this module
-----------------------------------
Same as yaml_builder.py: prediction.chains_to_predict, prediction.ligands,
prediction.extra_sequences (literal protein chains), prediction.sequences
(per-chain modifications/cyclic on PDB-derived chains), prediction.variants.
Called with the same variants.YamlSpec build_boltz_yaml receives; only the
serialization differs.

UNVERIFIED: "cyclic" on a protein entry. Neither example input uses a
cyclic chain, so this dialect's support for it is unconfirmed — if your
config sets a chain cyclic, validate the emitted JSON with
`esmfold2_predict --list-inputs` before trusting it in a real campaign.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .yaml_builder import _read_chain_sequences, _resolve_msa_for_chain


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

def build_af3_json(
    mpnn_pdb: Union[str, Path],
    out_json: Union[str, Path],
    chains_to_predict: List[str],
    *,
    name: str,
    seed: int = 0,
    msa: Optional[Union[str, Dict[str, str]]] = None,
    ligands: Optional[List[Dict[str, Any]]] = None,
    extra_sequences: Optional[List[Dict[str, Any]]] = None,
    modifications: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    cyclic_chains: Optional[Dict[str, bool]] = None,
    constraints: Optional[List[Dict[str, Any]]] = None,
    templates: Optional[List[Dict[str, Any]]] = None,
    properties: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Write a single AF3-format JSON input for *mpnn_pdb*.

    Same keyword signature as yaml_builder.build_boltz_yaml — both are
    called with `**variants.resolve_variant_yaml_spec(config, v)._asdict()`,
    so predict.py's prep() can dispatch between the two builders without
    two different spec-resolution code paths (see predict.py).

    Parameters
    ----------
    name:
        The AF3 JSON "name" field, and consequently the subdirectory this
        container creates under --output-dir. Pass
        variants.variant_subdir_name(design_id, variant_name) so the
        resulting layout matches what score.py's discovery function
        expects — see score.py's _find_esmfold2_outputs.
    seed:
        Written as modelSeeds: [seed]. The CLI's own --seed flag can
        override this per invocation; both are normally set to the same
        config-derived value (see runners.build_esmfold2_command).

    constraints / templates / properties raise ValueError if non-empty —
    see the module docstring for why these have no known equivalent here.
    """
    mpnn_pdb = Path(mpnn_pdb)
    out_json = Path(out_json)

    if constraints:
        raise ValueError(
            f"af3_builder: '{name}' has constraints configured, but this AF3 "
            f"dialect has no known equivalent (absent from both of the "
            f"container's example inputs). Remove constraints from this "
            f"variant/config for the esmfold2 predictor, or confirm real "
            f"support and extend build_af3_json()."
        )
    if templates:
        raise ValueError(
            f"af3_builder: '{name}' has templates configured, but this AF3 "
            f"dialect has no known equivalent. Remove from config, or "
            f"confirm support and extend build_af3_json()."
        )
    if properties:
        raise ValueError(
            f"af3_builder: '{name}' has properties (e.g. affinity) configured, "
            f"but this AF3 dialect has no known equivalent. Remove from "
            f"config, or confirm support and extend build_af3_json()."
        )

    chain_sequences = _read_chain_sequences(mpnn_pdb, chains_to_predict)

    sequences: List[Dict[str, Any]] = []

    # Protein chains
    for chain_id in chains_to_predict:
        seq = chain_sequences.get(chain_id, "")
        if not seq:
            raise ValueError(
                f"Chain '{chain_id}' not found or has no protein residues in {mpnn_pdb}"
            )
        protein: Dict[str, Any] = {"id": chain_id, "sequence": seq}

        msa_val = _resolve_msa_for_chain(msa, chain_id)
        if msa_val not in (None, "empty"):
            print(
                f"  WARNING: af3_builder: chain {chain_id} of '{name}' requests "
                f"msa={msa_val!r}, but no msa field is supported in this AF3 "
                f"dialect (unconfirmed by either example input). Ignoring — "
                f"folding single-sequence.",
            )

        chain_mods = (modifications or {}).get(chain_id)
        if chain_mods:
            # Boltz shape {position, ccd} -> AF3 shape
            # {basePosition, modificationType}. Positions are 1-based in
            # both.
            protein["modifications"] = [
                {"modificationType": str(m["ccd"]), "basePosition": int(m["position"])}
                for m in chain_mods
            ]

        chain_cyclic = (cyclic_chains or {}).get(chain_id)
        if chain_cyclic is not None:
            # UNVERIFIED for this dialect — see module docstring.
            protein["cyclic"] = bool(chain_cyclic)

        sequences.append({"protein": protein})

    # Literal protein chains (extra_sequences) — not in the design PDB, so the
    # sequence comes straight from config. Emitted after the PDB-derived
    # chains so adding one never renumbers them.
    for i, ent in enumerate(extra_sequences or []):
        chain_id = ent.get("id")
        seq = ent.get("sequence")
        if not chain_id or not seq:
            raise ValueError(
                f"extra_sequences[{i}] in '{name}' must specify both 'id' and "
                f"'sequence'; got {ent!r}"
            )
        if chain_id in chains_to_predict:
            raise ValueError(
                f"extra_sequences[{i}] in '{name}' declares chain '{chain_id}', which "
                f"is also in chains_to_predict {chains_to_predict} — a chain cannot be "
                f"both read from the PDB and given literally"
            )
        protein = {"id": chain_id, "sequence": str(seq)}

        msa_val = _resolve_msa_for_chain(msa, chain_id)
        if msa_val not in (None, "empty"):
            print(
                f"  WARNING: af3_builder: chain {chain_id} of '{name}' requests "
                f"msa={msa_val!r}, but no msa field is supported in this AF3 "
                f"dialect (unconfirmed by either example input). Ignoring — "
                f"folding single-sequence.",
            )

        if ent.get("modifications"):
            protein["modifications"] = [
                {"modificationType": str(m["ccd"]), "basePosition": int(m["position"])}
                for m in ent["modifications"]
            ]

        if ent.get("cyclic") is not None:
            # UNVERIFIED for this dialect — see module docstring.
            protein["cyclic"] = bool(ent["cyclic"])

        sequences.append({"protein": protein})

    # Ligand chains
    for lig in ligands or []:
        lig_id = lig["id"]
        if "ccd" in lig:
            ccd = lig["ccd"]
            lig_block: Dict[str, Any] = {
                "id": lig_id,
                "ccdCodes": [ccd] if isinstance(ccd, str) else list(ccd),
            }
        elif "smiles" in lig:
            lig_block = {"id": lig_id, "smiles": lig["smiles"]}
        else:
            raise ValueError(
                f"Ligand '{lig_id}' in '{name}' must specify either 'ccd' or 'smiles'"
            )
        sequences.append({"ligand": lig_block})

    doc: Dict[str, Any] = {
        "name": name,
        "modelSeeds": [int(seed)],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 4,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(doc, f, indent=2)
