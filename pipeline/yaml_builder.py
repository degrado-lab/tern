"""
Build Boltz input YAML files from MPNN output PDBs.

Boltz input YAML schema (v1) — fields written by this module
-------------------------------------------------------------

    version: 1
    sequences:
      - protein:
          id: CHAIN_ID
          sequence: SEQUENCE          # read from MPNN output PDB
          msa: MSA_PATH               # "empty", a path, or omitted
          modifications:              # optional
            - position: RES_IDX       # 1-based
              ccd: CCD_CODE
          cyclic: false               # optional, default false
      - ligand:
          id: CHAIN_ID
          ccd: CCD_CODE               # exclusive with smiles
          smiles: 'SMILES'            # exclusive with ccd
    constraints:                      # optional top-level list
      - bond:
          atom1: [CHAIN_ID, RES_IDX, ATOM_NAME]
          atom2: [CHAIN_ID, RES_IDX, ATOM_NAME]
      - pocket:
          binder: CHAIN_ID
          contacts: [[CHAIN_ID, RES_IDX], ...]
          max_distance: FLOAT         # optional, default 6.0 Å
          force: false                # optional
      - contact:
          token1: [CHAIN_ID, RES_IDX_OR_ATOM]
          token2: [CHAIN_ID, RES_IDX_OR_ATOM]
          max_distance: FLOAT         # optional
          force: false                # optional
    templates:                        # optional top-level list
      - cif: PATH                     # exclusive with pdb
        chain_id: CHAIN_ID            # optional
        template_id: CHAIN_ID         # optional
        force: false                  # optional
        threshold: FLOAT              # required if force: true
      - pdb: PATH                     # exclusive with cif
        chain_id: [CHAIN_ID, ...]     # optional
        template_id: [CHAIN_ID, ...]  # optional
    properties:                       # optional top-level list
      - affinity:
          binder: CHAIN_ID

Chain order in the emitted `sequences` list
--------------------------------------------
Entries are written in a fixed order:

    1. chains_to_predict, in the order listed  (sequence read from the PDB)
    2. extra_sequences, in the order listed    (sequence given literally)
    3. ligands, in the order listed

This order is a contract, because confidence metrics address chains by
POSITION, not by id: `chain_pair_iptm.0.1` means "entry 0 vs entry 1" of this
list. Adding an extra_sequences chain therefore shifts the index of every
ligand after it. If you add a literal chain to a config whose metrics use
positional keys, re-check those keys — a stale `chain_pair_iptm.0.1` will
keep resolving, but to a different pair of chains.

Config keys that drive this module
-----------------------------------
    boltz:
        chains_to_predict: [A, B]
        msa: ...                      # scalar or per-chain dict
        ligands: [...]                # optional
        extra_sequences:              # optional literal protein chains
            - {id: C, sequence: MKVLAA}
        constraints: [...]            # optional base constraints
        templates: [...]              # optional base templates
        properties: [...]             # optional base properties
        sequences:                    # optional per-chain overrides on the
            A:                        # PDB-derived chains ONLY — this cannot
                modifications:        # set a sequence (see extra_sequences)
                    - {position: 32, ccd: SEP}
                cyclic: false
        variants:
            - name: free
            - name: bond1
              constraints:
                - bond:
                    atom1: [A, 8, OH]
                    atom2: [B, 89, OH]
              sequences:
                A:
                    modifications:
                        - {position: 32, ccd: SEP}
              templates:
                - cif: /path/to/template.cif
              properties:
                - affinity:
                    binder: B

The variant dict is a partial overlay.  Each list-typed field (constraints,
templates, properties) in the variant *replaces* the corresponding base field
entirely when present — there is no concatenation.  Per-chain sequence
overrides (modifications, cyclic) in the variant replace the corresponding
base per-chain overrides for each chain present in the variant.sequences dict;
chains absent from variant.sequences keep their base overrides.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

def build_boltz_yaml(
    mpnn_pdb: Union[str, Path],
    out_yaml: Union[str, Path],
    chains_to_predict: List[str],
    *,
    msa: Optional[Union[str, Dict[str, str]]] = None,
    ligands: Optional[List[Dict[str, Any]]] = None,
    extra_sequences: Optional[List[Dict[str, Any]]] = None,
    modifications: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    cyclic_chains: Optional[Dict[str, bool]] = None,
    constraints: Optional[List[Dict[str, Any]]] = None,
    templates: Optional[List[Dict[str, Any]]] = None,
    properties: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Write a single Boltz input YAML for *mpnn_pdb*.

    Parameters
    ----------
    mpnn_pdb:
        The MPNN output PDB to read sequences from.
    out_yaml:
        Where to write the YAML.
    chains_to_predict:
        List of protein chain IDs to pull from the PDB.
    msa:
        MSA specification — scalar ``"empty"``/path or per-chain dict.
    ligands:
        List of ligand dicts, each with ``id`` and either ``ccd`` or
        ``smiles``.
    extra_sequences:
        Literal protein chains NOT present in *mpnn_pdb*, each a dict with
        ``id`` and ``sequence``, optionally ``modifications`` / ``cyclic``
        inline.  Those inline fields are read off the entry itself rather
        than from the ``modifications`` / ``cyclic_chains`` arguments, which
        address PDB-derived chains by id.  Emitted after all PDB-derived
        chains and before any ligands — see the module docstring on chain
        order and positional metric keys.
    modifications:
        Per-chain dict of modification lists.  Key = chain id, value = list
        of ``{position: int, ccd: str}`` dicts (1-based position).
    cyclic_chains:
        Per-chain dict of cyclic flags.  Key = chain id, value = bool.
    constraints:
        Top-level Boltz constraint list.  Each entry is a dict with exactly
        one of the keys ``bond``, ``pocket``, or ``contact``.
    templates:
        Top-level Boltz template list.  Each entry is a dict with exactly
        one of the keys ``cif`` or ``pdb``.
    properties:
        Top-level Boltz properties list.  Currently only ``affinity`` is
        supported.
    """
    mpnn_pdb = Path(mpnn_pdb)
    out_yaml = Path(out_yaml)

    chain_sequences = _read_chain_sequences(mpnn_pdb, chains_to_predict)

    doc: Dict[str, Any] = {"version": 1, "sequences": []}

    # Protein chains
    for chain_id in chains_to_predict:
        seq = chain_sequences.get(chain_id, "")
        if not seq:
            raise ValueError(
                f"Chain '{chain_id}' not found or has no protein residues in {mpnn_pdb}"
            )
        protein: Dict[str, Any] = {"id": chain_id, "sequence": seq}

        msa_val = _resolve_msa_for_chain(msa, chain_id)
        if msa_val is not None:
            protein["msa"] = msa_val

        chain_mods = (modifications or {}).get(chain_id)
        if chain_mods:
            protein["modifications"] = [
                {"position": int(m["position"]), "ccd": str(m["ccd"])}
                for m in chain_mods
            ]

        chain_cyclic = (cyclic_chains or {}).get(chain_id)
        if chain_cyclic is not None:
            protein["cyclic"] = bool(chain_cyclic)

        doc["sequences"].append({"protein": protein})

    # Literal protein chains (extra_sequences) — not in the design PDB, so the
    # sequence comes straight from config. Emitted after the PDB-derived
    # chains so adding one never renumbers them.
    for i, ent in enumerate(extra_sequences or []):
        chain_id = ent.get("id")
        seq = ent.get("sequence")
        if not chain_id or not seq:
            raise ValueError(
                f"extra_sequences[{i}] must specify both 'id' and 'sequence'; "
                f"got {ent!r}"
            )
        if chain_id in chains_to_predict:
            raise ValueError(
                f"extra_sequences[{i}] declares chain '{chain_id}', which is also in "
                f"chains_to_predict {chains_to_predict} — a chain cannot be both "
                f"read from the PDB and given literally"
            )
        protein = {"id": chain_id, "sequence": str(seq)}

        msa_val = _resolve_msa_for_chain(msa, chain_id)
        if msa_val is not None:
            protein["msa"] = msa_val

        if ent.get("modifications"):
            protein["modifications"] = [
                {"position": int(m["position"]), "ccd": str(m["ccd"])}
                for m in ent["modifications"]
            ]

        if ent.get("cyclic") is not None:
            protein["cyclic"] = bool(ent["cyclic"])

        doc["sequences"].append({"protein": protein})

    # Ligand chains
    for lig in ligands or []:
        lig_id = lig["id"]
        if "ccd" in lig:
            lig_block: Dict[str, Any] = {"id": lig_id, "ccd": lig["ccd"]}
        elif "smiles" in lig:
            lig_block = {"id": lig_id, "smiles": lig["smiles"]}
        else:
            raise ValueError(
                f"Ligand '{lig_id}' must specify either 'ccd' or 'smiles'"
            )
        doc["sequences"].append({"ligand": lig_block})

    # Top-level optional blocks
    if constraints:
        doc["constraints"] = constraints
    if templates:
        doc["templates"] = templates
    if properties:
        doc["properties"] = properties

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml, "w") as f:
        yaml.dump(doc, f, default_flow_style=False, sort_keys=False)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _read_chain_sequences(pdb_path: Path, chains: List[str]) -> Dict[str, str]:
    """Return {chain_id: amino_acid_sequence} for each requested chain."""
    try:
        from Bio.PDB import PDBParser
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("s", str(pdb_path))
    except ImportError:
        return _read_chain_sequences_raw(pdb_path, chains)

    from .pdb_utils import get_chain_sequence
    return {c: get_chain_sequence(structure, c) for c in chains}


def _read_chain_sequences_raw(pdb_path: Path, chains: List[str]) -> Dict[str, str]:
    """Fallback: parse ATOM records directly without Biopython."""
    THREE_TO_ONE = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        "HID": "H", "HIE": "H", "HIP": "H", "MSE": "M",
    }
    seen: Dict[str, Dict[int, str]] = {c: {} for c in chains}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            chain_id = line[21]
            if chain_id not in seen:
                continue
            try:
                resnum = int(line[22:26].strip())
                resname = line[17:20].strip()
            except ValueError:
                continue
            if resnum not in seen[chain_id]:
                seen[chain_id][resnum] = resname
    result: Dict[str, str] = {}
    for chain_id in chains:
        resnums = sorted(seen[chain_id].keys())
        result[chain_id] = "".join(
            THREE_TO_ONE.get(seen[chain_id][rn].upper(), "X") for rn in resnums
        )
    return result


def _resolve_msa_for_chain(
    msa: Optional[Union[str, Dict[str, Optional[str]]]],
    chain_id: str,
) -> Optional[str]:
    """Return the MSA value to write for *chain_id*, or None to omit the field.

    Scalar msa:  "empty" or a path string — applied to every chain.
    Dict msa:    {chain_id: value}.  Missing key or explicit null → omit.
    None:        omit msa for all chains.
    """
    if msa is None:
        return None
    if isinstance(msa, dict):
        val = msa.get(chain_id)
        return str(val) if val is not None else None
    return str(msa)
