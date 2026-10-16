"""
Selection-dict -> atom list.

Schema (section 3.2 of the plan). All keys are optional; a selection is the AND
of all keys that ARE present. An empty dict means "all atoms".

    chain               str or [str]
    resnum              int, [int], or "start-end" (inclusive range)
    resname             str or [str]
    atom_names          [str]                       whitelist
    exclude_atom_names  [str]                       blacklist (applied after atom_names)
    elements            [str]                       whitelist
    exclude_elements    [str]                       blacklist; almost always [H]
    selector            one of: protein, ligand, hetatm, backbone, sidechain, all
    name                str                         single atom name (only inside atom_a/atom_b)

For atom_a/atom_b inside `atom_pair_distance`, an additional key is allowed:

    resolve_from_template:
        coords: [x, y, z]
        element: O           # optional; if given, restricts the search
        tol: 0.001            # Angstroms

That sub-block is resolved once against the campaign's starting PDB; the
resulting resnum is then frozen into state.json and substituted in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple, Union

# Canonical sets used by `selector: backbone` / `selector: sidechain`.
BACKBONE_ATOM_NAMES = {"N", "CA", "C", "O", "OXT", "H", "HA", "H1", "H2", "H3"}
STANDARD_AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # plus common protonated/alternate names
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN", "MSE",
}

ALLOWED_SELECTOR_VALUES = {"protein", "ligand", "hetatm", "backbone", "sidechain", "all"}

# Keys allowed in any selection dict
_BASE_KEYS = {
    "chain", "resnum", "resname",
    "atom_names", "exclude_atom_names",
    "elements", "exclude_elements",
    "selector", "name",
}
# Keys additionally allowed for atom_a/atom_b
_PAIR_EXTRA_KEYS = {"resolve_from_template"}


class SelectionError(ValueError):
    """Raised when a selection dict is malformed."""


@dataclass
class CompiledSelection:
    """A validated, fast-to-evaluate selection."""
    chains: Optional[set] = None
    resnums: Optional[set] = None
    resname_set: Optional[set] = None
    atom_name_whitelist: Optional[set] = None
    atom_name_blacklist: Optional[set] = None
    element_whitelist: Optional[set] = None
    element_blacklist: Optional[set] = None
    selector: Optional[str] = None
    single_atom_name: Optional[str] = None
    source_dict: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Compilation                                                                 #
# --------------------------------------------------------------------------- #

def _as_str_set(val: Union[str, Sequence[str]], *, key: str) -> set:
    if isinstance(val, str):
        return {val}
    if isinstance(val, (list, tuple, set)):
        out = set()
        for x in val:
            if not isinstance(x, str):
                raise SelectionError(f"'{key}' must contain only strings; got {x!r}")
            out.add(x)
        return out
    raise SelectionError(
        f"'{key}' must be a string or list of strings; got {type(val).__name__}"
    )


def _parse_resnum(val: Any) -> set:
    """Accepts int, [int...], 'start-end', or a list mixing those."""
    out = set()
    items = val if isinstance(val, (list, tuple)) else [val]
    for item in items:
        if isinstance(item, int):
            out.add(item)
        elif isinstance(item, str):
            s = item.strip()
            if "-" in s and not s.startswith("-"):
                lo_s, hi_s = s.split("-", 1)
                try:
                    lo, hi = int(lo_s), int(hi_s)
                except ValueError as e:
                    raise SelectionError(f"Bad resnum range {item!r}") from e
                if lo > hi:
                    raise SelectionError(f"Empty resnum range {item!r} (start > end)")
                out.update(range(lo, hi + 1))
            else:
                try:
                    out.add(int(s))
                except ValueError as e:
                    raise SelectionError(f"Bad resnum value {item!r}") from e
        else:
            raise SelectionError(f"resnum entries must be int or string; got {item!r}")
    return out


def compile_selection(sel: Any, *, allow_pair_extras: bool = False) -> CompiledSelection:
    """
    Validate a selection dict and return a CompiledSelection.

    `allow_pair_extras` is True for atom_a/atom_b — those can additionally carry
    `name` (single atom). `resolve_from_template` must be resolved before this
    is called (use resolve_template_in_selection()).
    """
    if sel is None:
        sel = {}
    if not isinstance(sel, dict):
        raise SelectionError(f"Selection must be a dict; got {type(sel).__name__}")

    allowed = _BASE_KEYS | (_PAIR_EXTRA_KEYS if allow_pair_extras else set())
    unknown = set(sel) - allowed
    if unknown:
        raise SelectionError(f"Unknown selection keys: {sorted(unknown)}")

    if "resolve_from_template" in sel:
        raise SelectionError(
            "'resolve_from_template' must be resolved to a concrete resnum before "
            "compile_selection; call resolve_template_in_selection() first"
        )

    out = CompiledSelection(source_dict=dict(sel))

    if "chain" in sel:
        out.chains = _as_str_set(sel["chain"], key="chain")

    if "resnum" in sel:
        out.resnums = _parse_resnum(sel["resnum"])

    if "resname" in sel:
        out.resname_set = _as_str_set(sel["resname"], key="resname")

    if "atom_names" in sel:
        out.atom_name_whitelist = _as_str_set(sel["atom_names"], key="atom_names")

    if "exclude_atom_names" in sel:
        out.atom_name_blacklist = _as_str_set(
            sel["exclude_atom_names"], key="exclude_atom_names"
        )

    if "elements" in sel:
        out.element_whitelist = _as_str_set(sel["elements"], key="elements")

    if "exclude_elements" in sel:
        out.element_blacklist = _as_str_set(sel["exclude_elements"], key="exclude_elements")

    if "selector" in sel:
        s = sel["selector"]
        if s not in ALLOWED_SELECTOR_VALUES:
            raise SelectionError(
                f"selector must be one of {sorted(ALLOWED_SELECTOR_VALUES)}; got {s!r}"
            )
        out.selector = s

    if "name" in sel:
        if not allow_pair_extras:
            raise SelectionError("'name' (single-atom) is only valid inside atom_a/atom_b")
        if not isinstance(sel["name"], str):
            raise SelectionError("'name' must be a string")
        out.single_atom_name = sel["name"]

    return out


# --------------------------------------------------------------------------- #
# Evaluation                                                                  #
# --------------------------------------------------------------------------- #

def _residue_is_protein(resname: str) -> bool:
    return resname.strip().upper() in STANDARD_AMINO_ACIDS


def _selector_matches(selector: str, resname: str, atom_name: str, hetfield: str) -> bool:
    """hetfield is BioPython's residue.id[0]: ' ' for standard, 'H_*' for hetatms, 'W' for waters."""
    rn = resname.strip().upper()
    is_protein = _residue_is_protein(rn)
    is_hetatm = hetfield != " "
    if selector == "all":
        return True
    if selector == "protein":
        return is_protein
    if selector == "ligand":
        return is_hetatm and hetfield != "W" and rn != "HOH"
    if selector == "hetatm":
        return is_hetatm
    if selector == "backbone":
        return is_protein and atom_name.strip() in BACKBONE_ATOM_NAMES
    if selector == "sidechain":
        return is_protein and atom_name.strip() not in BACKBONE_ATOM_NAMES
    return False  # unreachable due to validation


def atom_passes(
    sel: CompiledSelection,
    chain_id: str,
    resnum: int,
    resname: str,
    atom_name: str,
    element: str,
    hetfield: str = " ",
) -> bool:
    """Check a single atom against a compiled selection."""
    a = atom_name.strip()
    e = (element or "").strip().upper()
    rn = resname.strip().upper()

    if sel.chains is not None and chain_id not in sel.chains:
        return False
    if sel.resnums is not None and resnum not in sel.resnums:
        return False
    if sel.resname_set is not None and rn not in {r.upper() for r in sel.resname_set}:
        return False
    if sel.atom_name_whitelist is not None and a not in sel.atom_name_whitelist:
        return False
    if sel.atom_name_blacklist is not None and a in sel.atom_name_blacklist:
        return False
    if sel.element_whitelist is not None and e not in {x.upper() for x in sel.element_whitelist}:
        return False
    if sel.element_blacklist is not None and e in {x.upper() for x in sel.element_blacklist}:
        return False
    if sel.selector is not None and not _selector_matches(sel.selector, rn, a, hetfield):
        return False
    if sel.single_atom_name is not None and a != sel.single_atom_name.strip():
        return False
    return True


# --------------------------------------------------------------------------- #
# Materialisation against a parsed structure                                  #
# --------------------------------------------------------------------------- #

def _iter_model_atoms(structure):
    """Yield (chain.id, resnum, hetfield, resname, atom) for model[0]."""
    try:
        model = next(iter(structure))
    except StopIteration:
        return
    for chain in sorted(model, key=lambda c: c.id):
        for residue in sorted(chain, key=lambda r: (r.id[1], r.id[2])):
            hetfield, resnum, _icode = residue.id
            resname = residue.get_resname()
            for atom in residue:
                yield chain.id, resnum, hetfield, resname, atom


def select_atoms_from_structure(structure, sel: CompiledSelection) -> List:
    """
    Walk a Bio.PDB.Structure and return atoms matching the selection.

    Returns a list of Bio.PDB.Atom objects in a deterministic order: chain ID
    (alphabetical), then residue number (ascending), then file order within
    the residue.  Determinism matters because `matching: by_order` depends on it.
    """
    out = []
    for chain_id, resnum, hetfield, resname, atom in _iter_model_atoms(structure):
        element = getattr(atom, "element", "") or atom.get_name()[0]
        if atom_passes(sel, chain_id, resnum, resname, atom.get_name(), element, hetfield):
            out.append(atom)
    return out


def select_atoms_with_keys(structure, sel: CompiledSelection) -> List[Tuple[Tuple, object]]:
    """
    Same as select_atoms_from_structure but each entry is ((chain, resnum, atom_name), Atom).

    Used by `by_atom_name` matching across two structures.
    """
    out = []
    for chain_id, resnum, hetfield, resname, atom in _iter_model_atoms(structure):
        element = getattr(atom, "element", "") or atom.get_name()[0]
        if atom_passes(sel, chain_id, resnum, resname, atom.get_name(), element, hetfield):
            out.append(((chain_id, resnum, atom.get_name().strip()), atom))
    return out


# --------------------------------------------------------------------------- #
# resolve_from_template                                                       #
# --------------------------------------------------------------------------- #

def resolve_template_in_selection(sel: dict, template_structure) -> dict:
    """
    Given an atom_a/atom_b dict that may contain a `resolve_from_template`
    sub-block, find the matching residue in the template structure and return
    a new dict with `resolve_from_template` replaced by a concrete `resnum`.

    Mirrors rf3_boltz_score.find_target_residue:
      - search all atoms in the template,
      - filter by `element` (default: any),
      - match coordinates within `tol` (default 0.001 A),
      - return the first hit's residue number.

    The result is suitable for caching in state.json and re-using on every
    subsequent generation.
    """
    if not isinstance(sel, dict) or "resolve_from_template" not in sel:
        return dict(sel) if isinstance(sel, dict) else sel

    block = sel["resolve_from_template"]
    if not isinstance(block, dict):
        raise SelectionError("'resolve_from_template' must be a dict")
    if "coords" not in block:
        raise SelectionError("'resolve_from_template' requires 'coords'")
    coords = block["coords"]
    if not (isinstance(coords, (list, tuple)) and len(coords) == 3):
        raise SelectionError("'resolve_from_template.coords' must be a list of 3 numbers")
    target = tuple(float(c) for c in coords)
    element_filter = block.get("element")
    if element_filter is not None:
        element_filter = element_filter.upper()
    tol = float(block.get("tol", 0.001))

    chain_filter = sel.get("chain")
    if isinstance(chain_filter, str):
        chain_filter = {chain_filter}
    elif isinstance(chain_filter, (list, tuple, set)):
        chain_filter = set(chain_filter)

    hit_resnum = None
    for model in template_structure:
        for chain in model:
            if chain_filter is not None and chain.id not in chain_filter:
                continue
            for residue in chain:
                for atom in residue:
                    elt = (getattr(atom, "element", "") or atom.get_name()[0]).upper()
                    if element_filter is not None and elt != element_filter:
                        continue
                    c = atom.coord
                    if (abs(c[0] - target[0]) < tol
                            and abs(c[1] - target[1]) < tol
                            and abs(c[2] - target[2]) < tol):
                        hit_resnum = residue.id[1]
                        break
                if hit_resnum is not None:
                    break
            if hit_resnum is not None:
                break
        if hit_resnum is not None:
            break

    if hit_resnum is None:
        raise SelectionError(
            f"resolve_from_template: no atom found at coords {target} "
            f"(element={element_filter}, tol={tol})"
        )

    new = {k: v for k, v in sel.items() if k != "resolve_from_template"}
    new["resnum"] = hit_resnum
    return new
