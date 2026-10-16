"""
PDB utilities — replaces laser_heater.py.

mark_designable_bfactors(input_pdb, output_pdb, designable_residues)
    Reads a PDB, sets B-factor to 0.0 for every residue in *designable_residues*
    and 1.0 for everything else, writes the result.  This is what LASErMPNN
    uses to determine which positions to design.

    *designable_residues* can be:
        - A space-separated string:  "B89 B90-B96 C50"
        - A list of strings:         ["B89", "B90-B96", "C50"]
        - A list of (chain, resnum): [("B", 89), ("B", 90), ...]
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable, Set, Tuple, Union


# --------------------------------------------------------------------------- #
# Residue-spec parsing                                                        #
# --------------------------------------------------------------------------- #

ResidueKey = Tuple[str, int]   # (chain_id, resnum)


def parse_residue_spec(spec: Union[str, Iterable]) -> Set[ResidueKey]:
    """
    Turn a space-separated string or iterable of tokens into a set of
    (chain_id, resnum) tuples.

    Supported token formats:
        B89          single residue
        B89-B96      inclusive range on the same chain
        B89-96       same-chain range, chain ID omitted on upper bound
    """
    if isinstance(spec, str):
        tokens = spec.split()
    else:
        tokens = list(spec)

    result: Set[ResidueKey] = set()
    for token in tokens:
        if isinstance(token, (tuple, list)) and len(token) == 2:
            # Already a (chain, resnum) pair
            chain, resnum = token
            result.add((str(chain), int(resnum)))
            continue
        token = str(token).strip()
        if not token:
            continue
        if "-" in token:
            # Range: "B89-B96" or "B89-96"
            lo_s, hi_s = token.split("-", 1)
            chain_lo, resnum_lo = _split_chain_resnum(lo_s)
            if hi_s and hi_s[0].isalpha():
                chain_hi, resnum_hi = _split_chain_resnum(hi_s)
                if chain_lo != chain_hi:
                    raise ValueError(
                        f"Range '{token}' spans two chains ({chain_lo} and {chain_hi}). "
                        "Use separate entries for separate chains."
                    )
            else:
                chain_hi = chain_lo
                resnum_hi = int(hi_s)
            if resnum_lo > resnum_hi:
                raise ValueError(
                    f"Empty range '{token}' (start {resnum_lo} > end {resnum_hi})"
                )
            for rn in range(resnum_lo, resnum_hi + 1):
                result.add((chain_lo, rn))
        else:
            chain, resnum = _split_chain_resnum(token)
            result.add((chain, resnum))

    return result


def _split_chain_resnum(token: str) -> Tuple[str, int]:
    """Split "B89" -> ("B", 89).  Accepts multi-char chains like "AA89"."""
    i = 0
    while i < len(token) and token[i].isalpha():
        i += 1
    if i == 0 or i == len(token):
        raise ValueError(f"Cannot parse chain+resnum from '{token}'")
    return token[:i], int(token[i:])


# --------------------------------------------------------------------------- #
# B-factor marking                                                            #
# --------------------------------------------------------------------------- #

def mark_designable_bfactors(
    input_pdb: Union[str, Path],
    output_pdb: Union[str, Path],
    designable_residues: Union[str, Iterable],
) -> None:
    """
    Write a copy of *input_pdb* to *output_pdb* with B-factors set to:
        0.0  for each residue in *designable_residues*  (LASErMPNN will design)
        1.0  for all other residues                     (LASErMPNN will fix)

    Uses Biopython when available; falls back to a line-by-line PDB edit if not.
    """
    designable = parse_residue_spec(designable_residues)

    try:
        from Bio.PDB import PDBParser, PDBIO
        _mark_bfactors_biopython(input_pdb, output_pdb, designable)
    except ImportError:
        _mark_bfactors_raw(input_pdb, output_pdb, designable)


def _mark_bfactors_biopython(input_pdb, output_pdb, designable: Set[ResidueKey]):
    from Bio.PDB import PDBParser, PDBIO
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("s", str(input_pdb))
    for model in structure:
        for chain in model:
            for residue in chain:
                _, resnum, _ = residue.id
                bval = 0.0 if (chain.id, resnum) in designable else 1.0
                for atom in residue:
                    atom.bfactor = bval
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(output_pdb))


def _mark_bfactors_raw(input_pdb, output_pdb, designable: Set[ResidueKey]):
    """
    Fallback: edit B-factor column in-place on raw PDB text.
    Handles standard 80-column ATOM/HETATM records only.

    Applies _fix_hetatm_resname_columns() before parsing so that the 4-char
    residue name column-shift introduced by Biopython PDBIO (e.g. "LIG1") does
    not cause int() to choke on a chain-ID character.
    """
    raw = Path(input_pdb).read_text()
    text = _fix_hetatm_resname_columns(raw)
    out_lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            try:
                chain_id = line[21]
                resnum = int(line[22:26].strip())
                bval = 0.0 if (chain_id, resnum) in designable else 1.0
                bval_str = f"{bval:6.2f}"
                line = line[:60] + bval_str + line[66:]
            except (ValueError, IndexError):
                pass
        out_lines.append(line)
    Path(output_pdb).write_text("".join(out_lines))


# --------------------------------------------------------------------------- #
# Structure I/O helpers used by score.py                                     #
# --------------------------------------------------------------------------- #

def load_structure(path: Union[str, Path], name: str = "s"):
    """Load a PDB or mmCIF file as a Bio.PDB.Structure.

    mmCIF: falls back to a tolerant parse when the file omits _atom_site
    columns that Biopython's MMCIFParser requires but the mmCIF spec
    treats as optional.

    Why this is needed: Biopython's MMCIFParser indexes
    ``mmcif_dict["_atom_site.occupancy"]`` unconditionally and raises
    KeyError when it is absent. Boltz's CIFs include occupancy;
    ESMFold2's do not. Without this fallback every design fails to score
    with "load failed: '_atom_site.occupancy'" despite the predictions
    themselves being fine.

    Occupancy is genuinely absent rather than zero, so synthesising 1.00
    is the correct reading: these are single-conformer predicted
    structures where every atom is fully occupied by definition. Nothing
    in this pipeline reads occupancy — it only ever needs coordinates,
    chain/residue identity, atom names and element symbols — so the
    synthesised value cannot affect any metric.
    """
    path = Path(path)
    if path.suffix.lower() in (".cif", ".mmcif"):
        try:
            from Bio.PDB import MMCIFParser
        except ImportError:
            raise ImportError("Biopython is required to read mmCIF files")
        parser = MMCIFParser(QUIET=True)
        try:
            return parser.get_structure(name, str(path))
        except KeyError as exc:
            missing = str(exc).strip("'\"")
            if not missing.startswith("_atom_site."):
                raise
            return _load_mmcif_tolerant(path, name, missing)
    else:
        try:
            from Bio.PDB import PDBParser
            parser = PDBParser(QUIET=True)
        except ImportError:
            raise ImportError("Biopython is required to read PDB files")
        return parser.get_structure(name, str(path))


# Defaults for _atom_site columns that the mmCIF spec allows to be omitted
# but Biopython's MMCIFParser accesses unconditionally. Values chosen to be
# semantically correct for a single-conformer predicted structure.
_OPTIONAL_ATOM_SITE_DEFAULTS = {
    "_atom_site.occupancy": "1.00",       # fully occupied, single conformer
    "_atom_site.B_iso_or_equiv": "0.00",  # no experimental B-factor
    "_atom_site.pdbx_formal_charge": "?",  # unknown / not specified
    "_atom_site.label_alt_id": ".",       # no alternate conformations
}


def _load_mmcif_tolerant(path: Path, name: str, first_missing: str):
    """Parse an mmCIF whose _atom_site loop omits optional columns.

    Builds the mmCIF dict directly, fills in any missing optional column
    with a per-column default (never a blanket value — an unknown charge
    and a unit occupancy are not the same kind of thing), then drives
    MMCIFParser's structure builder against the patched dict.

    Fills every known-optional column in one pass rather than retrying
    per-KeyError, so a file missing two of them doesn't need two rounds.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.StructureBuilder import StructureBuilder

    mmcif_dict = MMCIF2Dict(str(path))

    anchor = mmcif_dict.get("_atom_site.id")
    if anchor is None:
        raise ValueError(
            f"{path}: mmCIF has no _atom_site.id; cannot determine atom count "
            f"to backfill missing column {first_missing!r}"
        )
    n_atoms = len(anchor)

    filled = []
    for column, default in _OPTIONAL_ATOM_SITE_DEFAULTS.items():
        if column not in mmcif_dict:
            mmcif_dict[column] = [default] * n_atoms
            filled.append(column)

    if first_missing not in _OPTIONAL_ATOM_SITE_DEFAULTS and first_missing not in mmcif_dict:
        # An _atom_site column we have no considered default for. Refuse
        # rather than invent one — silently guessing at a column this code
        # has never seen is how a wrong value ends up inside a metric.
        raise KeyError(
            f"{path}: mmCIF is missing required column {first_missing!r}, which "
            f"has no known safe default. Add it to "
            f"_OPTIONAL_ATOM_SITE_DEFAULTS in pdb_utils.py if a correct "
            f"default exists for it."
        )

    parser = MMCIFParser(QUIET=True)
    parser._mmcif_dict = mmcif_dict
    parser._structure_builder = StructureBuilder()
    parser._build_structure(name)
    return parser._structure_builder.get_structure()


def save_structure(structure, path: Union[str, Path]) -> None:
    """Save a Bio.PDB.Structure as PDB, with HETATM column normalisation.

    Biopython PDBIO writes CIF component IDs verbatim into the residue-name
    field of HETATM records.  The PDB spec allocates cols 17-19 (3 chars) for
    residue name with col 20 mandated blank.  When Boltz names a ligand "LIG1"
    (4 chars), PDBIO fills cols 17-20, consuming the blank and shifting
    chain_id one column right.  Any subsequent PDB parser reading the file
    naively — including Biopython PDBParser — then tries to parse a letter as
    an integer and raises ValueError.

    After writing to a buffer, _fix_hetatm_resname_columns() rewrites affected
    HETATM lines so that residue name is right-justified in cols 17-19, col 20
    is blank, and chain_id / resseq are restored to their correct positions.
    ATOM records and already-correct HETATM records are never modified.
    """
    import io as _io
    from Bio.PDB import PDBIO
    pdbio = PDBIO()
    pdbio.set_structure(structure)
    buf = _io.StringIO()
    pdbio.save(buf)
    fixed = _fix_hetatm_resname_columns(buf.getvalue())
    Path(path).write_text(fixed)


def get_chain_sequence(structure, chain_id: str) -> str:
    """Return the one-letter amino-acid sequence of a chain (protein residues only)."""
    THREE_TO_ONE = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
        "HID": "H", "HIE": "H", "HIP": "H", "MSE": "M",
    }
    seq = []
    try:
        model = next(iter(structure))
        chain = model[chain_id]
    except (StopIteration, KeyError):
        return ""
    for residue in sorted(chain, key=lambda r: (r.id[1], r.id[2])):
        if residue.id[0] != " ":
            continue  # skip HETATMs and waters
        rn = residue.get_resname().strip().upper()
        seq.append(THREE_TO_ONE.get(rn, "X"))
    return "".join(seq)


# --------------------------------------------------------------------------- #
# HETATM column normalisation (applied by save_structure)                    #
# --------------------------------------------------------------------------- #

def _fix_hetatm_resname_columns(pdb_text: str) -> str:
    """Correct HETATM lines where a 4-char residue name has shifted columns.

    PDB fixed-column format (0-indexed):
        cols  0– 5   record type  ("HETATM")
        cols  6–10   serial number
        col  11      blank
        cols 12–15   atom name
        col  16      alternate location indicator
        cols 17–19   residue name          ← 3 chars
        col  20      blank                 ← must be blank
        col  21      chain ID
        cols 22–25   residue sequence number
        col  26      insertion code
        cols 30–37   x coordinate
        cols 38–45   y coordinate
        cols 46–53   z coordinate
        cols 54–59   occupancy
        cols 60–65   B-factor

    When Biopython's PDBIO writes a 4-char CIF component ID (e.g. "LIG1") it
    fills cols 17–20, consuming the mandatory blank and shifting chain_id one
    column right into col 22 (the start of resseq).  Any PDB parser that then
    reads the file tries int(line[22:26]) = int("B   ") and raises ValueError.

    This function detects the shift (col 20 non-blank on a HETATM record),
    right-aligns the residue name into cols 17–19, restores the blank at col 20,
    and returns chain_id and resseq to their correct columns.  Every other line
    is passed through unchanged.
    """
    out = []
    for line in pdb_text.splitlines(keepends=True):
        if line.startswith("HETATM") and len(line) >= 27 and line[20] != ' ':
            # 4-char residue name occupying cols 17-20.
            # In the shifted line:
            #   cols 17-20: 4-char resname (e.g. "LIG1")
            #   col  21:    ' '  (chain_id displaced)
            #   col  22:    chain_id (e.g. 'B')
            #   cols 23-26: resseq (e.g. '   1')
            #   col  27 on: insertion code, blanks, coordinates ...
            resname_3 = line[17:20]          # first 3 chars — drop the 4th
            chain_id  = line[22] if len(line) > 22 else ' '
            resseq    = line[23:27] if len(line) > 26 else '    '
            rest      = line[27:]  if len(line) > 27 else '\n'
            line = (
                line[:17]
                + f"{resname_3:<3s}"   # cols 17-19: resname, left-justified
                + ' '                  # col  20: mandatory blank
                + chain_id             # col  21: chain ID
                + resseq               # cols 22-25: resseq (4 chars)
                + rest                 # col  26 onward: icode, coords, bfactor…
            )
        out.append(line)
    return "".join(out)
