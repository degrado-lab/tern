"""
Load and validate the campaign config YAML.

The config is read once at campaign-init time and again at the start of every
generation's run.  Validation happens at load time so problems are caught
before any compute starts.

The runtime block
-----------------
Two axes, independent of each other:

    runtime.backend     "local" — one machine with GPUs attached, generations
                                  run as an in-process foreground loop.
                        "slurm" — a SLURM cluster; one job per generation,
                                  each submitting the next.

    runtime.predictor   "boltz" | "esmfold2" — which structure predictor
                        folds each design.

Every combination of the two is supported.  Container images are named once,
backend-independently, under runtime.containers:

    runtime:
      backend: slurm
      predictor: esmfold2
      containers:
        mpnn:     /path/to/mpnn.sif
        esmfold2: /path/to/esmfold2.sif

Deprecated key names from earlier releases (backend: lambda, runtime.lambda.*,
runtime.slurm.nise_sif, runtime.slurm.esmfold2_sif, runtime.slurm.predictor)
are translated to the above at load time — see _normalize_legacy_keys().
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .selectors import resolve_template_in_selection


# --------------------------------------------------------------------------- #
# Config dataclass                                                             #
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    """Typed view over the raw YAML dict.  Access raw fields via .raw."""

    raw: Dict[str, Any]

    campaign_name: str = ""
    max_generations: int = 20
    designs_per_generation: int = 100
    winners_per_generation: int = 1
    starting_pdb: Path = field(default_factory=lambda: Path("templates/starting.pdb"))

    # resolved_atoms[metric_name][key] = resolved_resnum (from resolve_from_template)
    resolved_atoms: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

REQUIRED_TOP_LEVEL = ["campaign", "mpnn", "prediction", "metrics", "filter", "select"]

VALID_BACKENDS = ("local", "slurm")
VALID_PREDICTORS = ("boltz", "esmfold2")

# Container roles named under runtime.containers. "boltz" is optional and
# falls back to "mpnn", because a single image commonly ships both LASErMPNN
# and Boltz; "esmfold2" is required only under predictor: esmfold2.
VALID_CONTAINER_ROLES = ("mpnn", "boltz", "esmfold2")

VALID_FILTER_OPS = {">", ">=", "<", "<=", "==", "!="}

VALID_METRIC_SOURCES = {
    "confidence_json",
    "boltz_json",   # deprecated alias, normalized at load time
    "alignment_rmsd",
    "postalign_atom_rmsd",
    "atom_pair_distance",
    "centroid_distance",
    "atom_set_displacement",
    "derived",
}

# Valid keys in a variant dict (name + all overlayable YAML fields).
_VARIANT_KNOWN_KEYS = {
    "name", "msa", "ligands", "sequences", "extra_sequences",
    "constraints", "templates", "properties",
}

# One-letter amino acid codes accepted in extra_sequences entries. X is allowed
# as the standard unknown-residue code; anything else (lowercase, three-letter,
# whitespace, '*') is rejected rather than folded as garbage.
_AA_ONE_LETTER = set("ACDEFGHIKLMNPQRSTVWYX")

# Valid constraint types.
_CONSTRAINT_TYPES = {"bond", "pocket", "contact"}

# Valid template file keys.
_TEMPLATE_FILE_KEYS = {"cif", "pdb"}


# --------------------------------------------------------------------------- #
# Loading                                                                     #
# --------------------------------------------------------------------------- #

def load_config(path: Path) -> Config:
    """Parse and validate config YAML at *path*."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config {path}: top-level must be a YAML mapping")

    _normalize_legacy_keys(raw, path)
    _validate(raw, path)

    camp = raw["campaign"]
    return Config(
        raw=raw,
        campaign_name=camp["name"],
        max_generations=int(camp.get("max_generations", 20)),
        designs_per_generation=int(camp.get("designs_per_generation", 100)),
        winners_per_generation=int(camp.get("winners_per_generation", 1)),
        starting_pdb=Path(camp.get("starting_pdb", "templates/starting.pdb")),
    )


def _note(path: Path, message: str) -> None:
    """Emit a deprecation note on stderr.

    stderr, not stdout: phase.py's campaign-root and current-generation
    subcommands promise that stdout carries ONLY their value, and
    submit_campaign.sh / gen_job.sh capture it. A note on stdout corrupts
    that capture.
    """
    print(f"[config] NOTE: {path}: {message}", file=sys.stderr)


def _normalize_runtime(raw: dict, path: Path) -> None:
    """Translate deprecated runtime key names to the canonical schema.

    The runtime block once encoded the execution backend's *vendor* rather
    than its shape ("lambda"), named the sequence-design image after one
    lab's container ("nise_sif"), and nested the predictor switch under the
    SLURM backend — which made ESMFold2 reachable only on a cluster, though
    nothing about it requires one. The canonical schema separates the two
    axes and names images by role:

        runtime.backend                 local | slurm
        runtime.predictor               boltz | esmfold2
        runtime.containers.mpnn         sequence design image
        runtime.containers.boltz        optional; defaults to .mpnn
        runtime.containers.esmfold2     required under predictor: esmfold2
        runtime.local.*                 local-backend settings
        runtime.slurm.*                 SLURM resource settings

    Old configs keep loading: every rename below happens once, here, at the
    boundary, so no other module ever sees a deprecated name.
    """
    runtime = raw.get("runtime")
    if not isinstance(runtime, dict):
        return

    containers = runtime.setdefault("containers", {})
    if not isinstance(containers, dict):
        raise ValueError(
            f"Config {path}: runtime.containers must be a mapping of "
            f"role -> image path, e.g. {{mpnn: /path/to/mpnn.sif}}"
        )

    # backend: lambda -> local
    if runtime.get("backend") == "lambda":
        runtime["backend"] = "local"
        _note(path, "runtime.backend 'lambda' is deprecated; read as 'local'")

    # runtime.lambda: {sif, max_wall_hours, auto_shutdown} -> runtime.local
    legacy_local = runtime.pop("lambda", None)
    if isinstance(legacy_local, dict):
        legacy_local = dict(legacy_local)
        sif = legacy_local.pop("sif", None)
        if sif and "mpnn" not in containers:
            containers["mpnn"] = sif
        local_block = runtime.setdefault("local", {})
        for k, v in legacy_local.items():
            local_block.setdefault(k, v)
        _note(
            path,
            "runtime.lambda is deprecated; read as runtime.local plus "
            "runtime.containers.mpnn",
        )
        # A bare `runtime: {lambda: {...}}` with no explicit backend used to
        # mean the single-instance backend by default. Preserve that reading
        # rather than letting it fall through to this release's default.
        runtime.setdefault("backend", "local")

    slurm = runtime.get("slurm")
    if isinstance(slurm, dict):
        if "nise_sif" in slurm:
            value = slurm.pop("nise_sif")
            containers.setdefault("mpnn", value)
            _note(
                path,
                "runtime.slurm.nise_sif is deprecated; read as "
                "runtime.containers.mpnn",
            )
        if "esmfold2_sif" in slurm:
            value = slurm.pop("esmfold2_sif")
            containers.setdefault("esmfold2", value)
            _note(
                path,
                "runtime.slurm.esmfold2_sif is deprecated; read as "
                "runtime.containers.esmfold2",
            )
        if "predictor" in slurm:
            value = slurm.pop("predictor")
            runtime.setdefault("predictor", value)
            _note(
                path,
                "runtime.slurm.predictor is deprecated; read as "
                "runtime.predictor (it applies to either backend)",
            )

    if not containers:
        runtime.pop("containers", None)


def _normalize_legacy_keys(raw: dict, path: Path) -> None:
    """Rewrite deprecated key names in place, so the rest of the codebase
    only ever sees the current ones.

    The block describing what to fold (chains, ligands, variants, msa) was
    originally named `boltz:` back when Boltz was the only predictor. It
    drives input construction for every predictor, so it is now
    `prediction:`. Configs using the old name still load — they are just
    renamed here, once, at the boundary.
    """
    _normalize_runtime(raw, path)

    if "prediction" not in raw and "boltz" in raw:
        raw["prediction"] = raw.pop("boltz")
        # stderr, not stdout: phase.py's campaign-root and
        # current-generation subcommands promise that stdout carries ONLY
        # their value, and submit_campaign.sh/gen_job.sh capture it. A
        # note on stdout corrupts that capture.
        print(
            f"[config] NOTE: {path} uses the deprecated top-level key "
            f"'boltz:'; it has been read as 'prediction:'. Rename it in "
            f"your config to silence this.",
            file=sys.stderr,
        )

    for m in raw.get("metrics") or []:
        if isinstance(m, dict) and m.get("source") == "boltz_json":
            m["source"] = "confidence_json"


# --------------------------------------------------------------------------- #
# Validation — top-level dispatcher                                           #
# --------------------------------------------------------------------------- #

def _validate(raw: dict, path: Path) -> None:
    """Raise ValueError with a clear message for any config problem."""
    for key in REQUIRED_TOP_LEVEL:
        if key not in raw:
            raise ValueError(f"Config {path}: missing required key '{key}'")

    camp = raw["campaign"]
    if "name" not in camp:
        raise ValueError(f"Config {path}: campaign.name is required")

    _validate_runtime(raw.get("runtime") or {}, path)

    prediction = raw["prediction"]
    chains_to_predict = prediction.get("chains_to_predict", [])

    # diffusion_samples / max_parallel_samples consistency
    diffusion = prediction.get("diffusion_samples")
    max_parallel = prediction.get("max_parallel_samples")
    if diffusion is not None and max_parallel is not None:
        if int(max_parallel) > int(diffusion):
            raise ValueError(
                f"Config {path}: prediction.max_parallel_samples ({max_parallel}) "
                f"must be <= prediction.diffusion_samples ({diffusion})"
            )

    # Literal (non-PDB-derived) protein chains. Validated before msa so that
    # their chain ids count as valid msa keys.
    base_extra_ids = _validate_extra_sequences(
        prediction.get("extra_sequences"), chains_to_predict, path,
        "prediction.extra_sequences",
    )
    _check_extra_vs_ligand_collisions(
        base_extra_ids, prediction.get("ligands"), path, "prediction.extra_sequences"
    )

    # Top-level msa chain keys
    _validate_msa(
        prediction.get("msa"), chains_to_predict + base_extra_ids, path, "prediction.msa"
    )

    # Top-level prediction overlay blocks (used as defaults when no variant overrides)
    _validate_constraints(prediction.get("constraints"), chains_to_predict, path, "prediction.constraints")
    _validate_templates(prediction.get("templates"), path, "prediction.templates")
    _validate_properties(prediction.get("properties"), chains_to_predict, path, "prediction.properties")
    _validate_sequences_overrides(prediction.get("sequences"), chains_to_predict, path, "prediction.sequences")

    # Variants
    variant_names = _validate_variants(prediction, chains_to_predict, path)

    # Metrics, filter, select
    valid_column_names = _validate_metrics(raw["metrics"], variant_names, path)
    _validate_filter(raw["filter"], valid_column_names, path)
    _validate_select(raw["select"], valid_column_names, path)


# --------------------------------------------------------------------------- #
# Runtime block validator                                                     #
# --------------------------------------------------------------------------- #

def _validate_runtime(runtime: dict, path: Path) -> None:
    """Validate runtime.backend, runtime.predictor and runtime.containers.

    The backend and the predictor are independent: any of the four
    combinations is valid, and each one requires the same images for the
    same reasons. Container requirements are therefore derived from the
    predictor alone, never from the backend.
    """
    backend = runtime.get("backend", "local")
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Config {path}: runtime.backend must be one of "
            f"{list(VALID_BACKENDS)}; got {backend!r}"
        )

    predictor = runtime.get("predictor", "boltz")
    if predictor not in VALID_PREDICTORS:
        raise ValueError(
            f"Config {path}: runtime.predictor must be one of "
            f"{list(VALID_PREDICTORS)}; got {predictor!r}"
        )

    containers = runtime.get("containers") or {}
    if not isinstance(containers, dict):
        raise ValueError(
            f"Config {path}: runtime.containers must be a mapping of "
            f"role -> image path, e.g. {{mpnn: /path/to/mpnn.sif}}"
        )
    unknown_roles = sorted(set(containers) - set(VALID_CONTAINER_ROLES))
    if unknown_roles:
        raise ValueError(
            f"Config {path}: runtime.containers has unknown role(s) "
            f"{unknown_roles}. Valid: {list(VALID_CONTAINER_ROLES)}"
        )

    if not containers.get("mpnn"):
        raise ValueError(
            f"Config {path}: runtime.containers.mpnn is required — the image "
            f"that runs LASErMPNN (e.g. /path/to/containers/mpnn.sif)"
        )

    if predictor == "esmfold2" and not containers.get("esmfold2"):
        raise ValueError(
            f"Config {path}: runtime.predictor is 'esmfold2', so "
            f"runtime.containers.esmfold2 is required "
            f"(e.g. /path/to/containers/esmfold2.sif)"
        )

    if backend == "slurm":
        slurm = runtime.get("slurm") or {}
        if slurm.get("auto_shutdown"):
            raise ValueError(
                f"Config {path}: runtime.slurm.auto_shutdown is not supported. "
                f"A SLURM job ends on its own when the script exits; shutting "
                f"down the node from inside the job is neither meaningful nor "
                f"safe on a shared cluster. Remove this key."
            )


# --------------------------------------------------------------------------- #
# Boltz block validators                                                      #
# --------------------------------------------------------------------------- #

def _validate_msa(msa, known_chains: list, path: Path, location: str) -> None:
    """Validate an msa scalar or per-chain dict.

    known_chains is every protein chain id in scope — chains_to_predict plus
    any extra_sequences chains that apply here — since a literal chain needs
    an msa value in the Boltz dialect just as a PDB-derived one does.
    """
    if msa is None:
        return
    if isinstance(msa, dict):
        unknown = set(msa.keys()) - set(known_chains)
        if unknown:
            raise ValueError(
                f"Config {path}: {location} dict contains chain(s) "
                f"{sorted(unknown)} that are not protein chains in scope here. "
                f"Known chains: {sorted(known_chains)} "
                f"(prediction.chains_to_predict plus any extra_sequences ids)"
            )


def _validate_mods_and_cyclic(chain_cfg: dict, path: Path, loc: str) -> None:
    """Validate the modifications/cyclic body of one chain entry.

    Shared by prediction.sequences (per-chain overrides on PDB-derived chains)
    and prediction.extra_sequences (literal chains), so both report the same
    errors against their own location string.
    """
    mods = chain_cfg.get("modifications")
    if mods is not None:
        if not isinstance(mods, list):
            raise ValueError(f"Config {path}: {loc}.modifications must be a list")
        for j, mod in enumerate(mods):
            if not isinstance(mod, dict):
                raise ValueError(f"Config {path}: {loc}.modifications[{j}] must be a dict")
            if "position" not in mod:
                raise ValueError(
                    f"Config {path}: {loc}.modifications[{j}] missing 'position'"
                )
            if "ccd" not in mod:
                raise ValueError(
                    f"Config {path}: {loc}.modifications[{j}] missing 'ccd'"
                )
            pos = mod["position"]
            if not isinstance(pos, int) or pos < 1:
                raise ValueError(
                    f"Config {path}: {loc}.modifications[{j}].position must be a "
                    f"positive integer (1-based residue index); got {pos!r}"
                )
    cyclic = chain_cfg.get("cyclic")
    if cyclic is not None and not isinstance(cyclic, bool):
        raise ValueError(
            f"Config {path}: {loc}.cyclic must be a boolean; got {cyclic!r}"
        )


def _validate_sequences_overrides(
    sequences_cfg, chains_to_predict: list, path: Path, location: str
) -> None:
    """Validate prediction.sequences (or variant.sequences): {chain_id: {modifications, cyclic}}.

    This overlays extra per-chain fields onto chains whose SEQUENCE comes from
    the design PDB. It cannot set a sequence — see prediction.extra_sequences
    for folding a literal sequence that is not in the PDB.
    """
    if sequences_cfg is None:
        return
    if not isinstance(sequences_cfg, dict):
        raise ValueError(
            f"Config {path}: {location} must be a dict keyed by chain id, e.g.\n"
            f"    {location}:\n"
            f"      A:\n"
            f"        modifications: [{{position: 32, ccd: SEP}}]\n"
            f"  It overlays modifications/cyclic onto chains read from the design "
            f"PDB; it cannot set a chain's sequence. To fold a literal sequence "
            f"that is not in the PDB, use prediction.extra_sequences "
            f"(a list of {{id, sequence}} dicts)."
        )
    for chain_id, chain_cfg in sequences_cfg.items():
        loc = f"{location}.{chain_id}"
        if not isinstance(chain_cfg, dict):
            raise ValueError(f"Config {path}: {loc} must be a dict")
        unknown_keys = set(chain_cfg) - {"modifications", "cyclic"}
        if unknown_keys:
            extra_hint = ""
            if "sequence" in unknown_keys:
                extra_hint = (
                    f" To fold a literal sequence not present in the design PDB, "
                    f"declare it in prediction.extra_sequences as "
                    f"{{id: {chain_id}, sequence: ...}} instead."
                )
            raise ValueError(
                f"Config {path}: {loc} contains unknown key(s) {sorted(unknown_keys)}. "
                f"Allowed: modifications, cyclic.{extra_hint}"
            )
        _validate_mods_and_cyclic(chain_cfg, path, loc)


def _validate_extra_sequences(
    extra, chains_to_predict: list, path: Path, location: str
) -> List[str]:
    """Validate prediction.extra_sequences (or variant.extra_sequences).

    Shape: a list of {id, sequence} dicts, each optionally carrying
    modifications/cyclic — literal protein chains folded alongside the
    PDB-derived ones. A list (not a dict) because order is significant: it
    fixes these chains' positional index in the emitted input, which is what
    positional metric keys like chain_pair_iptm.0.1 address.

    Returns the ordered list of chain ids declared, for the caller's
    collision checks.
    """
    if extra is None:
        return []
    if not isinstance(extra, list):
        raise ValueError(
            f"Config {path}: {location} must be a list of {{id, sequence}} dicts, e.g.\n"
            f"    {location}:\n"
            f"      - {{id: B, sequence: MKVLAA}}"
        )
    ids: List[str] = []
    for i, ent in enumerate(extra):
        loc = f"{location}[{i}]"
        if not isinstance(ent, dict):
            raise ValueError(f"Config {path}: {loc} must be a dict")

        unknown_keys = set(ent) - {"id", "sequence", "modifications", "cyclic"}
        if unknown_keys:
            raise ValueError(
                f"Config {path}: {loc} contains unknown key(s) {sorted(unknown_keys)}. "
                f"Allowed: id, sequence, modifications, cyclic"
            )

        chain_id = ent.get("id")
        if not chain_id or not isinstance(chain_id, str):
            raise ValueError(f"Config {path}: {loc} is missing a string 'id'")

        seq = ent.get("sequence")
        if not seq or not isinstance(seq, str):
            raise ValueError(
                f"Config {path}: {loc} (chain {chain_id!r}) is missing a string 'sequence'"
            )
        bad = sorted(set(seq) - _AA_ONE_LETTER)
        if bad:
            raise ValueError(
                f"Config {path}: {loc} (chain {chain_id!r}).sequence contains "
                f"{bad}, which {'is' if len(bad) == 1 else 'are'} not one-letter "
                f"amino acid code(s). Expected uppercase single-letter codes "
                f"(e.g. MKVLAA), not three-letter, lowercase, or whitespace-separated."
            )

        if chain_id in chains_to_predict:
            raise ValueError(
                f"Config {path}: {loc} declares chain {chain_id!r}, which is already in "
                f"prediction.chains_to_predict {chains_to_predict}. An extra_sequences "
                f"chain carries a literal sequence NOT read from the design PDB — a "
                f"chain cannot be both. To fold a chain that IS in the PDB, keep it in "
                f"chains_to_predict and drop it here."
            )
        if chain_id in ids:
            raise ValueError(
                f"Config {path}: {loc} declares duplicate chain id {chain_id!r} "
                f"within {location}"
            )
        ids.append(chain_id)

        _validate_mods_and_cyclic(ent, path, loc)

    return ids


def _ligand_ids(ligands) -> List[str]:
    """Chain ids declared by a ligands list, skipping malformed entries.

    Malformed ligand entries are left for the builders to reject — this only
    collects ids well-formed enough to collide.
    """
    if not isinstance(ligands, list):
        return []
    return [
        lig["id"] for lig in ligands
        if isinstance(lig, dict) and isinstance(lig.get("id"), str)
    ]


def _check_extra_vs_ligand_collisions(
    extra_ids: List[str], ligands, path: Path, location: str
) -> None:
    """A chain id cannot be both a literal protein chain and a ligand."""
    clash = sorted(set(extra_ids) & set(_ligand_ids(ligands)))
    if clash:
        raise ValueError(
            f"Config {path}: {location} declares chain(s) {clash} that are also "
            f"declared as ligand(s) in the ligands list that applies here. Each "
            f"chain id must appear exactly once across chains_to_predict, "
            f"extra_sequences, and ligands."
        )


def _validate_atom_triple(triple, path: Path, location: str) -> None:
    """Validate a [chain_id, res_idx, atom_name] triple."""
    if not (isinstance(triple, list) and len(triple) == 3):
        raise ValueError(
            f"Config {path}: {location} must be a list of "
            f"[chain_id, residue_index, atom_name]; got {triple!r}"
        )
    if not isinstance(triple[0], str):
        raise ValueError(
            f"Config {path}: {location}[0] (chain_id) must be a string; got {triple[0]!r}"
        )
    if not isinstance(triple[1], int) or triple[1] < 1:
        raise ValueError(
            f"Config {path}: {location}[1] (residue_index) must be a positive int; "
            f"got {triple[1]!r}"
        )
    if not isinstance(triple[2], str):
        raise ValueError(
            f"Config {path}: {location}[2] (atom_name) must be a string; got {triple[2]!r}"
        )


def _validate_token(token, path: Path, location: str) -> None:
    """Validate a [chain_id, res_idx_or_atom] pair for pocket/contact constraints."""
    if not (isinstance(token, list) and len(token) == 2):
        raise ValueError(
            f"Config {path}: {location} must be a list of "
            f"[chain_id, residue_index_or_atom_name]; got {token!r}"
        )
    if not isinstance(token[0], str):
        raise ValueError(
            f"Config {path}: {location}[0] (chain_id) must be a string; got {token[0]!r}"
        )
    if not isinstance(token[1], (int, str)):
        raise ValueError(
            f"Config {path}: {location}[1] must be an int (residue index) or "
            f"string (atom name); got {token[1]!r}"
        )


def _validate_constraints(
    constraints, chains_to_predict: list, path: Path, location: str
) -> None:
    if constraints is None:
        return
    if not isinstance(constraints, list):
        raise ValueError(f"Config {path}: {location} must be a list")
    for i, c in enumerate(constraints):
        if not isinstance(c, dict):
            raise ValueError(f"Config {path}: {location}[{i}] must be a dict")
        found = [k for k in c if k in _CONSTRAINT_TYPES]
        if len(found) != 1:
            raise ValueError(
                f"Config {path}: {location}[{i}] must have exactly one of "
                f"{sorted(_CONSTRAINT_TYPES)}; got keys {sorted(c)}"
            )
        kind = found[0]
        body = c[kind]
        loc = f"{location}[{i}].{kind}"

        if kind == "bond":
            if "atom1" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'atom1'")
            if "atom2" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'atom2'")
            _validate_atom_triple(body["atom1"], path, f"{loc}.atom1")
            _validate_atom_triple(body["atom2"], path, f"{loc}.atom2")

        elif kind == "pocket":
            if "binder" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'binder'")
            if "contacts" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'contacts'")
            if not isinstance(body["contacts"], list) or len(body["contacts"]) == 0:
                raise ValueError(
                    f"Config {path}: {loc}.contacts must be a non-empty list"
                )
            for j, token in enumerate(body["contacts"]):
                _validate_token(token, path, f"{loc}.contacts[{j}]")
            max_dist = body.get("max_distance")
            if max_dist is not None:
                if not isinstance(max_dist, (int, float)) or not (4.0 <= float(max_dist) <= 20.0):
                    raise ValueError(
                        f"Config {path}: {loc}.max_distance must be between 4.0 and 20.0 Å; "
                        f"got {max_dist!r}"
                    )

        elif kind == "contact":
            if "token1" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'token1'")
            if "token2" not in body:
                raise ValueError(f"Config {path}: {loc} missing 'token2'")
            _validate_token(body["token1"], path, f"{loc}.token1")
            _validate_token(body["token2"], path, f"{loc}.token2")
            max_dist = body.get("max_distance")
            if max_dist is not None:
                if not isinstance(max_dist, (int, float)) or not (4.0 <= float(max_dist) <= 20.0):
                    raise ValueError(
                        f"Config {path}: {loc}.max_distance must be between 4.0 and 20.0 Å; "
                        f"got {max_dist!r}"
                    )


def _validate_templates(templates, path: Path, location: str) -> None:
    if templates is None:
        return
    if not isinstance(templates, list):
        raise ValueError(f"Config {path}: {location} must be a list")
    for i, t in enumerate(templates):
        if not isinstance(t, dict):
            raise ValueError(f"Config {path}: {location}[{i}] must be a dict")
        file_keys = [k for k in t if k in _TEMPLATE_FILE_KEYS]
        if len(file_keys) != 1:
            raise ValueError(
                f"Config {path}: {location}[{i}] must have exactly one of "
                f"'cif' or 'pdb'; got keys {sorted(t)}"
            )
        file_key = file_keys[0]
        template_path = Path(t[file_key])
        if not template_path.exists():
            raise ValueError(
                f"Config {path}: {location}[{i}].{file_key} file not found: "
                f"{template_path}"
            )
        force = t.get("force", False)
        threshold = t.get("threshold")
        if force and threshold is None:
            raise ValueError(
                f"Config {path}: {location}[{i}] has force: true but is missing "
                f"'threshold' (required when force is set)"
            )


def _validate_properties(
    properties, chains_to_predict: list, path: Path, location: str
) -> None:
    if properties is None:
        return
    if not isinstance(properties, list):
        raise ValueError(f"Config {path}: {location} must be a list")
    for i, p in enumerate(properties):
        if not isinstance(p, dict):
            raise ValueError(f"Config {path}: {location}[{i}] must be a dict")
        if "affinity" not in p:
            raise ValueError(
                f"Config {path}: {location}[{i}] must have an 'affinity' key "
                f"(currently the only supported property)"
            )
        aff = p["affinity"]
        if not isinstance(aff, dict) or "binder" not in aff:
            raise ValueError(
                f"Config {path}: {location}[{i}].affinity must be a dict "
                f"with a 'binder' key"
            )


# --------------------------------------------------------------------------- #
# Variant validator                                                            #
# --------------------------------------------------------------------------- #

def _validate_variants(
    prediction: dict, chains_to_predict: list, path: Path
) -> List[Optional[str]]:
    """Validate prediction.variants and return the ordered list of variant names."""
    variants = prediction.get("variants")
    if variants is None:
        return [None]   # single synthetic variant

    if not isinstance(variants, list) or len(variants) == 0:
        raise ValueError(
            f"Config {path}: prediction.variants must be a non-empty list (or omitted)"
        )

    seen_names: set = set()
    variant_names: List[Optional[str]] = []

    for i, v in enumerate(variants):
        if not isinstance(v, dict):
            raise ValueError(f"Config {path}: prediction.variants[{i}] must be a dict")

        vname = v.get("name")
        if not vname or not isinstance(vname, str):
            raise ValueError(
                f"Config {path}: prediction.variants[{i}] is missing a string 'name'"
            )
        if "__" in vname:
            raise ValueError(
                f"Config {path}: prediction.variants[{i}].name {vname!r} cannot contain '__' "
                f"(reserved as the metric/variant separator in ledger column names)"
            )
        if vname in seen_names:
            raise ValueError(f"Config {path}: duplicate variant name {vname!r}")
        seen_names.add(vname)
        variant_names.append(vname)

        unknown_keys = set(v) - _VARIANT_KNOWN_KEYS
        if unknown_keys:
            raise ValueError(
                f"Config {path}: prediction.variants[{i}] ({vname!r}) contains unknown "
                f"key(s) {sorted(unknown_keys)}. "
                f"Allowed: {sorted(_VARIANT_KNOWN_KEYS)}"
            )

        loc = f"prediction.variants[{i}] ({vname!r})"

        # Resolve extra_sequences / ligands for THIS variant with the same
        # replace semantics variants.resolve_variant_yaml_spec() applies, so
        # collision and msa checks see what the builders will actually emit.
        effective_extra = (
            v["extra_sequences"] if "extra_sequences" in v
            else prediction.get("extra_sequences")
        )
        effective_ligands = (
            v["ligands"] if "ligands" in v else prediction.get("ligands")
        )
        extra_loc = (
            f"{loc}.extra_sequences" if "extra_sequences" in v
            else "prediction.extra_sequences"
        )
        variant_extra_ids = _validate_extra_sequences(
            effective_extra, chains_to_predict, path, extra_loc
        )
        _check_extra_vs_ligand_collisions(
            variant_extra_ids, effective_ligands, path,
            f"{extra_loc} (as it applies to variant {vname!r})",
        )

        _validate_msa(
            v.get("msa"), chains_to_predict + variant_extra_ids, path, f"{loc}.msa"
        )
        _validate_sequences_overrides(
            v.get("sequences"), chains_to_predict, path, f"{loc}.sequences"
        )
        _validate_constraints(
            v.get("constraints"), chains_to_predict, path, f"{loc}.constraints"
        )
        _validate_templates(v.get("templates"), path, f"{loc}.templates")
        _validate_properties(
            v.get("properties"), chains_to_predict, path, f"{loc}.properties"
        )

    return variant_names


# --------------------------------------------------------------------------- #
# Metrics / filter / select validators                                        #
# --------------------------------------------------------------------------- #

def _validate_metrics(
    metrics, variant_names: List[Optional[str]], path: Path
) -> set:
    """Validate metrics list and return the set of valid ledger column names."""
    if not isinstance(metrics, list) or len(metrics) == 0:
        raise ValueError(f"Config {path}: 'metrics' must be a non-empty list")

    has_variants = not (len(variant_names) == 1 and variant_names[0] is None)
    names_seen: set = set()
    valid_column_names: set = set()

    for i, m in enumerate(metrics):
        if not isinstance(m, dict):
            raise ValueError(f"Config {path}: metrics[{i}] must be a dict")
        name = m.get("name")
        if not name:
            raise ValueError(f"Config {path}: metrics[{i}] is missing 'name'")
        if name in names_seen:
            raise ValueError(f"Config {path}: duplicate metric name '{name}'")
        names_seen.add(name)

        source = m.get("source")
        if not source:
            raise ValueError(f"Config {path}: metric '{name}' is missing 'source'")
        if source not in VALID_METRIC_SOURCES:
            raise ValueError(
                f"Config {path}: metric '{name}' has unknown source '{source}'. "
                f"Valid: {sorted(VALID_METRIC_SOURCES)}"
            )

        per_variant = bool(m.get("per_variant", False))
        explicit_variant = m.get("variant")

        if source == "derived":
            if "expression" not in m:
                raise ValueError(
                    f"Config {path}: metric '{name}' (derived) missing 'expression'"
                )
            if per_variant or explicit_variant is not None:
                raise ValueError(
                    f"Config {path}: metric '{name}' (derived) cannot set "
                    f"per_variant or variant"
                )
            valid_column_names.add(name)
            continue

        if per_variant:
            if explicit_variant is not None:
                raise ValueError(
                    f"Config {path}: metric '{name}' has both per_variant=true "
                    f"and variant={explicit_variant!r}; choose one"
                )
            for vn in variant_names:
                from .variants import per_variant_column_name as _pcn
                valid_column_names.add(_pcn(name, vn))
        else:
            if has_variants and explicit_variant is None:
                m["variant"] = variant_names[0]
                explicit_variant = variant_names[0]
            if has_variants and explicit_variant not in variant_names:
                raise ValueError(
                    f"Config {path}: metric '{name}' references unknown "
                    f"variant {explicit_variant!r}. Known: {variant_names}"
                )
            valid_column_names.add(name)

    return valid_column_names


def _validate_filter(filt, valid_column_names: set, path: Path) -> None:
    if not isinstance(filt, list):
        raise ValueError(f"Config {path}: 'filter' must be a list")
    for i, clause in enumerate(filt):
        for key in ("metric", "op", "value"):
            if key not in clause:
                raise ValueError(f"Config {path}: filter[{i}] missing key '{key}'")
        if clause["op"] not in VALID_FILTER_OPS:
            raise ValueError(
                f"Config {path}: filter[{i}] has invalid op '{clause['op']}'. "
                f"Valid: {sorted(VALID_FILTER_OPS)}"
            )
        if clause["metric"] not in valid_column_names:
            raise ValueError(
                f"Config {path}: filter[{i}] references unknown column "
                f"'{clause['metric']}'. Known: {sorted(valid_column_names)}"
            )


def _validate_select(sel, valid_column_names: set, path: Path) -> None:
    if "sort_by" not in sel:
        raise ValueError(f"Config {path}: select.sort_by is required")
    if sel["sort_by"] not in valid_column_names:
        raise ValueError(
            f"Config {path}: select.sort_by references unknown column "
            f"'{sel['sort_by']}'. Known: {sorted(valid_column_names)}"
        )
    direction = sel.get("direction", "desc")
    if direction not in ("asc", "desc"):
        raise ValueError(f"Config {path}: select.direction must be 'asc' or 'desc'")


# --------------------------------------------------------------------------- #
# Template resolution                                                         #
# --------------------------------------------------------------------------- #

def resolve_template_references(config: Config, template_structure=None) -> None:
    """Walk every metric and resolve resolve_from_template sub-blocks."""
    metrics = config.raw["metrics"]
    needs_resolution = _find_metrics_needing_resolution(metrics)
    if not needs_resolution:
        return

    if template_structure is None:
        template_structure = _load_starting_pdb(config)

    for metric_name, atom_key, sel_dict in needs_resolution:
        resolved = resolve_template_in_selection(sel_dict, template_structure)
        if metric_name not in config.resolved_atoms:
            config.resolved_atoms[metric_name] = {}
        config.resolved_atoms[metric_name][atom_key] = resolved
        for m in metrics:
            if m.get("name") == metric_name:
                m[atom_key] = resolved
                break


def _find_metrics_needing_resolution(metrics: list):
    found = []
    for m in metrics:
        for key in ("atom_a", "atom_b"):
            sel = m.get(key)
            if isinstance(sel, dict) and "resolve_from_template" in sel:
                found.append((m["name"], key, sel))
    return found


def _load_starting_pdb(config: Config):
    try:
        from Bio.PDB import PDBParser
    except ImportError as e:
        raise ImportError(
            "Biopython is required for resolve_from_template. "
            "pip install biopython"
        ) from e
    p = PDBParser(QUIET=True)
    return p.get_structure("template", str(config.starting_pdb))


# --------------------------------------------------------------------------- #
# Persistence helpers                                                         #
# --------------------------------------------------------------------------- #

def save_resolved_atoms(config: Config, state: dict) -> None:
    state["resolved_atoms"] = copy.deepcopy(config.resolved_atoms)


def load_resolved_atoms(config: Config, state: dict) -> None:
    resolved = state.get("resolved_atoms", {})
    config.resolved_atoms = copy.deepcopy(resolved)
    for metric_name, atom_sels in resolved.items():
        for m in config.raw["metrics"]:
            if m.get("name") == metric_name:
                for atom_key, sel_dict in atom_sels.items():
                    m[atom_key] = sel_dict
                break


def resolved_metrics(config: Config) -> List[Dict[str, Any]]:
    return copy.deepcopy(config.raw["metrics"])
