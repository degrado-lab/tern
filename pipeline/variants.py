"""
variants.py — multi-prediction-per-design support.

This module groups the helpers needed when a single LASErMPNN-generated
sequence is structure-predicted against more than one Boltz "variant".

A variant is a partial Boltz YAML overlay applied on top of the campaign-
level boltz defaults.  All overlayable YAML sections are supported:

    ligands         — list of ligand chain blocks (ccd / smiles)
    msa             — per-chain MSA paths
    sequences       — per-chain overrides on PDB-derived chains:
                      modifications, cyclic
    extra_sequences — list of literal protein chains ({id, sequence}) folded
                      alongside the PDB-derived ones
    constraints     — top-level bond / pocket / contact list
    templates       — top-level CIF / PDB structural template list
    properties      — top-level properties list (currently: affinity)

Merge semantics
---------------
List-typed fields (constraints, templates, properties, ligands,
extra_sequences) in a variant *replace* the corresponding base field entirely
when present.  If the variant does not supply the field, the base value is
used.  An explicit empty list ([]) replaces the base with nothing.

The sequences dict (modifications, cyclic) is merged at the chain level: a
variant's per-chain overrides replace the base overrides for the chains it
mentions; chains absent from variant.sequences keep their base overrides.

sequences vs extra_sequences
----------------------------
These are different things and are not interchangeable:

    sequences        a dict keyed by chain id, overlaying modifications/cyclic
                     onto chains whose SEQUENCE is read from the design PDB.
                     It cannot set a sequence.
    extra_sequences  a list of {id, sequence} dicts naming chains that are NOT
                     in the design PDB at all, with their sequence given
                     literally.  Because it is per-variant overlayable, this
                     is what varies a partner chain's sequence across variants
                     (e.g. a human vs mouse ortholog folded against the same
                     design).

Public API
----------
    get_variants(config) -> List[dict]
    resolve_variant_yaml_spec(config, variant) -> YamlSpec
    variant_subdir_name(design_id, variant_name) -> str
    per_variant_column_name(metric_name, variant_name) -> str
    eval_derived(expression, row, allowed_names) -> float
"""

from __future__ import annotations

import ast
import copy
import math
import operator
from typing import Any, Dict, Iterable, List, NamedTuple, Optional


# --------------------------------------------------------------------------- #
# YamlSpec — the resolved, fully-typed spec passed to build_boltz_yaml        #
# --------------------------------------------------------------------------- #

class YamlSpec(NamedTuple):
    """All arguments that build_boltz_yaml accepts, resolved from config + variant."""
    msa: Any                                         # scalar or per-chain dict
    ligands: Optional[List[Dict[str, Any]]]
    extra_sequences: Optional[List[Dict[str, Any]]]  # literal [{id, sequence}, ...]
    modifications: Optional[Dict[str, List[Dict[str, Any]]]]  # {chain_id: [...]}
    cyclic_chains: Optional[Dict[str, bool]]                   # {chain_id: bool}
    constraints: Optional[List[Dict[str, Any]]]
    templates: Optional[List[Dict[str, Any]]]
    properties: Optional[List[Dict[str, Any]]]


# --------------------------------------------------------------------------- #
# Variant resolution                                                          #
# --------------------------------------------------------------------------- #

_DEFAULT_VARIANT_NAME = None


def get_variants(config: Any) -> List[Dict[str, Any]]:
    """Return the list of variants, or [{name: None}] for single-prediction runs."""
    prediction_cfg = config.raw.get("prediction") or {}
    variants = prediction_cfg.get("variants")
    if variants:
        return list(variants)
    return [{"name": _DEFAULT_VARIANT_NAME}]


def resolve_variant_yaml_spec(config: Any, variant: Dict[str, Any]) -> YamlSpec:
    """Resolve a variant dict against the campaign-level boltz defaults.

    For each field:
      - If the variant supplies it, the variant value wins (replace semantics).
      - Otherwise the base boltz value is used.
      - For the sequences dict, override is per-chain: only chains present in
        variant.sequences are overridden; others inherit from base.

    Returns a YamlSpec ready for unpacking into build_boltz_yaml(**spec._asdict()).
    """
    boltz = config.raw.get("prediction") or {}

    # --- msa ---
    msa = variant["msa"] if "msa" in variant else boltz.get("msa")

    # --- ligands ---
    ligands = variant["ligands"] if "ligands" in variant else boltz.get("ligands")

    # --- per-chain sequence overrides (modifications, cyclic) ---
    # Base overrides come from prediction.sequences (optional dict keyed by chain id).
    # Variant overrides come from variant.sequences (same shape).
    # Merge: start from base, then overwrite chains mentioned in variant.
    base_seq_overrides: Dict[str, Any] = boltz.get("sequences") or {}
    variant_seq_overrides: Dict[str, Any] = variant.get("sequences") or {}

    merged_seq: Dict[str, Any] = copy.deepcopy(base_seq_overrides)
    for chain_id, chain_override in variant_seq_overrides.items():
        merged_seq[chain_id] = copy.deepcopy(chain_override)

    modifications: Optional[Dict[str, List[Dict[str, Any]]]] = None
    cyclic_chains: Optional[Dict[str, bool]] = None

    for chain_id, chain_cfg in merged_seq.items():
        if not isinstance(chain_cfg, dict):
            continue
        if "modifications" in chain_cfg:
            if modifications is None:
                modifications = {}
            modifications[chain_id] = chain_cfg["modifications"]
        if "cyclic" in chain_cfg:
            if cyclic_chains is None:
                cyclic_chains = {}
            cyclic_chains[chain_id] = bool(chain_cfg["cyclic"])

    # --- list-typed top-level fields: replace semantics ---
    def _resolve_list(key: str) -> Optional[List[Any]]:
        if key in variant:
            return variant[key] or None   # explicit [] -> None (omit block)
        val = boltz.get(key)
        return val if val else None

    constraints = _resolve_list("constraints")
    templates   = _resolve_list("templates")
    properties  = _resolve_list("properties")

    # --- extra_sequences: literal protein chains, replace semantics ---
    # Entries are passed through verbatim, including any inline
    # modifications/cyclic — the builders read those off each entry rather than
    # from the modifications/cyclic_chains dicts above, which are reserved for
    # PDB-derived chains. (Config validation forbids an extra_sequences id from
    # also appearing in chains_to_predict, so the two can never target the same
    # chain.) An explicit [] drops the base chains for this variant, which is
    # how an apo variant opts out of a partner the base declares.
    extra_sequences = _resolve_list("extra_sequences")

    return YamlSpec(
        msa=msa,
        ligands=ligands,
        extra_sequences=extra_sequences,
        modifications=modifications,
        cyclic_chains=cyclic_chains,
        constraints=constraints,
        templates=templates,
        properties=properties,
    )


# --------------------------------------------------------------------------- #
# Naming helpers                                                              #
# --------------------------------------------------------------------------- #

def variant_subdir_name(design_id: str, variant_name: Optional[str]) -> str:
    """Return the predict_outputs/<subdir> name for one (design, variant) pair."""
    if variant_name is None:
        return design_id
    return f"{design_id}__{variant_name}"


def per_variant_column_name(metric_name: str, variant_name: Optional[str]) -> str:
    """Return the ledger column name for one (metric, variant) combination."""
    if variant_name is None:
        return metric_name
    return f"{metric_name}__{variant_name}"


# --------------------------------------------------------------------------- #
# Safe expression evaluator for `derived` metrics                             #
# --------------------------------------------------------------------------- #

_ALLOWED_BINOPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not:  operator.not_,
}
_ALLOWED_COMPAREOPS = {
    ast.Eq:    operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt:    operator.lt,
    ast.LtE:   operator.le,
    ast.Gt:    operator.gt,
    ast.GtE:   operator.ge,
}
_ALLOWED_BOOLOPS = {
    ast.And: all,
    ast.Or:  any,
}
_ALLOWED_FUNCS = {
    "min":  min,
    "max":  max,
    "abs":  abs,
    "sum":  sum,
    "sqrt": math.sqrt,
    "log":  math.log,
    "exp":  math.exp,
}


def eval_derived(
    expression: str,
    row: Dict[str, Any],
    allowed_names: Iterable[str],
) -> float:
    """Safely evaluate *expression* using values from *row*.

    Only arithmetic, comparisons, min/max/abs/sum/sqrt/log/exp, and names
    in *allowed_names* are permitted.  Returns float("nan") if any referenced
    value is NaN so downstream filters reject the row.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"derived expression {expression!r}: syntax error: {e}") from e

    allowed = set(allowed_names)

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return node.value
            raise ValueError(
                f"derived expression: literal of type {type(node.value).__name__} not allowed"
            )
        if isinstance(node, ast.Name):
            if node.id not in allowed:
                raise ValueError(
                    f"derived expression: unknown metric name {node.id!r}. "
                    f"Allowed: {sorted(allowed)}"
                )
            if node.id not in row:
                return float("nan")
            v = row[node.id]
            if v is None:
                return float("nan")
            try:
                return float(v)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"derived expression: metric {node.id!r} has non-numeric value {v!r}"
                ) from e
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_BINOPS:
                raise ValueError(f"derived expression: binary op {op_type.__name__} not allowed")
            left, right = _eval(node.left), _eval(node.right)
            if _is_nan(left) or _is_nan(right):
                return float("nan")
            return _ALLOWED_BINOPS[op_type](left, right)
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_UNARYOPS:
                raise ValueError(f"derived expression: unary op {op_type.__name__} not allowed")
            operand = _eval(node.operand)
            if _is_nan(operand):
                return float("nan")
            return _ALLOWED_UNARYOPS[op_type](operand)
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op_node, comparator in zip(node.ops, node.comparators):
                op_type = type(op_node)
                if op_type not in _ALLOWED_COMPAREOPS:
                    raise ValueError(f"derived expression: comparator {op_type.__name__} not allowed")
                right = _eval(comparator)
                if _is_nan(left) or _is_nan(right):
                    return float("nan")
                if not _ALLOWED_COMPAREOPS[op_type](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_BOOLOPS:
                raise ValueError(f"derived expression: bool op {op_type.__name__} not allowed")
            vals = [_eval(v) for v in node.values]
            return _ALLOWED_BOOLOPS[op_type](vals)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("derived expression: only simple calls like min()/max() allowed")
            fname = node.func.id
            if fname not in _ALLOWED_FUNCS:
                raise ValueError(
                    f"derived expression: function {fname!r} not allowed. "
                    f"Allowed: {sorted(_ALLOWED_FUNCS)}"
                )
            if node.keywords:
                raise ValueError("derived expression: keyword arguments not allowed")
            args = [_eval(a) for a in node.args]
            if any(_is_nan(a) for a in args):
                return float("nan")
            return _ALLOWED_FUNCS[fname](*args)
        raise ValueError(f"derived expression: AST node {type(node).__name__} not allowed")

    result = _eval(tree)
    try:
        return float(result)
    except (TypeError, ValueError):
        raise ValueError(
            f"derived expression {expression!r}: produced non-numeric result {result!r}"
        )


def _is_nan(x: Any) -> bool:
    return isinstance(x, float) and math.isnan(x)
