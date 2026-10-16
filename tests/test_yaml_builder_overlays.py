"""
Tests for the variant overlay system.

Covers:
  - Each overlay type in isolation (constraints, templates, properties,
    modifications, cyclic).
  - A composite variant combining several overlays at once.
  - Replace semantics: variant list-field replaces base entirely.
  - Explicit empty list ([]) in variant suppresses a base block.
  - resolve_variant_yaml_spec: base-only, variant-only, variant overrides base.
  - build_boltz_yaml: correct YAML structure for each overlay type.
  - config.py validation: unknown chain, missing template file,
    bad modifications, max_parallel > diffusion_samples.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import pytest
import yaml

from pipeline.variants import YamlSpec, resolve_variant_yaml_spec
from pipeline.yaml_builder import build_boltz_yaml


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _make_pdb(path: Path, chains: Dict[str, str]) -> None:
    """Write a minimal PDB with one CA atom per residue per chain."""
    lines = []
    atom_num = 1
    for chain_id, seq in chains.items():
        for resnum, aa in enumerate(seq, start=1):
            lines.append(
                f"ATOM  {atom_num:5d}  CA  ALA {chain_id}{resnum:4d}    "
                f"   0.000   0.000   0.000  1.00  0.00           C\n"
            )
            atom_num += 1
    lines.append("END\n")
    path.write_text("".join(lines))


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _fake_config(prediction_raw: dict) -> Any:
    """Build a minimal config-like object with .raw["prediction"] set."""
    class _FakeCfg:
        raw = {"prediction": prediction_raw}
    return _FakeCfg()


# --------------------------------------------------------------------------- #
# resolve_variant_yaml_spec                                                   #
# --------------------------------------------------------------------------- #

class TestResolveVariantYamlSpec:

    def test_empty_variant_returns_base_values(self):
        cfg = _fake_config({
            "msa": "empty",
            "ligands": [{"id": "C", "ccd": "ATP"}],
            "constraints": [{"bond": {"atom1": ["A", 1, "CA"], "atom2": ["B", 1, "CA"]}}],
            "templates": [],   # empty base -> should yield None
            "properties": [{"affinity": {"binder": "C"}}],
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "free"})
        assert spec.msa == "empty"
        assert spec.ligands == [{"id": "C", "ccd": "ATP"}]
        assert spec.constraints is not None and len(spec.constraints) == 1
        assert spec.templates is None   # empty list -> None
        assert spec.properties is not None and len(spec.properties) == 1

    def test_variant_msa_overrides_base(self):
        cfg = _fake_config({"msa": "empty"})
        spec = resolve_variant_yaml_spec(cfg, {"name": "v", "msa": {"A": "/msa/a.a3m", "B": "empty"}})
        assert spec.msa == {"A": "/msa/a.a3m", "B": "empty"}

    def test_variant_constraints_replace_base(self):
        cfg = _fake_config({
            "constraints": [{"bond": {"atom1": ["A", 1, "N"], "atom2": ["B", 1, "N"]}}],
        })
        variant_constraints = [{"pocket": {"binder": "B", "contacts": [["A", 10]]}}]
        spec = resolve_variant_yaml_spec(cfg, {"name": "v", "constraints": variant_constraints})
        assert spec.constraints == variant_constraints   # base replaced entirely

    def test_explicit_empty_list_suppresses_base_constraints(self):
        cfg = _fake_config({
            "constraints": [{"bond": {"atom1": ["A", 1, "N"], "atom2": ["B", 1, "N"]}}],
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "v", "constraints": []})
        assert spec.constraints is None   # [] -> None -> block omitted

    def test_variant_templates_replace_base(self):
        cfg = _fake_config({"templates": [{"cif": "/old.cif"}]})
        new_templates = [{"cif": "/new.cif", "chain_id": ["A"]}]
        spec = resolve_variant_yaml_spec(cfg, {"name": "v", "templates": new_templates})
        assert spec.templates == new_templates

    def test_variant_properties_replace_base(self):
        cfg = _fake_config({})
        spec = resolve_variant_yaml_spec(
            cfg, {"name": "v", "properties": [{"affinity": {"binder": "B"}}]}
        )
        assert spec.properties == [{"affinity": {"binder": "B"}}]

    def test_variant_ligands_replace_base(self):
        cfg = _fake_config({"ligands": [{"id": "C", "ccd": "ATP"}]})
        spec = resolve_variant_yaml_spec(
            cfg, {"name": "v", "ligands": [{"id": "D", "smiles": "CCO"}]}
        )
        assert spec.ligands == [{"id": "D", "smiles": "CCO"}]

    def test_variant_no_ligands_falls_back_to_base(self):
        cfg = _fake_config({"ligands": [{"id": "C", "ccd": "ATP"}]})
        spec = resolve_variant_yaml_spec(cfg, {"name": "v"})
        assert spec.ligands == [{"id": "C", "ccd": "ATP"}]

    def test_modifications_from_base_sequences(self):
        cfg = _fake_config({
            "sequences": {"B": {"modifications": [{"position": 12, "ccd": "SEP"}]}}
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "v"})
        assert spec.modifications == {"B": [{"position": 12, "ccd": "SEP"}]}

    def test_variant_sequences_override_per_chain(self):
        """Variant overrides chain B; chain A keeps the base modification."""
        cfg = _fake_config({
            "sequences": {
                "A": {"modifications": [{"position": 5, "ccd": "PTR"}]},
                "B": {"modifications": [{"position": 12, "ccd": "SEP"}]},
            }
        })
        spec = resolve_variant_yaml_spec(cfg, {
            "name": "v",
            "sequences": {"B": {"modifications": [{"position": 8, "ccd": "TYS"}, {"position": 12, "ccd": "SEP"}]}},
        })
        # Chain A: base modification preserved
        assert spec.modifications is not None
        assert spec.modifications["A"] == [{"position": 5, "ccd": "PTR"}]
        # Chain B: variant modification applied
        assert len(spec.modifications["B"]) == 2
        assert spec.modifications["B"][0]["ccd"] == "TYS"

    def test_cyclic_flag_from_base_sequences(self):
        cfg = _fake_config({"sequences": {"B": {"cyclic": True}}})
        spec = resolve_variant_yaml_spec(cfg, {"name": "v"})
        assert spec.cyclic_chains == {"B": True}

    def test_variant_cyclic_overrides_base(self):
        cfg = _fake_config({"sequences": {"B": {"cyclic": False}}})
        spec = resolve_variant_yaml_spec(
            cfg, {"name": "v", "sequences": {"B": {"cyclic": True}}}
        )
        assert spec.cyclic_chains == {"B": True}


# --------------------------------------------------------------------------- #
# build_boltz_yaml                                                            #
# --------------------------------------------------------------------------- #

class TestBuildBoltzYaml:

    def test_basic_protein_only(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDEFG", "B": "MVLSPAD"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A", "B"], msa="empty")
        doc = _load_yaml(out)
        assert doc["version"] == 1
        seqs = doc["sequences"]
        assert len(seqs) == 2
        assert seqs[0]["protein"]["id"] == "A"
        assert seqs[0]["protein"]["msa"] == "empty"
        assert seqs[1]["protein"]["id"] == "B"
        assert "constraints" not in doc
        assert "templates" not in doc
        assert "properties" not in doc

    def test_ligands_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A"],
                         ligands=[{"id": "C", "ccd": "ATP"}, {"id": "D", "smiles": "CCO"}])
        doc = _load_yaml(out)
        lig_entries = [e for e in doc["sequences"] if "ligand" in e]
        assert len(lig_entries) == 2
        assert lig_entries[0]["ligand"]["ccd"] == "ATP"
        assert lig_entries[1]["ligand"]["smiles"] == "CCO"

    def test_modifications_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDEFGHIJKLM"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A"],
                         modifications={"A": [{"position": 3, "ccd": "SEP"},
                                               {"position": 8, "ccd": "PTR"}]})
        doc = _load_yaml(out)
        protein = doc["sequences"][0]["protein"]
        assert "modifications" in protein
        mods = protein["modifications"]
        assert len(mods) == 2
        assert mods[0] == {"position": 3, "ccd": "SEP"}
        assert mods[1] == {"position": 8, "ccd": "PTR"}

    def test_cyclic_flag_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"B": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["B"], cyclic_chains={"B": True})
        doc = _load_yaml(out)
        assert doc["sequences"][0]["protein"]["cyclic"] is True

    def test_cyclic_false_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"B": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["B"], cyclic_chains={"B": False})
        doc = _load_yaml(out)
        assert doc["sequences"][0]["protein"]["cyclic"] is False

    def test_constraints_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE", "B": "MVLS"})
        out = tmp_path / "out.yaml"
        constraints = [
            {"bond": {"atom1": ["B", 1, "OH"], "atom2": ["A", 3, "OH"]}},
            {"pocket": {"binder": "B", "contacts": [["A", 5], ["A", 8]], "max_distance": 6.0}},
        ]
        build_boltz_yaml(pdb, out, ["A", "B"], constraints=constraints)
        doc = _load_yaml(out)
        assert "constraints" in doc
        assert doc["constraints"] == constraints

    def test_templates_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        templates = [{"cif": "/path/to/template.cif", "chain_id": ["A"]}]
        build_boltz_yaml(pdb, out, ["A"], templates=templates)
        doc = _load_yaml(out)
        assert "templates" in doc
        assert doc["templates"] == templates

    def test_properties_written(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"],
            ligands=[{"id": "B", "ccd": "ATP"}],
            properties=[{"affinity": {"binder": "B"}}],
        )
        doc = _load_yaml(out)
        assert "properties" in doc
        assert doc["properties"] == [{"affinity": {"binder": "B"}}]

    def test_none_fields_omitted(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A"])
        doc = _load_yaml(out)
        for block in ("constraints", "templates", "properties"):
            assert block not in doc, f"Expected {block} to be absent"

    def test_msa_none_omitted(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A"], msa=None)
        doc = _load_yaml(out)
        assert "msa" not in doc["sequences"][0]["protein"]

    def test_per_chain_msa_dict(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE", "B": "MVLS"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(pdb, out, ["A", "B"],
                         msa={"A": "/msa/a.a3m", "B": "empty"})
        doc = _load_yaml(out)
        seqs = {e["protein"]["id"]: e["protein"] for e in doc["sequences"]}
        assert seqs["A"]["msa"] == "/msa/a.a3m"
        assert seqs["B"]["msa"] == "empty"

    def test_composite_variant(self, tmp_path):
        """Single call combining modifications + constraints + templates + properties."""
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDEFGHIJK", "B": "MVLSPADKHE"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A", "B"],
            msa={"A": "/msa/a.a3m", "B": "empty"},
            modifications={"B": [{"position": 5, "ccd": "SEP"}]},
            cyclic_chains={"B": False},
            constraints=[{"bond": {"atom1": ["B", 8, "OH"], "atom2": ["A", 89, "OH"]}}],
            templates=[{"cif": "/tpl.cif", "chain_id": ["A"]}],
            properties=[{"affinity": {"binder": "C"}}],
        )
        doc = _load_yaml(out)
        # Sequence blocks
        seqs = {e["protein"]["id"]: e["protein"] for e in doc["sequences"] if "protein" in e}
        assert seqs["B"]["modifications"] == [{"position": 5, "ccd": "SEP"}]
        assert seqs["B"]["cyclic"] is False
        # Top-level blocks
        assert len(doc["constraints"]) == 1
        assert "bond" in doc["constraints"][0]
        assert doc["templates"] == [{"cif": "/tpl.cif", "chain_id": ["A"]}]
        assert doc["properties"] == [{"affinity": {"binder": "C"}}]

    def test_missing_chain_raises(self, tmp_path):
        pdb = tmp_path / "mpnn.pdb"
        _make_pdb(pdb, {"A": "ACDE"})
        out = tmp_path / "out.yaml"
        with pytest.raises(ValueError, match="Chain 'B' not found"):
            build_boltz_yaml(pdb, out, ["A", "B"])


# --------------------------------------------------------------------------- #
# config.py validation                                                        #
# --------------------------------------------------------------------------- #

class TestConfigValidation:
    """These tests drive _validate() directly via load_config()."""

    def _write_valid_config(self, tmp_path: Path, prediction_extra: dict = None,
                             variants: list = None, metrics_extra: list = None) -> Path:
        """Write a valid base config, optionally overriding prediction and variants."""
        cfg: dict = {
            "campaign": {"name": "test"},
            "runtime": {"backend": "local", "containers": {"mpnn": "/fake/mpnn.sif"}},
            "mpnn": {"designable_residues": "B1-10"},
            "prediction": {
                "chains_to_predict": ["A", "B"],
                "msa": {"A": "empty", "B": "empty"},
                "diffusion_samples": 5,
                "max_parallel_samples": 5,
            },
            "metrics": [
                {"name": "iptm", "source": "boltz_json", "key": "iptm"},
            ],
            "filter": [{"metric": "iptm", "op": ">", "value": 0.5}],
            "select": {"sort_by": "iptm", "direction": "desc"},
        }
        if prediction_extra:
            cfg["prediction"].update(prediction_extra)
        if variants is not None:
            cfg["prediction"]["variants"] = variants
            # Add per-variant metrics when variants are present
            cfg["metrics"] = [
                {"name": "iptm", "source": "boltz_json", "key": "iptm", "per_variant": True},
            ]
            cfg["filter"] = [{"metric": f"iptm__{variants[0]['name']}", "op": ">", "value": 0.5}]
            cfg["select"] = {"sort_by": f"iptm__{variants[0]['name']}", "direction": "desc"}
        if metrics_extra:
            cfg["metrics"].extend(metrics_extra)
        path = tmp_path / "config.yaml"
        import yaml as _yaml
        path.write_text(_yaml.dump(cfg))
        return path

    def _load(self, path):
        from pipeline.config import load_config
        return load_config(path)

    def test_valid_config_loads(self, tmp_path):
        path = self._write_valid_config(tmp_path)
        cfg = self._load(path)
        assert cfg.campaign_name == "test"

    def test_max_parallel_gt_diffusion_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "diffusion_samples": 2,
            "max_parallel_samples": 10,
        })
        with pytest.raises(ValueError, match="max_parallel_samples.*must be <="):
            self._load(path)

    def test_bond_constraint_validates(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "constraints": [{"bond": {"atom1": ["A", 8, "OH"], "atom2": ["B", 89, "OH"]}}]
        })
        self._load(path)  # should not raise

    def test_bond_constraint_bad_atom_triple_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "constraints": [{"bond": {"atom1": ["A", "bad", "OH"], "atom2": ["B", 1, "N"]}}]
        })
        with pytest.raises(ValueError, match="residue_index.*must be a positive int"):
            self._load(path)

    def test_pocket_constraint_bad_max_distance_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "constraints": [{
                "pocket": {
                    "binder": "B",
                    "contacts": [["A", 10]],
                    "max_distance": 100.0,  # out of 4-20 range
                }
            }]
        })
        with pytest.raises(ValueError, match="max_distance.*between 4.0 and 20.0"):
            self._load(path)

    def test_template_missing_file_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "templates": [{"cif": "/nonexistent/template.cif"}]
        })
        with pytest.raises(ValueError, match="file not found"):
            self._load(path)

    def test_template_force_without_threshold_raises(self, tmp_path):
        cif = tmp_path / "tpl.cif"
        cif.write_text("data_\n")
        path = self._write_valid_config(tmp_path, prediction_extra={
            "templates": [{"cif": str(cif), "force": True}]  # missing threshold
        })
        with pytest.raises(ValueError, match="threshold.*required when force is set"):
            self._load(path)

    def test_template_force_with_threshold_valid(self, tmp_path):
        cif = tmp_path / "tpl.cif"
        cif.write_text("data_\n")
        path = self._write_valid_config(tmp_path, prediction_extra={
            "templates": [{"cif": str(cif), "force": True, "threshold": 2.0}]
        })
        self._load(path)  # should not raise

    def test_modifications_bad_position_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "sequences": {"B": {"modifications": [{"position": 0, "ccd": "SEP"}]}}
        })
        with pytest.raises(ValueError, match="positive integer"):
            self._load(path)

    def test_modifications_missing_ccd_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "sequences": {"B": {"modifications": [{"position": 5}]}}
        })
        with pytest.raises(ValueError, match="missing 'ccd'"):
            self._load(path)

    def test_variant_unknown_key_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "v1", "unknown_field": "oops"},
        ])
        with pytest.raises(ValueError, match="unknown key"):
            self._load(path)

    def test_variant_constraints_validated(self, tmp_path):
        """A constraint in a variant must pass the same checks as a base constraint."""
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "v1"},
            {"name": "v2", "constraints": [{"bond": {"atom1": ["A", -1, "OH"], "atom2": ["B", 1, "N"]}}]},
        ])
        with pytest.raises(ValueError, match="positive int"):
            self._load(path)

    def test_variant_template_validated(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "v1"},
            {"name": "v2", "templates": [{"cif": "/does/not/exist.cif"}]},
        ])
        with pytest.raises(ValueError, match="file not found"):
            self._load(path)

    def test_variant_modifications_validated(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "v1"},
            {"name": "v2", "sequences": {"B": {"modifications": [{"position": "bad", "ccd": "SEP"}]}}},
        ])
        with pytest.raises(ValueError, match="positive integer"):
            self._load(path)

    def test_duplicate_variant_name_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "v1"},
            {"name": "v1"},
        ])
        with pytest.raises(ValueError, match="duplicate variant name"):
            self._load(path)

    def test_variant_name_with_double_underscore_raises(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "bad__name"},
        ])
        with pytest.raises(ValueError, match="cannot contain '__'"):
            self._load(path)


# --------------------------------------------------------------------------- #
# extra_sequences — literal protein chains not present in the design PDB      #
# --------------------------------------------------------------------------- #

class TestExtraSequencesResolution:
    """extra_sequences resolves with the same replace semantics as ligands."""

    def test_base_extra_sequences_used_when_variant_silent(self):
        cfg = _fake_config({
            "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}],
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "v"})
        assert spec.extra_sequences == [{"id": "C", "sequence": "MKVLAA"}]

    def test_variant_extra_sequences_replace_base(self):
        """The whole point: vary a partner chain's sequence per variant."""
        cfg = _fake_config({
            "extra_sequences": [{"id": "C", "sequence": "AAAAAA"}],
        })
        human = resolve_variant_yaml_spec(
            cfg, {"name": "human", "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}]}
        )
        mouse = resolve_variant_yaml_spec(
            cfg, {"name": "mouse", "extra_sequences": [{"id": "C", "sequence": "MKVLGG"}]}
        )
        assert human.extra_sequences == [{"id": "C", "sequence": "MKVLAA"}]
        assert mouse.extra_sequences == [{"id": "C", "sequence": "MKVLGG"}]

    def test_explicit_empty_list_drops_base_chain(self):
        """An apo variant opts out of a partner the base declares."""
        cfg = _fake_config({
            "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}],
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "apo", "extra_sequences": []})
        assert spec.extra_sequences is None

    def test_absent_everywhere_is_none(self):
        spec = resolve_variant_yaml_spec(_fake_config({}), {"name": "v"})
        assert spec.extra_sequences is None

    def test_inline_mods_pass_through_verbatim(self):
        """Inline modifications/cyclic ride on the entry, NOT in the
        modifications/cyclic_chains dicts (those address PDB-derived chains)."""
        cfg = _fake_config({
            "extra_sequences": [{
                "id": "C", "sequence": "MKVLAA",
                "modifications": [{"position": 2, "ccd": "SEP"}],
                "cyclic": True,
            }],
        })
        spec = resolve_variant_yaml_spec(cfg, {"name": "v"})
        assert spec.extra_sequences[0]["modifications"] == [{"position": 2, "ccd": "SEP"}]
        assert spec.extra_sequences[0]["cyclic"] is True
        assert spec.modifications is None
        assert spec.cyclic_chains is None


class TestExtraSequencesBoltzOutput:
    def test_literal_chain_emitted_after_pdb_chains_before_ligands(self, tmp_path):
        """Chain order is a contract — positional metric keys depend on it."""
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"],
            msa="empty",
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
            ligands=[{"id": "L", "ccd": "ATP"}],
        )
        doc = _load_yaml(out)
        kinds = [list(e.keys())[0] for e in doc["sequences"]]
        ids = [list(e.values())[0]["id"] for e in doc["sequences"]]
        assert kinds == ["protein", "protein", "ligand"]
        assert ids == ["A", "C", "L"]

    def test_literal_sequence_is_written_verbatim_not_read_from_pdb(self, tmp_path):
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"],
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
        )
        doc = _load_yaml(out)
        extra = doc["sequences"][1]["protein"]
        assert extra["sequence"] == "MKVLAA"
        # and the PDB-derived chain is unaffected (all-ALA, length 4)
        assert doc["sequences"][0]["protein"]["sequence"] == "AAAA"

    def test_scalar_msa_applies_to_literal_chain(self, tmp_path):
        """Boltz needs an msa value on every protein entry, literal included."""
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"], msa="empty",
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
        )
        doc = _load_yaml(out)
        assert doc["sequences"][1]["protein"]["msa"] == "empty"

    def test_per_chain_msa_dict_applies_to_literal_chain(self, tmp_path):
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"], msa={"A": "empty", "C": "/msa/c.a3m"},
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
        )
        doc = _load_yaml(out)
        assert doc["sequences"][1]["protein"]["msa"] == "/msa/c.a3m"

    def test_inline_mods_and_cyclic_emitted(self, tmp_path):
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"],
            extra_sequences=[{
                "id": "C", "sequence": "MKVLAA",
                "modifications": [{"position": 2, "ccd": "SEP"}],
                "cyclic": True,
            }],
        )
        extra = _load_yaml(out)["sequences"][1]["protein"]
        assert extra["modifications"] == [{"position": 2, "ccd": "SEP"}]
        assert extra["cyclic"] is True

    def test_pdb_chain_modifications_do_not_leak_onto_literal_chain(self, tmp_path):
        """modifications= is keyed by chain id but addresses PDB-derived chains
        only; a same-named key must not decorate a literal chain."""
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.yaml"
        build_boltz_yaml(
            pdb, out, ["A"],
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
            modifications={"C": [{"position": 1, "ccd": "SEP"}]},
        )
        extra = _load_yaml(out)["sequences"][1]["protein"]
        assert "modifications" not in extra

    def test_missing_sequence_raises(self, tmp_path):
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        with pytest.raises(ValueError, match="both 'id' and 'sequence'"):
            build_boltz_yaml(
                pdb, tmp_path / "o.yaml", ["A"],
                extra_sequences=[{"id": "C"}],
            )

    def test_collision_with_chains_to_predict_raises(self, tmp_path):
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        with pytest.raises(ValueError, match="cannot be both"):
            build_boltz_yaml(
                pdb, tmp_path / "o.yaml", ["A"],
                extra_sequences=[{"id": "A", "sequence": "MKVLAA"}],
            )


class TestExtraSequencesAf3Output:
    def test_literal_chain_emitted_in_order_with_af3_field_names(self, tmp_path):
        from pipeline.af3_builder import build_af3_json
        import json
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.json"
        build_af3_json(
            pdb, out, ["A"], name="design_0000__human", msa="empty",
            extra_sequences=[{
                "id": "C", "sequence": "MKVLAA",
                "modifications": [{"position": 2, "ccd": "SEP"}],
            }],
            ligands=[{"id": "L", "ccd": "ATP"}],
        )
        doc = json.loads(out.read_text())
        kinds = [list(e.keys())[0] for e in doc["sequences"]]
        ids = [list(e.values())[0]["id"] for e in doc["sequences"]]
        assert kinds == ["protein", "protein", "ligand"]
        assert ids == ["A", "C", "L"]
        extra = doc["sequences"][1]["protein"]
        assert extra["sequence"] == "MKVLAA"
        # AF3 dialect names, translated from the Boltz-shaped input spec
        assert extra["modifications"] == [
            {"modificationType": "SEP", "basePosition": 2}
        ]

    def test_no_msa_field_in_af3_output(self, tmp_path):
        from pipeline.af3_builder import build_af3_json
        import json
        pdb = tmp_path / "d.pdb"
        _make_pdb(pdb, {"A": "AAAA"})
        out = tmp_path / "out.json"
        build_af3_json(
            pdb, out, ["A"], name="n", msa="empty",
            extra_sequences=[{"id": "C", "sequence": "MKVLAA"}],
        )
        doc = json.loads(out.read_text())
        assert "msa" not in doc["sequences"][1]["protein"]


class TestExtraSequencesConfigValidation:
    """Borrows TestConfigValidation's helpers by reference rather than
    inheriting them — subclassing re-runs that class's own tests here too."""

    _write_valid_config = TestConfigValidation._write_valid_config
    _load = TestConfigValidation._load

    def test_valid_extra_sequences_loads(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "C", "sequence": "MKVLAA"}]}
        )
        cfg = self._load(path)
        assert cfg.raw["prediction"]["extra_sequences"][0]["id"] == "C"

    def test_dict_shape_rejected_with_list_hint(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": {"C": {"sequence": "MKVLAA"}}}
        )
        with pytest.raises(ValueError, match="must be a list of .*id, sequence"):
            self._load(path)

    def test_missing_sequence_rejected(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "C"}]}
        )
        with pytest.raises(ValueError, match="missing a string 'sequence'"):
            self._load(path)

    def test_lowercase_sequence_rejected(self, tmp_path):
        """A silently-folded garbage sequence is the failure mode to avoid."""
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "C", "sequence": "mkvlaa"}]}
        )
        with pytest.raises(ValueError, match="not one-letter"):
            self._load(path)

    def test_three_letter_sequence_rejected(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "C", "sequence": "MET LYS"}]}
        )
        with pytest.raises(ValueError, match="not one-letter"):
            self._load(path)

    def test_x_unknown_residue_allowed(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "C", "sequence": "MKXLAA"}]}
        )
        self._load(path)   # must not raise

    def test_collision_with_chains_to_predict_rejected(self, tmp_path):
        path = self._write_valid_config(
            tmp_path, prediction_extra={"extra_sequences": [{"id": "A", "sequence": "MKVLAA"}]}
        )
        with pytest.raises(ValueError, match="already in"):
            self._load(path)

    def test_collision_with_ligand_rejected(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "ligands": [{"id": "C", "ccd": "ATP"}],
            "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}],
        })
        with pytest.raises(ValueError, match="also .*declared as ligand"):
            self._load(path)

    def test_duplicate_extra_ids_rejected(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={"extra_sequences": [
            {"id": "C", "sequence": "MKVLAA"},
            {"id": "C", "sequence": "MKVLGG"},
        ]})
        with pytest.raises(ValueError, match="duplicate chain id"):
            self._load(path)

    def test_unknown_key_in_entry_rejected(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "extra_sequences": [{"id": "C", "sequence": "MKVLAA", "ccd": "ATP"}]
        })
        with pytest.raises(ValueError, match="unknown key"):
            self._load(path)

    def test_msa_dict_may_name_an_extra_chain(self, tmp_path):
        """Previously msa keys were restricted to chains_to_predict; a literal
        chain needs an msa value too."""
        path = self._write_valid_config(tmp_path, prediction_extra={
            "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}],
            "msa": {"A": "empty", "B": "empty", "C": "empty"},
        })
        self._load(path)   # must not raise

    def test_msa_dict_naming_unknown_chain_still_rejected(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "msa": {"A": "empty", "B": "empty", "Z": "empty"},
        })
        with pytest.raises(ValueError, match="not protein chains in scope"):
            self._load(path)

    def test_per_variant_extra_sequences_validated(self, tmp_path):
        path = self._write_valid_config(tmp_path, variants=[
            {"name": "human", "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}]},
            {"name": "mouse", "extra_sequences": [{"id": "C", "sequence": "bad"}]},
        ])
        with pytest.raises(ValueError, match="not one-letter"):
            self._load(path)

    def test_variant_extra_vs_base_ligand_collision_caught(self, tmp_path):
        """The variant supplies extra_sequences, the base supplies ligands —
        the collision only exists in the resolved combination."""
        path = self._write_valid_config(
            tmp_path,
            prediction_extra={"ligands": [{"id": "C", "ccd": "ATP"}]},
            variants=[{"name": "human", "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}]}],
        )
        with pytest.raises(ValueError, match="also .*declared as ligand"):
            self._load(path)

    def test_variant_may_override_colliding_ligands_away(self, tmp_path):
        """If the variant replaces ligands too, there is no collision."""
        path = self._write_valid_config(
            tmp_path,
            prediction_extra={"ligands": [{"id": "C", "ccd": "ATP"}]},
            variants=[{
                "name": "human",
                "ligands": [],
                "extra_sequences": [{"id": "C", "sequence": "MKVLAA"}],
            }],
        )
        self._load(path)   # must not raise

    def test_sequences_with_sequence_key_points_at_extra_sequences(self, tmp_path):
        """The mistake this feature exists to catch: trying to set a literal
        sequence via the per-chain overrides dict."""
        path = self._write_valid_config(tmp_path, prediction_extra={
            "sequences": {"A": {"sequence": "MKVLAA"}},
        })
        with pytest.raises(ValueError, match="extra_sequences"):
            self._load(path)

    def test_sequences_as_list_points_at_extra_sequences(self, tmp_path):
        path = self._write_valid_config(tmp_path, prediction_extra={
            "sequences": [{"id": "A", "sequence": "MKVLAA"}],
        })
        with pytest.raises(ValueError, match="extra_sequences"):
            self._load(path)
