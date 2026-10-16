"""
Tests for the execution backends and the runtime config schema.

Covers:
  - config.py: runtime.backend (local | slurm), runtime.predictor
    (boltz | esmfold2) and runtime.containers, including that the two axes
    are independent and that deprecated pre-1.0 spellings still load.
  - state.py: write_state() is atomic (os.replace(), no leftover temp file).
  - runners.py: container-path resolution per role, the --model_weights_path
    flag, prediction.cache passthrough, and the two script-emission helpers.
  - design.py / predict.py: the prep()/collect() split behaves exactly like
    the pre-split run() for the resume-skip case, the fresh-build case, and
    the local in-process case (prep + subprocess + collect).
  - phase.py: the CLI utility subcommands the SLURM shell scripts depend on
    (current-generation, campaign-root, should-continue), specifically
    their stdout and exit-code contracts.
  - submit_campaign.sh: the runtime-field reading block, run as shipped.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict
from unittest.mock import patch

import pytest
import yaml

from pipeline import af3_builder, design, orchestrate, pdb_utils, phase, predict, run_campaign, runners, score
from pipeline.config import load_config
from pipeline.state import read_state, state_path_for, write_state


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #

def _write_yaml(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(data, f)


def _minimal_campaign_config(backend: str = "local") -> dict:
    """A minimal-but-valid config dict, varying only the runtime block."""
    runtime = {
        "backend": backend,
        "containers": {"mpnn": "/fake/mpnn.sif"},
    }
    if backend == "slurm":
        runtime["slurm"] = {}
    else:
        runtime["local"] = {}
    return {
        "campaign": {
            "name": "test", "max_generations": 3,
            "designs_per_generation": 4, "winners_per_generation": 1,
            "starting_pdb": "templates/starting.pdb",
        },
        "runtime": runtime,
        "mpnn": {"designable_residues": "A1"},
        "prediction": {"chains_to_predict": ["A"]},
        "metrics": [{"name": "iptm", "source": "boltz_json", "key": "iptm"}],
        "filter": [{"metric": "iptm", "op": ">", "value": 0.0}],
        "select": {"sort_by": "iptm", "direction": "desc"},
    }


def _legacy_campaign_config(backend: str = "lambda") -> dict:
    """A config written against the pre-1.0 runtime schema.

    Exercises the deprecated spellings config._normalize_runtime() translates:
    backend: lambda, runtime.lambda.sif, runtime.slurm.nise_sif,
    runtime.slurm.esmfold2_sif and runtime.slurm.predictor.
    """
    raw = _minimal_campaign_config("slurm" if backend == "slurm" else "local")
    raw["runtime"].pop("containers", None)
    raw["runtime"].pop("local", None)
    if backend == "lambda":
        raw["runtime"] = {"backend": "lambda", "lambda": {"sif": "/fake/nise.sif"}}
    else:
        raw["runtime"] = {"backend": "slurm", "slurm": {"nise_sif": "/fake/nise.sif"}}
    return raw


def _esmfold2_campaign_config(backend: str = "slurm") -> dict:
    """A minimal-but-valid config with predictor: esmfold2 set."""
    raw = _minimal_campaign_config(backend)
    raw["runtime"]["predictor"] = "esmfold2"
    raw["runtime"]["containers"]["esmfold2"] = "/fake/esmfold2.sif"
    raw["esmfold2"] = {
        "num_diffusion_samples": 5, "num_loops": 20,
        "num_sampling_steps": 100, "seed": 0,
    }
    return raw


def _make_pdb(path: Path, chains: Dict[str, str]) -> None:
    """Write a minimal PDB with one CA atom per residue per chain."""
    lines = []
    atom_num = 1
    for chain_id, seq in chains.items():
        for resnum in range(1, len(seq) + 1):
            lines.append(
                f"ATOM  {atom_num:5d}  CA  ALA {chain_id}{resnum:4d}    "
                f"   0.000   0.000   0.000  1.00  0.00           C\n"
            )
            atom_num += 1
    lines.append("END\n")
    path.write_text("".join(lines))


def _stage_gen0_seed(campaign_dir: Path, stem: str = "starting") -> str:
    """Create templates/<stem>.pdb and stage it into gen00/seeds/ exactly
    the way orchestrate.cmd_init() does, returning the seed_pdbs-relative
    path.

    Tests below that hand-roll state.json (rather than going through real
    init) use this so seed_pdbs matches the invariant every real campaign
    actually has: from generation 0 onward, every seed_pdbs entry is
    seed_*.pdb-named — never a bare templates/ path. design._list_seeds()
    globs specifically for "seed_*.pdb"; a hand-rolled fixture pointing
    seed_pdbs at "templates/starting.pdb" directly would stage a file
    design.py can never find, a state a real campaign can never be in
    (orchestrate.cmd_init() always names the gen-0 seed
    seed_0_gen00_<stem>.pdb) but a fixture bug can silently produce.
    """
    templates_dir = campaign_dir / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    src = templates_dir / f"{stem}.pdb"
    if not src.exists():
        _make_pdb(src, {"A": "AAAA"})
    seeds_dir = campaign_dir / "gen00" / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)
    dest = seeds_dir / f"seed_0_gen00_{stem}.pdb"
    dest.write_bytes(src.read_bytes())
    return str(dest.relative_to(campaign_dir))


class _FakeDesignConfig:
    """Minimal config-like object for design.prep(), avoiding a full YAML
    round-trip when the test doesn't care about validation."""

    def __init__(self, designs_per_generation: int = 4, weights=None):
        self.designs_per_generation = designs_per_generation
        self.raw = {
            "mpnn": {"designable_residues": "A1"},
            "runtime": {
                "backend": "slurm",
                "slurm": {},
                "containers": {"mpnn": "/fake/mpnn.sif"},
            },
        }
        if weights is not None:
            self.raw["mpnn"]["weights"] = weights


# --------------------------------------------------------------------------- #
# config.py — slurm backend                                                   #
# --------------------------------------------------------------------------- #

class TestConfigSlurmBackend:
    def test_slurm_backend_accepted(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        assert config.raw["runtime"]["backend"] == "slurm"

    def test_mpnn_container_required(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        del raw["runtime"]["containers"]["mpnn"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="runtime.containers.mpnn"):
            load_config(cfg_path)

    def test_slurm_rejects_auto_shutdown(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["runtime"]["slurm"]["auto_shutdown"] = True
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="auto_shutdown"):
            load_config(cfg_path)

    def test_local_backend_accepted(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("local"))
        config = load_config(cfg_path)
        assert config.raw["runtime"]["backend"] == "local"

    def test_local_backend_requires_mpnn_container(self, tmp_path):
        raw = _minimal_campaign_config("local")
        del raw["runtime"]["containers"]["mpnn"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="runtime.containers.mpnn"):
            load_config(cfg_path)

    def test_unknown_backend_rejected(self, tmp_path):
        raw = _minimal_campaign_config("local")
        raw["runtime"]["backend"] = "kubernetes"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="local.*slurm"):
            load_config(cfg_path)

    def test_default_backend_is_local(self, tmp_path):
        raw = _minimal_campaign_config("local")
        raw["runtime"] = {"containers": {"mpnn": "/fake/mpnn.sif"}}  # no backend key
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)  # must not raise
        assert runners.get_backend(config) == "local"

    def test_unknown_container_role_rejected(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["runtime"]["containers"]["alphafold3"] = "/fake/af3.sif"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="unknown role"):
            load_config(cfg_path)


# --------------------------------------------------------------------------- #
# config.py — deprecated runtime spellings                                    #
# --------------------------------------------------------------------------- #

class TestLegacyRuntimeKeys:
    """Configs written against the pre-1.0 runtime schema must keep loading,
    normalised to the canonical keys before anything else reads them."""

    def test_lambda_backend_reads_as_local(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _legacy_campaign_config("lambda"))
        config = load_config(cfg_path)
        assert config.raw["runtime"]["backend"] == "local"
        assert "lambda" not in config.raw["runtime"]

    def test_lambda_sif_reads_as_mpnn_container(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _legacy_campaign_config("lambda"))
        config = load_config(cfg_path)
        assert config.raw["runtime"]["containers"]["mpnn"] == "/fake/nise.sif"
        assert runners._sif_path(config) == "/fake/nise.sif"

    def test_lambda_settings_move_to_local_block(self, tmp_path):
        raw = _legacy_campaign_config("lambda")
        raw["runtime"]["lambda"]["max_wall_hours"] = 12
        raw["runtime"]["lambda"]["auto_shutdown"] = False
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert config.raw["runtime"]["local"]["max_wall_hours"] == 12
        assert config.raw["runtime"]["local"]["auto_shutdown"] is False

    def test_bare_lambda_block_implies_local_backend(self, tmp_path):
        """`runtime: {lambda: {...}}` with no backend key used to mean the
        single-instance backend by default; that reading must survive."""
        raw = _legacy_campaign_config("lambda")
        del raw["runtime"]["backend"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert runners.get_backend(config) == "local"

    def test_nise_sif_reads_as_mpnn_container(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _legacy_campaign_config("slurm"))
        config = load_config(cfg_path)
        assert config.raw["runtime"]["containers"]["mpnn"] == "/fake/nise.sif"
        assert "nise_sif" not in config.raw["runtime"]["slurm"]

    def test_slurm_predictor_and_esmfold2_sif_lift_to_canonical(self, tmp_path):
        raw = _legacy_campaign_config("slurm")
        raw["runtime"]["slurm"]["predictor"] = "esmfold2"
        raw["runtime"]["slurm"]["esmfold2_sif"] = "/fake/esmfold2.sif"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert runners.get_predictor(config) == "esmfold2"
        assert runners._esmfold2_sif_path(config) == "/fake/esmfold2.sif"
        assert "predictor" not in config.raw["runtime"]["slurm"]

    def test_legacy_esmfold2_still_requires_its_image(self, tmp_path):
        raw = _legacy_campaign_config("slurm")
        raw["runtime"]["slurm"]["predictor"] = "esmfold2"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="runtime.containers.esmfold2"):
            load_config(cfg_path)

    def test_canonical_keys_win_over_legacy(self, tmp_path):
        """A config carrying both spellings keeps the canonical value —
        normalisation only fills gaps, it never overwrites."""
        raw = _legacy_campaign_config("slurm")
        raw["runtime"]["containers"] = {"mpnn": "/fake/canonical.sif"}
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert config.raw["runtime"]["containers"]["mpnn"] == "/fake/canonical.sif"


# --------------------------------------------------------------------------- #
# config.py — predictor is independent of backend                             #
# --------------------------------------------------------------------------- #

class TestPredictorBackendIndependence:
    """Either predictor runs under either backend: the container requirements
    follow from runtime.predictor alone, never from runtime.backend."""

    @pytest.mark.parametrize("backend", ["local", "slurm"])
    def test_esmfold2_accepted_under_either_backend(self, tmp_path, backend):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config(backend))
        config = load_config(cfg_path)
        assert runners.get_backend(config) == backend
        assert runners.get_predictor(config) == "esmfold2"
        assert runners._esmfold2_sif_path(config) == "/fake/esmfold2.sif"

    @pytest.mark.parametrize("backend", ["local", "slurm"])
    def test_esmfold2_requires_its_image_under_either_backend(self, tmp_path, backend):
        raw = _esmfold2_campaign_config(backend)
        del raw["runtime"]["containers"]["esmfold2"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="runtime.containers.esmfold2"):
            load_config(cfg_path)

    def test_boltz_container_defaults_to_mpnn_image(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        assert runners._container(config, "boltz") == "/fake/mpnn.sif"

    def test_boltz_container_overridable(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["runtime"]["containers"]["boltz"] = "/fake/boltz.sif"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert runners._container(config, "boltz") == "/fake/boltz.sif"
        assert runners._sif_path(config) == "/fake/mpnn.sif"


# --------------------------------------------------------------------------- #
# state.py — atomic write_state                                               #
# --------------------------------------------------------------------------- #

class TestAtomicWriteState:
    def test_write_then_read_roundtrip(self, tmp_path):
        state = {"schema_version": 2, "generation": 3, "seed_pdbs": ["a.pdb"]}
        write_state(tmp_path, state)
        assert read_state(tmp_path)["generation"] == 3
        assert read_state(tmp_path)["seed_pdbs"] == ["a.pdb"]

    def test_no_leftover_tmp_file_after_successful_write(self, tmp_path):
        write_state(tmp_path, {"generation": 0})
        leftovers = list(tmp_path.glob(".state.json.tmp.*"))
        assert leftovers == []

    def test_write_goes_through_os_replace(self, tmp_path, monkeypatch):
        """A kill between the temp write and this call must never be able to
        leave a truncated state.json — that requires the swap to be a single
        os.replace() onto the real path, not an in-place truncate+write."""
        import pipeline.state as state_mod

        calls = []
        real_replace = state_mod.os.replace

        def spy_replace(src, dst):
            calls.append((str(src), str(dst)))
            return real_replace(src, dst)

        monkeypatch.setattr(state_mod.os, "replace", spy_replace)
        write_state(tmp_path, {"generation": 1})

        assert len(calls) == 1
        src, dst = calls[0]
        assert dst == str(state_path_for(tmp_path))
        assert src != dst  # swapped from a distinct temp path, not in-place

    def test_second_write_overwrites_cleanly(self, tmp_path):
        write_state(tmp_path, {"generation": 0, "seed_pdbs": ["a.pdb"]})
        write_state(tmp_path, {"generation": 1, "seed_pdbs": ["b.pdb", "c.pdb"]})
        state = read_state(tmp_path)
        assert state["generation"] == 1
        assert state["seed_pdbs"] == ["b.pdb", "c.pdb"]
        assert list(tmp_path.glob(".state.json.tmp.*")) == []


# --------------------------------------------------------------------------- #
# runners.py                                                                  #
# --------------------------------------------------------------------------- #

class TestSifPathResolution:
    def test_local_sif_path(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("local"))
        config = load_config(cfg_path)
        assert runners._sif_path(config) == "/fake/mpnn.sif"

    def test_slurm_sif_path(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["runtime"]["containers"]["mpnn"] = "/data/containers/mpnn.sif"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert runners._sif_path(config) == "/data/containers/mpnn.sif"

    def test_sif_path_is_backend_independent(self, tmp_path):
        """The same containers block resolves identically under either
        backend — which image to use is not a scheduling question."""
        paths = []
        for backend in ("local", "slurm"):
            raw = _minimal_campaign_config(backend)
            raw["runtime"]["containers"]["mpnn"] = "/data/containers/mpnn.sif"
            cfg_path = tmp_path / f"config_{backend}.yaml"
            _write_yaml(cfg_path, raw)
            paths.append(runners._sif_path(load_config(cfg_path)))
        assert paths[0] == paths[1] == "/data/containers/mpnn.sif"


class TestMpnnCommandWeightsFlag:
    def test_weights_flag_is_model_weights_path(self, tmp_path):
        raw = _minimal_campaign_config("local")
        raw["mpnn"]["weights"] = "/opt/weights/laser.pt"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        cmd = runners.build_mpnn_command(config, "in", "out", 5)
        assert "--model_weights_path" in cmd
        assert cmd[cmd.index("--model_weights_path") + 1] == "/opt/weights/laser.pt"
        assert "--weights" not in cmd

    def test_no_weights_flag_when_unset(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("local"))
        config = load_config(cfg_path)
        cmd = runners.build_mpnn_command(config, "in", "out", 5)
        assert "--model_weights_path" not in cmd
        assert "--weights" not in cmd


class TestMpnnCommandBinds:
    """Regression coverage for a real cluster failure: LASErMPNN raised
    FileNotFoundError on mpnn_inputs even though prep-design had just
    written it there. Root cause — this command is emitted verbatim into
    _cmds/mpnn.sh and run standalone via a bare `bash _cmds/mpnn.sh`, with
    no surrounding `apptainer exec --bind ...` context to inherit.
    Apptainer only auto-binds $HOME/tmp/CWD, and campaigns normally live
    on a scratch or project filesystem, outside all three. The bind has to
    be part of the command itself."""

    def test_mpnn_inputs_and_outputs_are_bind_mounted(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        mpnn_in = tmp_path / "scratch_like" / "gen00" / "mpnn_inputs"
        mpnn_out = tmp_path / "scratch_like" / "gen00" / "mpnn_outputs"
        cmd = runners.build_mpnn_command(config, mpnn_in, mpnn_out, 5)

        # A same-path bind: the same absolute path on both sides of the ":",
        # so whatever LASErMPNN is told to open resolves to something that
        # actually exists inside the container.
        assert f"{mpnn_in.resolve()}:{mpnn_in.resolve()}" in cmd
        assert f"{mpnn_out.resolve()}:{mpnn_out.resolve()}" in cmd

    def test_positional_args_match_the_bound_paths_exactly(self, tmp_path):
        """The bind and the positional argument must be the identical
        string — a mismatch (e.g. one resolved, one not) reproduces the
        bug even with a bind flag present."""
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        mpnn_in = tmp_path / "scratch_like" / "gen00" / "mpnn_inputs"
        mpnn_out = tmp_path / "scratch_like" / "gen00" / "mpnn_outputs"
        cmd = runners.build_mpnn_command(config, mpnn_in, mpnn_out, 5)

        assert cmd[-3] == str(mpnn_in.resolve())
        assert cmd[-2] == str(mpnn_out.resolve())
        bind_arg = cmd[cmd.index("--bind") + 1]
        bound_src = bind_arg.split(":", 1)[0]
        assert bound_src == cmd[-3]  # same string as the positional arg


class TestBoltzCommandCache:
    def test_cache_flag_passthrough(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["prediction"]["cache"] = "/opt/boltz_cache"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        cmd = runners.build_boltz_command(config, tmp_path / "in", tmp_path / "out", tmp_path)
        assert "--cache" in cmd
        assert cmd[cmd.index("--cache") + 1] == "/opt/boltz_cache"

    def test_no_cache_flag_when_unset(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        cmd = runners.build_boltz_command(config, tmp_path / "in", tmp_path / "out", tmp_path)
        assert "--cache" not in cmd


class TestBoltzCommandBinds:
    """Same root cause as TestMpnnCommandBinds, for the predict.sh side."""

    def test_campaign_dir_is_bind_mounted(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "scratch_like" / "my_campaign"
        boltz_in = campaign_dir / "gen00" / "predict_inputs"
        boltz_out = campaign_dir / "gen00" / "predict_outputs"
        cmd = runners.build_boltz_command(config, boltz_in, boltz_out, campaign_dir)

        assert f"{campaign_dir.resolve()}:{campaign_dir.resolve()}" in cmd
        # The launcher and kernel-cache binds are separate and still
        # required — they relocate those two paths to fixed /tmp locations
        # the container code expects, which the campaign-wide bind doesn't.
        assert any(":/tmp/_boltz_launcher.py" in a for a in cmd)
        assert any(":/tmp/xdg_cache/torch/kernels" in a for a in cmd)

    def test_predict_inputs_and_outputs_resolve_under_the_bound_campaign_dir(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "scratch_like" / "my_campaign"
        boltz_in = campaign_dir / "gen00" / "predict_inputs"
        boltz_out = campaign_dir / "gen00" / "predict_outputs"
        cmd = runners.build_boltz_command(config, boltz_in, boltz_out, campaign_dir)

        assert str(boltz_in.resolve()).startswith(str(campaign_dir.resolve()))
        assert str(boltz_out.resolve()).startswith(str(campaign_dir.resolve()))
        assert str(boltz_in.resolve()) in cmd
        assert cmd[cmd.index("--out_dir") + 1] == str(boltz_out.resolve())


class TestEsmfold2Config:
    """runtime.slurm.predictor: 'boltz' (default) | 'esmfold2' — the Slurm 2
    switch. See runners.get_predictor() and the Slurm 2 migration plan."""

    def test_default_predictor_is_boltz(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)
        assert runners.get_predictor(config) == "boltz"

    def test_esmfold2_predictor_accepted_with_sif(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config())
        config = load_config(cfg_path)  # must not raise
        assert runners.get_predictor(config) == "esmfold2"

    def test_esmfold2_predictor_requires_esmfold2_sif(self, tmp_path):
        raw = _esmfold2_campaign_config()
        del raw["runtime"]["containers"]["esmfold2"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="containers.esmfold2"):
            load_config(cfg_path)

    def test_unknown_predictor_rejected(self, tmp_path):
        raw = _esmfold2_campaign_config()
        raw["runtime"]["predictor"] = "alphafold3"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        with pytest.raises(ValueError, match="boltz.*esmfold2"):
            load_config(cfg_path)

    def test_boltz_predictor_does_not_require_esmfold2_sif(self, tmp_path):
        """Explicitly setting predictor: boltz (rather than omitting it)
        must not start requiring esmfold2_sif."""
        raw = _minimal_campaign_config("slurm")
        raw["runtime"]["predictor"] = "boltz"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)  # must not raise
        assert runners.get_predictor(config) == "boltz"


class TestEsmfold2Command:
    """build_esmfold2_command() targets the PREBUILT esmfold2-apptainer
    container's real `esmfold2_predict` CLI (confirmed against a real
    --help and a real job run) — not this pipeline's abandoned hand-built
    wrapper. Same campaign_dir bind requirement as Boltz (see
    TestBoltzCommandBinds), simpler otherwise: no launcher shim, no
    kernel-cache bind — both were specific to this pipeline's prior
    Boltz/Lightning integration."""

    def test_campaign_dir_is_bind_mounted(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config())
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "scratch_like" / "my_campaign"
        af3_in = campaign_dir / "gen00" / "predict_inputs"
        esm_out = campaign_dir / "gen00" / "predict_outputs"
        cmd = runners.build_esmfold2_command(config, af3_in, esm_out, campaign_dir)

        assert f"{campaign_dir.resolve()}:{campaign_dir.resolve()}" in cmd

    def test_no_launcher_or_kernel_cache_binds(self, tmp_path):
        """Those two binds are specific to this pipeline's prior Boltz/
        Lightning integration and must not leak into the esmfold2 command."""
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config())
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "gen00" / "predict_inputs",
            campaign_dir / "gen00" / "predict_outputs", campaign_dir,
        )
        assert not any("_boltz_launcher.py" in a for a in cmd)
        assert not any("xdg_cache" in a for a in cmd)

    def test_esmfold2_sif_used_not_nise_sif(self, tmp_path):
        raw = _esmfold2_campaign_config()
        raw["runtime"]["slurm"]["nise_sif"] = "/fake/nise.sif"
        raw["runtime"]["containers"]["esmfold2"] = "/fake/esmfold2.sif"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "in", campaign_dir / "out", campaign_dir,
        )
        assert "/fake/esmfold2.sif" in cmd
        assert "/fake/mpnn.sif" not in cmd
        assert "esmfold2_predict" in cmd

    def test_input_output_metrics_paths_and_format(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config())
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        af3_in = campaign_dir / "gen00" / "predict_inputs"
        esm_out = campaign_dir / "gen00" / "predict_outputs"
        cmd = runners.build_esmfold2_command(config, af3_in, esm_out, campaign_dir)

        assert cmd[cmd.index("--input-dir") + 1] == str(af3_in.resolve())
        assert cmd[cmd.index("--output-dir") + 1] == str(esm_out.resolve())
        assert cmd[cmd.index("--metrics-json") + 1] == str(esm_out.resolve() / "metrics.json")
        assert cmd[cmd.index("--format") + 1] == "af3json"
        assert "--include-plddt" in cmd

    def test_inference_params_from_config(self, tmp_path):
        raw = _esmfold2_campaign_config()
        raw["esmfold2"] = {
            "num_diffusion_samples": 8, "num_loops": 4,
            "num_sampling_steps": 64, "seed": 7,
        }
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "in", campaign_dir / "out", campaign_dir,
        )
        # Real CLI uses hyphens, not underscores (--num-loops, not
        # --num_loops) — confirmed against esmfold2_predict --help.
        assert cmd[cmd.index("--num-diffusion-samples") + 1] == "8"
        assert cmd[cmd.index("--num-loops") + 1] == "4"
        assert cmd[cmd.index("--num-sampling-steps") + 1] == "64"
        assert cmd[cmd.index("--seed") + 1] == "7"

    def test_inference_params_default_when_esmfold2_block_omitted(self, tmp_path):
        raw = _esmfold2_campaign_config()
        del raw["esmfold2"]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "in", campaign_dir / "out", campaign_dir,
        )
        assert cmd[cmd.index("--num-diffusion-samples") + 1] == "5"
        # Official full-ESMFold2 defaults (20/100) — deliberately NOT the
        # container's own --num-sampling-steps default of 200, and NOT
        # Fast's 3/50.
        assert cmd[cmd.index("--num-loops") + 1] == "20"
        assert cmd[cmd.index("--num-sampling-steps") + 1] == "100"
        assert "--full-metrics" in cmd  # full_metrics defaults True
        assert cmd[cmd.index("--esmc-precision") + 1] == "bf16"
        assert "--model" not in cmd  # None -> let the container pick its own default

    def test_full_metrics_can_be_disabled(self, tmp_path):
        raw = _esmfold2_campaign_config()
        raw["esmfold2"]["full_metrics"] = False
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "in", campaign_dir / "out", campaign_dir,
        )
        assert "--full-metrics" not in cmd

    def test_explicit_model_passthrough(self, tmp_path):
        raw = _esmfold2_campaign_config()
        raw["esmfold2"]["model"] = "ESMFold2-Fast"
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        campaign_dir = tmp_path / "my_campaign"
        cmd = runners.build_esmfold2_command(
            config, campaign_dir / "in", campaign_dir / "out", campaign_dir,
        )
        assert cmd[cmd.index("--model") + 1] == "ESMFold2-Fast"


class TestAf3Builder:
    """build_af3_json() — schema confirmed against two real example inputs
    shipped with the esmfold2-apptainer container (all_types_smoke.json,
    hf_hhai_1mht.json), not the public AF3 spec (this dialect's version
    number, 4, doesn't match public AF3's 1-3)."""

    def _pdb(self, tmp_path, chains):
        p = tmp_path / "design_0000.pdb"
        _make_pdb(p, chains)
        return p

    def test_basic_protein_and_ligand_ccd(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(
            pdb, out, ["A"], name="design_0000__bound", seed=3,
            ligands=[{"id": "B", "ccd": "ITN"}],
        )
        doc = json.loads(out.read_text())
        assert doc["name"] == "design_0000__bound"
        assert doc["modelSeeds"] == [3]
        assert doc["dialect"] == "alphafold3"
        assert doc["version"] == 4
        protein = next(s["protein"] for s in doc["sequences"] if "protein" in s)
        assert protein["id"] == "A"
        assert protein["sequence"] == "AAAA"
        ligand = next(s["ligand"] for s in doc["sequences"] if "ligand" in s)
        assert ligand == {"id": "B", "ccdCodes": ["ITN"]}  # plural key, confirmed

    def test_ligand_smiles(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(
            pdb, out, ["A"], name="x", ligands=[{"id": "E", "smiles": "CCO"}],
        )
        doc = json.loads(out.read_text())
        ligand = next(s["ligand"] for s in doc["sequences"] if "ligand" in s)
        assert ligand == {"id": "E", "smiles": "CCO"}

    def test_ligand_requires_ccd_or_smiles(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        with pytest.raises(ValueError, match="ccd.*smiles"):
            af3_builder.build_af3_json(pdb, out, ["A"], name="x", ligands=[{"id": "B"}])

    def test_modifications_translate_key_names(self, tmp_path):
        """Boltz shape {position, ccd} -> AF3 shape {basePosition,
        modificationType} — confirmed against hf_hhai_1mht.json's
        "modificationType": "C36", "basePosition": 6."""
        pdb = self._pdb(tmp_path, {"A": "AAAAAAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(
            pdb, out, ["A"], name="x",
            modifications={"A": [{"position": 6, "ccd": "C36"}]},
        )
        doc = json.loads(out.read_text())
        protein = next(s["protein"] for s in doc["sequences"] if "protein" in s)
        assert protein["modifications"] == [{"modificationType": "C36", "basePosition": 6}]

    def test_cyclic_chain(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(
            pdb, out, ["A"], name="x", cyclic_chains={"A": True},
        )
        doc = json.loads(out.read_text())
        protein = next(s["protein"] for s in doc["sequences"] if "protein" in s)
        assert protein["cyclic"] is True

    def test_nonempty_msa_warns_and_is_dropped(self, tmp_path, capsys):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(pdb, out, ["A"], name="x", msa="/some/msa.a3m")
        doc = json.loads(out.read_text())
        protein = next(s["protein"] for s in doc["sequences"] if "protein" in s)
        assert "msa" not in protein
        assert "WARNING" in capsys.readouterr().out

    def test_empty_msa_is_silently_fine(self, tmp_path, capsys):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(pdb, out, ["A"], name="x", msa="empty")
        assert "WARNING" not in capsys.readouterr().out

    @pytest.mark.parametrize("field,value", [
        ("constraints", [{"bond": {"atom1": ["A", 1, "CA"], "atom2": ["B", 1, "CA"]}}]),
        ("templates", [{"cif": "/path/to/template.cif"}]),
        ("properties", [{"affinity": {"binder": "B"}}]),
    ])
    def test_unsupported_boltz_fields_raise(self, tmp_path, field, value):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        with pytest.raises(ValueError, match=field):
            af3_builder.build_af3_json(pdb, out, ["A"], name="x", **{field: value})

    def test_missing_chain_raises(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        with pytest.raises(ValueError, match="B"):
            af3_builder.build_af3_json(pdb, out, ["A", "B"], name="x")

    def test_default_seed_is_zero(self, tmp_path):
        pdb = self._pdb(tmp_path, {"A": "AAAA"})
        out = tmp_path / "out.json"
        af3_builder.build_af3_json(pdb, out, ["A"], name="x")
        doc = json.loads(out.read_text())
        assert doc["modelSeeds"] == [0]


class TestPredictionDiscoveryEsmfold2Layout:
    """score._find_esmfold2_outputs() / predict._prediction_dir_exists()
    for the PREBUILT container's flat output layout:
        <predict_outputs>/<name>/seed-<S>_sample-<N>/<name>_..._model.cif
    established from a real job's output — no nested results-dir glob,
    unlike Boltz's boltz_results_*/predictions/<id>/."""

    def _make_sample(self, pred_dir, seed, sample, with_json=True):
        sample_dir = pred_dir / f"seed-{seed}_sample-{sample}"
        sample_dir.mkdir(parents=True)
        name = pred_dir.name
        (sample_dir / f"{name}_seed-{seed}_sample-{sample}_model.cif").write_text("data_x\n")
        if with_json:
            (sample_dir / f"{name}_seed-{seed}_sample-{sample}_confidences.json").write_text("{}")
        return sample_dir

    def test_finds_all_samples_sorted(self, tmp_path):
        pred_dir = tmp_path / "design_0000__bound"
        self._make_sample(pred_dir, 0, 1)
        self._make_sample(pred_dir, 0, 0)
        found = score._find_esmfold2_outputs(pred_dir)
        assert len(found) == 2
        # sorted by (seed, sample) -> sample-0 before sample-1
        assert found[0][0].name.endswith("sample-0_model.cif")
        assert found[1][0].name.endswith("sample-1_model.cif")

    def test_pairs_model_with_its_own_confidences_json(self, tmp_path):
        pred_dir = tmp_path / "design_0000__bound"
        self._make_sample(pred_dir, 0, 0)
        found = score._find_esmfold2_outputs(pred_dir)
        model_path, json_path = found[0]
        assert model_path.name == "design_0000__bound_seed-0_sample-0_model.cif"
        assert json_path.name == "design_0000__bound_seed-0_sample-0_confidences.json"

    def test_missing_json_still_returns_model_with_none(self, tmp_path):
        pred_dir = tmp_path / "design_0000__bound"
        self._make_sample(pred_dir, 0, 0, with_json=False)
        found = score._find_esmfold2_outputs(pred_dir)
        assert len(found) == 1
        assert found[0][1] is None

    def test_no_prediction_dir_returns_empty(self, tmp_path):
        assert score._find_esmfold2_outputs(tmp_path / "nonexistent") == []

    def test_ignores_container_own_top_level_pick(self, tmp_path):
        """The container's own <name>_model.cif at the top level (its
        ranked pick) must NOT be picked up — only seed-*/sample-*
        subdirectories are real per-sample results."""
        pred_dir = tmp_path / "design_0000__bound"
        pred_dir.mkdir(parents=True)
        (pred_dir / "design_0000__bound_model.cif").write_text("data_x\n")
        (pred_dir / "design_0000__bound_confidences.json").write_text("{}")
        self._make_sample(pred_dir, 0, 0)
        found = score._find_esmfold2_outputs(pred_dir)
        assert len(found) == 1
        assert "seed-0_sample-0" in str(found[0][0])

    def test_predict_prediction_dir_exists_true_when_present(self, tmp_path):
        pred_dir = tmp_path / "design_0000"
        self._make_sample(pred_dir, 0, 0)
        assert predict._prediction_dir_exists(tmp_path, "design_0000", "esmfold2") is True

    def test_predict_prediction_dir_exists_false_when_absent(self, tmp_path):
        assert predict._prediction_dir_exists(tmp_path, "design_0000", "esmfold2") is False

    def test_predict_and_score_agree(self, tmp_path):
        """The two implementations must never disagree — a mismatch either
        re-runs already-complete work or lets scoring silently treat a
        real prediction as missing."""
        pred_dir = tmp_path / "design_0000"
        self._make_sample(pred_dir, 0, 0)
        assert bool(score._find_esmfold2_outputs(pred_dir)) == \
            predict._prediction_dir_exists(tmp_path, "design_0000", "esmfold2")
        assert bool(score._find_esmfold2_outputs(tmp_path / "design_9999")) == \
            predict._prediction_dir_exists(tmp_path, "design_9999", "esmfold2")

    def test_boltz_layout_unaffected(self, tmp_path):
        """Sanity check: the Boltz-side glob still works exactly as before
        — this migration must not regress the existing predictor."""
        pred_dir = tmp_path / "boltz_results_predict_inputs" / "predictions" / "design_0000"
        pred_dir.mkdir(parents=True)
        found = score._find_prediction_dir(tmp_path, "design_0000")
        assert found == pred_dir
        assert predict._prediction_dir_exists(tmp_path, "design_0000", "boltz") is True


class TestPredictDispatch:
    """predict.prep() must call build_esmfold2_command() under
    predictor: esmfold2 and build_boltz_command() under (the default)
    predictor: boltz — never both, never the wrong one."""

    def _manifest_gen_dir(self, tmp_path):
        gen_dir = tmp_path / "gen00"
        gen_dir.mkdir(parents=True)
        mpnn_pdb = gen_dir / "design_0000.pdb"
        _make_pdb(mpnn_pdb, {"A": "AAAA"})
        manifest_path = gen_dir / "design_manifest.csv"
        with open(manifest_path, "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["design_id", "mpnn_pdb", "mpnn_fasta", "parent_design_id"]
            )
            w.writeheader()
            w.writerow({
                "design_id": "design_0000", "mpnn_pdb": str(mpnn_pdb),
                "mpnn_fasta": "", "parent_design_id": "",
            })
        return gen_dir

    def test_esmfold2_predictor_calls_esmfold2_builder(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _esmfold2_campaign_config())
        config = load_config(cfg_path)

        with patch("pipeline.predict.build_esmfold2_command", return_value=["fake", "esmfold2", "cmd"]) as mock_esm, \
             patch("pipeline.predict.build_boltz_command") as mock_boltz:
            result = predict.prep(gen_dir, config)

        mock_esm.assert_called_once()
        mock_boltz.assert_not_called()
        assert result.command == ["fake", "esmfold2", "cmd"]

    def test_boltz_predictor_calls_boltz_builder(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        config = load_config(cfg_path)

        with patch("pipeline.predict.build_esmfold2_command") as mock_esm, \
             patch("pipeline.predict.build_boltz_command", return_value=["fake", "boltz", "cmd"]) as mock_boltz:
            result = predict.prep(gen_dir, config)

        mock_boltz.assert_called_once()
        mock_esm.assert_not_called()
        assert result.command == ["fake", "boltz", "cmd"]


class TestCommandScriptEmission:
    def test_emit_command_script_quotes_and_is_executable(self, tmp_path):
        script = tmp_path / "_cmds" / "test.sh"
        cmd = ["apptainer", "exec", "--nv", "/some path/with space.sif", "echo", "a:b"]
        runners.emit_command_script([cmd], script, comments=["a command"])
        assert script.exists()
        assert script.stat().st_mode & 0o111
        content = script.read_text()
        assert "set -euo pipefail" in content
        assert "'/some path/with space.sif'" in content
        assert "# a command" in content

    def test_emit_command_script_multiple_commands(self, tmp_path):
        script = tmp_path / "_cmds" / "multi.sh"
        runners.emit_command_script([["echo", "one"], ["echo", "two"]], script)
        content = script.read_text()
        assert content.count("echo") == 2

    def test_emit_skip_script(self, tmp_path):
        script = tmp_path / "_cmds" / "skip.sh"
        runners.emit_skip_script(script, "already done")
        assert script.exists()
        assert script.stat().st_mode & 0o111
        content = script.read_text()
        assert "already done" in content
        assert "set -euo pipefail" in content

    def test_emitted_script_actually_runs(self, tmp_path):
        import subprocess
        script = tmp_path / "_cmds" / "run.sh"
        marker = tmp_path / "marker.txt"
        cmd = ["bash", "-c", f"echo hello > {marker}"]
        runners.emit_command_script([cmd], script)
        result = subprocess.run(["bash", str(script)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert marker.read_text().strip() == "hello"


# --------------------------------------------------------------------------- #
# design.py — prep()/collect() split                                          #
# --------------------------------------------------------------------------- #

class TestDesignPrepCollect:
    STEM = "seed_0_design_0001"

    def _seed_gen_dir(self, tmp_path):
        gen_dir = tmp_path / "gen00"
        seeds_dir = gen_dir / "seeds"
        seeds_dir.mkdir(parents=True)
        _make_pdb(seeds_dir / f"{self.STEM}.pdb", {"A": "AAAA"})
        return gen_dir

    def test_prep_writes_inputs_and_script(self, tmp_path):
        gen_dir = self._seed_gen_dir(tmp_path)
        result = design.prep(gen_dir, _FakeDesignConfig(designs_per_generation=4))
        assert result.skipped is False
        assert len(result.commands) == 1
        assert (gen_dir / "mpnn_inputs" / f"{self.STEM}.pdb").exists()
        assert result.cmds_script.exists()
        assert result.cmds_script.stat().st_mode & 0o111
        assert "apptainer" in result.cmds_script.read_text()

    def test_prep_skips_when_output_already_present(self, tmp_path):
        gen_dir = self._seed_gen_dir(tmp_path)
        (gen_dir / "design_manifest.csv").write_text(
            "design_id,mpnn_pdb,mpnn_fasta,parent_design_id\n"
        )
        out_dir = gen_dir / "mpnn_outputs" / self.STEM
        out_dir.mkdir(parents=True)
        (out_dir / "design_0.pdb").write_text("ATOM\nEND\n")

        result = design.prep(gen_dir, _FakeDesignConfig())
        assert result.skipped is True
        assert "[skip]" in result.cmds_script.read_text()
        assert not (gen_dir / "mpnn_inputs").exists()

    def test_collect_builds_manifest_with_parent_id(self, tmp_path):
        gen_dir = self._seed_gen_dir(tmp_path)
        design.prep(gen_dir, _FakeDesignConfig(designs_per_generation=2))

        out_dir = gen_dir / "mpnn_outputs" / self.STEM
        out_dir.mkdir(parents=True)
        (out_dir / "design_0.pdb").write_text("ATOM\nEND\n")
        (out_dir / "design_1.pdb").write_text("ATOM\nEND\n")

        manifest = design.collect(gen_dir)
        assert len(manifest) == 2
        assert all(row["parent_design_id"] == "design_0001" for row in manifest)
        assert {row["design_id"] for row in manifest} == {"design_0000", "design_0001"}

    def test_collect_is_idempotent(self, tmp_path):
        gen_dir = self._seed_gen_dir(tmp_path)
        design.prep(gen_dir, _FakeDesignConfig(designs_per_generation=1))
        out_dir = gen_dir / "mpnn_outputs" / self.STEM
        out_dir.mkdir(parents=True)
        (out_dir / "design_0.pdb").write_text("ATOM\nEND\n")

        first = design.collect(gen_dir)
        second = design.collect(gen_dir)
        assert first == second

    def test_run_lambda_path_executes_and_collects(self, tmp_path):
        """The Lambda backend's run() = prep() + subprocess + collect(),
        unchanged in observable behaviour from before the split."""
        gen_dir = self._seed_gen_dir(tmp_path)
        config = _FakeDesignConfig(designs_per_generation=1)

        def fake_subprocess_run(cmd, check):
            out_dir = gen_dir / "mpnn_outputs" / self.STEM
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "design_0.pdb").write_text("ATOM\nEND\n")

        with patch("pipeline.design.subprocess.run", side_effect=fake_subprocess_run) as mock_run:
            manifest = design.run(gen_dir, config, dry_run=False)

        assert mock_run.call_count == 1
        assert len(manifest) == 1

    def test_run_dry_run_skips_subprocess(self, tmp_path):
        gen_dir = self._seed_gen_dir(tmp_path)
        config = _FakeDesignConfig(designs_per_generation=1)
        with patch("pipeline.design.subprocess.run") as mock_run:
            # No prior output exists, so collect() raises — matches the
            # pre-refactor behaviour exactly (dry-run is only meaningful
            # when re-running against already-generated output).
            with pytest.raises(RuntimeError, match="no PDB files"):
                design.run(gen_dir, config, dry_run=True)
        mock_run.assert_not_called()


# --------------------------------------------------------------------------- #
# predict.py — prep()/collect() split                                         #
# --------------------------------------------------------------------------- #

class TestLoadStructureTolerantMmcif:
    """load_structure() must tolerate mmCIF files missing _atom_site
    columns that Biopython's MMCIFParser requires unconditionally but the
    mmCIF spec treats as optional.

    Regression coverage for a real failure: the esmfold2-apptainer
    container's CIFs omit _atom_site.occupancy (Boltz's include it), so
    every design in a real campaign failed to score with
    "load failed: '_atom_site.occupancy'" while the predictions
    themselves were perfectly good. Confirmed against the real file
    before writing this fix; this fixture mirrors that file's exact
    _atom_site column set (minus occupancy) rather than a from-memory
    guess at mmCIF syntax.
    """

    def _write_cif(self, path, include_occupancy=False, extra_column=None):
        cols = [
            "group_PDB", "type_symbol", "label_atom_id", "label_alt_id",
            "label_comp_id", "label_asym_id", "label_entity_id",
            "label_seq_id", "pdbx_PDB_ins_code", "auth_seq_id",
            "auth_comp_id", "auth_asym_id", "auth_atom_id",
            "B_iso_or_equiv", "Cartn_x", "Cartn_y", "Cartn_z",
            "pdbx_PDB_model_num", "id",
        ]
        if include_occupancy:
            cols.insert(-1, "occupancy")
        if extra_column:
            cols.insert(-1, extra_column)

        lines = ["data_test", "#", "loop_"]
        lines += [f"_atom_site.{c}" for c in cols]

        def row(group, elem, atom, comp, asym, seq_id, auth_seq, x, y, z, atom_id):
            vals = {
                "group_PDB": group, "type_symbol": elem, "label_atom_id": atom,
                "label_alt_id": ".", "label_comp_id": comp, "label_asym_id": asym,
                "label_entity_id": "1", "label_seq_id": str(seq_id),
                "pdbx_PDB_ins_code": ".", "auth_seq_id": str(auth_seq),
                "auth_comp_id": comp, "auth_asym_id": asym, "auth_atom_id": atom,
                "B_iso_or_equiv": "50.0", "occupancy": "1.00",
                "Cartn_x": f"{x:.3f}", "Cartn_y": f"{y:.3f}", "Cartn_z": f"{z:.3f}",
                "pdbx_PDB_model_num": "1", "id": str(atom_id),
            }
            if extra_column:
                vals[extra_column] = "?"
            return " ".join(vals[c] for c in cols)

        lines.append(row("ATOM", "N", "N", "SER", "A", 1, 1, 0.0, 0.0, 0.0, 1))
        lines.append(row("ATOM", "C", "CA", "SER", "A", 1, 1, 1.5, 0.0, 0.0, 2))
        lines.append(row("HETATM", "S", "S1", "ITN", "B", 1, 1, 5.0, 5.0, 5.0, 3))

        path.write_text("\n".join(lines) + "\n")

    def test_missing_occupancy_parses(self, tmp_path):
        cif = tmp_path / "test.cif"
        self._write_cif(cif, include_occupancy=False)
        s = pdb_utils.load_structure(cif, "test")
        chains = {c.id for c in s[0]}
        assert chains == {"A", "B"}

    def test_missing_occupancy_preserves_ligand(self, tmp_path):
        """The specific thing that must survive — same check that
        mattered when validating the real file."""
        cif = tmp_path / "test.cif"
        self._write_cif(cif, include_occupancy=False)
        s = pdb_utils.load_structure(cif, "test")
        chain_b = next(c for c in s[0] if c.id == "B")
        resnames = {r.get_resname() for r in chain_b}
        assert resnames == {"ITN"}

    def test_present_occupancy_uses_normal_path(self, tmp_path):
        """When occupancy IS present (Boltz's CIFs), behaviour is
        unchanged — this fix must not alter the already-working path."""
        cif = tmp_path / "test.cif"
        self._write_cif(cif, include_occupancy=True)
        s = pdb_utils.load_structure(cif, "test")
        chains = {c.id for c in s[0]}
        assert chains == {"A", "B"}

    def test_unknown_missing_column_raises_rather_than_guessing(self, tmp_path):
        """A column this code has no considered default for must fail
        loudly, not silently synthesise a value that could be wrong."""
        cif = tmp_path / "test.cif"
        # Omit occupancy (has a default) AND reference a fabricated
        # required column with no default by simulating its absence:
        # write a normal file, then verify the "no known default" path
        # via a monkeypatched defaults table so the test doesn't depend
        # on inventing a real but-omitted mmCIF column.
        self._write_cif(cif, include_occupancy=False)
        original_defaults = dict(pdb_utils._OPTIONAL_ATOM_SITE_DEFAULTS)
        try:
            pdb_utils._OPTIONAL_ATOM_SITE_DEFAULTS.clear()
            with pytest.raises(KeyError, match="no known safe default"):
                pdb_utils.load_structure(cif, "test")
        finally:
            pdb_utils._OPTIONAL_ATOM_SITE_DEFAULTS.update(original_defaults)

    def test_non_atom_site_keyerror_still_raises(self, tmp_path, monkeypatch):
        """Only _atom_site.* KeyErrors get the tolerant-parse fallback —
        anything else must propagate normally rather than being masked."""
        cif = tmp_path / "test.cif"
        self._write_cif(cif, include_occupancy=True)

        from Bio.PDB import MMCIFParser
        def broken_get_structure(self, name, filename):
            raise KeyError("_totally_unrelated_field")
        monkeypatch.setattr(MMCIFParser, "get_structure", broken_get_structure)

        with pytest.raises(KeyError, match="_totally_unrelated_field"):
            pdb_utils.load_structure(cif, "test")


class TestLegacyKeyNormalization:
    """The `boltz:` config block was renamed `prediction:` (it drives input
    construction for every predictor, not just Boltz), and metric source
    `boltz_json` became `confidence_json`. Old configs still load — they
    are renamed once, at the config boundary."""

    def test_legacy_boltz_block_is_read_as_prediction(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["boltz"] = raw.pop("prediction")
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert "prediction" in config.raw
        assert "boltz" not in config.raw
        assert config.raw["prediction"]["chains_to_predict"] == ["A"]

    def test_legacy_boltz_json_source_is_normalized(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["metrics"] = [{"name": "iptm", "source": "boltz_json", "key": "iptm"}]
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert config.raw["metrics"][0]["source"] == "confidence_json"

    def test_deprecation_note_goes_to_stderr_not_stdout(self, tmp_path, capsys):
        """phase.py's campaign-root and current-generation promise stdout
        carries ONLY their value, and submit_campaign.sh/gen_job.sh capture
        it — a note on stdout would corrupt that capture."""
        raw = _minimal_campaign_config("slurm")
        raw["boltz"] = raw.pop("prediction")
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        load_config(cfg_path)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "deprecated" in captured.err

    def test_new_prediction_block_produces_no_note(self, tmp_path, capsys):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        load_config(cfg_path)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_prediction_block_wins_if_both_present(self, tmp_path):
        raw = _minimal_campaign_config("slurm")
        raw["boltz"] = {"chains_to_predict": ["Z"]}   # stale leftover
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, raw)
        config = load_config(cfg_path)
        assert config.raw["prediction"]["chains_to_predict"] == ["A"]


class TestPredictPrepCollect:
    def _manifest_gen_dir(self, tmp_path):
        gen_dir = tmp_path / "gen00"
        gen_dir.mkdir(parents=True)
        mpnn_pdb = gen_dir / "design_0000.pdb"
        _make_pdb(mpnn_pdb, {"A": "AAAA"})
        manifest_path = gen_dir / "design_manifest.csv"
        with open(manifest_path, "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["design_id", "mpnn_pdb", "mpnn_fasta", "parent_design_id"]
            )
            w.writeheader()
            w.writerow({
                "design_id": "design_0000", "mpnn_pdb": str(mpnn_pdb),
                "mpnn_fasta": "", "parent_design_id": "",
            })
        return gen_dir

    def _config(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        _write_yaml(cfg_path, _minimal_campaign_config("slurm"))
        return load_config(cfg_path)

    def test_prep_builds_yaml_and_script(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)
        result = predict.prep(gen_dir, config)
        assert result.skipped is False
        assert (gen_dir / "predict_inputs" / "design_0000.yaml").exists()
        assert result.cmds_script.exists()
        assert result.cmds_script.stat().st_mode & 0o111

    def test_prep_skips_when_predictions_exist(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)
        pred_dir = gen_dir / "predict_outputs" / "boltz_results_x" / "predictions" / "design_0000"
        pred_dir.mkdir(parents=True)

        result = predict.prep(gen_dir, config)
        assert result.skipped is True
        assert "[skip]" in result.cmds_script.read_text()
        assert not (gen_dir / "predict_inputs").exists()

    def test_collect_raises_when_prediction_missing(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)
        with pytest.raises(RuntimeError, match="missing"):
            predict.collect(gen_dir, config)

    def test_collect_passes_when_prediction_present(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)
        pred_dir = gen_dir / "predict_outputs" / "boltz_results_x" / "predictions" / "design_0000"
        pred_dir.mkdir(parents=True)
        predict.collect(gen_dir, config)  # must not raise

    def test_run_lambda_path_verifies_after_execute(self, tmp_path):
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)

        def fake_subprocess_run(cmd, check):
            pred_dir = (
                gen_dir / "predict_outputs" / "boltz_results_x"
                / "predictions" / "design_0000"
            )
            pred_dir.mkdir(parents=True, exist_ok=True)

        with patch("pipeline.predict.subprocess.run", side_effect=fake_subprocess_run) as mock_run:
            predict.run(gen_dir, config, dry_run=False)  # must not raise
        assert mock_run.call_count == 1

    def test_run_lambda_path_raises_if_subprocess_silently_incomplete(self, tmp_path):
        """New rigor from the refactor: run() now verifies completeness
        after executing, rather than trusting a zero exit code alone."""
        gen_dir = self._manifest_gen_dir(tmp_path)
        config = self._config(tmp_path)

        with patch("pipeline.predict.subprocess.run") as mock_run:  # no side effect: writes nothing
            with pytest.raises(RuntimeError, match="missing"):
                predict.run(gen_dir, config, dry_run=False)
        assert mock_run.call_count == 1


# --------------------------------------------------------------------------- #
# phase.py — shell-driver utility subcommands                                 #
# --------------------------------------------------------------------------- #

class TestPhaseUtilities:
    def _init_campaign(self, tmp_path, max_generations=2, generation=0):
        campaign_dir = tmp_path / "campaign"
        campaign_dir.mkdir()
        cfg_raw = _minimal_campaign_config("slurm")
        cfg_raw["campaign"]["max_generations"] = max_generations
        _write_yaml(campaign_dir / "config.yaml", cfg_raw)
        write_state(campaign_dir, {
            "schema_version": 2, "generation": generation,
            "parent_generation": None, "seed_pdbs": [], "resolved_atoms": {},
            "winners_global": [], "history": [],
        })
        return campaign_dir

    def test_current_generation_prints_int_only(self, tmp_path, capsys):
        campaign_dir = self._init_campaign(tmp_path, generation=3)
        phase.main(["current-generation", str(campaign_dir)])
        assert capsys.readouterr().out.strip() == "3"

    def test_campaign_root_resolves(self, tmp_path, capsys):
        campaign_dir = self._init_campaign(tmp_path)
        phase.main(["campaign-root", str(campaign_dir / "config.yaml")])
        out = capsys.readouterr().out.strip()
        assert Path(out) == campaign_dir.resolve()

    def test_should_continue_exits_0_when_below_max(self, tmp_path):
        campaign_dir = self._init_campaign(tmp_path, max_generations=5, generation=2)
        with pytest.raises(SystemExit) as exc:
            phase.main(["should-continue", str(campaign_dir)])
        assert exc.value.code == 0

    def test_should_continue_exits_3_when_at_max(self, tmp_path):
        campaign_dir = self._init_campaign(tmp_path, max_generations=3, generation=3)
        with pytest.raises(SystemExit) as exc:
            phase.main(["should-continue", str(campaign_dir)])
        assert exc.value.code == 3

    def test_unknown_subcommand_errors(self, tmp_path):
        with pytest.raises(SystemExit):
            phase.main(["not-a-real-subcommand", str(tmp_path)])


# --------------------------------------------------------------------------- #
# Backend guards — run_campaign.py and orchestrate.py are Lambda-only         #
# --------------------------------------------------------------------------- #

class TestBackendGuards:
    def _slurm_campaign(self, tmp_path, max_generations=2):
        """A minimal on-disk campaign (config + state) with backend: slurm."""
        campaign_dir = tmp_path / "campaign"
        seed_rel = _stage_gen0_seed(campaign_dir)

        cfg_raw = _minimal_campaign_config("slurm")
        cfg_raw["campaign"]["max_generations"] = max_generations
        _write_yaml(campaign_dir / "config.yaml", cfg_raw)

        write_state(campaign_dir, {
            "schema_version": 2, "generation": 0, "parent_generation": None,
            "seed_pdbs": [seed_rel], "resolved_atoms": {},
            "winners_global": [], "history": [],
        })
        return campaign_dir

    def test_run_campaign_refuses_slurm_backend(self, tmp_path):
        campaign_dir = self._slurm_campaign(tmp_path)
        with pytest.raises(RuntimeError, match="slurm"):
            run_campaign.run_campaign(campaign_dir)

    def test_run_campaign_still_works_for_lambda_backend_config(self, tmp_path):
        """Confirms the guard checks the backend value, not just that a
        runtime block exists — a lambda config must sail past it and only
        then hit the ordinary "no seeds staged yet" style failure further
        in, not the backend RuntimeError."""
        campaign_dir = tmp_path / "campaign"
        seed_rel = _stage_gen0_seed(campaign_dir)
        cfg_raw = _minimal_campaign_config("local")
        cfg_raw["campaign"]["max_generations"] = 0  # loop exits immediately
        _write_yaml(campaign_dir / "config.yaml", cfg_raw)
        write_state(campaign_dir, {
            "schema_version": 2, "generation": 0, "parent_generation": None,
            "seed_pdbs": [seed_rel], "resolved_atoms": {},
            "winners_global": [], "history": [],
        })
        # max_generations: 0 means the loop body never runs; this should
        # complete cleanly rather than raising the backend guard.
        run_campaign.run_campaign(campaign_dir)
        assert (campaign_dir / "COMPLETE.tar.gz").exists()

    def test_orchestrate_submit_refuses_slurm_backend(self, tmp_path):
        campaign_dir = self._slurm_campaign(tmp_path)
        config_path = campaign_dir / "config.yaml"
        with pytest.raises(SystemExit, match="submit_campaign.sh"):
            orchestrate.main(["init", str(config_path), "--submit"])

    def test_orchestrate_init_without_submit_works_for_slurm(self, tmp_path):
        """init alone (no --submit) is backend-agnostic — only the
        in-process --submit launcher is Lambda-only."""
        raw = _minimal_campaign_config("slurm")
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "templates").mkdir()
        _make_pdb(src_dir / "templates" / "starting.pdb", {"A": "AAAA"})
        config_path = src_dir / "config.yaml"
        _write_yaml(config_path, raw)  # no campaign.root -> root = config's dir

        orchestrate.main(["init", str(config_path)])  # must not raise
        assert (src_dir / "state.json").exists()


# --------------------------------------------------------------------------- #
# Real subprocess boundary — the exact shape gen_job.sh runs                  #
# --------------------------------------------------------------------------- #

class TestSubprocessBoundary:
    """Everything above calls phase.main() in-process, which exercises the
    logic but not process isolation itself. gen_job.sh invokes each
    subcommand as a genuinely separate `python -m pipeline.phase ...`
    process, so state.json and the campaign directory are the only channel
    between steps — no in-memory state survives between them. This test
    runs prep-design and post-design that way, with a stub standing in for
    the containerised LASErMPNN call (the same role gen_job.sh's real
    `bash _cmds/mpnn.sh` line plays), to catch anything an
    in-process call would paper over: stale relative paths, a fixture
    accidentally depending on interpreter state, etc.
    """

    def test_prep_design_then_post_design_across_real_processes(self, tmp_path):
        import subprocess
        import sys

        campaign_dir = tmp_path / "campaign"
        (campaign_dir / "templates").mkdir(parents=True)
        _make_pdb(campaign_dir / "templates" / "starting.pdb", {"A": "AAAA"})

        cfg_raw = _minimal_campaign_config("slurm")
        cfg_raw["campaign"]["designs_per_generation"] = 2
        config_path = campaign_dir / "config.yaml"
        _write_yaml(config_path, cfg_raw)

        # Real init, exactly as submit_campaign.sh runs it — this is what
        # actually establishes state.json and stages the seed_*.pdb-named
        # gen-0 seed that design.prep() requires.
        orchestrate.main(["init", str(config_path)])
        assert (campaign_dir / "state.json").exists()

        def run_phase(*args):
            result = subprocess.run(
                [sys.executable, "-m", "pipeline.phase", *args],
                capture_output=True, text=True,
            )
            assert result.returncode == 0, (
                f"pipeline.phase {' '.join(args)} failed:\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )
            return result

        run_phase("prep-design", str(campaign_dir))

        gen_dir = campaign_dir / "gen00"
        seeds = list((gen_dir / "seeds").glob("*.pdb"))
        assert len(seeds) == 1
        stem = seeds[0].stem
        assert (gen_dir / "mpnn_inputs" / f"{stem}.pdb").exists()
        assert (gen_dir / "_cmds" / "mpnn.sh").exists()

        # Stand-in for the containerised LASErMPNN step gen_job.sh runs
        # between prep-design and post-design.
        out_dir = gen_dir / "mpnn_outputs" / stem
        out_dir.mkdir(parents=True)
        for i in range(2):
            (out_dir / f"design_{i}.pdb").write_text("ATOM\nEND\n")

        run_phase("post-design", str(campaign_dir))

        manifest_path = gen_dir / "design_manifest.csv"
        assert manifest_path.exists()
        rows = list(csv.DictReader(open(manifest_path)))
        assert len(rows) == 2

        # A third, independent process reads back the same state cleanly —
        # confirms nothing was left implicit in the first two processes'
        # memory.
        gen_result = subprocess.run(
            [sys.executable, "-m", "pipeline.phase", "current-generation", str(campaign_dir)],
            capture_output=True, text=True,
        )
        assert gen_result.returncode == 0
        assert gen_result.stdout.strip() == "0"  # score-advance hasn't run yet


# --------------------------------------------------------------------------- #
# phase.py score-advance — end-to-end wiring                                  #
# --------------------------------------------------------------------------- #

class TestScoreAdvanceIntegration:
    """Exercises _load() -> score.run() -> advance_after_score() against a
    real campaign_dir on disk: state.json, config.yaml, gen_dir layout, and
    the next generation's seeds/ directory it produces. score.run() itself
    is mocked (it is unchanged by this refactor and is exercised by its own
    tests elsewhere); what's under test here is that phase.py's score-advance
    subcommand wires everything around it correctly — the same wiring that
    run_one_generation() uses for the Lambda backend, via the same shared
    advance_after_score() function.
    """

    def test_score_advance_advances_state_and_writes_next_seeds(self, tmp_path):
        campaign_dir = tmp_path / "campaign"
        seed_rel = _stage_gen0_seed(campaign_dir)

        cfg_raw = _minimal_campaign_config("slurm")
        cfg_raw["campaign"]["max_generations"] = 5
        _write_yaml(campaign_dir / "config.yaml", cfg_raw)

        write_state(campaign_dir, {
            "schema_version": 2, "generation": 0, "parent_generation": None,
            "seed_pdbs": [seed_rel], "resolved_atoms": {},
            "winners_global": [], "history": [],
        })

        gen_dir = campaign_dir / "gen00"
        aligned_dir = gen_dir / "aligned"
        aligned_dir.mkdir(parents=True)
        winner_pdb = aligned_dir / "design_0000.pdb"
        _make_pdb(winner_pdb, {"A": "AAAA"})

        # metrics.csv as score.run() would leave it: this is what
        # advance_after_score() -> _build_global_winner_records() reads.
        metrics_path = gen_dir / "metrics.csv"
        with open(metrics_path, "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["design_id", "passed_filter", "aligned_pdb", "iptm"]
            )
            w.writeheader()
            w.writerow({
                "design_id": "design_0000", "passed_filter": True,
                "aligned_pdb": str(winner_pdb), "iptm": 0.85,
            })

        with patch("pipeline.phase.score.run", return_value=(["design_0000"], None)) as mock_score:
            phase.main(["score-advance", str(campaign_dir)])

        assert mock_score.call_count == 1
        _, kwargs = mock_score.call_args
        assert kwargs["generation"] == 0

        state = read_state(campaign_dir)
        assert state["generation"] == 1
        assert len(state["winners_global"]) == 1
        assert state["winners_global"][0]["design_id"] == "design_0000"

        assert len(state["seed_pdbs"]) == 1
        next_seed = campaign_dir / state["seed_pdbs"][0]
        assert next_seed.exists()
        assert next_seed.parent == campaign_dir / "gen01" / "seeds"

    def test_score_advance_falls_back_when_nothing_passes(self, tmp_path):
        campaign_dir = tmp_path / "campaign"
        seed_rel = _stage_gen0_seed(campaign_dir)

        cfg_raw = _minimal_campaign_config("slurm")
        _write_yaml(campaign_dir / "config.yaml", cfg_raw)

        write_state(campaign_dir, {
            "schema_version": 2, "generation": 0, "parent_generation": None,
            "seed_pdbs": [seed_rel], "resolved_atoms": {},
            "winners_global": [], "history": [],
        })

        gen_dir = campaign_dir / "gen00"
        metrics_path = gen_dir / "metrics.csv"
        with open(metrics_path, "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["design_id", "passed_filter", "aligned_pdb", "iptm"]
            )
            w.writeheader()
            w.writerow({
                "design_id": "design_0000", "passed_filter": False,
                "aligned_pdb": "", "iptm": 0.1,
            })

        with patch("pipeline.phase.score.run", return_value=([], None)):
            phase.main(["score-advance", str(campaign_dir)])

        state = read_state(campaign_dir)
        assert state["generation"] == 1
        assert state["winners_global"] == []
        assert state["history"][-1].get("fallback") is True
        # Fallback carries the ORIGINAL seed forward, not a copy of a
        # winner — and it stays seed_*-named, same as every seed_pdbs entry
        # in a real campaign from generation 0 onward.
        next_seed = campaign_dir / state["seed_pdbs"][0]
        assert next_seed.exists()
        assert next_seed.name == "seed_0_gen00_starting.pdb"


class TestSubmitCampaignFieldParsing:
    """submit_campaign.sh reads 10 runtime values out of a Python one-liner's
    stdout. Regression coverage for a real production bug: an IFS=$'\\t'
    read -r ... splitter silently drops an empty field (e.g. no account: set,
    which is the default in every example config) because bash always treats
    tab as IFS-whitespace and collapses runs of it — shifting every field
    after the empty one left by one slot. The fix reads one field per line
    via mapfile, which does not collapse empty lines. These tests run the
    actual shipped script's field-reading block (extracted between its
    literal anchor lines, not a copy) against a stubbed field producer, so a
    regression back to the collapsing pattern fails here rather than in a
    real sbatch submission."""

    SCRIPT_PATH = Path(__file__).resolve().parents[1] / "slurm" / "submit_campaign.sh"
    _START_ANCHOR = "mapfile -t _CFG_FIELDS < <("
    _END_ANCHOR = 'CFG_BOLTZ_SIF="${_CFG_FIELDS[9]}"'

    FIELD_NAMES = [
        "CFG_PARTITION", "CFG_GRES", "CFG_CPUS", "CFG_MEM", "CFG_TIME",
        "CFG_ACCOUNT", "CFG_PREDICTOR", "CFG_MPNN_SIF", "CFG_ESMFOLD2_SIF",
        "CFG_BOLTZ_SIF",
    ]

    def _extract_field_reading_block(self) -> str:
        text = self.SCRIPT_PATH.read_text()
        start = text.index(self._START_ANCHOR)
        end = text.index(self._END_ANCHOR) + len(self._END_ANCHOR)
        return text[start:end]

    def _run(self, tmp_path, fields):
        """fields: the 10 runtime values in order. Stubs out the
        `apptainer exec ... python -c '...'` pipeline with a fake that
        prints the given fields one per line, exactly like the real
        one-liner does, then sources the script's actual field-reading
        block and dumps the resulting CFG_* variables."""
        import subprocess

        assert len(fields) == len(self.FIELD_NAMES)
        block = self._extract_field_reading_block()
        fields_file = tmp_path / "fields.txt"
        fields_file.write_text("\n".join(fields) + "\n")

        dumps = "\n".join(
            f"printf '{name}=%s\\n' \"${name}\"" for name in self.FIELD_NAMES
        )
        script = f"""
set -euo pipefail
die() {{ echo "DIE: $*" >&2; exit 1; }}
BINDS=()
PIPE_SIF="/fake/designpipe.sif"
CAMPAIGN="/fake/campaign"
apptainer() {{
    # stub for: apptainer exec "${{BINDS[@]}}" "$PIPE_SIF" python -c '...' "$CAMPAIGN/config.yaml"
    cat "{fields_file}"
}}
{block}
{dumps}
"""
        result = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0, result.stderr
        out = dict(line.split("=", 1) for line in result.stdout.strip().splitlines())
        return out

    def test_extraction_anchors_still_present(self):
        """Guards the test itself: if these anchors ever drift out of the
        real script, fail loudly here instead of silently testing nothing."""
        text = self.SCRIPT_PATH.read_text()
        assert self._START_ANCHOR in text
        assert self._END_ANCHOR in text

    def test_no_account_esmfold2_predictor(self, tmp_path):
        """The shape that first exposed the bug: esmfold2 predictor, no
        account set, so the account field arrives empty."""
        out = self._run(tmp_path, [
            "gpu", "gpu:nvidia_l40s:1", "8", "96G", "0:59:00",
            "", "esmfold2", "/containers/mpnn.sif",
            "/containers/esmfold2.sif", "",
        ])
        assert out["CFG_ACCOUNT"] == ""
        assert out["CFG_PREDICTOR"] == "esmfold2"
        assert out["CFG_ESMFOLD2_SIF"] == "/containers/esmfold2.sif"

    def test_no_account_default_boltz_predictor(self, tmp_path):
        """The common case: default boltz predictor, no account, no
        esmfold2 image. Previously this silently produced CFG_ACCOUNT=boltz
        (a bogus --account=boltz on sbatch) and an empty CFG_PREDICTOR."""
        out = self._run(tmp_path, [
            "gpu", "gpu:1", "8", "96G", "12:00:00", "", "boltz",
            "/containers/mpnn.sif", "", "",
        ])
        assert out["CFG_ACCOUNT"] == ""
        assert out["CFG_PREDICTOR"] == "boltz"
        assert out["CFG_ESMFOLD2_SIF"] == ""
        assert out["CFG_MPNN_SIF"] == "/containers/mpnn.sif"

    def test_trailing_empty_fields_preserved(self, tmp_path):
        """The last two fields are both optional and both commonly empty.
        A trailing empty line is exactly what a naive splitter drops, so
        assert the array length survives intact."""
        out = self._run(tmp_path, [
            "gpu", "gpu:1", "8", "96G", "12:00:00", "", "boltz",
            "/containers/mpnn.sif", "", "",
        ])
        assert out["CFG_ESMFOLD2_SIF"] == ""
        assert out["CFG_BOLTZ_SIF"] == ""

    def test_all_fields_populated(self, tmp_path):
        out = self._run(tmp_path, [
            "gpu", "gpu:nvidia_h100_nvl:1", "16", "128G", "24:00:00",
            "mylab_gpu", "esmfold2", "/containers/mpnn.sif",
            "/containers/esmfold2.sif", "/containers/boltz.sif",
        ])
        assert out == {
            "CFG_PARTITION": "gpu",
            "CFG_GRES": "gpu:nvidia_h100_nvl:1",
            "CFG_CPUS": "16",
            "CFG_MEM": "128G",
            "CFG_TIME": "24:00:00",
            "CFG_ACCOUNT": "mylab_gpu",
            "CFG_PREDICTOR": "esmfold2",
            "CFG_MPNN_SIF": "/containers/mpnn.sif",
            "CFG_ESMFOLD2_SIF": "/containers/esmfold2.sif",
            "CFG_BOLTZ_SIF": "/containers/boltz.sif",
        }
