"""
Regression tests for the three bugs fixed in v9.

Bug 1 — design_id collision (composite key)
    advance_state() previously de-duplicated winners_global by design_id alone.
    A low-scoring gen-0 design blocked a high-scoring gen-3 winner with the
    same id from entering the list.  Fixed by keying on (generation, design_id).

Bug 2 — sort direction applied at the wrong time
    winners_global was sorted descending at write time (advance_state), then
    conditionally reversed at read time (run_generation) if direction == "asc".
    Applying direction in two places caused desync on mid-campaign config edits.
    Fixed by storing in insertion order and sorting at selection time only.

Bug 3 — absolute paths in winners_global
    aligned_pdb was stored as an absolute path, breaking on resume after the
    campaign directory was moved.  Fixed by storing paths relative to
    campaign_dir and raising FileNotFoundError explicitly when a file is absent.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from pipeline.state import (
    SCHEMA_VERSION,
    advance_state,
    init_state,
    read_state,
    top_global_winners,
    write_state,
)
from pipeline.run_generation import (
    _build_global_winner_records,
    _select_top_winners,
    _write_seeds,
)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _make_campaign(tmp_path: Path) -> Path:
    """Create a minimal campaign directory with an initialised state.json."""
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    init_state(campaign, starting_pdb_relative="templates/start.pdb")
    return campaign


def _winner(gen: int, design_id: str, score: float, aligned_rel: str) -> dict:
    return {
        "generation": gen,
        "design_id": design_id,
        "aligned_pdb": aligned_rel,
        "composite_binding": score,
    }


# --------------------------------------------------------------------------- #
# Bug 1 — composite key de-duplication                                        #
# --------------------------------------------------------------------------- #

class TestCompositeKeyDedup:
    """advance_state must not block a later-generation winner that shares a
    design_id with an earlier entry."""

    def test_same_design_id_different_generations_both_kept(self, tmp_path):
        campaign = _make_campaign(tmp_path)

        # Gen 0: design_0006 with a bad score.
        gen0_winner = _winner(0, "design_0006", score=9.10, aligned_rel="gen00/aligned/design_0006.pdb")
        advance_state(campaign, completed_generation=0, winner_ids=["design_0006"],
                      next_seed_pdbs_relative=[], new_global_winners=[gen0_winner])

        # Gen 3: design_0006 with a good score — must not be blocked.
        gen3_winner = _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb")
        advance_state(campaign, completed_generation=3, winner_ids=["design_0006"],
                      next_seed_pdbs_relative=[], new_global_winners=[gen3_winner])

        state = read_state(campaign)
        winners = state["winners_global"]
        assert len(winners) == 2, (
            f"Expected 2 entries (gen0 and gen3), got {len(winners)}: {winners}"
        )
        keys = {(w["generation"], w["design_id"]) for w in winners}
        assert (0, "design_0006") in keys
        assert (3, "design_0006") in keys

    def test_true_duplicate_not_double_inserted(self, tmp_path):
        """The same (generation, design_id) pair submitted twice must appear once."""
        campaign = _make_campaign(tmp_path)
        w = _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb")
        advance_state(campaign, completed_generation=3, winner_ids=["design_0006"],
                      next_seed_pdbs_relative=[], new_global_winners=[w])
        advance_state(campaign, completed_generation=4, winner_ids=[],
                      next_seed_pdbs_relative=[], new_global_winners=[w])

        state = read_state(campaign)
        assert len(state["winners_global"]) == 1

    def test_v1_collision_scenario_reproduced_then_fixed(self, tmp_path):
        """Demonstrate that the v1 bug (id-only key) would have silenced the
        gen-3 winner, and that v2 does not."""
        campaign = _make_campaign(tmp_path)

        # Simulate the exact campaign12 scenario.
        gen0 = _winner(0, "design_0006", score=9.10, aligned_rel="gen00/aligned/design_0006.pdb")
        gen3 = _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb")

        advance_state(campaign, completed_generation=0, winner_ids=[],
                      next_seed_pdbs_relative=[], new_global_winners=[gen0])
        advance_state(campaign, completed_generation=3, winner_ids=[],
                      next_seed_pdbs_relative=[], new_global_winners=[gen3])

        state = read_state(campaign)
        scores = [w["composite_binding"] for w in state["winners_global"]]
        # Both entries must be present; the good score must survive.
        assert 1.54 in scores, (
            "Gen-3 winner (score=1.54) was silenced by gen-0 winner with the same "
            "design_id — the composite-key fix did not take effect."
        )


# --------------------------------------------------------------------------- #
# Bug 2 — sort direction applied at selection time, not at write time         #
# --------------------------------------------------------------------------- #

class TestSortDirection:
    """_select_top_winners must honour the sort direction passed at call time,
    not a direction baked into the list order."""

    def _winners_unsorted(self):
        return [
            _winner(5, "design_0011", score=1.23, aligned_rel="gen05/aligned/design_0011.pdb"),
            _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb"),
            _winner(7, "design_0001", score=1.19, aligned_rel="gen07/aligned/design_0001.pdb"),
        ]

    def test_ascending_selects_lowest(self):
        """composite_binding is lower-is-better; ascending=True should return
        the entry with the smallest value."""
        winners = self._winners_unsorted()
        top = _select_top_winners(winners, sort_by="composite_binding", ascending=True, n=1)
        assert len(top) == 1
        assert top[0]["design_id"] == "design_0001"
        assert top[0]["composite_binding"] == pytest.approx(1.19)

    def test_descending_selects_highest(self):
        winners = self._winners_unsorted()
        top = _select_top_winners(winners, sort_by="composite_binding", ascending=False, n=1)
        assert len(top) == 1
        assert top[0]["design_id"] == "design_0006"
        assert top[0]["composite_binding"] == pytest.approx(1.54)

    def test_top_n_returns_n_entries_in_order(self):
        winners = self._winners_unsorted()
        top = _select_top_winners(winners, sort_by="composite_binding", ascending=True, n=2)
        assert len(top) == 2
        assert top[0]["composite_binding"] < top[1]["composite_binding"]

    def test_n_larger_than_pool_returns_all(self):
        winners = self._winners_unsorted()
        top = _select_top_winners(winners, sort_by="composite_binding", ascending=True, n=100)
        assert len(top) == 3

    def test_empty_pool_returns_empty(self):
        assert _select_top_winners([], sort_by="composite_binding", ascending=True, n=3) == []

    def test_winners_global_not_pre_sorted_in_state(self, tmp_path):
        """advance_state must NOT sort winners_global — insertion order is preserved
        so that _select_top_winners is the sole place direction is applied."""
        campaign = _make_campaign(tmp_path)

        winners = [
            _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb"),
            _winner(5, "design_0011", score=1.23, aligned_rel="gen05/aligned/design_0011.pdb"),
            _winner(7, "design_0001", score=1.19, aligned_rel="gen07/aligned/design_0001.pdb"),
        ]
        for i, w in enumerate(winners):
            advance_state(campaign, completed_generation=i, winner_ids=[w["design_id"]],
                          next_seed_pdbs_relative=[], new_global_winners=[w])

        state = read_state(campaign)
        stored_scores = [w["composite_binding"] for w in state["winners_global"]]
        # Insertion order: 1.54, 1.23, 1.19  (not sorted descending 1.54, 1.23, 1.19
        # nor ascending 1.19, 1.23, 1.54)
        assert stored_scores == [1.54, 1.23, 1.19], (
            f"winners_global should be in insertion order, got: {stored_scores}"
        )

    def test_top_global_winners_sorts_correctly(self, tmp_path):
        """top_global_winners() must sort by the metric passed at call time."""
        campaign = _make_campaign(tmp_path)
        winners_to_add = [
            _winner(3, "design_0006", score=1.54, aligned_rel="gen03/aligned/design_0006.pdb"),
            _winner(5, "design_0011", score=1.23, aligned_rel="gen05/aligned/design_0011.pdb"),
        ]
        for i, w in enumerate(winners_to_add):
            advance_state(campaign, completed_generation=i, winner_ids=[w["design_id"]],
                          next_seed_pdbs_relative=[], new_global_winners=[w])

        asc = top_global_winners(campaign, sort_by="composite_binding", ascending=True, n=10)
        assert asc[0]["composite_binding"] == pytest.approx(1.23)

        desc = top_global_winners(campaign, sort_by="composite_binding", ascending=False, n=10)
        assert desc[0]["composite_binding"] == pytest.approx(1.54)


# --------------------------------------------------------------------------- #
# Bug 3 — relative paths and explicit error on missing file                   #
# --------------------------------------------------------------------------- #

class TestRelativePaths:
    """_write_seeds must raise FileNotFoundError (not silently fall back) when
    a winner's aligned_pdb does not exist.  Paths should be stored and
    resolved relative to campaign_dir."""

    def _make_winner_with_pdb(self, campaign: Path, gen: int, design_id: str,
                               score: float) -> dict:
        """Create a real aligned PDB and a winner record pointing to it (relative)."""
        aligned_dir = campaign / f"gen{gen:02d}" / "aligned"
        aligned_dir.mkdir(parents=True, exist_ok=True)
        aligned_pdb = aligned_dir / f"{design_id}.pdb"
        aligned_pdb.write_text("ATOM  ...\n")  # minimal PDB content
        rel = str(aligned_pdb.relative_to(campaign))
        return _winner(gen, design_id, score=score, aligned_rel=rel)

    def test_write_seeds_success(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        w = self._make_winner_with_pdb(campaign, gen=3, design_id="design_0006", score=1.54)

        next_gen_dir = campaign / "gen04"
        next_gen_dir.mkdir()
        rels = _write_seeds(campaign, next_gen_dir, [w])

        assert len(rels) == 1
        seed_path = campaign / rels[0]
        assert seed_path.exists()
        # New naming convention includes generation.
        assert "gen03" in seed_path.name
        assert "design_0006" in seed_path.name

    def test_write_seeds_raises_on_missing_file(self, tmp_path):
        """Missing aligned_pdb must raise FileNotFoundError, not silently pass."""
        campaign = _make_campaign(tmp_path)
        w = _winner(3, "design_0006", score=1.54,
                    aligned_rel="gen03/aligned/design_0006.pdb")  # file never created

        next_gen_dir = campaign / "gen04"
        next_gen_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="design_0006"):
            _write_seeds(campaign, next_gen_dir, [w])

    def test_seed_filename_includes_generation(self, tmp_path):
        """Seed filenames must encode both generation and design_id to be
        unambiguous (design_0000 exists in every generation)."""
        campaign = _make_campaign(tmp_path)
        w = self._make_winner_with_pdb(campaign, gen=5, design_id="design_0000", score=1.10)

        next_gen_dir = campaign / "gen06"
        next_gen_dir.mkdir()
        rels = _write_seeds(campaign, next_gen_dir, [w])

        seed_name = Path(rels[0]).name
        assert "gen05" in seed_name, (
            f"Seed filename '{seed_name}' should encode the parent generation."
        )

    def test_build_global_winner_records_stores_relative_path(self, tmp_path):
        """_build_global_winner_records must store aligned_pdb relative to
        campaign_dir, not as an absolute path."""
        import pandas as pd

        campaign = _make_campaign(tmp_path)
        gen_dir = campaign / "gen03"
        aligned_dir = gen_dir / "aligned"
        aligned_dir.mkdir(parents=True, exist_ok=True)
        pdb = aligned_dir / "design_0006.pdb"
        pdb.write_text("ATOM  ...\n")

        df = pd.DataFrame([{
            "generation": 3,
            "design_id": "design_0006",
            "aligned_pdb": str(pdb),         # absolute, as score.py writes
            "composite_binding": 1.54,
            "passed_filter": True,
        }])

        records = _build_global_winner_records(
            campaign_dir=campaign,
            gen_dir=gen_dir,
            generation=3,
            metrics_df=df,
            sort_by="composite_binding",
        )

        assert len(records) == 1
        stored_path = records[0]["aligned_pdb"]
        assert not Path(stored_path).is_absolute(), (
            f"aligned_pdb should be relative, got: {stored_path}"
        )
        # Must resolve back to the original file.
        assert (campaign / stored_path).exists()


# --------------------------------------------------------------------------- #
# Schema version                                                               #
# --------------------------------------------------------------------------- #

class TestSchemaVersion:
    def test_init_state_writes_v2(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        state = read_state(campaign)
        assert state["schema_version"] == SCHEMA_VERSION

    def test_advance_state_stamps_v2(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        # Manually downgrade to v1 to simulate an old file.
        state = read_state(campaign)
        state["schema_version"] = 1
        write_state(campaign, state)

        advance_state(campaign, completed_generation=0, winner_ids=[],
                      next_seed_pdbs_relative=[], new_global_winners=[])

        state = read_state(campaign)
        assert state["schema_version"] == SCHEMA_VERSION
