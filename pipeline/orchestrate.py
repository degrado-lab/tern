"""Campaign-level CLI.

    orchestrate.py init            <config.yaml>      set up dirs, submit gen 0
    orchestrate.py status          [campaign_dir]     print where we are
    orchestrate.py resume          [campaign_dir]     re-launch the campaign loop
    orchestrate.py rebuild-ledger  [campaign_dir]     re-derive ledger.csv
    orchestrate.py rebuild-winners [campaign_dir]     re-derive winners_global from ledger
    orchestrate.py top-winners     [campaign_dir]     show global top designs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .config import (
    load_config,
    resolve_template_references,
    save_resolved_atoms,
)
from .run_generation import _gen_dir, _seeds_dir
from .state import (
    SCHEMA_VERSION,
    init_state,
    read_state,
    write_state,
    state_path_for,
    top_global_winners,
)


def campaign_dir_for_config(config_path: Path) -> Path:
    """Resolve a config.yaml to its campaign root.

    Public: also used by pipeline/phase.py's 'campaign-root' subcommand,
    which submit_campaign.sh calls right after 'init' to discover where the
    campaign landed on disk (campaign.root in the config, or the config's
    own directory).
    """
    cfg = load_config(config_path)
    root = cfg.raw["campaign"].get("root")
    return Path(root).resolve() if root else config_path.parent.resolve()


def cmd_init(args):
    config_path = Path(args.config).resolve()
    campaign_dir = campaign_dir_for_config(config_path)
    campaign_dir.mkdir(parents=True, exist_ok=True)

    target_config = campaign_dir / "config.yaml"
    if config_path.resolve() != target_config.resolve():
        shutil.copy2(config_path, target_config)
    config = load_config(target_config)

    templates_dir = campaign_dir / "templates"
    templates_dir.mkdir(exist_ok=True)
    starting_src = (config_path.parent / config.starting_pdb).resolve() \
        if not config.starting_pdb.is_absolute() \
        else config.starting_pdb
    if not starting_src.exists():
        starting_src = (campaign_dir / config.starting_pdb).resolve()
    if not starting_src.exists():
        raise FileNotFoundError(
            f"starting_pdb {config.starting_pdb} not found "
            f"(tried relative to config and campaign root)"
        )
    starting_target = templates_dir / starting_src.name
    if not starting_target.exists():
        shutil.copy2(starting_src, starting_target)

    resolve_template_references(config)

    starting_rel = str(starting_target.relative_to(campaign_dir))
    init_state(
        campaign_dir,
        starting_pdb_relative=starting_rel,
        resolved_atoms=config.resolved_atoms,
    )

    # Stage gen00 seeds/ directory (single seed at gen 0).
    gen0 = _gen_dir(campaign_dir, 0)
    gen0.mkdir(exist_ok=True)
    seeds0 = _seeds_dir(gen0)
    seeds0.mkdir(exist_ok=True)
    seed0 = seeds0 / f"seed_0_gen00_{starting_target.stem}.pdb"
    if not seed0.exists():
        shutil.copy2(starting_target, seed0)

    state = read_state(campaign_dir)
    state["seed_pdbs"] = [str(seed0.relative_to(campaign_dir))]
    write_state(campaign_dir, state)

    (campaign_dir / "logs").mkdir(exist_ok=True)

    print(f"campaign initialized at {campaign_dir}")
    print(f"  state.json:   {state_path_for(campaign_dir)}")
    print(f"  starting_pdb: {starting_target.relative_to(campaign_dir)}")
    print(f"  gen0 seed:    {seed0.relative_to(campaign_dir)}")

    if args.submit:
        backend = config.raw.get("runtime", {}).get("backend", "local")
        if backend == "slurm":
            raise SystemExit(
                "runtime.backend is 'slurm'; 'orchestrate.py init --submit' "
                "only supports the local backend's in-process foreground "
                "loop. Initialise without --submit, then launch with "
                "submit_campaign.sh."
            )
        _launch_local_campaign(campaign_dir)
    else:
        print(
            f"To start the campaign:\n"
            f"    nohup python -m pipeline.run_campaign {campaign_dir} "
            f"> {campaign_dir}/logs/campaign.log 2>&1 &\n"
            "or re-run init with --submit."
        )


def _launch_local_campaign(campaign_dir: Path) -> None:
    log_file = campaign_dir / "logs" / "campaign.log"
    cmd = [sys.executable, "-m", "pipeline.run_campaign", str(campaign_dir)]
    print(f"[init] launching: {' '.join(cmd)}  > {log_file}")
    with open(log_file, "a") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"[init] campaign loop started, PID={proc.pid} (log: {log_file})")


def cmd_status(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    state = read_state(campaign_dir)
    config_path = campaign_dir / "config.yaml"

    print(f"campaign: {campaign_dir}")
    print(f"  schema_version: {state.get('schema_version', 1)}")
    print(f"  generation:     {state['generation']}")
    print(f"  seed_pdbs:      {state.get('seed_pdbs', [])}")

    history = state.get("history", [])
    fallback_count = sum(1 for h in history if h.get("fallback"))
    print(f"  history:        {len(history)} generations")
    if fallback_count:
        print(f"  fallback rounds:{fallback_count} (no designs passed filter)")

    # ------------------------------------------------------------------ #
    # Sanity check: compare state's best with ledger's best               #
    # ------------------------------------------------------------------ #
    gw = state.get("winners_global", [])
    ledger = campaign_dir / "ledger.csv"

    if config_path.exists() and ledger.exists() and gw:
        try:
            config = load_config(config_path)
            sort_by = config.raw["select"]["sort_by"]
            ascending = config.raw["select"].get("direction", "desc") == "asc"

            # Best from state
            state_best = sorted(
                gw,
                key=lambda w: float(w.get(sort_by, float("inf") if ascending else float("-inf"))),
                reverse=not ascending,
            )[0]

            # Best from ledger
            df = pd.read_csv(ledger)
            passed = df[df["passed_filter"] == True]
            if not passed.empty and sort_by in passed.columns:
                ledger_best_row = (
                    passed.loc[passed[sort_by].idxmin()]
                    if ascending
                    else passed.loc[passed[sort_by].idxmax()]
                )
                ledger_best_val = float(ledger_best_row[sort_by])
                state_best_val = float(state_best.get(sort_by, float("nan")))

                print(f"\n  best in state  ({sort_by}): {state_best_val:.4f} "
                      f"— gen{state_best['generation']:02d}/{state_best['design_id']}")
                print(f"  best in ledger ({sort_by}): {ledger_best_val:.4f} "
                      f"— gen{int(ledger_best_row['generation']):02d}/{ledger_best_row['design_id']}")

                # Warn if state best is materially worse than ledger best.
                gap = abs(state_best_val - ledger_best_val)
                relative_gap = gap / (abs(ledger_best_val) + 1e-9)
                if relative_gap > 0.01:
                    print(
                        f"\n  *** WARNING: state best ({state_best_val:.4f}) does not match "
                        f"ledger best ({ledger_best_val:.4f}). winners_global may be stale. "
                        f"Run: orchestrate.py rebuild-winners {campaign_dir} ***"
                    )
        except Exception as e:
            print(f"  (sanity check skipped: {e})")

    elif gw:
        best = gw[0]
        meta = {"generation", "design_id", "aligned_pdb", "schema_version"}
        metric_str = ", ".join(
            f"{k}={v:.4f}" for k, v in best.items() if k not in meta
        )
        print(f"  global winners: {len(gw)}")
        print(f"  current best:   {best['design_id']} (gen {best['generation']}) — {metric_str}")

    if ledger.exists():
        df = pd.read_csv(ledger)
        print(f"\n  ledger rows:    {len(df)}")
        if "passed_filter" in df.columns:
            print(f"  passed_filter:  {int(df['passed_filter'].sum())}")

    schema_ver = state.get("schema_version", 1)
    if schema_ver < SCHEMA_VERSION:
        print(
            f"\n  *** WARNING: state.json is schema v{schema_ver} (current: v{SCHEMA_VERSION}). "
            f"Run: orchestrate.py rebuild-winners {campaign_dir} ***"
        )


def cmd_resume(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    _launch_local_campaign(campaign_dir)


def cmd_rebuild_ledger(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    frames = []
    for d in sorted(campaign_dir.glob("gen*")):
        m = d / "metrics.csv"
        if m.exists():
            frames.append(pd.read_csv(m))
    if not frames:
        print("no per-generation metrics.csv found")
        return
    out = pd.concat(frames, ignore_index=True)
    out_path = campaign_dir / "ledger.csv"
    out.to_csv(out_path, index=False)
    print(f"rebuilt {out_path} with {len(out)} rows from {len(frames)} generations")


def cmd_rebuild_winners(args):
    """Rebuild winners_global in state.json from ledger.csv.

    Use this command to:
      - Migrate a v1 state.json (created before the composite-key fix).
      - Recover from a corrupted winners_global (e.g. caused by the v1
        design_id collision bug).
      - Rebuild after moving a campaign directory (fixes stale absolute paths).

    The rebuild reads ledger.csv as ground truth, filters to passed_filter,
    resolves aligned_pdb to a path relative to campaign_dir, and replaces
    winners_global in state.json.  All other state (generation, seed_pdbs,
    history, resolved_atoms) is preserved.
    """
    campaign_dir = Path(args.campaign_dir).resolve()
    ledger_path = campaign_dir / "ledger.csv"
    config_path = campaign_dir / "config.yaml"

    if not ledger_path.exists():
        print(f"ERROR: ledger.csv not found at {ledger_path}")
        sys.exit(1)
    if not config_path.exists():
        print(f"ERROR: config.yaml not found at {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    sort_by = config.raw["select"]["sort_by"]
    ascending = config.raw["select"].get("direction", "desc") == "asc"

    df = pd.read_csv(ledger_path)
    passed = df[df["passed_filter"] == True].copy()

    if passed.empty:
        print("No passing designs found in ledger.csv. winners_global will be empty.")
        new_winners = []
    else:
        new_winners = []
        missing = []
        for _, row in passed.iterrows():
            aligned_abs = str(row.get("aligned_pdb", ""))
            if not aligned_abs:
                continue
            aligned_path = Path(aligned_abs)

            # Resolve to relative path; handle both absolute (v1) and relative (v2).
            if aligned_path.is_absolute():
                if not aligned_path.exists():
                    missing.append(aligned_abs)
                    continue
                try:
                    aligned_rel = str(aligned_path.relative_to(campaign_dir))
                except ValueError:
                    # Outside campaign_dir — try to re-anchor via gen*/aligned/*.
                    stem = aligned_path.stem
                    gen_str = f"gen{int(row['generation']):02d}"
                    candidate = campaign_dir / gen_str / "aligned" / aligned_path.name
                    if candidate.exists():
                        aligned_rel = str(candidate.relative_to(campaign_dir))
                        print(f"  re-anchored {aligned_abs} -> {aligned_rel}")
                    else:
                        missing.append(aligned_abs)
                        continue
            else:
                # Already relative or just a stem.
                candidate = campaign_dir / aligned_abs
                if not candidate.exists():
                    missing.append(aligned_abs)
                    continue
                aligned_rel = aligned_abs

            sort_val = row.get(sort_by)
            if sort_val is None or (isinstance(sort_val, float) and pd.isna(sort_val)):
                continue

            new_winners.append({
                "generation": int(row["generation"]),
                "design_id": str(row["design_id"]),
                "aligned_pdb": aligned_rel,
                sort_by: float(sort_val),
            })

        if missing:
            print(f"  WARNING: {len(missing)} aligned PDB(s) not found (skipped):")
            for p in missing[:10]:
                print(f"    {p}")
            if len(missing) > 10:
                print(f"    ... and {len(missing) - 10} more")

    # De-duplicate by composite key — last write wins (most recently seen in
    # ledger row order is kept).
    seen: dict = {}
    for w in new_winners:
        key = (w["generation"], w["design_id"])
        seen[key] = w
    new_winners = list(seen.values())

    # Confirm with the user before overwriting.
    if not args.yes:
        print(f"\nWill replace winners_global in {state_path_for(campaign_dir)}")
        print(f"  {len(new_winners)} winner(s) from {passed['generation'].nunique()} generation(s)")
        sorted_preview = sorted(
            new_winners,
            key=lambda w: float(w.get(sort_by, float("inf") if ascending else float("-inf"))),
            reverse=not ascending,
        )
        for w in sorted_preview[:5]:
            print(f"    gen{w['generation']:02d}/{w['design_id']}  {sort_by}={w[sort_by]:.4f}")
        if len(sorted_preview) > 5:
            print(f"    ... and {len(sorted_preview) - 5} more")
        answer = input("\nProceed? [y/N] ").strip().lower()
        if answer != "y":
            print("Aborted.")
            return

    state = read_state(campaign_dir)
    old_count = len(state.get("winners_global", []))
    state["winners_global"] = new_winners
    state["schema_version"] = SCHEMA_VERSION
    write_state(campaign_dir, state)
    print(
        f"Rebuilt winners_global: {old_count} -> {len(new_winners)} entries. "
        f"Schema upgraded to v{SCHEMA_VERSION}."
    )


def cmd_top_winners(args):
    campaign_dir = Path(args.campaign_dir).resolve()
    config_path = campaign_dir / "config.yaml"

    if not config_path.exists():
        print(f"ERROR: config.yaml not found at {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    sort_by = config.raw["select"]["sort_by"]
    ascending = config.raw["select"].get("direction", "desc") == "asc"

    winners = top_global_winners(campaign_dir, sort_by=sort_by, ascending=ascending, n=args.n)
    if not winners:
        print("No global winners yet (no design has passed the filter).")
        return
    print(f"Top {len(winners)} global winner(s) for {campaign_dir.name}  "
          f"(sorted by {sort_by}, {'asc' if ascending else 'desc'}):")
    meta = {"generation", "design_id", "aligned_pdb"}
    for rank, w in enumerate(winners, 1):
        metric_str = "  ".join(
            f"{k}={v:.4f}" for k, v in w.items() if k not in meta
        )
        print(f"  #{rank:2d}  gen={w['generation']:02d}  {w['design_id']}  {metric_str}")
        print(f"       aligned: {w['aligned_pdb']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orchestrate.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="set up campaign + optionally launch")
    p_init.add_argument("config", help="path to config.yaml")
    p_init.add_argument("--submit", action="store_true",
                        help="launch campaign loop after initialization")
    p_init.set_defaults(func=cmd_init)

    p_status = sub.add_parser("status", help="print state.json + ledger summary")
    p_status.add_argument("campaign_dir", nargs="?", default=".")
    p_status.set_defaults(func=cmd_status)

    p_resume = sub.add_parser("resume", help="re-launch the campaign loop")
    p_resume.add_argument("campaign_dir", nargs="?", default=".")
    p_resume.set_defaults(func=cmd_resume)

    p_rb = sub.add_parser("rebuild-ledger",
                           help="re-derive ledger.csv from per-gen metrics.csv files")
    p_rb.add_argument("campaign_dir", nargs="?", default=".")
    p_rb.set_defaults(func=cmd_rebuild_ledger)

    p_rw = sub.add_parser(
        "rebuild-winners",
        help=(
            "rebuild winners_global in state.json from ledger.csv "
            "(use to migrate v1 state or fix stale paths after moving a campaign)"
        ),
    )
    p_rw.add_argument("campaign_dir", nargs="?", default=".")
    p_rw.add_argument(
        "-y", "--yes", action="store_true",
        help="skip confirmation prompt",
    )
    p_rw.set_defaults(func=cmd_rebuild_winners)

    p_tw = sub.add_parser("top-winners",
                           help="show global top designs across all generations")
    p_tw.add_argument("campaign_dir", nargs="?", default=".")
    p_tw.add_argument("-n", type=int, default=10,
                      help="number of top winners to show (default: 10)")
    p_tw.set_defaults(func=cmd_top_winners)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
