"""
phase.py — per-phase CLI for the SLURM backend.

The orchestrator runs inside designpipe.sif, which cannot exec into
the GPU images itself (nested Apptainer is unsupported on a stock cluster
install — see runners.py's module docstring). So under backend: slurm, a
generation is not driven in-process the way run_generation.run_one_generation()
drives it for the local backend; instead gen_job.sh calls one subcommand
per job step, alternating designpipe.sif (these subcommands) with the GPU
images
(the emitted _cmds/*.sh scripts) as sibling containers:

    prep-design      mark seeds, emit _cmds/mpnn.sh
    [ the mpnn image runs _cmds/mpnn.sh ]
    post-design      collect design_manifest.csv
    prep-predict      build predictor inputs, emit _cmds/predict.sh
    [ the predictor image runs _cmds/predict.sh ]
    post-predict      verify every (design, variant) prediction landed
    score-advance     score, filter, select, advance state.json

Plus small utilities the shell driver needs:

    current-generation   print the campaign's current generation (int only)
    campaign-root         resolve a config.yaml to its campaign root
    should-continue       exit 0 to keep chaining, 3 if max_generations reached
    finalize               write COMPLETE.tar.gz

Every subcommand above the seed of a generation is idempotent, because it
is a thin wrapper around functions that are already idempotent
(design.prep/collect, predict.prep/collect, score.run): a requeued SLURM
job re-invokes whichever subcommand it was on and resumes rather than
restarting. score-advance is the exception in the sense that it is not
naturally safe to re-run after it has partially completed — but
advance_state()'s composite-key de-dup and write_state()'s atomicity
(state.py) mean a kill during score-advance leaves state.json either at
its pre-score-advance value or its fully-advanced value, never in between,
so a requeue simply re-runs score.run() and advance_after_score() against
unchanged inputs and reaches the same result.

Not used by the local backend, which drives generations in-process via
pipeline.run_generation.run_one_generation().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from . import design, predict, score
from .config import Config, load_config, load_resolved_atoms
from .orchestrate import campaign_dir_for_config
from .run_campaign import write_completion_tarball
from .run_generation import _gen_dir, _stage_seeds, advance_after_score
from .state import read_state


# --------------------------------------------------------------------------- #
# Shared preamble                                                             #
# --------------------------------------------------------------------------- #

def _load(campaign_dir: str) -> Tuple[Path, Dict[str, Any], int, Config, Path]:
    """Resolve the campaign's current generation and load its config.

    Every phase subcommand below operates on state["generation"] as read at
    call time. That value only changes at score-advance, so it is stable
    across prep-design / post-design / prep-predict / post-predict within
    one gen_job.sh invocation, and correctly picks up the next generation
    once score-advance has run.
    """
    campaign_dir = Path(campaign_dir).resolve()
    state = read_state(campaign_dir)
    generation = int(state["generation"])
    config_path = campaign_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")
    config = load_config(config_path)
    load_resolved_atoms(config, state)
    gen_dir = _gen_dir(campaign_dir, generation)
    gen_dir.mkdir(exist_ok=True)
    return campaign_dir, state, generation, config, gen_dir


# --------------------------------------------------------------------------- #
# Design phase                                                                #
# --------------------------------------------------------------------------- #

def cmd_prep_design(args: argparse.Namespace) -> None:
    campaign_dir, state, generation, config, gen_dir = _load(args.campaign_dir)
    seed_pdbs = state["seed_pdbs"]
    if not seed_pdbs:
        raise ValueError(
            f"[phase] state.seed_pdbs is empty for generation {generation}"
        )
    _stage_seeds(campaign_dir, gen_dir, seed_pdbs)
    result = design.prep(gen_dir, config)
    if result.skipped:
        print(f"[phase] prep-design: gen {generation} already complete, wrote stub script")
    else:
        print(
            f"[phase] prep-design: gen {generation}, {len(result.commands)} "
            f"seed command(s) written to {result.cmds_script}"
        )


def cmd_post_design(args: argparse.Namespace) -> None:
    _, _, generation, _, gen_dir = _load(args.campaign_dir)
    manifest = design.collect(gen_dir)
    print(f"[phase] post-design: gen {generation}, {len(manifest)} design(s) in manifest")


# --------------------------------------------------------------------------- #
# Predict phase                                                               #
# --------------------------------------------------------------------------- #

def cmd_prep_predict(args: argparse.Namespace) -> None:
    _, _, generation, config, gen_dir = _load(args.campaign_dir)
    result = predict.prep(gen_dir, config)
    if result.skipped:
        print(f"[phase] prep-predict: gen {generation} already complete, wrote stub script")
    else:
        print(f"[phase] prep-predict: gen {generation}, boltz command written to {result.cmds_script}")


def cmd_post_predict(args: argparse.Namespace) -> None:
    _, _, generation, config, gen_dir = _load(args.campaign_dir)
    predict.collect(gen_dir, config)   # raises RuntimeError if incomplete
    print(f"[phase] post-predict: gen {generation}, all predictions verified")


# --------------------------------------------------------------------------- #
# Score + advance                                                             #
# --------------------------------------------------------------------------- #

def cmd_score_advance(args: argparse.Namespace) -> None:
    campaign_dir, state, generation, config, gen_dir = _load(args.campaign_dir)
    parent_generation = state.get("parent_generation")
    winner_ids, _ = score.run(
        gen_dir, config,
        generation=generation,
        parent_generation=parent_generation,
        parent_design_id=None,
    )
    advance_after_score(
        campaign_dir, gen_dir, generation, winner_ids, state["seed_pdbs"], config
    )


# --------------------------------------------------------------------------- #
# Shell-driver utilities                                                      #
# --------------------------------------------------------------------------- #

def cmd_current_generation(args: argparse.Namespace) -> None:
    """Print ONLY the generation number — gen_job.sh captures this via
    `$(... | tail -1)`, so no other output belongs on stdout here."""
    campaign_dir = Path(args.campaign_dir).resolve()
    state = read_state(campaign_dir)
    print(int(state["generation"]))


def cmd_campaign_root(args: argparse.Namespace) -> None:
    """Print ONLY the resolved campaign root — same stdout contract as
    current-generation, for submit_campaign.sh's `$(... | tail -1)`."""
    config_path = Path(args.config).resolve()
    print(campaign_dir_for_config(config_path))


def cmd_should_continue(args: argparse.Namespace) -> None:
    """Exit-code contract for gen_job.sh's chaining decision:
        0  -> keep chaining
        3  -> max_generations reached; campaign complete
        *  -> a real error; gen_job.sh treats anything else as a failure
              and halts the chain rather than silently stopping.
    """
    campaign_dir = Path(args.campaign_dir).resolve()
    state = read_state(campaign_dir)
    config = load_config(campaign_dir / "config.yaml")
    generation = int(state["generation"])
    if generation >= config.max_generations:
        print(
            f"[phase] generation {generation} >= max_generations "
            f"({config.max_generations}); campaign complete."
        )
        sys.exit(3)
    print(
        f"[phase] generation {generation} < max_generations "
        f"({config.max_generations}); continuing."
    )
    sys.exit(0)


def cmd_finalize(args: argparse.Namespace) -> None:
    campaign_dir = Path(args.campaign_dir).resolve()
    write_completion_tarball(campaign_dir)


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="phase.py",
        description="Per-phase CLI for the SLURM backend; see module docstring.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_campaign_cmd(name: str, func, help_text: str):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("campaign_dir")
        p.set_defaults(func=func)
        return p

    _add_campaign_cmd("prep-design", cmd_prep_design,
                       "mark seeds, emit _cmds/mpnn.sh")
    _add_campaign_cmd("post-design", cmd_post_design,
                       "collect design_manifest.csv")
    _add_campaign_cmd("prep-predict", cmd_prep_predict,
                       "build predictor inputs, emit _cmds/predict.sh")
    _add_campaign_cmd("post-predict", cmd_post_predict,
                       "verify every (design, variant) prediction landed")
    _add_campaign_cmd("score-advance", cmd_score_advance,
                       "score, filter, select, advance state.json")
    _add_campaign_cmd("current-generation", cmd_current_generation,
                       "print the current generation number")
    _add_campaign_cmd("should-continue", cmd_should_continue,
                       "exit 0 to continue, 3 if max_generations reached")
    _add_campaign_cmd("finalize", cmd_finalize,
                       "write COMPLETE.tar.gz")

    p_root = sub.add_parser("campaign-root",
                             help="resolve a config.yaml to its campaign root")
    p_root.add_argument("config")
    p_root.set_defaults(func=cmd_campaign_root)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
