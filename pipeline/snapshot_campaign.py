#!/usr/bin/env python3
"""
snapshot_campaign.py — produce a SNAPSHOT_<timestamp>.tar.gz for an in-progress
or interrupted campaign.

Mirrors the logic of run_campaign._write_completion_tarball exactly:
  - Includes: state.json, config.yaml, ledger.csv, logs/, templates/,
              gen*/seeds/, gen*/aligned/, gen*/metrics.csv, gen*/winners.json,
              gen*/cross_variant_matrices/
  - Excludes: gen*/mpnn_outputs/, gen*/predict_outputs/,
              gen*/mpnn_inputs/,  gen*/predict_inputs/
  - Excludes: any existing .tar.gz files (avoids recursive inclusion)

The output file is written inside the campaign directory and is named
SNAPSHOT_<YYYYMMDD_HHMMSS>.tar.gz so that multiple snapshots can coexist
without overwriting each other.

Usage
-----
    python snapshot_campaign.py <campaign_dir>
    python snapshot_campaign.py <campaign_dir> --output /tmp/my_snapshot.tar.gz
    python snapshot_campaign.py <campaign_dir> --dry-run

Options
-------
    campaign_dir            Path to the campaign root (contains state.json).
    -o / --output PATH      Write the tarball to PATH instead of the default
                            SNAPSHOT_<timestamp>.tar.gz inside campaign_dir.
    --dry-run               List files that would be included without writing.
    -q / --quiet            Suppress per-file output; only print the final line.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from datetime import datetime
from pathlib import Path


# --------------------------------------------------------------------------- #
# Inclusion / exclusion logic — kept identical to _write_completion_tarball   #
# --------------------------------------------------------------------------- #

_HEAVY_DIRS = frozenset({
    "mpnn_outputs",
    "predict_outputs",
    "mpnn_inputs",
    "predict_inputs",
})


def _keep(path: Path) -> bool:
    """Return True if *path* should go into the tarball."""
    # Exclude heavy intermediate output trees.
    if _HEAVY_DIRS & set(path.parts):
        return False
    # Never include existing tarballs (avoids recursive inclusion).
    # Note: the pipeline's _write_completion_tarball checks
    # `path.suffix == ".tar.gz"`, which never matches because Path.suffix
    # only returns the last extension (".gz").  The correct check is below.
    if path.suffix == ".gz" and path.stem.endswith(".tar"):
        return False
    if path.suffix == ".tar":
        return False
    return True


# --------------------------------------------------------------------------- #
# Snapshot writer                                                              #
# --------------------------------------------------------------------------- #

def snapshot(
    campaign_dir: Path,
    output: Path,
    dry_run: bool = False,
    quiet: bool = False,
) -> None:
    """Write (or list) the snapshot tarball."""
    campaign_dir = campaign_dir.resolve()

    _check_campaign_dir(campaign_dir)

    files = sorted(
        p for p in campaign_dir.rglob("*")
        if p.is_file() and _keep(p)
    )

    if not files:
        print("WARNING: no files matched — the campaign directory appears empty.",
              file=sys.stderr)

    if dry_run:
        print(f"[dry-run] would include {len(files)} file(s):")
        for p in files:
            print(f"  {p.relative_to(campaign_dir.parent)}")
        return

    # Write to a temp name in the same directory, then rename atomically so a
    # failed write never leaves a corrupt file at the final path.
    tmp_path = output.with_suffix(".tar.gz.tmp")
    try:
        with tarfile.open(tmp_path, "w:gz") as tar:
            for p in files:
                arcname = str(p.relative_to(campaign_dir.parent))
                if not quiet:
                    print(f"  + {arcname}")
                tar.add(p, arcname=arcname)
        tmp_path.rename(output)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size_mb = output.stat().st_size / (1024 * 1024)
    gen = _current_generation(campaign_dir)
    print(
        f"[snapshot] wrote {output}  "
        f"({size_mb:.1f} MB, {len(files)} files, "
        f"generation {gen})"
    )


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _check_campaign_dir(campaign_dir: Path) -> None:
    if not campaign_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {campaign_dir}")
    state_path = campaign_dir / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(
            f"state.json not found in {campaign_dir} — "
            "is this a campaign root directory?"
        )
    config_path = campaign_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found in {campaign_dir} — "
            "is this a campaign root directory?"
        )


def _current_generation(campaign_dir: Path) -> str:
    """Read the current generation from state.json for the summary line."""
    try:
        with open(campaign_dir / "state.json") as f:
            state = json.load(f)
        gen = state.get("generation", "?")
        max_gen = None
        config_path = campaign_dir / "config.yaml"
        if config_path.exists():
            # Read max_generations directly from YAML without importing the
            # full pipeline (so this script works outside an installed env).
            try:
                import yaml  # type: ignore
                with open(config_path) as f:
                    cfg = yaml.safe_load(f)
                max_gen = cfg.get("campaign", {}).get("max_generations")
            except Exception:
                pass
        if max_gen is not None:
            return f"{gen}/{max_gen}"
        return str(gen)
    except Exception:
        return "?"


def _default_output(campaign_dir: Path) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return campaign_dir / f"SNAPSHOT_{ts}.tar.gz"


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Produce a SNAPSHOT_<timestamp>.tar.gz for an in-progress or "
            "interrupted campaign, using the same inclusion/exclusion rules "
            "as the pipeline's own completion tarball."
        )
    )
    ap.add_argument(
        "campaign_dir",
        help="path to the campaign root directory (must contain state.json)",
    )
    ap.add_argument(
        "-o", "--output",
        default=None,
        metavar="PATH",
        help=(
            "write the tarball to PATH "
            "(default: SNAPSHOT_<timestamp>.tar.gz inside campaign_dir)"
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="list files that would be included without writing anything",
    )
    ap.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="suppress per-file output; only print the final summary line",
    )
    args = ap.parse_args(argv)

    campaign_dir = Path(args.campaign_dir)
    output = Path(args.output) if args.output else _default_output(campaign_dir.resolve())

    try:
        snapshot(
            campaign_dir=campaign_dir,
            output=output,
            dry_run=args.dry_run,
            quiet=args.quiet,
        )
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
