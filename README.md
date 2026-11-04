# Templating Enabled by Repeated application of neural Networks (TERN) 

Like a migratory tern that seasonally alternates between habitats for foraging and 
breeding, a little protein can traverse great distances by moving iteratively through 
sequence and structure space. This iterative protein optimization workflow passes 
between MPNN-sequence design and parallel all atom structure to jointly optimize
scaffold coordinates and sequence for the design of cross-reactive binders, proteins
that adopt multiple states, or proteins incorporating noncanonical amino acids.
This workflow was specifically intended for the  optimization of proteins that bind
or interact with other proteins or ligands.

The iterative protein design loop is config-driven. **LASErMPNN** designs sequences
onto a backbone, a structure predictor folds them, configurable metrics filter
and rank the results, and the top design's structure becomes the next
generation's starting point.

```
seed backbone → LASErMPNN (N sequences) → structure prediction (per variant)
              → metrics → filter → select winner → next seed
```

Campaign configurations are stored in YAML files.
This package was inspired by iterative optimization strategies, both as classically implemented in 
Rosetta and as developed for ligand binding by NISE (https://github.com/polizzilab/NISE), but it
seeks to generalize across structure predictors and to accept multiple protein chains and parameters. 

**Two structure predictors:** ESMFold2 or Boltz-2.
**Two execution backends:** a SLURM cluster, or one machine with GPUs (for temporary cloud compute).

The two are independent; all four combinations are supported and are selected
by two lines of config.

---

## Contents

- [What the pipeline does](#what-the-pipeline-does)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Execution backends](#execution-backends)
- [Structure predictors](#structure-predictors)
- [Campaign directory layout](#campaign-directory-layout)
- [Configuration reference](#configuration-reference)
  - [campaign](#campaign)
  - [runtime](#runtime)
  - [mpnn](#mpnn)
  - [prediction](#prediction)
  - [Variants](#variants)
  - [metrics](#metrics)
  - [Selection syntax](#selection-syntax)
  - [filter and select](#filter-and-select)
- [Operating a campaign](#operating-a-campaign)
- [Calibration](#calibration)
- [Troubleshooting](#troubleshooting)
- [Extending the pipeline](#extending-the-pipeline)
- [Tests](#tests)
- [License and attribution](#license-and-attribution)

---

## What the pipeline does

One **generation** is seven steps:

| Step | What happens |
|---|---|
| 1. prep-design | The seed structure's B-factor column is marked: 0.0 for designable positions, 1.0 for fixed. This is how `designable_residues` reaches LASErMPNN. |
| 2. design | LASErMPNN generates N sequences per seed, threaded onto the seed backbone. |
| 3. post-design | Outputs are walked and assigned flat `design_NNNN` IDs in `design_manifest.csv`. |
| 4. prep-predict | One input file per (design × variant) is written — AF3-format JSON for ESMFold2, Boltz YAML for Boltz-2. |
| 5. predict | The structure predictor folds every input. |
| 6. post-predict | Every expected prediction is verified present. A partial run fails loudly here rather than looking like designs that failed their filter. |
| 7. score-advance | Metrics are computed, filters applied, survivors ranked, winners' structures aligned to the seed and written as the next generation's seeds. |

A **campaign** is a chain of generations, each seeded by the last one's
winners, stopping at `campaign.max_generations`.

Three ideas carry most of the pipeline's expressive power:

**Variants.** A single designed sequence can be folded several different ways
in the same generation — with a ligand and without, against one partner
protein or another, with and without a post-translational modification. Each
variant is a separate prediction, and metrics can be computed against all of
them or any one of them. This is what makes selectivity campaigns possible:
you can select for designs that bind X *and not* Y.

**A metric vocabulary rather than fixed scores.** Confidence-JSON fields, RMSDs
after superposition, atom-pair distances, centroid distances, and arithmetic
over any of those. What makes a design good is a config question.

**Resumability.** Every phase is idempotent and `state.json` is written
atomically. A preempted job, a hit walltime limit, or a Ctrl-C resumes where
it stopped rather than restarting the generation.

---

## Installation

### Dependencies

The orchestrator itself is small — Python 3.9+, `biopython`, `numpy`,
`pandas`, `pyyaml`. All heavy compute happens inside containers.

```bash
pip install -e .
```

### Containers

Three images, run as **siblings** — never nested, since a stock cluster
Apptainer install cannot run one container from inside another.

| Role | Contents | Where it comes from |
|---|---|---|
| `designpipe.sif` | This package: orchestration, scoring, selection (CPU only) | `container/designpipe.def` |
| mpnn image | LASErMPNN (GPU) | [NISE-apptainer](https://huggingface.co/benf549/NISE) |
| esmfold2 image | ESMFold2 (GPU) | [esmfold2-apptainer](https://github.com/magnusbauer/esmfold2-apptainer) |

The esmfold2 image is only needed under `runtime.predictor: esmfold2`. Boltz-2
is assumed to ship inside the mpnn image, which is a common arrangement; if
yours is a separate image, name it under `runtime.containers.boltz`.

Build the orchestrator from the repository root:

```bash
apptainer build --fakeroot designpipe.sif container/designpipe.def
```

Rebuild it whenever the `pipeline/` package changes — the container installs a
snapshot at build time, not a live mount. For iterating without rebuilds, see
[`--dev`](#running-against-a-working-copy).

### Single-machine bootstrap

On a fresh GPU machine, `pipeline/node/bootstrap_node.sh` installs Apptainer,
pulls the mpnn image, sets up a Python environment and smoke-tests the result:

```bash
bash pipeline/node/bootstrap_node.sh
```

It prints the `runtime:` block to paste into your config when it finishes.
Override `MPNN_SIF_URL` to pull your own image.

---

## Quick start

```bash
# 1. Set up a campaign directory
mkdir -p /path/to/campaigns/my_campaign
cd /path/to/campaigns/my_campaign
cp /path/to/designpipe/examples/config_slurm_esmfold2.yaml config.yaml
mkdir templates && cp ~/my_backbone.pdb templates/starting.pdb

# 2. Edit config.yaml — every line marked EDIT

# 3a. Launch on SLURM
/path/to/designpipe/slurm/submit_campaign.sh --config config.yaml

# 3b. ...or on one GPU machine
python -m pipeline.orchestrate init config.yaml --submit
```

Under SLURM each generation submits the next on success, so that command
returns immediately. Follow along with:

```bash
squeue -u $USER
apptainer exec designpipe.sif python -m pipeline.orchestrate status .
tail -f logs/gen*.out
```

`submit_campaign.sh --dry-run` prints the `sbatch` command without submitting —
the cheapest way to check your `--gres` string before queueing anything.

---

## Execution backends

Set by `runtime.backend`.

### `slurm`

One SLURM job per generation. Each job runs all seven phases and, on success,
submits the next generation with `--dependency=afterok`. The chain stops at
`max_generations`, at a `--max-chain` cap, or on a real error.

The orchestrator runs inside `designpipe.sif` (CPU only) and cannot `exec` into
the GPU images directly. So instead of calling them, it *writes* the commands
it would have run into `genNN/_cmds/mpnn.sh` and `genNN/_cmds/predict.sh`, and
the job script runs those as separate steps outside any container. Each emitted
command carries its own `apptainer exec --nv` invocation and bind flags, fully
resolved.

Jobs are submitted with `--requeue` and `--signal=B:USR1@120`. Preemption or a
hit walltime limit requeues the job, which resumes at the phase it stopped on.

Job names are `design_gen-<campaign-id>-g<N>`, scoped per campaign, so several
campaigns can run at once. `submit_campaign.sh` refuses to start a second chain
on the *same* campaign, which would corrupt `state.json`.

**Site configuration.** Apptainer auto-binds only `$HOME`, `/tmp` and the
current directory. Campaigns usually live somewhere else — a scratch or project
filesystem — so name any such mount explicitly:

```bash
export EXTRA_BINDS=/scratch:/scratch,/projects:/projects
./slurm/submit_campaign.sh --config config.yaml
# or: --bind /scratch:/scratch --bind /projects:/projects
```

The campaign directory itself is always bound automatically. Two more
environment variables cover the rest of what differs between clusters:

| Variable | Purpose |
|---|---|
| `CONTAINERS` | Directory holding `designpipe.sif` (default: `<repo>/containers`) |
| `DESIGNPIPE_SIF` | Full path to the orchestrator image, overriding `CONTAINERS` |
| `EXTRA_BINDS` | Comma-separated Apptainer bind specs, applied everywhere |
| `SLURM_MODULES` | Space-separated `module load` names to run inside each job |
| `NODE_SCRATCH_ROOT` | Node-local scratch root (default: `$TMPDIR`, else `/tmp`) |

### `local`

A single machine with GPUs. Generations run as an in-process foreground loop;
`design.run()` and `predict.run()` execute their commands with
`subprocess.run()` directly rather than emitting scripts.

```bash
python -m pipeline.orchestrate init config.yaml --submit
```

`--submit` spawns the loop in a detached process writing to
`logs/campaign.log`. Without it, start the loop yourself:

```bash
nohup python -m pipeline.run_campaign /path/to/campaign > logs/campaign.log 2>&1 &
```

`runtime.local.max_wall_hours` stops the loop cleanly between generations;
re-running the same command resumes. `auto_shutdown: true` powers the machine
off five minutes after the campaign completes, which is worth setting on a
metered instance and worth *not* setting anywhere else.

---

## Structure predictors

Set by `runtime.predictor`, independently of the backend.

| | ESMFold2 | Boltz-2 |
|---|---|---|
| Input format | AF3-style JSON (`af3_builder.py`) | Boltz YAML v1 (`yaml_builder.py`) |
| MSA | single-sequence only | single-sequence or per-chain MSA paths |
| Output layout | `<outputs>/<name>/seed-S_sample-N/` | `<outputs>/*_results_*/predictions/<name>/` |
| Samples per input | `esmfold2.num_diffusion_samples` | `prediction.diffusion_samples` |
| Covalent bonds, templates, affinity | not supported | supported |
| Settings block | `esmfold2:` | `prediction:` |

Both consume the same `prediction:` block for *what* to fold — chains,
ligands, variants, modifications. Only the serialisation differs, so switching
predictors is normally a one-line change.

The exception is `constraints`, `templates` and `properties`. These are
Boltz-specific, and the AF3 dialect ESMFold2 consumes has no known equivalent.
`af3_builder.py` **raises** rather than silently dropping them: a config that
explicitly asked for a covalent bond should not lose it because the predictor
changed.

When multiple samples are produced per input, each metric is computed per
sample and **averaged over the valid ones**. Sample 0 of the primary variant is
the structure written to `aligned/` and carried forward as the next seed —
structures are never averaged.

---

## Campaign directory layout

```
my_campaign/
├── config.yaml               # the only file you edit
├── state.json                # generation counter, seeds, winner ledger
├── ledger.csv                # every design, every generation, all metrics
├── templates/                # starting structure
├── gen00/
│   ├── seeds/                # this generation's input backbone(s)
│   ├── _cmds/                # emitted GPU commands (mpnn.sh, predict.sh)
│   ├── mpnn_inputs/          # B-factor-marked seeds
│   ├── mpnn_outputs/         # LASErMPNN designs
│   ├── predict_inputs/       # AF3 JSON (ESMFold2) or YAML (Boltz)
│   ├── predict_outputs/      # predicted structures + confidence JSON
│   ├── aligned/              # winner structures, aligned to the seed
│   ├── design_manifest.csv
│   ├── metrics.csv           # this generation's scores
│   └── winners.json
├── gen01/ ...
└── logs/                     # per-generation stdout/stderr
```

`predict_inputs/` and `predict_outputs/` keep those names under either
predictor. Under `predictor: esmfold2` the inputs are JSON, not YAML — naming
legacy, kept deliberately so a predictor switch changes nothing on disk.

`ledger.csv` is the campaign's full record: one row per design per generation,
with every metric column, `passed_filter`, `selected_for_next_round` and a
`notes` column carrying any per-design failures. It is the file to load in
pandas when the campaign finishes.

---

## Configuration reference

A config has six required top-level blocks — `campaign`, `mpnn`, `prediction`,
`metrics`, `filter`, `select` — plus the optional `runtime` and predictor
settings. Everything is validated at load time, before any compute starts.

`examples/config_showcase.yaml` exercises the entire surface below in one
annotated file.

### campaign

```yaml
campaign:
  name: my_campaign
  root: /path/to/campaign      # optional; defaults to the config's directory
  max_generations: 10
  designs_per_generation: 48   # split across seeds; last seed takes the remainder
  winners_per_generation: 2    # how many winners seed the next generation
  starting_pdb: templates/starting.pdb
```

`starting_pdb` is resolved relative to the config file, then relative to the
campaign root. It is copied into `templates/` at init, and generation 0 seeds
from that copy.

### runtime

```yaml
runtime:
  backend: slurm | local          # default: local
  predictor: boltz | esmfold2     # default: boltz

  containers:
    mpnn:     /path/to/mpnn.sif       # required — LASErMPNN
    esmfold2: /path/to/esmfold2.sif   # required under predictor: esmfold2
    boltz:    /path/to/boltz.sif      # optional; defaults to the mpnn image

  slurm:                          # read only under backend: slurm
    partition: gpu
    gres: gpu:1
    cpus_per_task: 8
    mem: 96G
    time: "8:00:00"               # per generation
    account: your_allocation      # optional

  local:                          # read only under backend: local
    max_wall_hours: 24
    auto_shutdown: false
```

Get `gres` right. An unmatched gres string leaves the job pending indefinitely
with no error message; a too-generic one (`gpu:1`) lands on whatever GPU the
partition happens to offer. Confirm against `sinfo -o "%P %G"`.

<details>
<summary>Deprecated runtime spellings (pre-1.0 configs)</summary>

Older configs still load — these are translated once at load time, with a note
on stderr:

| Deprecated | Canonical |
|---|---|
| `backend: lambda` | `backend: local` |
| `runtime.lambda.sif` | `runtime.containers.mpnn` |
| `runtime.lambda.max_wall_hours` | `runtime.local.max_wall_hours` |
| `runtime.slurm.nise_sif` | `runtime.containers.mpnn` |
| `runtime.slurm.esmfold2_sif` | `runtime.containers.esmfold2` |
| `runtime.slurm.predictor` | `runtime.predictor` |
| top-level `boltz:` block | `prediction:` |
| metric `source: boltz_json` | `source: confidence_json` |

Where both spellings are present, the canonical one wins.
</details>

### mpnn

```yaml
mpnn:
  designable_residues: "A1-A96"   # positions LASErMPNN may change
  disabled_residues: "C"          # residue types it may never choose
  sequence_temp: 0.5
  first_shell_sequence_temp: 0.2  # separate temp for pocket-lining residues
  fix_beta: true
  weights: null                   # null = whatever the image bakes in
  mpnn_python: python             # interpreter inside the image
  mpnn_module: LASErMPNN.run_batch_inference
  device: cuda:0                  # or cpu, cuda:1, ...
  extra_args: []
```

`designable_residues` accepts space-separated tokens of `<chain><resnum>`,
optionally as inclusive ranges:

```
"A1-A96"       residues 1–96 of chain A
"A1-96"        same, chain omitted on the upper bound
"A12 A15 A19"  individual positions
"B89-B96 C50-C66"  several chains
```

Everything not listed is held fixed. To fold a partner chain that is in the
starting PDB without redesigning it, keep it in `chains_to_predict` and leave
it out of `designable_residues`.

`mpnn_python` matters when the image installs LASErMPNN into a virtual
environment rather than on `PATH`. Find it with:

```bash
apptainer exec mpnn.sif find / -name python -path '*/.venv/*' 2>/dev/null
```

### prediction

This block drives *both* input builders — it describes what to fold, not how.

```yaml
prediction:
  chains_to_predict: [A, T]     # sequences READ FROM the design PDB
  msa: empty                    # "empty", a path, or a per-chain dict

  ligands:
    - {id: L, ccd: ATP}         # ccd OR smiles, exactly one
    - {id: M, smiles: "CCO"}

  extra_sequences:              # literal chains NOT in the PDB
    - {id: B, sequence: MKVLAAGIVLLYR}

  sequences:                    # overlays on PDB-derived chains
    A:
      cyclic: false
      modifications:
        - {position: 24, ccd: SEP}

  diffusion_samples: 3          # Boltz
  max_parallel_samples: 3       # must be <= diffusion_samples
  num_workers: 4
  cache: /opt/boltz_cache       # Boltz weights/CCD inside the image
  no_kernels: true              # triangle-attention kernels off (pre-Blackwell)
  extra_args: []

  constraints: [...]            # Boltz only
  templates: [...]              # Boltz only
  properties: [...]             # Boltz only

  variants: [...]               # see below
```

#### Where a chain's sequence comes from

Three different keys put a chain into the folded complex, and they are **not**
interchangeable. This is the most common source of confusion in the config.

| Key | Sequence comes from | Use for |
|---|---|---|
| `chains_to_predict` | the design PDB, re-read every generation | the designed chain; any partner already present as a chain in the starting structure |
| `extra_sequences` | this config file, literally | a fixed-sequence protein or peptide partner that is **not** in the PDB at all |
| `ligands` | — (a CCD code or SMILES string) | small molecules |

`prediction.sequences` is a fourth thing and a frequent trap: it is a dict
keyed by chain id that overlays `modifications` and `cyclic` onto chains whose
sequence comes from the PDB. **It cannot set a sequence.** Putting a
`sequence:` key under it is rejected at config load with a pointer to
`extra_sequences`.

Sequences in `extra_sequences` are uppercase one-letter codes (`X` allowed for
unknown). Lowercase, three-letter or whitespace-separated input is rejected at
load rather than folded as garbage.

#### Chain order is a contract

Entries are emitted in a fixed order:

```
chains_to_predict (in order) → extra_sequences (in order) → ligands (in order)
```

Positional metric keys address *that* order. `chain_pair_iptm.0.1` means
"entry 0 versus entry 1". Adding a literal chain therefore shifts the index of
every ligand after it — and a stale positional key keeps resolving, just to a
different pair of chains. Re-check them whenever you add a chain.

Because `extra_sequences` is variant-overlayable, the same ligand can sit at
different indices in different variants of one campaign. See the
`holo_ortholog` variant in `config_showcase.yaml` for a worked example.

### Variants

Each variant is a separate prediction of **every** design in the generation.
Ten designs and five variants is fifty structure predictions per generation —
the main cost lever in the whole config.

A variant is a partial overlay on the `prediction` block:

```yaml
prediction:
  chains_to_predict: [A]
  ligands:
    - {id: B, ccd: ATP}
  extra_sequences:
    - {id: C, sequence: MKVLAAGIVLLYR}

  variants:
    - name: bound                    # inherits everything above
    - name: decoy
      ligands: [{id: B, ccd: GTP}]   # REPLACES the base ligand list
    - name: apo
      ligands: []                    # explicit empty list drops it
      extra_sequences: []            # ...and the partner too
    - name: phospho
      sequences:
        A:
          modifications: [{position: 24, ccd: SEP}]
```

**Merge semantics.** List-typed fields — `ligands`, `extra_sequences`,
`constraints`, `templates`, `properties` — *replace* the base list entirely
when present. They never merge entry by entry. An explicit `[]` replaces the
base with nothing, which is how an apo variant opts out.

The `sequences` dict is different: it merges per chain. A variant's overrides
replace the base overrides for the chains it mentions; chains it does not
mention keep theirs.

Overlayable fields: `msa`, `ligands`, `sequences`, `extra_sequences`,
`constraints`, `templates`, `properties`. `chains_to_predict` is **not**
overlayable — it is the same for every variant.

Variant names may not contain `__`, which is reserved as the metric/variant
separator in ledger column names.

### metrics

Every metric becomes one or more columns in `metrics.csv` and `ledger.csv`:

- `per_variant: true` → one column per variant, named `<metric>__<variant>`
- `variant: <name>` → a single column, computed against that variant
- neither → a single column, computed against the **first** variant

A metric that fails on a given design records `NaN` plus an explanation in that
row's `notes` column, rather than killing the generation. A `NaN` never passes
a filter.

#### Metric sources

| Source | What it reads |
|---|---|
| `confidence_json` | any field from the predictor's confidence JSON, by dot-path |
| `alignment_rmsd` | RMSD over `measure_on` after superposing on `align_on` |
| `postalign_atom_rmsd` | displacement of one atom set after aligning on another |
| `atom_set_displacement` | alias for `postalign_atom_rmsd` |
| `atom_pair_distance` | distance between two single atoms |
| `centroid_distance` | distance between two atom groups' centroids |
| `derived` | arithmetic over already-computed metric columns |

**`confidence_json`** takes a dot-separated `key`, with integer components
indexing into lists:

```yaml
- {name: plddt, source: confidence_json, key: plddt_mean, per_variant: true}
- {name: iface, source: confidence_json, key: chain_pair_iptm.0.1, variant: bound}
```

Scalars both predictors expose: `plddt_mean`, `ptm`, `iptm`. Arrays indexed by
chain order: `chain_ptm`, `chain_iptm`, `chain_pair_iptm`. Under Boltz with
`properties: [{affinity: {binder: X}}]`, also `affinity_probability_binary`
and friends.

**`alignment_rmsd`** superposes the prediction onto the seed using `align_on`,
then reports RMSD over `measure_on`:

```yaml
- name: backbone_rmsd
  source: alignment_rmsd
  align_on:   {chain: T, atom_names: [CA]}
  measure_on: {chain: A, atom_names: [CA]}
```

The *first* metric of a non-`confidence_json`, non-`derived`,
non-`per_variant` kind that carries an `align_on` also determines which
prediction gets aligned and written to `aligned/<design_id>.pdb` to seed the
next generation. If no such metric exists, nothing is written there and
`_write_seeds()` raises `FileNotFoundError` when the generation tries to
advance — so even a campaign that only cares about confidence scores needs one
alignment metric to produce next-generation seeds.

**`postalign_atom_rmsd`** aligns on one selection and measures another — how
far the ligand moved once the protein is superposed:

```yaml
- name: ligand_displacement
  source: postalign_atom_rmsd
  align_on:   {selector: protein, atom_names: [CA]}
  measure_on: {resname: ATP, exclude_elements: [H]}
  matching: by_atom_name    # by_atom_name | by_centroid | by_order
```

`matching` controls how prediction and seed atoms are paired: `by_atom_name`
(default) pairs by `(chain, resnum, atom name)` and uses only atoms present in
both; `by_centroid` returns the distance between the two centroids; `by_order`
pairs by file order.

**`derived`** evaluates a guarded expression over columns computed above:

```yaml
- name: selectivity
  source: derived
  expression: "iptm__agonist - max(iptm__decoy1, iptm__decoy2)"
```

Allowed: arithmetic, comparisons, and `min`, `max`, `abs`, `sum`, `sqrt`,
`log`, `exp`. Everything else — attribute access, imports, other calls — is
rejected. Any `NaN` input makes the result `NaN`. Derived metrics cannot set
`per_variant` or `variant`; they run last, over the whole row.

### Selection syntax

`align_on`, `measure_on`, `atom_a`, `atom_b`, `group_a` and `group_b` all take
a **selection dict**. All keys are optional, and a selection is the AND of
every key present. An empty dict means all atoms.

| Key | Accepts |
|---|---|
| `chain` | str or list of str |
| `resnum` | int, list of int, or `"start-end"` (inclusive) |
| `resname` | str or list of str |
| `atom_names` | list of str — whitelist |
| `exclude_atom_names` | list of str — blacklist, applied after the whitelist |
| `elements` | list of str — whitelist |
| `exclude_elements` | list of str — blacklist; almost always `[H]` |
| `selector` | one of `protein`, `ligand`, `hetatm`, `backbone`, `sidechain`, `all` |
| `name` | single atom name — only valid inside `atom_a` / `atom_b` |

`atom_a` and `atom_b` must each resolve to exactly one atom; the metric errors
if they match zero or several.

#### resolve_from_template

Hard-coded residue indices are a silent-failure vector: if numbering shifts
between generations, a stale index does not error, it measures the wrong atom.
Instead of hard-coding, find the residue by the coordinates of one of its atoms
in the starting PDB:

```yaml
atom_a:
  chain: T
  resolve_from_template:
    coords: [12.345, 6.789, 10.111]
    element: O      # optional; restricts the search
    tol: 0.001      # Ångströms
  name: OH
```

The lookup runs once at campaign init and the resolved residue number is frozen
into `state.json`, so every subsequent generation measures the same atom.

### filter and select

```yaml
filter:
  - {metric: iptm__bound,         op: ">", value: 0.7}
  - {metric: ligand_displacement, op: "<", value: 5.0}

select:
  sort_by: selectivity
  direction: desc        # desc = higher is better
  top_n: 1
```

Filter clauses are ANDed. Operators: `>`, `>=`, `<`, `<=`, `==`, `!=`. Every
`metric` and `sort_by` must name a column that actually exists — config
validation rejects unknown column names at load time, including per-variant
columns that were never generated.

`select.top_n` marks rows in `metrics.csv`;
`campaign.winners_per_generation` decides how many actually seed the next
generation.

A generation where **nothing** passes the filter is not fatal: the seeds carry
forward unchanged and the round is recorded with `fallback: true` in
`state.json`'s history. Several fallback rounds in a row mean the thresholds
are wrong, not that the designs are.

---

## Operating a campaign

All of these run inside the orchestrator container under SLURM
(`apptainer exec designpipe.sif python -m ...`), or directly in your
environment under the local backend.

```bash
# Where is this campaign?
python -m pipeline.orchestrate status <campaign_dir>

# Best designs across all generations
python -m pipeline.orchestrate top-winners <campaign_dir> -n 20

# Re-derive ledger.csv from the per-generation metrics.csv files
python -m pipeline.orchestrate rebuild-ledger <campaign_dir>

# Rebuild winners_global from ledger.csv — after moving a campaign
# directory, or if status reports a state/ledger mismatch
python -m pipeline.orchestrate rebuild-winners <campaign_dir>

# Bundle the small outputs (no mpnn_outputs/, no predict_outputs/)
python -m pipeline.snapshot_campaign <campaign_dir>
```

`status` cross-checks `state.json`'s best design against `ledger.csv`'s and
warns if they disagree — which usually means `winners_global` went stale and
`rebuild-winners` is needed.

### Resuming

```bash
./slurm/submit_campaign.sh --resume /path/to/campaign      # SLURM
python -m pipeline.run_campaign /path/to/campaign          # local
```

Resume is automatic within a generation too: each phase checks whether its
output already exists and skips if so.

### Stopping a chain

```bash
squeue -u $USER -h -o '%i %j' \
  | awk '$2 ~ /^design_gen-<campaign-id>-/ {print $1}' \
  | xargs -r scancel
```

`submit_campaign.sh` prints the exact command, with the campaign ID filled in,
when it submits. Use `--max-chain N` to cap the chain length up front.

### Running against a working copy

`--dev /path/to/repo` binds a source tree over the container's installed copy,
so pipeline changes can be tested without rebuilding:

```bash
./slurm/submit_campaign.sh --resume /path/to/campaign --dev /path/to/designpipe
```

Rebuild before a production run — `--dev` never verifies the package installs
cleanly.

---

## Calibration

**The thresholds in the examples are illustrative. They are not calibrated for
your system and copying them is the most common way to get a campaign that
selects nothing, or everything.**

The reliable procedure:

1. Run one generation with a permissive or empty filter.
2. Look at the distributions in `gen00/metrics.csv`.
3. Set thresholds from what you actually see.

Two specifics worth knowing before you start:

**`chain_pair_iptm` is a harder score than `iptm`.** It measures one specific
interface rather than the whole complex, and its useful range sits well below
whole-complex iPTM. A 0.7 threshold copied from an `iptm` filter will reject
everything.

**iPTM is undefined for single-chain predictions.** It is computed from
inter-chain predicted aligned error, so an apo variant with no partner and no
ligand has no iPTM at all. Filtering on `iptm__<apo variant>` can never pass.
Use `ptm`, `plddt_mean` or `chain_ptm.<i>` for single-chain variants.

---

## Troubleshooting

**The job pends forever with no error.** Almost always an unmatched `gres`
string. Check it against `sinfo -o "%P %G"` and re-run with `--dry-run` to see
exactly what is being requested.

**`LASErMPNN: Could not find <path>`.** The campaign directory is not visible
inside the container. Apptainer auto-binds only `$HOME`, `/tmp` and the current
directory; name your scratch filesystem in `EXTRA_BINDS`.

**Boltz tries to download weights on a node with no internet.** Apptainer binds
the host `$HOME` over the container's, which can shadow the cache baked into
the image. Pin it explicitly with `prediction.cache`, after finding the real
path:

```bash
apptainer exec mpnn.sif find / -maxdepth 4 \
    \( -name ".boltz" -o -name "ccd.pkl" \) 2>/dev/null
```

**Every design fails to score with a `_atom_site.*` KeyError.** Biopython's
`MMCIFParser` treats some optional mmCIF columns as required. `pdb_utils.py`
backfills the known-optional ones with per-column defaults; a column it has no
considered default for raises deliberately rather than inventing a value. If
you hit one, add it to `_OPTIONAL_ATOM_SITE_DEFAULTS` with a correct default.

**A metric reads plausible but wrong values.** Check your positional chain
indices. A stale `chain_pair_iptm.0.1` after adding a chain does not error — it
resolves to a different pair. See [chain order is a
contract](#chain-order-is-a-contract).

**`af3_builder: ... has constraints configured`.** Constraints, templates and
properties are Boltz-only. Either switch to `predictor: boltz` or remove them.

**Nothing passes the filter, generation after generation.** Check `status` for
the fallback count, then look at `gen00/metrics.csv` and recalibrate. See
[Calibration](#calibration).

**`status` warns that state and ledger disagree.** Run
`orchestrate rebuild-winners`. This happens after moving a campaign directory
(stale absolute paths) or editing `select.sort_by` mid-campaign.

---

## Extending the pipeline

**A new metric source.** Write a handler in `metric_handlers.py` with the
signature `(prediction, seed, metric, ctx) -> float`, register it in
`SOURCE_HANDLERS`, and add its name to `VALID_METRIC_SOURCES` in `config.py`.
`MetricContext` caches Kabsch superpositions, so several metrics sharing an
`align_on` compute it once.

**A new structure predictor.** Four places:

1. an input builder, matching `build_boltz_yaml`'s keyword signature so
   `predict.py` can dispatch without a second spec-resolution path;
2. `runners.build_<predictor>_command()`;
3. `score._find_<predictor>_outputs()`, returning
   `(model_path, confidence_json_path)` per sample;
4. `predict._prediction_dir_exists()`, which must agree with (3) — if the
   resume check and the discovery function disagree, the pipeline either
   re-runs completed work or silently treats real predictions as missing.

Then add the name to `VALID_PREDICTORS` in `config.py` and a container role in
`VALID_CONTAINER_ROLES`. Everything downstream — metric handlers, alignment,
selection — is already predictor-agnostic.

**A new execution backend.** `runners.py` builds commands; `phase.py` exposes
one CLI subcommand per phase with documented stdout and exit-code contracts, so
a new scheduler needs a shell driver calling those subcommands rather than
changes to the Python.

---

## Tests

```bash
python -m pytest tests/ -q
```

Coverage spans config validation and the deprecated-key translations, the
backend and predictor matrix, variant overlay semantics, state atomicity, the
`prep`/`collect` split, and `phase.py`'s stdout and exit-code contracts. One
suite extracts the field-reading block from `slurm/submit_campaign.sh` as
shipped and runs it against a stubbed field producer, so a regression in that
shell parsing fails in CI rather than in a real submission.

---

## License and attribution

This repository is released under the MIT License — see [LICENSE](LICENSE).

That license covers **this orchestration layer only**. The models and software
it invokes — LASErMPNN, Boltz-2, ESMFold2/ESMC — are separate upstream projects
with their own licenses and their own citation requirements, and model weights
are often licensed separately from the code that runs them. No weights are
vendored here.

See [ATTRIBUTION.md](ATTRIBUTION.md) for the upstream projects, the links to
check before redistributing derived container images, and the citations to use
if you publish work that relies on them.

ATTRIBUTION.md also carries this repository's disclosure on the use of large
language models in its preparation.
