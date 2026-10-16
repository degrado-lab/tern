# Attribution

This repository is an orchestration layer. It schedules, configures and scores
an iterative design loop built out of other people's models and software. It is
not the upstream LASErMPNN, Boltz, or ESMFold2 project, it contains no model
weights, and it makes no claim to the methods it invokes.

What is original here is the campaign loop itself: the config schema, the
variant overlay system, the metric and selection vocabulary, the resumable
generation state machine, and the SLURM and single-node drivers. Everything
that predicts a structure or designs a sequence is upstream work, called
through a container.

> **Before redistributing anything derived from this repository** — especially
> container images that bundle upstream weights — check each upstream project's
> current license and usage terms at the links below. Licenses change, and model
> weights are frequently licensed separately from the code that runs them.

---

## Sequence design — LASErMPNN

Used for every sequence-design step (`pipeline/runners.py`,
`build_mpnn_command`). Invoked inside a container that the user supplies; this
repository neither vendors nor redistributes it.

- LASErMPNN listing: https://sbgrid.org/software/titles/lasermpnn
- A prebuilt container used by the default bootstrap script:
  https://huggingface.co/benf549/NISE

The method was described in
"Zero-shot design of drug-binding proteins via neural selection-expansion"
(Nature 10.1038/s41586-026-10670-w, Polizzi lab). Please cite if using this workflow.

## Structure prediction — Boltz-2

One of the two selectable predictors (`runtime.predictor: boltz`). Driven
through the `boltz predict` CLI inside a container the user supplies.

- Upstream repository: https://github.com/jwohlwend/boltz

Boltz-2 is released by the Barzilay and Jaakkola labs, please cite the preprint 
(bioarxiv 2025, 10.1101/2025.06.14.659707v1) if you use this.

## Structure prediction — ESMFold2 / ESMC

The other selectable predictor (`runtime.predictor: esmfold2`), reached through
a third-party Apptainer packaging layer. This repository is not that packaging
layer either — it only calls its `esmfold2_predict` CLI.

- Apptainer packaging used here:
  https://github.com/magnusbauer/esmfold2-apptainer
- ESM code and documentation: https://github.com/Biohub/esm
- ESMFold2 model weights: https://huggingface.co/biohub/ESMFold2
- ESMC-6B model weights: https://huggingface.co/biohub/ESMC-6B
- Biohub ESM overview: https://biohub.ai/esm/protein

The upstream `esm` README states that the ESMC, ESMFold2, and related model
artifacts are available under the MIT license. Check the upstream repositories
and model cards for the current license and usage terms before redistributing
derived images.

If you use ESMFold2, ESMC, or the ESM software in research, cite the upstream
Biohub ESMFold2/ESMC work:

> Candido et al. "Language Modeling Materializes a World Model of Protein
> Biology." Preprint, 2026. https://biohub.ai/papers/esm_protein.pdf

Also cite the upstream ESM software record when appropriate:

> EvolutionaryScale Team. "evolutionaryscale/esm." Zenodo, 2024.
> https://doi.org/10.5281/zenodo.14219303

## Supporting software

- **Apptainer** — container runtime for every GPU step, and for the
  orchestrator itself. https://apptainer.org
- **Biopython** — structure parsing, superposition I/O, PDB/mmCIF handling
  (`pipeline/pdb_utils.py`, `pipeline/selectors.py`). https://biopython.org
- **NumPy**, **pandas**, **PyYAML** — numerics, the ledger, and config parsing.
- **SLURM** — the cluster backend's scheduler. https://slurm.schedmd.com

Chemical component (CCD) codes used in ligand and modification specifications
refer to the wwPDB Chemical Component Dictionary: https://www.wwpdb.org/data/ccd

---

## Use of large language models

Parts of this repository — including documentation, configuration
comments, tests, and mosty heavily, the code itself — were drafted or revised 
with the assistance of a large language model, under human direction and review.

All of it was reviewed, run and tested by the authors before release. The
authors are responsible for the contents of this repository, including any
errors; no claim of correctness rests on the provenance of any particular line.
