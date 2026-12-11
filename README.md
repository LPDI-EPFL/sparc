# SPARC design

## Design pipeline for creating switchable proteins using retinal

A start to finish pipeline for creating light responsive heterodimers. The steps are:

1. Generate alternative states of de novo retinal-binding proteins using RFDiffusion-All-Atom
2. Score the generated backbones to filter for realistic structures
3. Design a single sequence using 'multistate' LigandMPNN to fit both the inactive and active conformation
4. Predict the sequences using AlphaFold2 and 3 in both conformations

----

## System requirements

### Hardware

- A CUDA-compatible NVIDIA GPU is required for RFdiffusionAA, LigandMPNN, AF2 and AF3. Tested on NVIDIA L40S (48 GB) and H100 GPUs.
- The pipeline submits its GPU jobs to a [slurm](https://slurm.schedmd.com/) cluster. The default jobs ask for 1 GPU, 8 CPUs and 12-32 GB RAM each.
- Disk space: ~35 GB for the `Sparc` environment, ~13 GB for `Sparc_AF3`, ~5.3 GB of AF2 weights, ~14 GB for the RFdiffusionAA container and weights, and ~630 GB for the AF3 genetic databases (only needed if you install AF3 yourself; the pipeline runs AF3 in single-sequence mode).

### Operating system

- Linux only (x86_64). Tested on Red Hat Enterprise Linux 9.4 (kernel 5.14).

### Software dependencies

| Dependency | Tested version |
|---|---|
| conda (or mamba) | conda 24.7.1 |
| slurm | 24.11.5 |
| apptainer (for RFdiffusionAA) | 1.4.5 |
| CUDA | 12.4 (driver); conda env built with `--cuda 12.4` |

Main packages installed by `install_sparc.sh` into the `Sparc` environment (tested versions):

| Package | Version | Package | Version |
|---|---|---|---|
| python | 3.10.12 | pyrosetta | 2026.39 |
| jax / jaxlib (CUDA) | 0.6.0 | pytorch (CUDA) | 2.7.1 |
| dm-haiku | 0.0.17 | flax | 0.9.0 |
| optax | 0.2.8 | chex | 0.1.90 |
| ColabDesign | 1.1.3 | numpy | 1.26.4 |
| pandas | 2.3.3 | scipy | 1.15.2 |
| biopython | 1.88 | prody | 2.6.1 |
| rdkit | 2026.03.6 | openmm / pdbfixer | 8.6.0 / 1.12 |
| cudnn | 9.10.2 | cuda-nvcc | 12.9 |

External tools (tested versions):

| Tool | Version |
|---|---|
| RFdiffusion-All-Atom | `rf_se3_diffusion.sif` container and `RFDiffusionAA_paper_weights.pt` |
| LigandMPNN | LPDI-EPFL fork (batch symmetry residues/weights); checkpoint `ligandmpnn_v_32_030_25.pt` |
| AlphaFold2 | ColabDesign 1.1.3 with the `alphafold_params_2022-12-06` weights |
| AlphaFold3 | 3.0.1, python 3.12, HMMER 3.4, jax 0.4.34 |

----

## Installation

Clone this repository:

```bash
git clone https://github.com/LPDI-EPFL/sparc
cd sparc
```

SPARC requires a CUDA-compatible NVIDIA graphics card to run (see [System requirements](#system-requirements)). It was tested with CUDA version 12.4 on H100 and L40S graphics cards.

Installation can be done through Conda, or an alternative package manager such as Mamba. Note that this script installs PyRosetta, which requires a licence for commercial use.

Run `install_sparc.sh` from the repository root, where the pipeline looks for the software by default (to install it elsewhere, run the script from that directory and set `SPARC_SOFTWARE_DIR` to it before starting jupyter). It creates the `Sparc` conda environment (Python packages, PyRosetta and ColabDesign), registers it as the `Sparc` jupyter kernel, and downloads the AF2 weights into `params/` (approx 5.3 GB):

```bash
bash install_sparc.sh --cuda 12.4 --pkg_manager conda
```

This pipeline relies on software made by many other amazing people:

- RFDIffusionAllAtom (https://www.science.org/doi/10.1126/science.adl2528)
- LigandMPNN (https://www.nature.com/articles/s41592-025-02626-1)
- AlphaFold2 (https://www.nature.com/articles/s41586-021-03819-2)
- AlphaFold3 (https://www.nature.com/articles/s41586-024-07487-w)

AlphaFold2 is installed by default as part of the ColabDesign platform (https://github.com/sokrypton/ColabDesign)

The other tools used by the pipeline can be installed at the same time with the following flags. If you already have them installed, there is no need to reinstall but the install directories should be entered in params.py.

Note - the version of LigandMPNN installed has been modified to enable batch input of symmetry residues and weights. Recommend installing this version, or modifying run.py in your installation to enable this functionality.

| Flag | Installs | Location |
|---|---|---|
| `-l`, `--install_LigandMPNN` | LigandMPNN and its weights. Uses the `Sparc` environment | `LigandMPNN/` |
| `-r`, `--install_RFDaa` | RFDiffusion-All-Atom, its apptainer container and weights. Requires [apptainer](https://apptainer.org/docs/admin/main/installation.html) | `rf_diffusion_all_atom/` |
| `-a`, `--install_AF3` | AlphaFold3 in a separate `Sparc_AF3` environment (Python 3.12, HMMER) | `alphafold3/` |

To install everything:

```bash
bash install_sparc.sh --cuda 12.4 --pkg_manager conda -l -r -a
```

AlphaFold3 needs two more steps that the script cannot do for you:

- The model weights must be requested from Google, see [Obtaining Model Parameters](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters), and placed in `alphafold3/models/`.
- The genetic databases (approx 630 GB) are downloaded with `bash alphafold3/fetch_databases.sh alphafold3/databases`.

Once installed, activate the environment with `conda activate Sparc`. The pipeline finds the software where `install_sparc.sh` put it. To use existing installs instead (e.g. shared AF3 weights and databases), set their locations in the software section of `params.py`.

By default, the many large intermediate files are written to `working/` in the repository. On a cluster, point this to a scratch filesystem with `SPARC_WORKING_DIR`, or by setting `working_dir` in `params.py`.

### Typical install time

Rough estimates for a node with a ~100 Mbit/s-1 Gbit/s connection. Most of the time goes to the conda solve and to downloading weights and containers, so they vary a lot with network speed and with whether you use mamba, which solves much faster.

| Part | Download | Approx. time |
|---|---|---|
| `Sparc` environment (conda packages, PyRosetta, ColabDesign, jupyter kernel) | several GB of packages | 20-45 min (10-20 min with mamba) |
| AF2 weights | 5.3 GB | 5-15 min |
| LigandMPNN (`-l`) | ~120 MB weights | 1-3 min |
| RFdiffusion-All-Atom (`-r`) | 12.7 GB container + 1.3 GB weights | 15-40 min |
| AlphaFold3 (`-a`), environment and `build_data` | ~1-2 GB | 15-30 min |
| **Default install** | | **~30-60 min** |
| **Everything (`-l -r -a`)** | | **~1-2 h** |

Not included: getting the AF3 weights from Google (manual request) and the optional AF3 databases (~630 GB, several hours). `install_sparc.sh` prints its own run time when it finishes.

----

## Running the pipeline

The whole pipeline is run from one notebook, `run_sparc_design.ipynb` (kernel: `Sparc`). All settings are at the top; the notebook then runs the 6 steps in order, submitting each compute job (RFdiffusionAA, LigandMPNN, AF2, AF3) to slurm and waiting for it before running the next step:

| Step | Runs in the notebook | Slurm job |
|---|---|---|
| 1. Backbone generation | isomerise the retinal, set up the RFdiffusionAA sweep | `submission_scripts/rfdiffusion_aa.sh` |
| 2. Backbone scoring | score, filter and split the backbones (resumable) | - |
| 3. Multistate design | multistate pdbs, designed positions, LigandMPNN inputs | `multistate_mpnn.sh` |
| 4. AF2 | filter the AF2 predictions of both states | `af2.sh` |
| 5. AF3 prediction | AF3 inputs for the AF2-filtered designs, restart of unfinished predictions | `af3.sh` |
| 6. AF3 analysis | measure and filter the AF3 predictions of both states | - |

- Every step reads its inputs from the files written by the previous step, so after an interruption run the imports and settings cells and continue from the interrupted step.
- `TEST_RUN = True` (with a separate output directory, see Settings) runs a small version of the whole pipeline to check that everything works (about 15 minutes when GPUs are free).
- `SUBMIT = False` only writes the inputs, task file and slurm script of the next job and stops; submit it yourself with `sbatch submission_scripts/<script>.sh` (or only the first tasks with `sbatch --array=1-2 ...`).

### Expected run time (demo batch)

The demo is the test run (`TEST_RUN = True`) on the 13 example structures in `input/01_input_structure/`: 10 RFdiffusionAA tasks (20 backbones), 2 LigandMPNN sequences per design, a permissive AF2 filter, and 2 designs predicted with AF3. The times below were measured on NVIDIA L40S GPUs with free slurm nodes. They include model loading and JIT compilation, but not queue time.

| Step | Where | Demo batch | Approx. time |
|---|---|---|---|
| 1. Backbone generation: retinal isomerisation + sweep setup | notebook (CPU) | 13 structures | < 5 s |
| 1. RFdiffusionAA | slurm, 10 GPU tasks in parallel | 20 backbones (2 per task) | 2-3 min per task, ~2-8 min wall time |
| 2. Backbone scoring and filtering | notebook (CPU) | 20 backbones | ~20 s (~1 s per backbone) |
| 3. Multistate setup (design positions, LigandMPNN inputs) | notebook (CPU) | 4 designs | < 5 s |
| 3. LigandMPNN | slurm, 1 GPU task | 2 sequences per design | ~30 s (up to 2 min) |
| 4. AF2 (monomer + complex) and filtering | slurm, 1 GPU task | ~8 sequences | ~1-2.5 min |
| 5. AF3 prediction (single-sequence mode) | slurm, 2 GPU tasks (monomer, complex) | 2 designs | ~1.5 min |
| 6. AF3 analysis and filtering | notebook (CPU) | 2 designs x 2 states | < 5 s |
| **Total** | | | **~15-20 min** (plus slurm queue time) |

The notebook checks slurm every `POLL_SECONDS` (60 s), so each submitted step takes about one minute longer than the job itself.

A full run uses the default sweep, which has 520 RFdiffusionAA tasks (1,040 backbones from the 13 inputs), about 20-25 GPU-hours. Backbone scoring takes ~1 s per backbone (~15-20 min). The run time of the later steps depends on how many designs pass each filter, and the wall time depends mainly on how many GPUs the cluster gives you at once.

### Settings

- `params.py` - settings shared by all steps (directories, ligand, design variables, Lys/Glu positions). The notebook uses `params.config` and `params.paths`.
- `sparc/config.py` - `PipelineConfig` (incl. software install locations and conda environments in `ToolPaths`) and `PipelinePaths`, the location of every intermediate directory and log file.
- Step specific settings (diffusion sweep, filter thresholds, MPNN settings, ...) are set in the settings cell of the notebook.

For a test run without touching the default output, set `SPARC_WORKING_DIR`, `SPARC_OUTPUT_DIR` and `SPARC_SUBMISSION_DIR` before starting jupyter.

### Code structure

```
run_sparc_design.ipynb   the pipeline notebook
params.py                global settings
sparc/          the pipeline steps as classes (one module per step) + config and slurm helpers
utils/          general structure / analysis utilities, and the AF2 prediction script
input/          starting structures, retinal conformers and templates, RET-cis CCD for AF3
submission_scripts/   generated task files and slurm scripts
tests/          quick checks: python -m unittest discover tests
```

---

## What the pipeline does

## Alternative state generation

Our alternative state is a *heterodimer*. To generate this alternative state, we take as input a (presumed) monomeric retinal binding protein, where the retinal is in the dark (11-cis) conformation. To simulate the light (all-trans) conformation, we isomerise the retinal *in silico*, and examine where it clashes with the backbone.

With the isomerised structure, we use RFDiffusion-All-Atom to move (diffuse) part of the starting structure and resolve the clash with retinal. To create a heterodimer, we also simultaneously diffuse a new polypeptide to bind to the newly exposed PPI interface on the protein.

For our proteins, the starting structures are 5 helical bundles, and the new polypeptide is a 6th helix. Because RFDiffusion-All-Atom cannot accept multiple protein chains, the new polypeptide is generated as an extension to the original protein, and then split into two chains in post-processing.

----

## Backbone scoring

For backbone scoring, we pull all of the generated backbones and score for clashes and contacts to retinal, and the extent of changes to the starting structure using RMSD and LDDT. 

----

## Multistate sequence design

We design a single sequence to the two states using MPNN. This step is still under optimisation, but currently we are experimenting with using LigandMPNN to do the multistate sequence design. This enables MPNN to be aware of the ligand for design.

### Selecting residues for design

Residues are selected for design using two selections.

First - an LDDT measurement between the two conformations. This is a measurement of the local changes to each residue. If the residue is found to have a high level of local changes, it is selected for design.

Second - to enable better packing of the retinal in both conformations, all the residues within 5 A of the retinal (as measured in the inactive conformation) are selected for design.

### 'Multistate' design

Multistate design is achieved by tying the residues of the two conformations of the protein together, as if we were designing a homodimer. The additional polypeptide (6th helix) is designed only in the active (bound) conformation.

The weight of the tied positions can be biased towards the active or inactive conformation. For now, it is equal (0.5:0.5).

### Residue biases

Some residue biases are imposed on residues that contact the retinal. This is because LigandMPNN has shown poor selection of residues for residues contacting the ligand in the past.

----

## Prediction of active and inactive models

Sequences are predicted in both conformations (inactive - monomeric, and active - heterodimeric) using AF2 and AF3

### AF2

AlphaFold2 has no awareness of the ligand, but the predictions are very fast. We predict both conformations with AF2 first to roughly filter out the promising sequences. 

Filtering here is only on pLDDT and RMSD to active and inactive conformations.

### AF3

Sequences that pass prediction with AF2 are then predicted with AF3. Here, we can predict the protein:ligand complex.

For this, we measure whether the retinal is in the correct conformation in the inactive and active states. AF3 cannot fix the ligand conformation, so a large variety of 'isomers' are producted during prediction. Currently, we have to filter out the correct isomer for the given state.

We also perform several measurements to check that the ligand binding site is still arranged properly.

