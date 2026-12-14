# QMugs

## Directory Layout
```
qmugs
|
├── figs                                   # functions to plot things
|   ├── density_matrix_visualizers.py      # density matrix heatmaps
|   ├── density_visualizers.py             # electron density point clouds and isosurfaces
|   ├── dipole_moment_visualizers.py       # dipole moment vectors and parity plots
|   ├── metrics_visualizers.py             # error metrics vs. molecule size
|   └── schur_decoder_visualizers.py       # block error vs k, pivots and latent norms
|
├── scripts                                # SLURM scripts, one subdirectory per machine
|   ├── dcc                                # Duke Compute Cluster
|   |   ├── qmugs_densmat_dcc.sh           # runs training
|   |   ├── qmugs_figs_dcc.sh              # runs figures given a previous inference run
|   |   ├── qmugs_inference_dcc.sh         # runs inference
|   |   ├── qmugs_pre_dcc.sh               # runs data preprocessing to prep for training
|   |   ├── qmugs_schur_dcc.sh             # runs training with the Schur decoder
|   |   ├── qmugs_schur_pre_dcc.sh         # runs data preprocessing for the Schur decoder
|   |   ├── qmugs_schur_inference_dcc.sh   # runs inference with a Schur decoder model
|   |   ├── qmugs_schur_figs_dcc.sh        # runs standalone figures, Schur or dense
|   |   └── test.sh                        # tests environment and package setup
|
├── schur_long                             # restart card, segment driver and report of the 400-epoch Schur run
├── slurm_output                           # SLURM logs, one subdirectory per job type
├── utils
|   ├── download_data.json                 # data download config, UPDATE THIS to point to your own directories
|   ├── download_data.py                   # Python wrapper for data download functions
|   ├── download_data.sh                   # shell script to run the data download
|   ├── inference_utils.py                 # utilities used only by the inference path
|   └── utils.py                           # utilities, importantly including density matrix pre/post-processing
|
├── figs.py                                # Python script to run figure plotting
├── qmugs_densmat.json                     # HydraGNN configuration for the learning task
├── qmugs_schur.json                       # HydraGNN configuration for the Schur decoder
├── qmugs_densmat_inference.py             # Python script to run inference on a trained model
├── qmugs_densmat_train.py                 # Python script to run preprocessing or training
├── qmugs.py                               # Python file containing QMugsDataset and QMugsInference
├── requirements.txt                       # QMugs-specific dependencies
└── README.md

```
Archived on 2026-10-21 to `/work/xw262/HydraGNN_archive/` (see its `README.md` and `MANIFEST.tsv`): `eda.py` and `eda/`, `scripts/perlmutter/`, `sync_checks/`, `schur_decomp_test.py`, `schur_decoder_test.py`, `scan_dataset_health.py`, `inspect_checkpoints.py` and their DCC scripts. The README sections below that describe them refer to the archived copies.
---

## Dev Reminders for Perlmutter

### Module Loading and Environment Activation
Before doing anything, make sure the correct modules are loaded on the machine. From the HydraGNN root directory, run
```
source installation_DOE_supercomputers/module_loads_perlmutter.sh
load_perlmutter_modules "12.9"
module -t list | sort
```

Activate the `conda` environment by running
```
conda activate HydraGNN-Installation-Perlmutter/hydragnn_venv/
```

The `psi4` package only supports downloading via `conda`. With the `conda` environment activated and all other HydraGNN dependencies installed, run:
```
conda install psi4 python=3.11 -c conda-forge
```

Navigate to the `qmugs/` directory to run the code:
```
cd examples/qmugs
```

### Environment Setup
Set up the `conda` environment by running
```
bash installation_DOE_supercomputers/hydragnn_installation_bash_script_perlmutter.sh
conda activate HydraGNN-Installation-Perlmutter/hydragnn_venv/
python -m pip install -e . --no-deps
```
Note the `--no-deps` flag avoids reinstalling possibly incompatible versions of torch family modules after compatible ones have been installed by the installation script. 

---

## Dev for Duke Compute Cluster (DCC)

### Module Loading and Environment Activation
Before doing anything, make sure the correct modules are loaded on the machine. From the HydraGNN root directory, run
```
source installation_other/module_loads_dcc.sh
load_dcc_modules "12.8"
module -t list | sort
```

Activate the `conda` environment by running
```
conda activate /hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv
```

Always load the modules BEFORE activating the environment. `load_dcc_modules` begins with `module purge`, which unloads `Anaconda3` and tears down the `conda` shell function; running it after activation silently leaves you on the system Python. Unlike on Perlmutter, `psi4` is installed by the installation script and needs no separate `conda install` step.

### Environment Setup

Set up the `conda` environment by running
```
bash installation_other/hydragnn_installation_bash_script_dcc.sh
conda activate /hpc/group/youlab/$USER/HydraGNN-Installation-Duke-Compute-Cluster/hydragnn_venv
python -m pip install -e . --no-deps
```
Note the `--no-deps` flag avoids reinstalling possibly incompatible versions of torch family modules after compatible ones have been installed by the installation script. 

The environment is built under `/hpc/group/youlab/$USER/`, NOT inside the repository as on Perlmutter. This is not a preference: the VAST filesystem backing `/work` rejects filenames containing `*`, `?`, `:`, or `|`, and `psi4` ships basis sets named e.g. `6-31g**.g94`, so it cannot be installed there. Override with `INSTALL_ROOT` if needed. See `references/dcc_info/perlmutter_to_dcc_transfer.md`. 

---

## Learning Task Configs

Since the upstream sync with ORNL/HydraGNN (named data schema, #527), HydraGNN itself no longer
reads `Variables_of_interest`. This example still does: `output_names` selects the task variant,
`output_dim` is the padded head width (or the Schur decoder's stub width), and `mask_output_loss`
configures masking. `input_node_features`, `output_index`, `type` and `denormalize_output` are kept
for the record but are no longer read. `qmugs_densmat_train.py` builds the top-level `Variables`
section HydraGNN requires from `output_names` and N_pad (`utils.density_matrix_variables`), writes
it into the saved config, and applies it to stored samples through `utils.DensityMatrixDataset`,
which reproduces the old load-time transform (x = atomic number, y and y_loc per head, compact
masks), so pickles preprocessed before the sync load unchanged.

### Learning total density (alpha + beta)
For learning the total density matrix, set `config.json` as follows:
```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [4008004],
    "output_names": [
        "density_matrix"
    ],
    "type": ["graph"],
    ...
}
```

### Delta learning total density
For delta learning the total density with the promolecular density matrix as a baseline, set `config.json` as follows:

```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [4008004],
    "output_names": [
        "density_matrix_delta"
    ],
    "type": ["graph"],
    ...
}
```

The preprocessing path requires `--artifacts_dir` and saves unpadded promolecular density matrices as float32 NumPy files under `artifacts_dir/promolecular_density_matrices/<chembl_id>/conf_<conformer_id>.npy`. Training targets are padded total-density deltas, while inference and figures add the stored promolecular baseline back before computing metrics or downstream physical quantities.


### Learning only the upper triangle
To learn only the upper triangle of the total density, set `config.json` as follows:

```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [2005003],
    "output_names": [
        "density_matrix_uptr"
    ],
    "type": ["graph"],
    ...
}
```

To delta learn only the upper triangle of the total density, set `config.json` as follows:

```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [2005003],
    "output_names": [
        "density_matrix_delta_uptr"
    ],
    "type": ["graph"],
    ...
}
```


### Learning alpha and beta separately

For learning alpha and beta density matrices separately, set `config.json` as follows:
```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0, 1],
    "output_dim": [4008004, 4008004],
    "output_names": [
        "alpha_density_matrix",
        "beta_density_matrix"
    ],
    "type": ["graph", "graph"],
    ...
}
```


### Masking
NOTE: the padded region is by default masked out from the train, validation, and test losses. The `mask_output_loss` configuration only determines how the train and validation losses are further masked, and does NOT affect the test loss. 

The `data.y_mask` attribute stores this further train and validation mask. The `data.y_test_mask` attribute stores the default mask for the train and validation losses and the only mask for the test loss. 


### Specifying output constraints

**Not implemented (checked 2026-10-22).** `output_constraint_selection` in
`hydragnn/models/utils/model.py` is a stub and is never called, so the `output_constraints` key
below has no effect. For a trace constraint use `density_matrix.trace_normalization` (dense head)
or `SchurDecoder.trace_normalization`; see "Trace normalization" and "Composite loss terms". The
original description follows.

The density matrix learning pipeline supports 2 forms of output constraints. By "output constaints",
we mean constraints applied on the output of the last output head of the network before loss computation, such that the network architecture remains identical. 

For learning the total density matrix (full or upper triangle), the `trace_norm` constraint is implemented, which normalizes the trace of the output to equal the number of electrons in the molecule. 

```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [4008004],
    "output_names": [
        "density_matrix"
    ],
    "output_constraints": [
        ["trace_norm"]
    ],
    "type": ["graph"],
}
```

For delta learning the total density matrix (full or upper triangle), the `trace_zero` constraint is
implemented, which zeros out the trace of the delta matrix, as the promolecular and total density
matrices are expected to have equal trace.

```
"Variables_of_interest": {
    "input_node_features": [0],
    "output_index": [0],
    "output_dim": [4008004],
    "output_names": [
        "density_matrix_delta"
    ],
    "output_constraints": [
        ["trace_zero"]
    ],
    "type": ["graph"],
    ...
}
```

### Overlap matrix and electron count in the dataset

The electron count of a density matrix is the trace of the overlap matrix times the density
matrix, not the plain trace. The trace constraint and the overlap-weighted losses therefore need
the atomic orbital overlap matrix and the number of electrons of each conformer. Two optional
fields hold them:

- `overlap_upper_triangle`: the row-major upper triangle of the overlap matrix, float32, zero
  padded exactly like `promolecular_upper_triangle` (length 320400 at a padding of 800). It comes
  from `psi4.core.MintsHelper(wfn.basisset()).ao_overlap()`, in the same orbital order as the
  stored density matrix.
- `n_electrons`: the number of electrons described by the density matrix, int32. This is the sum
  of atomic numbers minus the charge minus the core electrons that def2-SVP replaces by an
  effective core potential (28 for iodine, none up to krypton). It is checked against the number
  of alpha plus beta electrons of the wavefunction when it is written. Using the plain sum of
  atomic numbers would be wrong by 28 for every molecule containing iodine.

Both fields add about 1.3 MB per conformer. Datasets without them still work everywhere; the
metrics below are then skipped with one warning.

**Adding the fields to an existing dataset.** `utils/add_overlap.py` reads every pickle of a
dataset, opens its wavefunction from the stored `wfn_path`, attaches the two fields and writes the
pickle to the same relative path under a new directory. The meta files are copied unchanged, so the
splits and the sample order are the same. It refuses to write into a non-empty directory. From
`examples/qmugs/`:

```
ADD_OVERLAP_SOURCE=/work/$USER/qmugs/QMugs001_max800_delta_uptr_decodercmp.pickle \
ADD_OVERLAP_DESTINATION=/work/$USER/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle \
ADD_OVERLAP_ELECTRON_COUNT_TOLERANCE=1e-5 \
sbatch scripts/dcc/qmugs_add_overlap_dcc.sh
```

The source pickle in this example, `QMugs001_max800_delta_uptr_decodercmp.pickle`, was deleted on
2026-10-28 after the `_overlap` pickle was verified to hold the same split
(`logs/baselines/split_QMugs001_max800.json`); the command is kept as the record of how the
`_overlap` pickle was made.

With `ADD_OVERLAP_CHECK_ONLY=1` nothing is written except the log directory.
`ADD_OVERLAP_MAX_SAMPLES` limits the number of conformers per split, for tests.

**Storing the fields during preprocessing.** `qmugs_densmat_train.py --store_overlap_matrix`
attaches the same two fields in `QMugsDataset._mol_to_graph`. The DCC preprocessing scripts set it
with `SCHUR_STORE_OVERLAP=1` (`qmugs_schur_pre_dcc.sh`) or `STORE_OVERLAP=1` (`qmugs_pre_dcc.sh`).
Both routes use the same helpers, `overlap_matrix` and `number_of_electrons` in `utils/utils.py`,
and write identical fields. Preprocessing with `--max_density_matrix_size` reads
`eda/densmat_eda.json`.

**Ground-truth checks.** For every conformer, `utils/add_overlap.py` evaluates the quantities
below on the true density matrix: once from the wavefunction in float64, and once from the stored
float32 fields as the model sees them. Per-conformer rows go to `ground_truth_checks.csv` and
per-split statistics to `summary.json`, both in `logs/qmugs-add-overlap-<jobid>/`:

- the electron count error;
- the closed-shell idempotency defect, and the alpha and beta defects for open-shell cases;
- the natural occupations, which are the eigenvalues of the overlap-symmetrized density matrix;
- the overlap-weighted error of the promolecular baseline;
- the smallest eigenvalue of the overlap matrix, and the largest deviation of its diagonal from 1.

**Inference metrics.** When the dataset stores the overlap matrix, `QMugsInference` adds these
metrics, for the Schur decoder and the dense head alike, all computed in float64:

| metric | definition |
|---|---|
| `electron_count_error` | trace of overlap times predicted density matrix, minus the number of electrons (signed, in electrons) |
| `electron_count_relative_error` | absolute value of the above divided by the number of electrons |
| `true_electron_count_error` | the same for the true density matrix, a data check |
| `s_metric_relative_error` | square root of tr(R S R S) / tr(D S D S), with R the prediction error, S the overlap matrix and D the true density matrix |
| `idempotency_relative_defect` | Frobenius norm of (predicted times overlap times predicted minus twice predicted), divided by the Frobenius norm of the true density matrix |
| `true_idempotency_relative_defect` | the same for the true density matrix |

`trace_error` remains the plain trace and is not the electron count.

**What to expect.** On 9 test conformers (3 per split), the true density matrices gave electron
count errors below 6e-7 and idempotency defects of 5e-8 to 7e-8. Occupations were all within 4e-8
of 0 or 2, and there were no fractional occupations. The promolecular baseline has an
overlap-weighted error of about 0.55. The 2026-10-21 calibration on the epoch-391 Schur model gave
an electron count error of about -37 electrons, an overlap-weighted error of 0.388 and an
idempotency defect of 0.546.

### Raw data location

`utils/download_data.json` has two directory keys:

```
"data_dir": "/work/xw262/qmugs",
"qmugs_data_dir": "/cwork/xw262/qmugs",
```

`data_dir` is where preprocessing writes `<modelname>.pickle` and where training reads it.
`qmugs_data_dir` is where preprocessing reads the raw QMugs files: `tarball_assignment.csv`, `wfns/`
and `structures/` (`QMugsDataset.__init__` in `qmugs.py`). Without `qmugs_data_dir`, the raw files
are read from `data_dir`, as before 2026-10-29. The inference scripts take the raw directory
separately, as `QMUGS_DATA_DIR`, which defaults to `/cwork/$USER/qmugs`. It is needed only for the
dipole and electron-density checks and for bonds in figures.

**History.** The raw data was moved from `/work` to `/cwork` on 2026-10-29. Every item was checked
for an identical file list and sizes, plus 50 sampled checksums (`logs/move-raw/verify/`). A 0.01%
subset was then preprocessed from both locations, and the two datasets were identical in every
sample and field, apart from the stored root of `wfn_path` (`logs/move-raw/compare_equivcheck.py`).
Datasets preprocessed before the move store `wfn_path` under `/work`. Inference falls back to
`QMUGS_DATA_DIR` for them and logs a warning once.

**What to expect.** `/cwork` is purged after 75 days by modification time, so the raw data becomes
purge-eligible around 2027-01-12. After that, preprocessing and the downstream inference checks need
a re-download (URLs in `download_data.json`). Training and the matrix metrics read only the
preprocessed datasets.

**Known issue.** `qmugs.py` stores `natoms = torch.IntTensor(number of atoms)`, which is an
uninitialized int32 tensor with one entry per atom, not the atom count. This affects every dataset
so far. Nothing in the pipeline reads the field: inference and figures use `natoms_int`, and the
only readers in `hydragnn/` are the EScAIP and UMA models. It is not fixed yet.

### Nested datasets

The default preprocessing draws its molecules with `random.sample` over the molecules below the
size cap. Two datasets with different fractions or caps therefore share no structure: a molecule in
the test set of one can sit in the training set of another, so results on different datasets are
not comparable. The nested split is an opt-in alternative for building a family of datasets that
are comparable.

Every molecule ID in `tarball_assignment.csv` is sorted and shuffled once with the fixed seed (0).
A molecule's position in that order fixes its label: positions ending in 0 to 7 (modulo 10) are
train, 8 is validation, 9 is test. The dataset for fraction p and cap c is the set of molecules
whose position is below p times the number of molecules (665,911) and whose density matrix size,
from `eda/densmat_eda.json`, is at most c. Consequently:

- the 1% set is contained in the 5% set, which is contained in the 10% set, at every cap;
- the cap 500 set is contained in the cap 800 set, which is contained in the cap 1600 set, at
  every fraction;
- a molecule has the same label in every dataset that contains it.

These datasets are not nested with `QMugs001_max800_delta_uptr_decodercmp_overlap`, which was
drawn with the default split. The 1,608 molecules without a size entry in `eda/densmat_eda.json`
are skipped, as in the default path.

It is turned on with `--nested_split`, which `qmugs_densmat_train.py` accepts only together with
`--preonly --streaming_preonly`, so it cannot affect a training run. The selection is
`QMugsDataset._nested_train_val_test_ids` in `qmugs.py`. It requires `--perc_train=0.8` and a
size cap. The SLURM script builds seven datasets, one per array index:

```bash
sbatch --array=0 scripts/dcc/qmugs_nested_pre_dcc.sh        # one dataset
sbatch --array=1-6%2 scripts/dcc/qmugs_nested_pre_dcc.sh    # the rest, two at a time
sbatch scripts/dcc/qmugs_check_nested_dcc.sh                # checks, see below
```

| index | dataset | fraction | cap | molecules (train / val / test) |
|---|---|---|---|---|
| 0 | `QMugs001_max500_delta_uptr_nested` | 0.01 | 500 | 2120 / 274 / 257 |
| 1 | `QMugs005_max500_delta_uptr_nested` | 0.05 | 500 | 10594 / 1334 / 1341 |
| 2 | `QMugs01_max500_delta_uptr_nested` | 0.10 | 500 | 21217 / 2646 / 2642 |
| 3 | `QMugs001_max800_delta_uptr_nested` | 0.01 | 800 | 4964 / 617 / 609 |
| 4 | `QMugs005_max800_delta_uptr_nested` | 0.05 | 800 | 24810 / 3099 / 3093 |
| 5 | `QMugs01_max800_delta_uptr_nested` | 0.10 | 800 | 49647 / 6180 / 6208 |
| 6 | `QMugs001_max1600_delta_uptr_nested` | 0.01 | 1600 | 5302 / 664 / 663 |

The molecule counts were computed by calling `_nested_train_val_test_ids` on the real molecule IDs
on 2026-10-28. Each molecule has up to three conformers.

**What each dataset holds.** The same fields as a dataset from `qmugs_schur_pre_dcc.sh` with
`SCHUR_STORE_OVERLAP=1`: the delta target as a padded upper triangle, the promolecular upper
triangle, the overlap matrix, the number of electrons and the orbital metadata. The padding width
is the cap. The dataset is written to `/work/$USER/qmugs/<name>.pickle` and its promolecular
matrices to `/work/$USER/artifacts/DCC_MODEL-<name>_DATA-<name>`. `nested_split.json` inside the
dataset folder records the definition, the counts, and every selected molecule with its position,
label and size.

**Training on them.** Set `SCHUR_MODELNAME` to the dataset name. The cap 500 and cap 800 datasets
work with `qmugs_schur.json` as it is, since its `max_basis_dim` is 800. The cap 1600 dataset needs
`max_basis_dim` of at least 1600 in the training config.

**What to expect.** The measured 1% cap 800 default dataset is 74.7 GB, plus 21.6 GB of
promolecular matrices. Scaling by molecule count and padded triangle size gives roughly 13, 63 and
126 GB for the cap 500 sets, 75, 374 and 747 GB for the cap 800 sets, and 320 GB for the cap 1600
set, plus about 460 GB of promolecular matrices in total. The old 10% cap 800 dataset took 8 hours
on one node. `utils/check_nested_split.py`, run by `qmugs_check_nested_dcc.sh`, checks the
following and exits 1 on any failure:

- it recomputes each `nested_split.json` from its definition;
- it reads every sample and compares the molecules with the record;
- it compares the electron count from the stored matrices with the stored number of electrons, on
  a few samples per split, to 1e-5;
- it checks the nesting and the labels across all datasets present.

## Schur Decoder

The Schur decoder replaces the dense output head with a sequential construction that builds the
density matrix one atomic orbital at a time. At step `k` the network predicts two latents,
`z_k` and `alpha_k`, and the matrix grows by bordering its leading principal submatrix:

```
c_k = D_{k-1} z_k,    d_k = z_k^T c_k + delta_k,    delta_k = f(alpha_k) >= 0
```

By Theorem 2.1 of `references/schur_decoder.tex` the result is positive semidefinite for *any*
`z_k` and any nonnegative `delta_k`, so constraints (1) and (3) of Section 3.1 — symmetry and
PSD — hold structurally rather than by penalty, and no pseudoinverse is ever formed. Constraint
(2), trace normalization against the AO overlap, is **not** implemented for the decoder.

Three heads, all shared across every step and every molecule, supply the latents: the `d_1` head
of Section 5.2, the `z_{k,i}` head of Section 5.3, and the `alpha_k` head of Section 5.4.

### Using the Schur decoder

Use `qmugs_schur.json`, or add a `SchurDecoder` block to your own config as a sibling of
`Architecture`, `Variables_of_interest` and `Training`:

```
"SchurDecoder": {
  "enable": true,

  "conditioning_type": "concat",
  "use_sequence_position": true,
  "condition_z_on_graph": false,

  "orbital_dim": 64,
  "orbital_hidden_dims": [128],
  "global_dim": 32,
  "global_hidden_dims": [64],
  "z_hidden_dims": [128, 128],
  "alpha_hidden_dims": [128, 128],
  "d1_hidden_dims": [64],
  "num_radial_basis": 16,
  "radial_cutoff": 10.0,
  "f": "softplus",
  "alpha_bias_init": -2.0,

  "target": "delta",
  "routing": "teacher_forcing",
  "supervision": "joint",
  "chunk_width": null,
  "epochs_per_chunk": 1,

  "w_schedule": "per_entry",
  "step_normalization": "entry_count",
  "z_regularization_weight": 0.0,
  "delta_regularization_weight": 0.0,

  "z_row_chunk": 128,
  "checkpoint_z_head": true,
  "max_basis_dim": 800,
  "report_stride": 50
}
```

Setting `"enable": false`, or leaving the block out entirely, leaves the run behaving exactly as
it does today. Starting from `qmugs_densmat.json`, four things change:

1. add the `SchurDecoder` block;
2. set `"output_dim": [1]` and `"dim_headlayers": [32]`. The Base output head is never called
   once the decoder is attached, and this is what makes it free. It also removes the
   `Linear(10000, 2005003)` the dense configuration carries, which alone is 2e10 parameters;
3. keep `"output_names"` as it is. All four variants work: the decoder unpads each molecule to
   its own `n_basis`, accepts either the square or the upper-triangle layout, and rebuilds the
   total from `y + D_pro` when the name is a delta variant. `qmugs_schur.json` ships with
   `"density_matrix_delta_uptr"` so that it can share a dataset with the dense-head route;
4. set `"batch_size": 8` and `"continue": 0`.

### Configuration keys

| key | reference | meaning |
|---|---|---|
| `enable` | — | false leaves the run on the existing dense head |
| `conditioning_type` | 5.2-5.4 | how metadata and the graph enter the heads; only `concat` is implemented |
| `use_sequence_position` | — | append `k / n_basis` to the per-orbital vector |
| `condition_z_on_graph` | 5.3 | concatenate the graph vector into the `z_{k,i}` head; off by default |
| `orbital_dim`, `orbital_hidden_dims` | — | the per-orbital projection shared by all three heads |
| `global_dim`, `global_hidden_dims` | 5.1 | the per-molecule projection of the pooled embedding and the molecular scalars |
| `z_hidden_dims` | 5.3, Eq. 12 | hidden widths of the `z_{k,i}` head |
| `alpha_hidden_dims` | 5.4, Eq. 13 | hidden widths of the `alpha_k` head |
| `d1_hidden_dims` | 5.2, Eq. 11 | hidden widths of the `d_1` head |
| `num_radial_basis`, `radial_cutoff` | 5.3 | fixed Gaussian basis on the interatomic distance |
| `f` | 3.4 | the nonnegative map giving `delta_k = f(alpha_k)`; `softplus` or `exp` |
| `alpha_bias_init` | — | initial bias of the final layer, so `delta_k` starts near the median target diagonal |
| `target` | 3.5, Eq. 17 | `total` compares against `D`, `delta` against `D - D_pro` |
| `routing` | 6.4 | `teacher_forcing` or `free_running` |
| `supervision` | 6.1-6.3 | `joint`, `semi_sequential` or `per_step` |
| `chunk_width`, `epochs_per_chunk` | 6.3 | the window of steps supervised, and how many epochs it is held |
| `w_schedule` | 4.2 | the step weights `w_k`; `uniform` weights each step equally, `per_entry` each matrix entry |
| `step_normalization` | 4.2 | the per-step normalization `N_k`; `entry_count` is `1/(2k+1)` |
| `z_regularization_weight`, `delta_regularization_weight` | 4.3 | the two penalty weights, both 0 by default |
| `z_row_chunk`, `checkpoint_z_head` | — | memory controls for the pair head |
| `max_basis_dim` | — | conformers larger than this are skipped and logged |
| `report_stride` | — | one diagnostic line every this many calls to `loss()`; `0` silences it |
| `trace_normalization` | 2.2, Thm. 2.1 | scale each prediction to the number of electrons after the last step; `false` by default, needs the overlap dataset and `joint` supervision |

**How each head is conditioned.** The reference leaves "metadata" and the graph open in
Equations 11-13. This implementation resolves them as concatenation followed by an MLP, in three
stages. First a per-orbital vector, built once per molecule:

```
v_orbital = MLP_orb( [ v[j(k)], onehot(l), onehot(index within shell),
                       onehot(shell within atom), onehot(species), k / n_basis ] )
```

where `j(k)` is the atom carrying orbital `k` and `v[j(k)]` is that atom's node embedding out of
the message-passing trunk. The `k / n_basis` channel is not in the reference; it is there because
Section 10.3 of `logs/qmugs-schur-diagnostics/schur_decomp_test.md` found the difficulty of a step
to be a strong function of `k/K` — the median `||z_k||` runs from 0.70 in the first tenth of the
sequence to 0.028 in the last twentieth. Drop it with `"use_sequence_position": false`.

Second a per-molecule vector, which is how the graph and the a priori metadata enter:

```
g = MLP_global( [ G, n_atoms / 100, n_basis / 1000, charge, multiplicity ] )
```

Third the heads themselves:

```
d_1     = f( MLP_d1(    [ v_orbital[0], g ] ) )
alpha_k =    MLP_alpha( [ v_orbital[k], g ] )
z_{k,i} =    MLP_z(     [ v_orbital[k], v_orbital[i], rbf(|r_{j(k)} - r_{j(i)}|) ] )
```

The graph vector `g` is left out of the `z_{k,i}` head by default. Section 5.3 says the pair of
node embeddings are the primary inputs, "with the rest of `G` present only as auxiliary
information if needed... the hope is that the encoder already injected this information into
`v^{j(k)}` and `v^{j(i)}`". It is also the one input that would be broadcast across all `K^2`
pairs, adding about 82 MB to the concatenated pair tensor at `K = 800` for no new information.
Set `"condition_z_on_graph": true` to include it.

To change the parametric form of the conditioning, edit the `conditioning()` and
`conditioning_dim()` methods on the relevant head in
`hydragnn/decoders/schur/heads.py`. Each head's first linear layer is sized from
`conditioning_dim()`, so the two cannot drift apart without an immediate shape error, and
`schur_decoder_test.py` checks that they agree across the width options. The natural second form
to try is FiLM, `h <- (1 + scale(g)) * h + shift(g)`, which conditions the `z_{k,i}` head on `g`
without widening the `K^2`-row tensor at all; `Base._ensure_graph_conditioner` in
`hydragnn/models/base.py` is an existing implementation to copy the shape of.

**Choosing `target`.** Theorem 2.2 runs the recursion on the total matrix whichever target is
chosen, because Equation 17's `(D_pro_{k-1} + Delta D_{k-1})` is just `D_{k-1}`. The same latents
therefore produce both, and the residual is literally the same matrix:

```
Delta D_hat - Delta D = (D_hat - D_pro) - (D - D_pro) = D_hat - D
```

So under MAE with `entry_count` normalization the two settings agree to the last bit. The choice
starts to matter as soon as the loss or the metric depends on the target's own magnitude: a
relative error, where `||Delta D||` is much smaller than `||D||`, or a target-dependent `N_k` or
weight matrix `W`. Those settings are the natural follow-up and are not implemented yet. The
delta-relative error is logged either way, since it is the more demanding number.

`"target": "delta"` requires a dataset preprocessed with `--density_matrix_delta`, which is what
stores the promolecular baseline in the batch.

**Choosing `routing`.** Teacher forcing feeds the ground-truth `D_{k-1}` into `c_k = D_{k-1} z_k`;
free running feeds the model's own reconstruction. Teacher forcing is far better conditioned,
being linear in `z_k` given the true block, but the trained model then has an exposure gap when
it has to run autoregressively at inference. Free running has no gap, since training and
inference compute the same thing, but it propagates every step's error into the next through
`dc_k = dD_{k-1} z_k`, which is what Section 10.5 of the diagnostics measured. Section 6.4 of the
reference recommends the obvious curriculum: teacher forcing first, then free-running fine
tuning. Note also that only the free-running reconstruction carries the PSD guarantee; each
teacher-forced step block is PSD, but the assembled teacher-forced matrix is not the output of
any single valid recursion.

**Choosing `supervision`.** All three schemes read off the same forward pass and differ in which
steps carry nonzero `w_k` in a given epoch:

| mode | reference | active window per epoch |
|---|---|---|
| `joint` | 6.1 | all `k`, every epoch |
| `semi_sequential` | 6.3 | a contiguous window of `chunk_width` steps, advancing every `epochs_per_chunk` epochs |
| `per_step` | 6.2 | the same with `chunk_width` fixed at 1 |

This is the curriculum reading of Section 6.2 — run the decoder, take the loss against `D_k`,
backpropagate until convergence, then increment `k` — with "until convergence" realized as
`epochs_per_chunk`. All three take one optimizer step per batch. The two non-joint modes detach
the recursion at window boundaries, which makes them *cheaper* than `joint`, not more expensive.
The literal reading of Section 4.2(3), several optimizer steps inside one batch, would need
`retain_graph=True` once per window and is not implemented.

### Running it on DCC

The Schur task has its own SLURM scripts, with their own config, checkpoint directory and shell
variables. They **share a dataset** with the dense-head route, which is what makes the two
comparable:

```
sbatch scripts/dcc/qmugs_schur_pre_dcc.sh     # preprocessing, writes QMugs001_max800_delta_uptr_decodercmp
sbatch scripts/dcc/qmugs_schur_dcc.sh         # training
```

`scripts/dcc/qmugs_pre_dcc.sh` writes that same dataset and the same artifacts directory, so
**run one of the two preprocessing scripts, not both**. They are separate entry points only
because each route has its own config file, and they are interchangeable because preprocessing
reads exactly four things from the config, on which `qmugs_densmat.json` and `qmugs_schur.json`
agree: `Architecture.radius`, `Architecture.max_neighbours`,
`Variables_of_interest.output_names` and `Variables_of_interest.mask_output_loss`. Change any of
those in one config and the two routes stop sharing a dataset.

One dataset serves both because `_mol_to_graph` attaches the per-orbital metadata to every
conformer regardless of task, and the delta output name additionally stores the promolecular
upper triangle. The dense head reads `y` (which is `Delta D`); the decoder reads `y` plus the
promolecular triangle and rebuilds the total before its recursion.

**Preprocessing must be re-run** before the first training job. The decoder reads four
per-orbital fields that older pickled datasets do not carry, and the one-hot widths and species
list are derived from the dataset rather than assumed. Training stops with an explicit error
naming the missing metadata keys if the dataset predates this change. `SCHUR_MODELNAME` must
agree between the two scripts, since it is the on-disk dataset name, and
`SCHUR_MAX_DENSITY_MATRIX_SIZE` should be at or below `max_basis_dim` in the config so that
conformers are filtered at load time rather than skipped inside the decoder.

**Comparing the two decoders.** With the shared dataset the remaining difference is the loss
itself: the dense head takes a plain MAE over the unpadded upper triangle, while the decoder
takes the per-step form of Section 4.2. Setting `"w_schedule": "per_entry"` collapses the
per-step form exactly to the plain full-matrix MAE, which differs from the dense head's
upper-triangle MAE only by the constant factor `K^2 / T(K)` of about 2. `qmugs_schur.json`
ships with `per_entry` and `"target": "delta"` for that reason. Leave `"w_schedule": "uniform"`
only when the point is the decoder's own objective rather than a head-to-head comparison.

The three settings most worth sweeping are exposed as command line overrides, so a sweep needs
no config edits and the saved config still records what actually ran:

```
SCHUR_ROUTING=free_running SCHUR_SUPERVISION=per_step sbatch scripts/dcc/qmugs_schur_dcc.sh
```

The run name records all three, so sweep points do not overwrite each other's logs.

Note that the training script sets `HYDRAGNN_USE_FSDP=0`, against 1 in the dense-head script.
The decoder is attached by composition around the backbone and its unused Base heads are frozen
so that DDP with `find_unused_parameters=False` accepts them; sharding the wrapper under FSDP is
untested.

### What to expect

- *Memory.* The recursion grows the matrix out of place, so the retained autograd graph is about
  `K^3 / 3` floats per molecule: 288 MB at `K = 600` and 683 MB at `K = 800` in fp32. `batch_size`
  is the lever; 4 to 8 is the working range. Typical QMugs conformers sit at `K` of 300 to 600,
  four to eight times cheaper than the worst case.
- *Throughput.* The recursion is `K` sequential steps of a few small operations each, so it is
  latency bound rather than compute bound: roughly 0.6 s per batch at `K = 800` with
  `batch_size` 8. If that becomes the binding cost, the fix is to run one masked loop over the
  whole batch instead of one loop per molecule.
- *The pair head is the other cost.* It evaluates an MLP on all `K^2` ordered orbital pairs.
  With `checkpoint_z_head` on, only the `(K, K)` output survives into the backward pass, at the
  price of one recomputed forward. Turning it off is roughly 660 MB per molecule at `K = 800`.
- *Molecules above `max_basis_dim`* are skipped with a log line, not silently dropped. If every
  conformer in a batch is skipped the run stops with an error.
- *Checkpoints are not interchangeable.* Attaching the decoder prefixes every state-dict key
  with `backbone.`, so a checkpoint from a dense-head run will not load into a Schur model, or
  the reverse. Use a fresh `--modelname` and keep `"continue": 0`.

### Trace normalization

The electron count of a density matrix is the trace of the overlap matrix times the density
matrix. Section 2.2 of the reference fixes it after the last step of the recursion: the predicted
total is multiplied by the number of electrons over its electron count, before the loss. A
positive scalar keeps the prediction symmetric and PSD, so under free running all three density
matrix constraints then hold exactly. The scale is applied by `trace_normalize` in
`hydragnn/decoders/schur/model.py`.

```
"SchurDecoder": {
    ...
    "supervision": "joint",
    "trace_normalization": true
}
```

**Data.** The batch must carry `overlap_upper_triangle` and `n_electrons`; see "Overlap matrix
and electron count in the dataset" above. Without them the decoder stops with an error.

**Delta target.** The recursion always builds the total, promolecular plus delta (Theorem 2.2),
and the total is what gets scaled. The delta loss then compares the scaled total minus the
promolecular matrix with the true delta. Scaling only the delta part cannot work: the
promolecular matrix already has the right electron count.

**Supervision.** Only `joint` is accepted. The scale depends on every entry, so under
`semi_sequential` or `per_step` the loss of a window would depend on steps outside it.

**Leading blocks.** The whole matrix is scaled, so the leading k by k block of the output is the
recursion state times the same scalar. The `schur_block_relative_error_k*` metrics are computed on
the scaled blocks.

**Inference.** `--schur_trace_normalization` (`SCHUR_TRACE_NORMALIZATION` in
`qmugs_schur_inference_dcc.sh`) is `config` by default, which keeps the trained setting; `on` or
`off` overrides it, for instance to normalize a model trained without it. The scale of each
conformer is saved as `schur_trace_scale`. The flag adds no parameters, so existing checkpoints
load unchanged.

**Tests.** `schur_trace_test.py` (`scripts/dcc/qmugs_schur_trace_test_dcc.sh`) checks the exact
electron count, symmetry and PSD after scaling, a gradcheck through recursion and scaling, and
the flag end to end through `SchurDecoderModel` for both targets and both routings.

**What to expect.** The stride log line reports the mean trace scale and the mean relative
electron deficit before scaling. Normalizing the epoch-391 model after training fixes the
electron count, but makes the dipole and the relative Frobenius error worse (REPORT-2026-10-21
§4.1), because its missing charge sits in the overlap population and not on the diagonal.

### Composite loss terms

Extra loss terms are added to the entrywise loss through the `composite` provider of
`hydragnn/domain_losses/`, for the Schur decoder and the dense head alike. Each term is a mean
over the molecules of the batch, and each enters the objective times its weight.

```
"Training": {
    ...
    "loss": {
        "enabled": true,
        "provider": "composite",
        "terms": [
            {"name": "electron_count", "weight": 0.24},
            {"name": "overlap_metric", "weight": 0.032},
            {"name": "idempotency", "weight": 0.012},
            {"name": "frobenius_total", "weight": 0.020},
            {"name": "frobenius_delta", "weight": 0.0}
        ]
    }
}
```

| term | definition | what it targets |
|---|---|---|
| `electron_count` | (trace of overlap times raw prediction minus number of electrons, over number of electrons), squared | the electron count; on the Schur decoder it acts on the prediction before trace normalization, which pins its scale |
| `overlap_metric` | tr(R S R S) / tr(D S D S), with R the prediction error, S the overlap matrix, D the true density matrix | the error in the norm weighted by the overlap matrix, which weights the bonding off-diagonal entries |
| `idempotency` | squared Frobenius norm of (prediction times overlap times prediction minus twice the prediction), over the squared Frobenius norm of the true density matrix; molecules with multiplicity 1 only | the occupation spectrum of a closed-shell density matrix |
| `frobenius_total` | squared Frobenius norm of the prediction error, over that of the true total density matrix | the relative error of the total, each molecule weighted equally |
| `frobenius_delta` | squared Frobenius norm of the prediction error, over that of the true delta against the promolecular matrix | the relative error of the delta, which weights molecules close to the promolecular matrix more |

The terms are the squares of the inference metrics `electron_count_relative_error`,
`s_metric_relative_error`, `idempotency_relative_defect`, `relative_frobenius_error` and
`schur_relative_delta_error`.

**Total or delta target.** For any entrywise loss the two targets give the same loss, because the
residual of the delta, the predicted delta minus the true delta, equals the residual of the total.
The long Schur run trained with target `total` (`run_segment.sh` exports `SCHUR_TARGET=total`,
which overrides the config), and the dense head predicts the delta, but both minimized the same
entrywise residual. The choice matters only for the relative Frobenius terms, which share that
residual and differ in the denominator. `frobenius_delta` needs `promolecular_upper_triangle`.

**Data.** The terms need `overlap_upper_triangle` and `n_electrons`; see "Overlap matrix and
electron count in the dataset". On the dense head, `qmugs_densmat_train.py` sets
`density_matrix.dense_target` to `delta` or `total` from the output name and logs it, since the
dense output must be unpacked and, for the delta target, have the promolecular matrix added.

**Weights.** The example weights make each term about equal to the MAE of the epoch-391 Schur
model under teacher forcing, the routing used in training (MAE 3.04e-3, job 59257158). From the
term values measured there, weight = 3.04e-3 / value:

| term | value | weight |
|---|---|---|
| `electron_count` | 0.0129 | 0.24 |
| `overlap_metric` | 0.0954 | 0.032 |
| `idempotency` | 0.2529 | 0.012 |
| `frobenius_total` | 0.151 | 0.020 |
| `frobenius_delta` | 0.458 | 0.0066 |

They are starting points, not tuned values.
On a barely trained model the terms are much larger: in a 20-batch dense head check the raw
idempotency term was 3.64, so its weighted value was four times the entrywise loss.

**With trace normalization.** Trace normalization alone leaves the raw scale of the prediction
free, and trained from scratch it diverged within about 16 steps (job 59258340). Train it only
with `electron_count` at a nonzero weight; the training script warns otherwise.

**Dense trace normalization.** `"density_matrix": {"trace_normalization": true}` in the `loss`
block scales the dense head's total (promolecular plus predicted delta, for a delta output name)
to the number of electrons, with the same function as the Schur decoder (`trace_normalize`).
`Base.loss` applies it before the entrywise loss, through `CompositeLoss.transform_prediction`, so
the entrywise loss compares the normalized prediction with the target; the electron count term
sees the raw prediction. `QMugsInference` applies the same scaling when the saved config has the
key and reports `dense_trace_scale`. Only upper-triangle outputs are supported. It needs the
composite provider enabled and is refused on the Schur decoder.

**Validation.** By default the validation and test losses include the terms, so the learning
rate scheduler and the best checkpoint follow the full objective, and the validation loss is not
comparable with runs without the terms. With `"include_in_evaluation": false` in the `loss` block,
the terms are still computed and reported in validation and test but left out of the returned
loss, so the scheduler and the best checkpoint follow the entrywise loss only. Training always
includes them. The per-epoch `LossComponents` line reports each part separately; the entrywise
part is `supervised.reconstruction` for the Schur decoder and `supervised.head_0` for the dense
head.

**Checkpoints.** The provider is a plain object attached to the model, with no parameters, so it
changes no state dict key, and existing checkpoints load unchanged.

**Other models.** Any HydraGNN model whose `loss` method takes a `data` argument (`Base` and
`SchurDecoderModel`) receives the batch, and new terms are registered in
`hydragnn/domain_losses/composite.py`; see the comment at the top of that file.

**Tests.** `composite_loss_test.py` (`scripts/dcc/qmugs_composite_loss_test_dcc.sh`) checks each
term at the truth, against numpy, and by gradcheck; that the Schur and dense adapters agree; that
the loss is unchanged without the provider; and that the electron count term keeps the trace scale
bounded over training steps.

**What to expect.** Each enabled term appears as `domain.<term>` in the `LossComponents` line.

### Electron density loss terms

Two further composite terms act on the electron density rather than on the matrix entries. The density is the basis
values times the density matrix times the basis values.

| term | definition |
|---|---|
| `density_l2` | integral of the squared density error over the integral of the squared true density, the square of the relative integrated L2 error |
| `density_afe` | integral of the absolute density error over the number of electrons, the absolute fractional error |

**Only `density_afe` is used.** Since 2026-11-06 `density_l2` is not used, but it stays available in
`hydragnn/domain_losses/`. Its normalizing integral, of the squared true density, is dominated by the heavy-atom cores,
so the term mostly measures core errors and dominated the loss on a fresh model. The configs in `density_loss/` and
the example below contain `density_afe` only. Report: `density_loss/REPORT-2026-11-06.md`.

```
"loss": {
    "enabled": true,
    "provider": "composite",
    "terms": [{"name": "density_afe", "weight": 0.0169}],
    "density_matrix": {
        "electron_density": {
            "basis_table": "/work/xw262/HydraGNN/examples/qmugs/utils/def2-svp_shells.json",
            "num_points": 20000,
            "sampler_widths_bohr": [0.2, 0.7, 2.0],
            "core_rungs": 4,
            "seed": 0
        }
    }
}
```

**How the integrals are computed.** Each conformer gets `num_points` random points, drawn from Gaussians centred on
its atoms. Each atom has the widths in `sampler_widths_bohr`, plus `core_rungs` narrower widths. The narrowest of
these is set by the tightest exponent of the atom's element. The integrals are estimated by importance sampling, and
the estimates and their gradients are unbiased.
- **Training:** new points every step.
- **Validation and test:** the same seed for every conformer, so the values do not depend on batch order.
- **Variance check:** the estimates have finite variance only if the widest width exceeds 1.09 bohr. The value comes
  from the smallest exponent of def2-SVP, and the code refuses smaller widths.

**Basis table.** The basis functions are evaluated in torch from `utils/def2-svp_shells.json`, written by
`utils/make_basis_table.py`. The table holds psi4's shells per element and an angular transform fitted to psi4's own
basis function values: p ordered z, x, y, and d as the real solid harmonics. Positions come from `data.pos` and orbitals
from the stored orbital metadata, so every existing dataset works unchanged.

**Core rungs are needed for `density_l2`.** The squared density is dominated by the heavy-atom cores. Bromine is
all-electron in def2-SVP with a tightest exponent of 1.1e5, so its core is about 0.001 bohr wide. Without core rungs,
6 to 20 % of conformers had estimates more than 3 standard errors from the exact value. With 4 core rungs this fell
to 0.5 %.

**What to expect.** Measured in `density_loss/REPORT-2026-11-06.md`, with both terms enabled at the V5 weights.
- **Noise of one estimate:** about 3 % relative for `density_l2` and 1.6 % for `density_afe`.
- **Speed:** 11 ms per conformer forward.
- **Cost in training:** 2 % per epoch on 2 nodes with 64 conformers per rank, and 2.3 GB more GPU memory.
- **Weights:** these are the loss-trial rule applied to the epoch-391 Schur model. On a fresh model `density_l2`
  dominates the objective and slows the decrease of the entrywise loss over the first epochs.

**Inference metric.** The inference metric `electron_density_absolute_fractional_error` agrees with `density_afe` to
within 6 % per conformer. `electron_density_integrated_l2_error`, computed on a 0.2 bohr cube, differs from the exact
value by factors of 0.47 to 3.6 on molecules with Br, Cl or S, because the cube does not resolve their cores.

**Tests and checks.** Check 8 of `composite_loss_test.py` covers the terms. `check_density_loss.py` held
the checks against psi4 and against a psi4 molecular grid; it is archived in `/work/xw262/HydraGNN_archive/density_loss/code/`.

### Inference and figures

`qmugs_densmat_inference.py` and `figs.py` recognise a Schur model from the `SchurDecoder` block of
its saved `config.json`. The Schur scripts take every value from the environment;
`MODEL_DIR` and `CHECKPOINT_PATH` are required, since the default checkpoint search sorts names
and puts `_epoch_10.pk` before `_epoch_9.pk`:

```
MODEL_DIR=/work/$USER/HydraGNN/logs/<run> CHECKPOINT_PATH=<run>_epoch_<n>.pk \
    SCHUR_ROUTING=free_running PERC_DOWNSAMPLE_TEST=1.0 \
    sbatch scripts/dcc/qmugs_schur_inference_dcc.sh
LOG_DIR=/work/$USER/HydraGNN/logs/<inference run> RUN_SAMPLE_FIGS=1 \
    sbatch scripts/dcc/qmugs_schur_figs_dcc.sh
```

- `SCHUR_ROUTING=free_running` (the default) feeds `D_hat_{k-1}` back, so no ground truth enters
  the prediction and every prediction is PSD. `teacher_forcing` reproduces the training forward
  pass and is for checking against the logged loss.
- Besides the dense-head metrics, each conformer gets `schur_block_relative_error_k{10,25,50,75}`
  (the relative Frobenius error of the leading `k %` block, which under free running is the
  recursion's state at that step), `schur_relative_delta_error`, `schur_min_pivot`,
  `schur_max_pivot` and `schur_max_abs_z`.
- Downstream calculations (`RUN_DOWNSTREAM_CALCULATION=1`, `DOWNSTREAM_CALCULATIONS="electron_density
  dipole_moment"`) and figures (`RUN_FIGS=1` plus the `RUN_*_FIGS` and `FIGS_*` variables) work
  as for the dense head. Schur models add a block-error-vs-`k` curve, pivots and `||z_k||` vs `k`
  (`figs/schur_decoder_visualizers.py`); both model types get eigenvalue spectra.
- Give each downstream run its own `ARTIFACTS_DIR`. Cube files are written under it with no run
  name in the path, so a later run would overwrite an earlier run's predicted cubes. `figs.py`
  checks a reused cube's integral against the record and recomputes it on a mismatch.
- `qmugs_schur_figs_dcc.sh` also works on dense-head inference runs, and unlike
  `qmugs_figs_dcc.sh` it has no hard-coded block overriding the environment.

The 2026-10-21 evaluation of the 400-epoch run, with every inference run and ledger, is in
`schur_long/REPORT-2026-10-21.md`. Its job ledger and runs were archived on 2026-10-28 (ledger
`/work/xw262/HydraGNN_archive/schur_long_evaluation/ledger_schur-inference_jobs.tsv`). The reference
evaluations kept for comparison, on the overlap dataset, are listed in `logs/baselines/README.md`.

### Verifying the implementation

`schur_decoder_test.py` checks the decoder in float64 on CPU: PSD and symmetry of the
reconstruction, an oracle round trip in which exact latents from an independent unpivoted
`LDL^T` factorization must drive the recursion back to the matrix they came from, teacher forcing
and the PSD of every step block, that detaching changes gradients and not values, that the
per-step loss collapses to the plain full-matrix loss at the matching weights, `gradcheck` in
both routings, the delta-learning identities, that every head's declared conditioning width
matches what it assembles, and an end-to-end pass over a two-molecule batch of different sizes.
Run it with

```
sbatch scripts/dcc/qmugs_schur_decoder_test_dcc.sh
```

Set `DECODER_WFN_PATH` to a Psi4 wavefunction file to run the oracle checks on a real conformer
as well as on synthetic matrices. The script exits nonzero if any check fails.

**Archived on 2026-10-21.** `schur_decoder_test.py` and its script now live in
`/work/xw262/HydraGNN_archive/schur_development/code/`. Copy both back to run the suite.

## PhiSNet backbone and matrix head

Added 2026-11-19. PhiSNet (Unke et al., NeurIPS 2021, `references/phisnet/`) is ported from the nablaDFT code (MIT
license, `hydragnn/models/backends/phisnet/LICENSE_nablaDFT.txt`) in two parts:

- **Backbone, `mpnn_type: "PhiSNet"`** (`hydragnn/models/phisnet_stack.py`, layers in `hydragnn/models/backends/phisnet/`).
  - It is task-agnostic.
  - Its degree-0 atomic features are HydraGNN's node features, so graph heads (for example energy), mlp node heads,
    the interatomic potential provider (forces), the dense head and the Schur decoder all work on it unchanged.
- **Matrix head, `PhiSNetMatrixModel`** (`hydragnn/decoders/phisnet/`).
  - It is a wrapper around the backbone, like `SchurDecoderModel`.
  - It builds the density matrix block by block from equivariant pair features, so the predicted matrix rotates
    with the molecule.
  - Since 2026-11-20 it is wired into `qmugs_densmat_train.py`, `QMugsInference` and `figs.py`; see "Training and
    inference with the matrix head" below.
  - The temporary checks of 2026-11-19 (`phisnet_checks/`) were archived on 2026-11-21 to
    `/work/xw262/HydraGNN_archive/phisnet_development/code/phisnet_checks/`.

The dense head and the Schur decoder read only rotation-invariant features, on PaiNN as on PhiSNet, so their
predicted matrix does not change when the molecule is rotated. Check C4 (`phisnet_checks/check_head.py`, job 62177048)
measured this on CHEMBL1388109 under one random rotation:
- **The true matrix changes by 44%** in relative Frobenius norm. An invariant prediction therefore has a relative
  error of at least 22% in one of the two orientations.
- **The Schur decoder's input features are invariant to 2.8e-16.** Its free-running prediction changes by only
  2.6e-9, which is round-off amplified by the 574-step recursion.
- **The PhiSNet head with target total is equivariant to 1.5e-15.**

The 22% bound holds only for orientations far apart. Conformers in the dataset are not in random orientations
relative to each other, and how much this matters in practice has not been measured.

**Full matrix only (decision 2026-11-20).** The PhiSNet head is trained on the total density matrix only. The
delta target is ignored for now, because the stored SAD promolecular matrix is not rotation-invariant (C4,
`phisnet/REPORT-2026-11-20.md`): the delta target is then not an equivariant function of the geometry.

### Backbone configuration (`NeuralNetwork.Architecture`)

Units are Angstrom, like the rest of HydraGNN. The paper's values in bohr are converted with psi4's constant
0.52917721067 Angstrom per bohr. The backbone logs the values it uses in both units.

| key | meaning | paper value |
|---|---|---|
| `mpnn_type` | `"PhiSNet"` | |
| `hidden_dim` | feature channels | 128 |
| `num_conv_layers` | modular blocks | 5 |
| `max_ell` | maximum feature degree, at most 5 | 4 |
| `num_radial` | exponential Bernstein radial functions | 128 |
| `radius` | smooth cutoff, Angstrom; radial functions are exactly zero from it on | 7.93765816005 (15 bohr) |
| `phisnet_graph` | `"within_cutoff"` (default): every pair of atoms in a molecule closer than `radius`, built from `data.pos`; the stored `edge_index`, and so `max_neighbours`, is not used. `"stored"`: `data.edge_index`, row 1 receiving as in PyG. `"stored_reversed"` (2026-11-20): `data.edge_index` with row 0 receiving, as `PAINNStack` reads it; the capped stored graphs are not symmetric, so only this option gives PhiSNet exactly the messages of the PaiNN runs | |
| `phisnet_rbf_initial_gamma` | initial inverse length scale of the radial functions, per Angstrom; default 0.5 per bohr = 0.944863 per Angstrom | |
| `phisnet_num_residual_pre_x`, `_post_x`, `_pre_vi`, `_pre_vj`, `_post_v`, `_output` | residual blocks at each place of a modular block | 1 each |

Notes on the configuration:
- **The default graph avoids the neighbour cap.** Under the default `"within_cutoff"`, the backbone does not
  have the problem of the stored graphs, where `max_neighbours` 7 drops about 30% of bonds.
- **Activations.** Internal activations are PhiSNet's learnable generalized SiLU. `activation_function` applies
  only to HydraGNN's MLP heads.
- **Atomic numbers** are read from `data.atomic_numbers`, or else from `data.x[:, 0]`, and must lie between 1
  and 86.
- **Refusals.** The backbone raises an error for global attention, graph attribute conditioning, periodic
  boundary conditions, edge features and conv-type node heads.

### Matrix head configuration (`PhiSNetMatrixModel` arguments)

| argument | meaning | default |
|---|---|---|
| `species_orbitals` | atomic number to the angular momentum of each shell, in psi4 order, from `utils/def2-svp_shells.json`. Each forward pass checks every atom's orbital metadata against it | required |
| `target` | `"total"`, or `"delta"`, where the output is added to the stored promolecular matrix. **Decision 2026-11-20: only `"total"` (the full matrix) is used for now; `"delta"` is ignored.** The stored psi4 SAD matrix is not rotation-invariant (check C4: under one rotation it changes by 21% relative Frobenius norm), so with `"delta"` the prediction is not exactly equivariant | `"total"` |
| `loss` | `"entrywise"`: per molecule, the mean of the elementwise `loss_function_type` (mae or mse) over all entries, averaged over molecules, as the Schur decoder's `per_entry` schedule. `"frobenius"`: per molecule, the sum of squared entry errors, averaged over molecules, as in the paper | `"entrywise"` |
| `trace_normalization` | scale the total to the number of electrons, with the Schur decoder's `trace_normalize`; requires `target="delta"`, since the zero-initialized output layers make the first total prediction the zero matrix | false |
| `num_residual_pc`, `_pn`, `_ii`, `_ij`, `_full_ii`, `_full_ij` | residual blocks of the head | 1, 1, 1, 1, 2, 2 |
| `triplet_chunk_size` | the pair features sum over every triplet of atoms, literally as in the reference, in chunks of this many triplets; affects memory only | 200000 |

Behaviour of the head:
- **Output.** The forward pass returns the same dict as the Schur decoder (`graph_index`, `D_hat` as totals,
  `D`, `promolecular`, and `trace_scale` with trace normalization). The composite loss terms therefore work on
  it unchanged.
- **Output channels.** Each (element, element, shell, shell, degree) key gets one output channel, counted over
  all species for diagonal blocks and all ordered species pairs for off-diagonal blocks. For QMugs this gives
  2045, 3264, 2284, 768 and 144 off-diagonal channels for degrees 0 to 4; each atom pair computes only the
  channels of its own element pair.
- **Orbital order.** psi4's pure p and d functions equal PhiSNet's spherical harmonics after the permutations
  p [2, 0, 1] and d [4, 2, 0, 1, 3]. The factor is one positive constant per degree, with no sign changes.
- **Symmetry.** PhiSNet is equivariant under rotations and translations, as the paper states. It is not
  guaranteed under reflections.

Differences from the reference code, each covered by `phisnet_test.py`:
1. Tensor products are written with `torch.einsum`, so the same sums are taken in a different order.
2. Only each pair's own output channels are computed.
3. Pairs beyond the cutoff are dropped from message passing, since their contributions are exactly zero.
4. Blocks are assembled directly in psi4 order.
5. Radial buffers are in the run dtype.
6. There are no overlap, core Hamiltonian or energy branches.

### Verifying the implementation

```
cd /work/xw262/HydraGNN/examples/qmugs
sbatch scripts/dcc/qmugs_phisnet_test_dcc.sh
```

The script runs `phisnet_test.py` in float64 on CPU, on real MD17 and QMugs molecules, and then
`composite_loss_test.py` and `schur_trace_test.py`. Jobs 62176622 and 62180293 (the final code, 2026-11-20) passed all of them. In
`phisnet_test.py`, the measures below are relative differences unless stated otherwise:

| check | result in job 62176622 |
|---|---|
| 1. psi4 order: permutation and one positive factor per degree; Clebsch-Gordan table identical to the reference file | largest residual 1.3e-15 |
| 2. same weights in the reference code (`references/phisnet/phisnet_code/nn`): atomic features, diagonal and pair features, matrix | at most 1.7e-15, on ethanol and three QMugs conformers with S, Cl and Br (up to 1,094 ordered pairs beyond the cutoff), at a small size and at the paper's size |
| 3. equivariance under a rotation and translation, with the rotation of the matrix computed from psi4's own basis functions; exact symmetry; atom permutation | at most 4.3e-15; asymmetry 0 |
| 4. forces against central finite differences, invariant energy, rotating forces, interatomic potential provider | finite differences 3.9e-9, the rest at most 1.7e-15 |
| 5. `phisnet_graph` `"stored"` on the complete graph against `"within_cutoff"` | 0 |
| 6. triplet chunk sizes 1, 1000 and 1e9 | 0 |
| 7. delta target at initialization equals the promolecular matrix, electron count after trace normalization, losses, the six refusals | exact, 0, 0, all refused |

### Training and inference with the matrix head

The head is enabled by a `PhiSNetMatrixHead` block in `NeuralNetwork`, read by `qmugs_densmat_train.py` and
`QMugsInference` like the `SchurDecoder` block:

```
"PhiSNetMatrixHead": {
  "enable": true,
  "basis_table": "/work/xw262/HydraGNN/examples/qmugs/utils/def2-svp_shells.json",
  "target": "total",
  "loss": "entrywise",
  "trace_normalization": false,
  "num_residual_pc": 1, "num_residual_pn": 1, "num_residual_ii": 1, "num_residual_ij": 1,
  "num_residual_full_ii": 2, "num_residual_full_ij": 2,
  "triplet_chunk_size": 200000
}
```

Rules for the block:
- **It needs the PhiSNet backbone.** The block requires `Architecture.mpnn_type` `"PhiSNet"` and cannot be
  enabled together with `SchurDecoder`. The `--schur_*` options are refused with it, both in training and in
  inference.
- **The output head stays a stub.** As for the Schur decoder, the Base output head is pinned to the stub width of
  `Variables_of_interest.output_dim`, because the head builds unpadded matrices itself.
- **`species_orbitals` is written by the training script, not by hand.** For every species in the pickle
  metadata, it takes the angular momentum of each shell from `basis_table`. The result is written into the saved
  config and logged; inference reads it back. For MD17 it is
  `{'1': [0, 0, 1], '6': [0, 0, 0, 1, 1, 2], '8': [0, 0, 0, 1, 1, 2]}`.
- **Full matrix only.** `target` stays `"total"` (decision 2026-11-20).

Configs and wrappers:

| file | what |
|---|---|
| `examples/md17_densmat/md17_phisnet.json` | MD17: paper size (128 features, degree 4, 128 radial functions, 5 blocks, cutoff 15 bohr), MAE only (c1), 32 conformers per rank, 50 epochs, patience 50; not tuned |
| `examples/qmugs/qmugs_phisnet.json` | QMugs: the same, 1 conformer per rank, `conv_checkpointing` on; not tuned |
| `examples/md17_densmat/scripts/dcc/md17_phisnet_dcc.sh`, `md17_phisnet_inference_dcc.sh` | MD17 training and inference, run names `md17-phisnet-train-` and `md17-phisnet-inference-` |
| `scripts/dcc/qmugs_phisnet_dcc.sh`, `qmugs_phisnet_inference_dcc.sh` | QMugs training and inference, run names `qmugs-phisnet-train-` and `qmugs-phisnet-inference-` |

Figures use the existing `md17_schur_figs_dcc.sh` and `qmugs_schur_figs_dcc.sh` with `LOG_DIR` set to the
inference run. The four wrappers are copies of the Schur wrappers without the Schur options.

MD17 commands, from `examples/md17_densmat`:

```
sbatch scripts/dcc/md17_phisnet_dcc.sh
MODEL_DIR=/work/xw262/HydraGNN/logs/<run> CHECKPOINT_PATH=<run>_epoch_<n>.pk sbatch scripts/dcc/md17_phisnet_inference_dcc.sh
MODEL_DIR=... CHECKPOINT_PATH=... PERC_DOWNSAMPLE_TEST=0.1 RUN_DOWNSTREAM_CALCULATION=1 \
    DOWNSTREAM_CALCULATIONS='electron_density dipole_moment' sbatch scripts/dcc/md17_phisnet_inference_dcc.sh
LOG_DIR=/work/xw262/HydraGNN/logs/<inference run> RUN_SAMPLE_FIGS=1 RUN_ELECTRON_DENSITY_FIGS=1 RUN_DIPOLE_FIGS=1 \
    sbatch scripts/dcc/md17_schur_figs_dcc.sh
```

Verification of the wiring, 2026-11-20 (ledger `logs/phisnet/jobs.tsv`):

| check | job | result |
|---|---|---|
| tests (`phisnet_test.py`, `composite_loss_test.py`, `schur_trace_test.py`) | 62181130 | all pass |
| regression, Schur c1 MD17 epoch 47, new code against recorded inference 61236587 | 62181131 | 52 non-timing metrics agree to 4.7e-7 relative |
| regression, dense c1 MD17 epoch 48, new code against recorded inference 61230696 | 62181132 | 36 non-timing metrics agree to 2.9e-7 relative |
| MD17 head training, 1 epoch of 20 batches | 62181133 | finite losses, `species_orbitals` in the saved config |
| MD17 head inference, full test | 62181482 | 3,001 conformers, none non-finite |
| MD17 head inference, 10% subset with electron density and dipole | 62181483 | 300 conformers, all metrics present |
| MD17 head figures | 62181865 | 65 figures |
| QMugs head training, 1 epoch of 5 batches, and inference on 1% of the test set | 62181134, 62181512 | finite losses; 18 conformers, none non-finite |

The smoke runs check that the scripts work. Their numbers are not results.

### Profile at the paper's size

Measured by `phisnet_checks/profile_memory.py` in job 62176626 (`profile-62176626/profile.json`, both archived in
`/work/xw262/HydraGNN_archive/phisnet_development/`). The
run used one RTX A5000 (24 GB), float32, 128 features, degree 4, 128 radial functions and 5 blocks, and measured
one forward and backward pass as a mean of 3. The backbone has 12.2M parameters and the head brings the total to
14.9M to 15.4M, depending on the species.

| batch | backbone and head | same, `conv_checkpointing` | backbone only |
|---|---|---|---|
| QMugs largest conformer, 93 atoms, 798 functions | out of memory | 19.4 GB, 3.78 s | 14.2 GB, 1.72 s |
| QMugs median conformer, 52 atoms, 538 functions | 9.4 GB, 1.61 s | 5.0 GB, 2.50 s | 4.5 GB, 1.10 s |
| MD17 ethanol, 10 conformers | 3.8 GB, 1.33 s | 1.3 GB, 2.21 s | 2.5 GB, 1.09 s |
| MD17 ethanol, 32 conformers | 11.4 GB, 1.59 s | 4.0 GB, 2.50 s | 7.6 GB, 1.18 s |

- **Checkpointing covers the backbone only.** `conv_checkpointing` recomputes the backbone's modular blocks, not
  the head.
- **QMugs at paper size.** It fits only one conformer per GPU, and the largest conformers only with
  checkpointing.
- **Epoch time is not measured.** At 1.6 to 3.8 s per conformer, an epoch of the 14,867 QMugs training
  conformers on 4 GPUs would take roughly 2 to 4 hours. This is arithmetic from the table above, not a
  measurement.

## Diagnosing NaNs during training

Several runs, with the dense head and with the Schur decoder alike, produced NaN after roughly a
thousand optimizer steps. Under DDP or FSDP the gradients are all-reduced before the step, so one
non-finite gradient on one rank writes NaN into the parameters of every rank, and the run then
fails somewhere unrelated many batches later. The tools below exist to find the first offender
rather than the eventual symptom.

**Guarding the optimizer step.** Two environment variables, both inert when unset, so leaving
them out reproduces the old behaviour exactly:

| variable | effect |
| --- | --- |
| `HYDRAGNN_CLIP_GRAD_NORM` | clip the total gradient norm to this value before every step |
| `HYDRAGNN_SKIP_NONFINITE_STEP` | `1` skips a step whose gradient norm is NaN or Inf, logging the epoch, batch and the ChEMBL ids in that batch, instead of writing it into the parameters |
| `HYDRAGNN_GRAD_NORM_STRIDE` | log the gradient norm every this many batches even when it is finite |

Turning on the skip alone costs one extra reduction per batch and answers the question "which
conformers were in the batch that broke it". The stride answers the other half: a norm that creeps
up over epochs is a slow blow-up, one that is flat and then jumps in a single step is one bad
batch, and the loss shows neither. Turning on clipping as well is the remedy once the answer is in.

Both DCC training scripts export all three with `:-0` defaults, so they are set from the submitting
shell and no file needs editing:

```
HYDRAGNN_SKIP_NONFINITE_STEP=1 HYDRAGNN_GRAD_NORM_STRIDE=10 \
    sbatch scripts/dcc/qmugs_schur_dcc.sh
```

**Where the NaN entered the decoder.** When the Schur decoder sees a non-finite `z` or `delta` it
walks the stages in order — backbone `v` and `G`, positions, orbital embedding, global embedding,
then each head — and logs which one is already non-finite, separating an encoder failure from a
decoder failure. Independently, `report_stride` in the `SchurDecoder` block prints one diagnostic
line every that many calls to `loss()`, carrying the reconstruction and regularization terms, both
relative Frobenius errors, and `max|z|`, `max delta`, `max|D_hat|`. The latent magnitudes are the
drift to watch: the ideal `z_k` solves `c_k = D_{k-1} z_k` with a rank-deficient `D_{k-1}`, so
`max|z|` can grow steadily while the loss still falls. Set `report_stride` to `0` to silence it.

**Screening the dataset.** `scan_dataset_health.py` opens the pickled conformers and reports the
minimum interatomic distance, atoms with no neighbour inside the cutoff, self-loops, non-finite
positions or targets, and the distribution of `max |target entry|`, naming the worst conformers in
each case. PAINN divides by the interatomic distance twice, so a conformer with two atoms nearly on
top of each other yields enormous but finite features: a trigger that only becomes fatal once the
weights have drifted. It is read-only, single process, and uses no GPU. Torch is not installed on
the DCC login nodes, so it runs as a batch job:

```
sbatch scripts/dcc/qmugs_scan_dcc.sh
```

The defaults scan the three draws that matter for the NaN investigation. 
Override with `SCAN_DATASETS`, `SCAN_DATASET_DIR`, `SCAN_LABELS`, `SCAN_RADIUS`,
`SCAN_N_REPORT`, and `SCAN_LIMIT`, for instance

```
SCAN_DATASETS="QMugs001_max800_delta_uptr_decodercmp" SCAN_LIMIT=2000 \
    sbatch scripts/dcc/qmugs_scan_dcc.sh
```

The cost is dominated by reading the pickles, roughly 2.5 MB per conformer: about 18 GB for the
0.01 draw and 180 GB for the 0.1 draw, which is what `SCAN_LIMIT` is for. Keep `SCAN_RADIUS` equal
to the `radius` the graphs were built with, or the isolated-atom count means nothing.

Note that `qmugs.py` draws molecules with `random.sample`, so the `perc_load` subsets are
independent draws rather than nested ones, and a pathological conformer can be present in one and
absent from another.

**Reading a checkpoint.** `inspect_checkpoints.py` memory maps a saved `.pk` and reports, per
parameter and rolled up per module, the number of entries, the number of non-finite entries and
the largest finite magnitude, then does the same for the AdamW moments. It answers two questions
that no amount of log reading can: which modules hold the NaN in a poisoned checkpoint, and
whether the weights of a run that later died were already anomalously large compared with a
sibling run that survived longer. It is read-only, single process, and uses no GPU:

```
sbatch scripts/dcc/qmugs_inspect_ckpt_dcc.sh
```

Override `CKPT_PATHS` with a space-separated list to point it elsewhere, and `CKPT_TOP` to change
how many extreme tensors are named. The dense checkpoints are 6.3 GB because the output head is
`1600 x 320400` and AdamW keeps two moments of it, which is why the job asks for 48 GB and the
script scans in 16M-element chunks rather than calling `.abs().max()` on whole tensors.

**What the runs so far have established.** The dataset scan found no degenerate geometry, no
isolated atoms, no self-loops and no non-finite inputs or targets in any draw, so the inputs are
not at fault. Single-variable controls then exonerated the loss function (MSE failed at epoch 7
against MAE's 10), FSDP (plain DDP failed at epoch 19) and the Schur decoder itself, whose `max|z|`
plateaus around 1.4 rather than running away. The decoder's stage trace localized the failure: on
the batch that killed run 53692784 the positions were finite, the backbone `v` was not, and the
orbital embedding — which reads only discrete metadata and nothing continuous from the conformer —
was also non-finite, which only NaN weights can do. So the NaN is created in a backward pass and
written into the shared PAINN backbone by an optimizer step, and the giant dense output head is
not involved. PAINN carries no normalization: `node_scalar += a_sv * inner_prod` with `inner_prod`
quadratic in the vector features, iterated over six layers (`hydragnn/models/painn_stack.py`).

## Other Architecture Configs (added for this task)

### Concat-style graph pooling

The default pooling modes (`"sum"`, `"mean"`, `"max"`) are permutation invariant; they collapse the
node embeddings into a single `hidden_dim`-wide vector in which the atom ordering is lost. But the
target density matrix is indexed by atomic-orbital blocks ordered by the atom ordering in the
SDF/wfn files, which is the same ordering as the graph nodes (specifically, the ordering used by Psi4 
for the def2-SVP basis). Concatenation pooling zero-pads the node embeddings to a fixed number 
of atoms and flattens them, so the head receives a per-atom resolved representation in which row/column 
position is still recoverable.

To use it, set the `Architecture` block of `config.json` as follows:

```
"Architecture": {
    "mpnn_type": "PAINN",
    "hidden_dim": 200,
    "graph_pooling": "concat",
    "output_heads": {
        "graph": {
            "num_sharedlayers": 0,
            "dim_sharedlayers": 400,
            "num_headlayers": 2,
            "dim_headlayers": [1000, 4000]
        }
    },
    ...
}
```

The pooled embedding has width `pooled_dim = max_nodes * hidden_dim`, where `max_nodes` is the
padding width in atoms.

**Specifying `max_nodes`.** You may set `"max_nodes"` explicitly in the `Architecture` block to pin
the architecture. If you leave it out, `qmugs_densmat_train.py` fills it from the `max_natoms` value
recorded in the pickle metadata during preprocessing, which is the largest atom count over the
train, validation, and test splits. Datasets preprocessed before this feature was added do not
carry `max_natoms`; training will stop with an error asking you to either set `max_nodes` by hand or
re-run preprocessing.

**Automatic widening of the first layer.** A single `Linear(pooled_dim, dim_sharedlayers)` would
contract the concatenated embedding by two orders of magnitude in one step. The training script
therefore widens whichever layer consumes the pooled embedding to `pooled_dim`, and logs a warning
naming the old value, the new value, and the contraction ratio it avoided:

- with `"num_sharedlayers": 0` the shared trunk is skipped entirely and the head consumes the
  pooled embedding directly, so `dim_headlayers[0]` is widened;
- with `"num_sharedlayers"` at least 1, `dim_sharedlayers` is widened instead.

Setting `"num_sharedlayers": 0` is the recommended configuration, since it leaves exactly one
`pooled_dim`-wide layer in the network and lets `dim_headlayers` control everything downstream of
it. Note that `dim_sharedlayers` must still be present in the config even when it is ignored.

Both the resolved `max_nodes` and the widened layer dimension are written into the saved
`logs/<run>/config.json`, so inference reconstructs the identical model with no extra flags.

**What to expect.**

- *Parameter count.* At `hidden_dim: 200` and roughly 160 atoms, `pooled_dim` is about 32,000 and
  the widened layer alone holds about 1.0e9 parameters, on top of whatever the final
  `Linear(dim_headlayers[-1], output_dim)` costs. Check the warning in the log for the exact figures
  for your dataset, and size `hidden_dim` and `dim_headlayers` accordingly.
- *Loss of permutation invariance.* This is the intended trade, but now the
  model is tied to the atom ordering in the source files. That ordering must be identical between
  preprocessing and inference, and the model will not generalize to a reordering of the same
  molecule. The QMugs SDF/wfn files provide a fixed ordering, which is the same ordering that
  defines the basis ordering of the target, so this holds for the pipeline as written.
- *Molecules larger than `max_nodes`.* Training or inference stops with an error naming the
  offending atom count. It does not silently drop atoms.
- *Supported models.* Only `"PAINN"` and `"EGNN"` accept `"concat"`. Other `mpnn_type` values 
  raise an error at model construction.

Existing checkpoints trained with `"sum"` or `"mean"` pooling are unaffected and still run under
`qmugs_densmat_inference.py` with no config edits, since each checkpoint is rebuilt from its own
saved `config.json`.
