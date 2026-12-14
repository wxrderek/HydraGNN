# MD17 ethanol density matrices (not QMugs)

This directory builds a density matrix dataset of a single molecule, ethanol, at 30,000 snapshots of an MD17
trajectory. The purpose is an easier benchmark for the Schur decoder than QMugs: one molecule, many geometries,
72 basis functions instead of 150 to 2002.

The upstream HydraGNN example `examples/md17/` is a different thing (energies and forces). It is not used or
modified here.

Reports: `REPORT-2026-11-19.md` (dense and Schur loss trials up to 200 epochs) and `REPORT-2026-11-20.md` (every
MD17 run of 2026-11-19 and 2026-11-20: PhiSNet, DeepDFT and the Schur architecture trials, in one comparison).

## Source data

- SchNOrb MD17 ethanol release: K. T. Schütt, M. Gastegger, A. Tkatchenko, K.-R. Müller, R. J. Maurer, Nat.
  Commun. 10, 5024 (2019). File `schnorb_hamiltonian_ethanol_dft.tgz` from quantum-machine.org/datasets.
  - The archive is 825,352,532 bytes. Its sha256 is `e380326d49358e04b8098ffe22acdb002e9361822baa339ce3ab357b6e5d40cb`,
    computed on download, since none is published.
  - It holds one ASE sqlite database with 30,000 rows. Each row has the positions in Angstrom, the energy, the
    forces, the Kohn-Sham Hamiltonian and the overlap matrix, all stored as float32.
  - The database metadata records the sampling as "random MD17" and the ORCA input as
    `! PBE def2-SVP Grid4 FinalGrid5 VeryTightSCF EnGrad NORI` (ORCA 4.0.1.2).
- Every row has the same atoms in the same order: C, C, O, H, H, H, H, H, H.
- The archive is deleted after extraction; the database `raw/schnorb_hamiltonian_ethanol_dft.db` and the sha256
  record stay.
  - On 2026-11-19 the database had disappeared. The extraction had kept the archive's file time, May 2020, so the
    /work purge, which removes files by modification time, most likely deleted it around 2026-11-15.
  - It was downloaded again (job 62175250), with the same sha256 and 30,000 rows. Its modification time was set to
    the extraction date.
  - `md17_data_dcc.sh` now extracts with `tar -m`, which gives the extracted files the current time.

## Ground truth

The density matrices are computed with psi4 1.11, not taken from the SchNOrb files. The pipeline reads psi4
wavefunction files, and with psi4 every stored quantity comes from one program. The SchNOrb matrices are used
only to check the psi4 results.

psi4 settings (`utils/md17_data.json`):
- restricted Kohn-Sham PBE/def2-SVP;
- exact integrals (`scf_type pk`), like ORCA's `NORI`;
- energy and density convergence 1e-10, integral tolerance 1e-12;
- a (99, 590) DFT grid;
- the molecule is neutral and singlet, with `no_com`, `no_reorient` and `symmetry c1`, so the AO matrices are in
  the frame of the stored positions.

Positions are rounded to 4 decimals in Angstrom before the SCF. An SDF file stores 4 decimals, and the pipeline
reads the positions from the SDF file. Rounding first makes the stored positions exactly the geometry of the
stored density matrix, as in QMugs.

## Checks

Every snapshot gets one row of checks from the build stage of `md17_data.py`, written to `logs/md17-build-<job id>/`:
1. Electron count: the trace of the density matrix times the overlap matrix minus 26.
2. Idempotency: the largest entry of the density matrix times the overlap matrix times the density matrix, minus
   twice the density matrix.
3. Overlap against SchNOrb: psi4's overlap matrix at the published unrounded geometry, against the published one.
   - The ORCA to psi4 orbital order and signs are found from the overlap matrices of the first snapshot, not
     assumed. They come out as the identity with all signs positive.
4. Density against SchNOrb: the density matrix from the published Hamiltonian, which has its lowest 13
   generalized eigenvectors doubly occupied, against psi4's.
5. Energy against SchNOrb, reported only.

Test on the first 20 snapshots (job 61217874, `/work/xw262/HydraGNN_archive/md17_tests/logs/md17-build-61217874/checks_0_20.csv`, archived 2026-11-06), mean and max over the
snapshots:

| check | mean | max |
|---|---|---|
| electron count error | 2.9e-14 | 6.4e-14 |
| idempotency error | 1.4e-14 | 2.6e-14 |
| overlap against SchNOrb, unrounded geometry | 9.4e-7 | 1.3e-6 |
| density against SchNOrb, unrounded geometry, mean absolute entry difference | 3.2e-6 | 4.1e-6 |
| density against SchNOrb, unrounded geometry, largest entry difference | 1.5e-4 | 2.5e-4 |
| density change from rounding the positions, largest entry | 3.6e-5 | 7.4e-5 |
| psi4 energy minus SchNOrb energy, Hartree | 3.5e-5 | 5.6e-5 |

The overlap difference is at the float32 precision of the stored SchNOrb matrices. The density difference
between psi4 and ORCA comes from the two programs and their DFT grids. It is small on average, but its largest
entries reach about 2.5e-4.

The finalize stage of `md17_data.py` requires checks 1 to 3 to pass on all 30,000 snapshots and summarizes the other
columns.

Full build (array 61217988, finalize job 61221394, `/work/xw262/HydraGNN_archive/md17_data/logs/md17-build-61217988/finalize.log`, archived
2026-11-19), all 30,000 snapshots:

| check | mean | max |
|---|---|---|
| electron count error | 3.1e-14 | 1.6e-13 |
| idempotency error | 1.4e-14 | 4.5e-14 |
| overlap against SchNOrb, unrounded geometry | 9.5e-7 | 1.6e-6 |
| density against SchNOrb, mean absolute entry difference | 3.5e-6 | 6.6e-6 |
| density against SchNOrb, largest entry difference | 1.5e-4 | 4.3e-4 |
| psi4 energy minus SchNOrb energy, Hartree | 3.3e-5 | 7.1e-5 |

Preprocessed pickle (job 61221771, 1.3 GB), checked by `utils/check_md17_pickle.py`, now the check stage of
`md17_data.py` (job 61223696, `logs/md17-check-61223696/`):
- every sample has dataset_name md17, 72 basis functions and 26 electrons;
- the electron count from the stored float32 fields is off by at most 2.5e-7;
- the stored fields match the wavefunction files to about 1e-7 (first 20 samples of each split);
- the split record is `logs/md17-check-61223696/split_MD17ethanol_pbe_def2svp_delta_uptr_overlap.json`.

Smoke test of the Schur decoder (job 61223697, `/work/xw262/HydraGNN_archive/md17_tests/logs/md17-schur-train-61223697-NN1-DCC-teacher_forcing-joint-total/`, archived 2026-11-06 without its checkpoint):
`scripts/dcc/md17_schur_dcc.sh` with one epoch of 5 batches per split. Training, validation and test ran with finite
losses, about 1.5 GB of GPU memory per rank, and no skipped conformer.

## Layout

The data is written in the QMugs layout, so `QMugsDataset` in `examples/qmugs/qmugs.py` reads it unchanged. Each
snapshot is one "molecule" with one conformer:

```
/work/xw262/md17/
├── raw/                                  # SchNOrb archive, its sha256 and the ASE database
├── wfns/md17_ethanol/ethanol_<index>/conf_00.npy   # psi4 wavefunction, index 00000 to 29999
├── structures/ethanol_<index>/conf_00.sdf          # rounded positions, bonds, DFT:TOTAL_ENERGY
├── tarball_assignment.csv                # snapshot list, read by QMugsDataset
├── densmat_sizes.json                    # 72 basis functions per snapshot, read by QMugsDataset
└── MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle/   # preprocessed dataset
```

- The column and field named `chembl_id` hold the snapshot ID, for example `ethanol_00042`. These are NOT ChEMBL
  IDs. `conformer_id` is always `00`.
- The SDF property `GFN2:TOTAL_ENERGY` is NaN, because no xTB energy exists. `QMugsDataset` reads it but does not
  store it.
- Every sample carries `dataset_name` "md17".
- The promolecular density matrices are in
  `/work/xw262/artifacts/DCC_MODEL-MD17ethanol_pbe_def2svp_delta_uptr_overlap_DATA-MD17ethanol_pbe_def2svp_delta_uptr_overlap/`.

## Changes to `examples/qmugs/`

Three opt-in edits, each with the old behaviour as the default:
- `qmugs_densmat_train.py`: the argument `--download_config`, default `utils/download_data.json`.
- `qmugs.py`: the optional key `densmat_sizes_path` in the download config, default `eda/densmat_eda.json`.
- `qmugs.py`: the optional key `dataset_name`, default "qmugs".

Regression check (job 61218142, `/work/xw262/HydraGNN_archive/md17_tests/logs/md17-qmugs-regression/`, archived 2026-11-06): QMugs preprocessing with perc_load 0.0001 and the
overlap matrix stored, run with the code from before the edits and with the edited code. The two outputs give
identical samples in the same order (183 samples). The path fields differ only in their root directory.

## Pipeline and files

Only the data building is specific to MD17. Preprocessing, training, inference and figures run the QMugs scripts in
`examples/qmugs/` with MD17 settings.

| step | script here | QMugs script it runs | SLURM wrapper |
|---|---|---|---|
| download, inspect, build, finalize, check | `md17_data.py` (stages `inspect`, `build`, `finalize`, `check`) | helpers from `utils/utils.py` | `md17_data_dcc.sh` (`MD17_STAGE`) |
| preprocessing into the pickle | | `qmugs_densmat_train.py --preonly` | `md17_schur_pre_dcc.sh` |
| training, Schur decoder | `md17_schur.json` | `qmugs_densmat_train.py` | `md17_schur_dcc.sh` |
| training, dense head | `loss_trials/md17_dense_c1.json` | `qmugs_densmat_train.py` | `md17_densmat_dcc.sh` |
| inference | | `qmugs_densmat_inference.py` | `md17_schur_inference_dcc.sh`, `md17_inference_dcc.sh` |
| figures | | `figs.py` | `md17_schur_figs_dcc.sh` |
| promolecular baseline | | `promolecular_baseline.py` | `md17_promolecular_dcc.sh` |

All wrappers are in `scripts/dcc/` and are submitted from `examples/md17_densmat`.

Other files:
- `utils/md17_data.json`: paths, the download URL and the psi4 settings.
- `md17_schur.json`: `examples/qmugs/qmugs_schur.json` with `max_basis_dim` 72, nothing else changed.
- `utils/check_neighbour_cap.py`, `utils/check_radius_cap_settings.py`: the neighbour cap diagnostics (see "Known
  issue" below).
- `loss_trials/`: the configs of the loss trials of 2026-11-06, and the chain scripts `continue_dcc.sh` and
  `eval_after_dcc.sh`. New rounds write their ledger to `logs/md17-loss-trials/`. `summarize.py` prints the tables of
  `REPORT-2026-11-19.md`.
- `REPORT-2026-11-19.md`: the results of the loss trials, dense and Schur, up to 200 epochs.
- `slurm_output/`: SLURM logs, one subdirectory per job type.

**Consolidation of 2026-11-19.** `md17_data.py` and `md17_data_dcc.sh` replaced the following:
- `utils/inspect_raw.py`, `utils/build_wfns.py`, `utils/finalize_md17.py` and `utils/check_md17_pickle.py`;
- `md17_download_dcc.sh`, `md17_build_dcc.sh` and `md17_check_dcc.sh`.

The code of each stage is unchanged. The old files are in `/work/xw262/HydraGNN_archive/md17_data/code_before_2026-11-19/`. The only additions:
- the finalize option `--output_dir`;
- a download that checks the stored sha256 instead of overwriting it;
- `tar -m`.

Regression check, job 62175369, `/work/xw262/HydraGNN_archive/md17_data/logs/md17-data-regression-2026-11-19/`:
- **build:** snapshots 0 and 1 were rebuilt into a scratch directory. The largest density matrix difference against
  the existing wavefunctions is 5.8e-13 and 8.6e-13.
- **finalize:** rerun on the full build. `tarball_assignment.csv` is byte-identical, and the sizes in
  `densmat_sizes.json` are identical. Only its `source` field differs, because it now names `md17_data.py`.

`promolecular_baseline.py` moved unchanged from `utils/` to `examples/qmugs/`, since nothing in it is specific to
MD17.

## Commands

From `examples/md17_densmat`, in order:

```
MD17_STAGE=download sbatch --mem=16G -t 02:00:00 scripts/dcc/md17_data_dcc.sh
MD17_STAGE=build MD17_STOP=20 MD17_PER_TASK=20 MD17_UNROUNDED_CHECK=1 sbatch --array=0 scripts/dcc/md17_data_dcc.sh
MD17_STAGE=build MD17_PER_TASK=300 sbatch --array=0-99 scripts/dcc/md17_data_dcc.sh
MD17_STAGE=finalize MD17_BUILD_LOG_DIR=/work/$USER/HydraGNN/logs/md17-build-<array job id> sbatch -c 4 --mem=32G scripts/dcc/md17_data_dcc.sh
sbatch scripts/dcc/md17_schur_pre_dcc.sh
MD17_STAGE=check sbatch -c 4 --mem=32G -t 04:00:00 scripts/dcc/md17_data_dcc.sh
```

## Split

`QMugsDataset._train_val_test_ids` with `--perc_load 1.0 --perc_train 0.8` and the fixed seed of
`qmugs_densmat_train.py`, random over snapshots: 24,000 train, 2,999 validation, 3,001 test. The validation count
is 2,999 rather than 3,000 because the existing code computes the validation fraction as (1 - 0.8) / 2, which is
0.09999999999999998 in floating point, and truncates 30,000 times that to 2,999. The split is recorded by the check
stage of `md17_data.py`.
- MD frames are correlated, so a random split is optimistic about generalization. PhiSNet and QHNet also use
  random splits on this data, but with 25,000 train, 500 validation and 4,500 test.

## Known issue: the neighbour cap drops bonds

`md17_schur.json` keeps `radius` 7.0 and `max_neighbours` 7 from `qmugs_schur.json`. The radius graph built during
preprocessing then keeps at most 7 incoming edges per atom, and these are not the nearest atoms. In ethanol each
atom has 8 candidates, and in every sample the hydroxyl hydrogen (atom 8) sends no message to any atom, including
its bonded oxygen. `utils/check_neighbour_cap.py` (`logs/md17-neighbour-cap-2026-11-05/`) on 50 test samples:

| dataset | targets receiving from exactly their nearest candidates | directed edges shorter than 1.6 Angstrom missing |
|---|---|---|
| MD17 ethanol | 32% | 6.3% |
| QMugs001_max800 (QMugs baseline) | 1.4% | 29.5% |

The edges are stored in the pickle, so changing `max_neighbours` requires preprocessing again. Not changed yet
(decision 2026-11-05: keep 7 for now).

Cause:
- `torch_geometric.transforms.RadiusGraph` calls torch_cluster. torch_cluster's documentation says that when an
  atom has more candidates within the radius than `max_num_neighbors`, the returned neighbours "are picked
  randomly".
- HydraGNN's periodic class `RadiusGraphPBC` (`hydragnn/preprocess/graph_samples_checks_and_updates.py`,
  `_limit_neighbors`) sorts the candidates by edge length and keeps the nearest. Only the non-periodic path is
  affected.

Settings of other HydraGNN examples (`utils/check_radius_cap_settings.py`, same log directory). Their datasets are not
on disk, so each example's radius and cap are applied to 50 stored test geometries of MD17 ethanol (9 atoms) and of
QMugs (21 to 75 atoms). Rebuilding with radius 7 and cap 7 reproduces the stored edges in 50 of 50 samples of both.
The table gives the fraction of directed edges shorter than 1.6 Angstrom that are missing:

| example settings | radius, cap | MD17 ethanol | QMugs |
|---|---|---|---|
| qmugs, md17_densmat | 7, 7 | 0.063 | 0.295 |
| md17 (upstream, uracil) | 7, 5 | 0.196 | 0.442 |
| ani1_x, qcml, open_molecules_2025 | 10, 10 | 0 | 0.184 |
| ani1_x mlip, qm7x, transition1x | 5, 50 | 0 | 0 |
| nabla2_dft | 5, 40 | 0 | 0 |
| multibranch GFM260, multidataset_hpo_sc26 mlip | 5, 20 | 0 | 0.025 |
| pubchem_gaussian | 11.34, 64 | 0 | 0 |

qm9 and zinc use the bond graphs of the PyG datasets, not a radius graph, so their settings do not apply.

## Known carry-over

`natoms` is uninitialized memory in every sample, as in every QMugs dataset (`examples/qmugs/qmugs.py`,
`torch.IntTensor(number of atoms)`). Nothing reads it; `natoms_int` holds the number of atoms.

## PhiSNet backbone and matrix head

The PhiSNet backbone (`mpnn_type: "PhiSNet"`) and its equivariant matrix head were added on 2026-11-19. They are
documented in "PhiSNet backbone and matrix head" in `examples/qmugs/README.md`.

Full matrix only: since 2026-11-20 the PhiSNet head is trained on the total density matrix, and the delta target is
ignored for now, because the stored SAD promolecular matrix is not rotation-invariant.

What concerns MD17:
- **Neighbour cap.** Under its default `phisnet_graph` `"within_cutoff"`, the backbone builds its own graph from
  all atom pairs closer than the cutoff. The known issue above (the hydroxyl hydrogen sends no messages) does not
  arise. All 72 ordered pairs of ethanol lie within the 15 bohr cutoff in the tested snapshot.
- **Profile.** At the paper's size, one forward and backward pass of backbone and head on one RTX A5000 needs:
  - 3.8 GB and 1.33 s for 10 conformers;
  - 11.4 GB and 1.59 s for 32 conformers.

  Source: job 62176626, `/work/xw262/HydraGNN_archive/phisnet_development/logs/phisnet/profile-62176626/profile.json`.
- **Smoke runs.** 1-epoch runs (5 batches, a small PhiSNet) through the unchanged training script, with the Schur
  decoder (job 62176771) and the dense head (job 62176772), completed with finite losses. Runs and configs are archived in
  `/work/xw262/HydraGNN_archive/phisnet_development/`.

Training and inference with the matrix head (since 2026-11-20), from `examples/md17_densmat`:
- `sbatch scripts/dcc/md17_phisnet_dcc.sh` trains with `md17_phisnet.json`: paper size, MAE only, 32 conformers per
  rank, 50 epochs. The log goes to `slurm_output/phisnet_train/`, the run to `logs/md17-phisnet-train-<job>-NN1-DCC`.
- `MODEL_DIR=... CHECKPOINT_PATH=... sbatch scripts/dcc/md17_phisnet_inference_dcc.sh` runs inference. Add
  `PERC_DOWNSAMPLE_TEST=0.1 RUN_DOWNSTREAM_CALCULATION=1 DOWNSTREAM_CALCULATIONS='electron_density dipole_moment'`
  for the 300-conformer downstream subset. The log goes to `slurm_output/phisnet_inference/`.
- Figures use `scripts/dcc/md17_schur_figs_dcc.sh` with `LOG_DIR` set to the inference run.
- The verification of the wiring is in "Training and inference with the matrix head" in `examples/qmugs/README.md`.

The 50-epoch MD17 runs with the PhiSNet backbone (dense head, Schur decoder, PhiSNet head; 2026-11-20) are in
`phisnet_runs/`, see its `README.md`.
