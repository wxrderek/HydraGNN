# DeepDFT: electron density on a grid (not the 1-RDM)

This directory trains and evaluates DeepDFT models in HydraGNN. DeepDFT predicts the electron density
directly at query points ("probes"), instead of predicting the density matrix. It is an alternative to
the 1-RDM models of `examples/qmugs/` and `examples/md17_densmat/`, and is evaluated on the same test
conformers and the same grid, so the numbers compare directly.

References, in `references/deepdft/`:
- P. B. Jørgensen and A. Bhowmik, NeurIPS 2020 workshop: the invariant model, SchNet-like, `deepdft_arxiv/`.
- P. B. Jørgensen and A. Bhowmik, npj Comput. Mater. 8, 183 (2022): the equivariant model, PaiNN-like,
  `s41524-022-00863-y.pdf`.
- The authors' code and pretrained QM9 models, `deepdft_code/` (MIT license).

Plan: `~/.claude/plans/luminous-wiggling-spring.md` (approved 2026-11-19). Verification report and job
ledger: `REPORT-2026-11-20.md` in this directory and `logs/deepdft-density/jobs.tsv`.

## The model

- An atom model, which is a HydraGNN backbone, runs T message-passing steps between atoms.
- Probe vertices only receive messages: probe step t receives messages from the atom states after atom
  step t. A final network maps each probe state to the density there.

There are two reference variants, and the probe decoder can also run on HydraGNN's own backbones:

| config | atom model | probe decoder | T | features | reference |
|---|---|---|---|---|---|
| `deepdft_painn.json` | `DeepDFTPaiNN`, the reference's PaiNN atom model | equivariant | 3 | 128 | yes, npj 2022 |
| `deepdft_schnet.json` | `DeepDFTSchNet`, the reference's invariant atom model | invariant | 6 | 128 | yes, NeurIPS 2020 |
| `hydragnn_painn_probe.json` | HydraGNN `PAINN`, unchanged | equivariant | 3 | 128 | no |
| `hydragnn_scf_probe.json` | HydraGNN `SchNet` (SCFStack), unchanged | invariant | 6 | 128 | no |

The last two rows are not DeepDFT. HydraGNN's PAINN differs from the reference's in three ways:
- it adds a Linear-Tanh-Linear after each layer;
- it embeds atoms through a linear layer, not a per-element table;
- its last layer does not update the vector state, so the equivariant probe's last step reads the vector
  state after the message step.

HydraGNN's SchNet layer is a plain CFConv, without DeepDFT's residual transition network or receiver state.

**Code:**
- `hydragnn/models/deepdft_stack.py`: the two atom models;
- `hydragnn/models/backends/deepdft/layers.py`: the ported layers, with the MIT license file;
- `hydragnn/decoders/deepdft/`: the probe models, `probe.py`, and the wrapper `DeepDFTDensityModel`, `model.py`;
- `Base.encode_layer_states` in `hydragnn/models/base.py`: the node states after every layer.

## Data and targets

The existing pickles are used unchanged:
- `/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle`;
- `/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle`.

Both have the same splits as every 1-RDM run.

**Grid.** Each molecule's grid is psi4's cube grid: the atoms' bounding box plus 4 bohr on each side, at a
spacing of 0.2 bohr. This is the literal rule of `CubicScalarGrid::build_grid` (archived `csg.cc`), and the
same grid as the 1-RDM density metric. It is close to the paper's QM9 setup: a vacuum gap of at least 4 Å
between images and a spacing of about 0.1 Å.

**Probes.**
- Training: 1000 grid points per molecule, uniform with replacement, fresh every step.
- Validation and test: 5000 per molecule, fixed by a seed and the conformer's identifiers, so they do
  not depend on batching.

**Target.** The density at a probe is the basis functions there, times the stored true density matrix (the
delta target plus the promolecular matrix), times the basis functions there. It is evaluated exactly in
float64 with `hydragnn/domain_losses/electron_density.py:basis_values`. No grid files are written.

**Units.**
- Positions are in Å and densities in electrons per cubic Å, as in the reference.
- The conversion uses psi4's constant, 0.52917721067 Å per bohr.

**Loss.** The MSE of the probe densities. The MAE is logged as `diagnostic.probe_mae`.

## Configuration

Atom model, `NeuralNetwork.Architecture`:

| key | meaning | value in the configs |
|---|---|---|
| `mpnn_type` | `DeepDFTPaiNN` or `DeepDFTSchNet` | |
| `hidden_dim` | node state size | 128 |
| `num_conv_layers` | interaction steps | 3 (PaiNN), 6 (SchNet) |
| `radius` | cutoff, Å | 4.0 |
| `num_radial` | DeepDFTPaiNN sinc functions | 30 |
| `deepdft_gaussian_step` | DeepDFTSchNet Gaussian spacing and width, Å; ceil(cutoff / step) = 40 functions | 0.1 |
| `deepdft_graph` | `within_cutoff`: all atom pairs closer than the cutoff, no neighbour cap; `stored`: the pickle's edges | `within_cutoff` |

Decoder, `NeuralNetwork.DeepDFTDecoder`:

| key | meaning | value |
|---|---|---|
| `variant` | `invariant` or `equivariant` | |
| `stored_target` | what `y` holds, `delta` or `total`; both pickles hold `delta` | `delta` |
| `basis_table` | `examples/qmugs/utils/def2-svp_shells.json` | |
| `cutoff` | probe-to-atom cutoff, Å; must equal `radius` for the DeepDFT atom models | 4.0 |
| `num_radial`, `gaussian_step` | probe edge expansion; must equal the atom model's | 30, 0.1 |
| `train_probes`, `eval_probes` | probes per molecule | 1000, 5000 |
| `grid_spacing_bohr`, `grid_overage_bohr` | the grid | 0.2, 4.0 |
| `seed` | seed of the evaluation probes | 0 |

**Refused** with a ValueError:
- the equivariant probe on a backbone other than DeepDFTPaiNN or PAINN;
- a cutoff or edge expansion that differs from a DeepDFT atom model's;
- for the DeepDFT atom models: global attention, graph conditioning, periodic boundary conditions and
  edge features.

**Training settings** (`Training` block and `deepdft_density_train.py`): Adam at learning rate 1e-4, 2
molecules per step, one GPU, MSE.

## Deviations from the reference

- **Learning-rate decay.** The reference multiplies the rate by 0.96 to the power (step / 100,000) after every
  step. HydraGNN's `train_validate_test` calls the scheduler once per epoch, so the same formula is applied
  once per epoch with the number of steps done (`DeepDFTLearningRateDecay`). On MD17, at 12,000 steps per
  epoch, the rate changes by about 0.5 % within an epoch.
- **Validation.** Once per epoch rather than every 5000 steps. The best epoch is chosen by the validation MSE,
  the loop's loss; the reference chooses by the validation MAE, which is logged as `diagnostic.probe_mae`.
- **No rotating pool.** It was an I/O workaround for CHGCAR files.
- **Graphs.** Atom and probe edges come from enumerating every pair within a molecule, not from a neighbour
  list. The result is the same set of edges; `torch_cluster` radius searches were not used because they
  cap the number of neighbours (32 by default).
- **Periodic cells.** The cell displacement of the reference is dropped; molecules are isolated.
- **Data.** The densities come from psi4 (QMugs ωB97X-D, MD17 PBE, def2-SVP), not from VASP PBE grids.

## Paper versus code

The code is ported literally. The released weights were trained with the code, and check T1 loads them.
Where the papers' equations differ from the code:
- **Invariant atom messages.** The code concatenates the sender and the receiver states
  (`include_receiver=True`); the 2020 paper's message function uses the sender only.
- **Invariant probe forget gate.** The code computes it from the probe state; the paper's equation writes it
  with the message.
- **Invariant probe messages.** These also concatenate the atom (sender) and probe (receiver) states.
- **Activation.** The paper names the softplus; the code uses the shifted softplus, softplus minus the
  logarithm of 2.

## Checks

`deepdft_density_test.py`, CPU float64, and `scripts/dcc/deepdft_density_test_dcc.sh`. Results are in
`REPORT-2026-11-20.md` in this directory, which also holds the MD17 50-epoch results of both variants (2026-11-20).

| check | what | result |
|---|---|---|
| T1 | port against the reference code, both variants, released QM9 weights loaded into both, on MD17 and QMugs molecules | identical: largest difference 0 |
| T2 | densities under rotation and translation of atoms and probes, and under atom permutation, all four configs | changes of at most 4e-15 relative |
| T3 | batched against single-molecule output, evaluation probes against batch composition | identical probes; differences at most 6e-17 |
| T4 | exact target against psi4 cubeprop values at 20,000 grid points, 2 MD17 and 2 QMugs conformers | relative differences at most 7.6e-6, the 5 significant digits of a cube file |
| T5 | grid origin, spacing and shape against psi4-written cubes | same shapes and spacing, origins within 1e-6 bohr |
| T6 | last state of `encode_layer_states` against `encode`, all four backbones | identical; the Base.py edit adds 34 lines and removes none |

## Commands

From `examples/deepdft_density`:

```
sbatch scripts/dcc/deepdft_density_test_dcc.sh
DEEPDFT_CONFIG=deepdft_painn.json DEEPDFT_DATASET=md17 DEEPDFT_NUM_EPOCH=50 sbatch scripts/dcc/deepdft_density_train_dcc.sh
DEEPDFT_MODEL_DIR=<run dir> DEEPDFT_CHECKPOINT=<run dir>/<run>_epoch_<n>.pk DEEPDFT_DATASET=md17 DEEPDFT_PERC_DOWNSAMPLE=0.1 \
    DEEPDFT_REFERENCE_CONFORMERS=/work/xw262/HydraGNN/logs/md17-promolecular-61230363/downstream/conformers.json \
    sbatch scripts/dcc/deepdft_density_inference_dcc.sh
```

- `HYDRAGNN_MAX_NUM_BATCH` caps the batches per epoch. Unlike the 1-RDM wrappers, the training wrapper
  leaves it unset, so an epoch is a full pass.
- The downstream subsets are the same as in the 1-RDM runs (`--perc_downsample 0.1`):
  - MD17: 300 conformers, reference list `logs/md17-promolecular-61230363/downstream/conformers.json`;
  - QMugs: 186 conformers, reference list `logs/deepdft-density/reference_conformers_qmugs_59411997.json`.
- The wrappers stop if CUDA is unavailable. On 2026-11-20 the GPU of node `dcc-youlab-gpu-ferc-s-aa25-19`
  failed CUDA initialization, and torch fell back to the CPU without stopping. Submit with
  `--exclude=dcc-youlab-gpu-ferc-s-aa25-19` until it is fixed.

## Known issues

- With `hydragnn_painn_probe.json`, PAINN reads the pickle's stored graph (radius 7, at most 7 neighbours),
  which drops some bond edges ([neighbour cap issue](../md17_densmat/README.md)). The DeepDFT atom models
  build their own graph without a cap.
- The integrated L² metric on the 0.2 bohr grid does not resolve heavy-atom cores. On QMugs it is unreliable
  for molecules with Br, Cl or S (`examples/qmugs/density_loss/REPORT-2026-11-06.md`). The absolute
  fractional error is not affected in the same way.
