###########################################################################################
# Checks of the DeepDFT port and density model (hydragnn/decoders/deepdft/, hydragnn/models/DeepDFTStack.py)
#
#   T1  port against the reference code with the released QM9 weights, both variants, float64
#   T2  rotation, translation and atom permutation of the predicted densities, all four atom-model and decoder pairs
#   T3  batched against single-molecule output, and evaluation probes independent of the batch
#   T4  target densities against psi4 cubeprop values at the same grid points
#   T5  the probe grid against the grid of a psi4-written cube
#   T6  last state of Base.encode_layer_states against Base.encode
# CPU, float64. MD17 ethanol and QMugs baseline test samples, read from the existing pickles.
#
# Run from examples/deepdft_density with the HydraGNN environment:
#   python deepdft_density_test.py --log_dir ... [--checks T1 T2 ...]
###########################################################################################

import os, sys, json
import logging
import argparse

import numpy as np
import torch
import psi4
from torch_geometric.data import Batch

from hydragnn.utils.datasets.pickledataset import SimplePickleDataset
from hydragnn.models.create import create_model
from hydragnn.decoders import DeepDFTDensityModel
from hydragnn.decoders.deepdft.model import (
    PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM,
    cube_grid,
    grid_points,
    true_density_at_points,
)
from hydragnn.domain_losses.electron_density import load_basis_table
from hydragnn.utils.model.deepdft.layers import BOHR_IN_ANGSTROM, pairs_within_cutoff

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REFERENCE_CODE = os.path.join(ROOT, 'references', 'deepdft', 'deepdft_code')
BASIS_TABLE = os.path.join(ROOT, 'examples', 'qmugs', 'utils', 'def2-svp_shells.json')
DATASETS = {
    'md17': '/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle',
    'qmugs': '/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle',
}
# the raw QMugs wavefunctions moved from /work to /cwork on 2026-10-29; the stored paths still name /work
WFN_PREFIXES = {'/work/xw262/qmugs/': '/cwork/xw262/qmugs/'}
NUM_SAMPLES = 2
EVAL_PROBES = 400
OUTPUT_HEADS = {'graph': [{'type': 'branch-0', 'architecture': {'num_sharedlayers': 0, 'dim_sharedlayers': 8, 'num_headlayers': 1, 'dim_headlayers': [8]}}]}

sys.path.insert(0, os.path.join(ROOT, 'examples', 'qmugs'))
from utils.inference_utils import write_cubeprops, read_cubeprops


def load_samples(name: str):
    '''first test samples of one dataset, in float64, with the atomic number as the only node input feature'''
    dataset = SimplePickleDataset(basedir=DATASETS[name], label='testset')
    samples = []
    for index in range(NUM_SAMPLES):
        sample = dataset.get(index)
        sample.x = sample.x[:, :1].to(torch.float64)
        for key in ('pos', 'y', 'promolecular_upper_triangle', 'atomic_numbers', 'edge_shifts'):
            setattr(sample, key, getattr(sample, key).to(torch.float64))
        samples.append(sample)
    return samples


def build_backbone(kind: str, num_layers: int):
    '''a backbone of hidden size 128 built through create_model, the factory used by create_model_config'''
    arguments = dict(
        input_dim=1, hidden_dim=128, output_dim=[1], pe_dim=0, global_attn_engine=None, global_attn_type=None,
        global_attn_heads=0, output_type=['graph'], output_heads=OUTPUT_HEADS, activation_function='relu',
        loss_function_type='mse', task_weights=[1.0], num_conv_layers=num_layers, use_gpu=False,
    )
    if kind == 'DeepDFTPaiNN':
        return create_model('DeepDFTPaiNN', radius=4.0, num_radial=30, **arguments)
    if kind == 'DeepDFTSchNet':
        return create_model('DeepDFTSchNet', radius=4.0, deepdft_gaussian_step=0.1, **arguments)
    if kind == 'PAINN':
        # the stored graphs of both pickles were built with radius 7 and max_neighbours 7
        return create_model('PAINN', radius=7.0, num_radial=6, max_neighbours=7, **arguments)
    if kind == 'SchNet':
        return create_model('SchNet', radius=4.0, num_gaussians=40, num_filters=128, max_neighbours=64, **arguments)
    raise ValueError(kind)


def build_model(kind: str, num_layers: int):
    '''backbone plus decoder in evaluation mode, the equivariant probe on PaiNN backbones and the invariant probe otherwise'''
    variant = 'equivariant' if kind in ('DeepDFTPaiNN', 'PAINN') else 'invariant'
    model = DeepDFTDensityModel(
        build_backbone(kind, num_layers), variant, 'delta', BASIS_TABLE, cutoff=4.0, num_radial=30,
        gaussian_step=0.1, eval_probes=EVAL_PROBES,
    )
    return model.eval()


def predict(model, batch, positions, probe_batch):
    '''predicted densities at given probe positions'''
    inv_states, equiv_states = model.backbone.encode_layer_states(batch)
    return model.probe_density(batch, inv_states, equiv_states, positions, probe_batch)


def check_t1(log):
    '''port against the reference with the released QM9 weights'''
    sys.path.insert(0, REFERENCE_CODE)
    import ase.data
    import densitymodel
    import layer
    assert len(ase.data.atomic_numbers) == 119
    failures = []
    for variant, folder, num_layers, kind in (
        ('equivariant', 'qm9_painn', 3, 'DeepDFTPaiNN'),
        ('invariant', 'qm9_schnet', 6, 'DeepDFTSchNet'),
    ):
        state = torch.load(os.path.join(REFERENCE_CODE, 'pretrained_models', folder, 'best_model.pth'), map_location='cpu')['model']
        if variant == 'equivariant':
            reference = densitymodel.PainnDensityModel(num_layers, 128, 4.0)
        else:
            reference = densitymodel.DensityModel(num_layers, 128, 4.0)
        reference.load_state_dict(state)
        reference = reference.double().eval()

        # the same weights in the port, by renaming the reference keys
        model = build_model(kind, num_layers)
        mapped = {}
        for key, value in state.items():
            parts = key.split('.')
            if key.startswith('atom_model.atom_embeddings'):
                mapped['backbone.atom_embeddings.' + parts[-1]] = value
            elif key.startswith('atom_model.interactions.'):
                mapped[f'backbone.graph_convs.{parts[2]}.interaction.' + '.'.join(parts[3:])] = value
            elif key.startswith('atom_model.scalar_vector_update.'):
                mapped[f'backbone.graph_convs.{parts[2]}.update.' + '.'.join(parts[3:])] = value
            elif key.startswith('probe_model.'):
                mapped[key] = value
            else:
                raise KeyError(key)
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        assert not unexpected, unexpected
        # only the backbone's unused HydraGNN heads are left without reference weights
        stray = [k for k in missing if not k.startswith(('backbone.heads_NN', 'backbone.graph_shared'))]
        assert not stray, stray
        log.info(f'T1 {variant}: {len(mapped)} reference tensors mapped, {len(missing)} unused head tensors not mapped')

        for name in ('md17', 'qmugs'):
            samples = load_samples(name)
            batch = Batch.from_data_list(samples)
            with torch.no_grad():
                grid_index, probe_batch = model.sample_probes(batch)
                positions = model.probe_positions(batch, grid_index, probe_batch)
                ported = predict(model, batch, positions, probe_batch)

                # the reference's padded dictionaries, with the same atom and probe edges
                dicts = []
                for graph, sample in enumerate(samples):
                    atoms = sample.pos # (n_atoms, 3)
                    probes = positions[probe_batch == graph] # (n_probes, 3)
                    zeros_atoms = torch.zeros(atoms.shape[0], dtype=torch.long)
                    zeros_probes = torch.zeros(probes.shape[0], dtype=torch.long)
                    atom_edges = pairs_within_cutoff(atoms, zeros_atoms, atoms, zeros_atoms, 4.0, exclude_self=True)
                    probe_edges = pairs_within_cutoff(atoms, zeros_atoms, probes, zeros_probes, 4.0, exclude_self=False)
                    dicts.append({
                        'nodes': sample.atomic_numbers.reshape(-1).to(torch.long),
                        'atom_edges': atom_edges,
                        'atom_edges_displacement': torch.zeros((atom_edges.shape[0], 3), dtype=torch.float64),
                        'probe_edges': probe_edges,
                        'probe_edges_displacement': torch.zeros((probe_edges.shape[0], 3), dtype=torch.float64),
                        'num_nodes': torch.tensor(atoms.shape[0]),
                        'num_atom_edges': torch.tensor(atom_edges.shape[0]),
                        'num_probe_edges': torch.tensor(probe_edges.shape[0]),
                        'num_probes': torch.tensor(probes.shape[0]),
                        'probe_xyz': probes,
                        'atom_xyz': atoms,
                        'cell': torch.zeros((3, 3), dtype=torch.float64),
                    })
                input_dict = {k: layer.pad_and_stack([d[k] for d in dicts]) for k in dicts[0]}
                expected = reference(input_dict) # (num_molecules, n_probes)
            assert expected.shape == (len(samples), EVAL_PROBES)
            difference = float(torch.max(torch.abs(expected.reshape(-1) - ported)))
            scale = float(torch.max(torch.abs(expected)))
            log.info(f'T1 {variant} {name}: largest absolute difference {difference:.3e}, largest density {scale:.3e} electrons per cubic Angstrom')
            if difference > 1e-10:
                failures.append(f'T1 {variant} {name}: {difference:.3e}')
    return failures


def check_t2(log):
    '''rotation, translation and permutation of the atoms and probes'''
    failures = []
    generator = torch.Generator().manual_seed(0)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] = -rotation[:, 0]
    shift = torch.tensor([0.7, -1.3, 2.1], dtype=torch.float64)
    for kind, num_layers in (('DeepDFTPaiNN', 3), ('DeepDFTSchNet', 6), ('PAINN', 3), ('SchNet', 6)):
        model = build_model(kind, num_layers)
        for name in ('md17', 'qmugs'):
            sample = load_samples(name)[0]
            batch = Batch.from_data_list([sample])
            with torch.no_grad():
                grid_index, probe_batch = model.sample_probes(batch)
                positions = model.probe_positions(batch, grid_index, probe_batch)
                original = predict(model, batch, positions, probe_batch)

                # rotation about the centroid and a translation, applied to atoms and probes
                center = sample.pos.mean(dim=0)
                moved = sample.clone()
                moved.pos = (sample.pos - center) @ rotation.T + center + shift
                moved_positions = (positions - center) @ rotation.T + center + shift
                rotated = predict(model, Batch.from_data_list([moved]), moved_positions, probe_batch)

                # a random order of the atoms, with the stored edges renumbered
                permutation = torch.randperm(sample.pos.shape[0], generator=generator)
                inverse = torch.argsort(permutation)
                permuted = sample.clone()
                for key in ('pos', 'x', 'atomic_numbers'):
                    setattr(permuted, key, getattr(sample, key)[permutation])
                permuted.edge_index = inverse[sample.edge_index]
                shuffled = predict(model, Batch.from_data_list([permuted]), positions, probe_batch)

            scale = float(torch.max(torch.abs(original)))
            rotation_error = float(torch.max(torch.abs(rotated - original))) / scale
            permutation_error = float(torch.max(torch.abs(shuffled - original))) / scale
            log.info(f'T2 {kind} {name}: relative change under rotation and translation {rotation_error:.3e}, '
                     f'under atom permutation {permutation_error:.3e}')
            if rotation_error > 1e-9 or permutation_error > 1e-9:
                failures.append(f'T2 {kind} {name}: {rotation_error:.3e}, {permutation_error:.3e}')
    return failures


def check_t3(log):
    '''batched against single-molecule output'''
    failures = []
    for kind, num_layers in (('DeepDFTPaiNN', 3), ('DeepDFTSchNet', 6)):
        model = build_model(kind, num_layers)
        for name in ('md17', 'qmugs'):
            samples = load_samples(name)
            with torch.no_grad():
                together = model(Batch.from_data_list(samples))
                target_together = model.target_density(Batch.from_data_list(samples), together['grid_index'], together['probe_batch'])
                for graph, sample in enumerate(samples):
                    alone = model(Batch.from_data_list([sample]))
                    mask = together['probe_batch'] == graph
                    same_probes = torch.equal(alone['grid_index'], together['grid_index'][mask])
                    difference = float(torch.max(torch.abs(alone['density'] - together['density'][mask])))
                    target_alone = model.target_density(Batch.from_data_list([sample]), alone['grid_index'], alone['probe_batch'])
                    target_difference = float(torch.max(torch.abs(target_alone - target_together[mask])))
                    log.info(f'T3 {kind} {name} molecule {graph}: same evaluation probes {same_probes}, largest '
                             f'density difference {difference:.3e}, largest target difference {target_difference:.3e}')
                    if not same_probes or difference > 1e-10 or target_difference > 1e-12:
                        failures.append(f'T3 {kind} {name} {graph}')
    return failures


def check_t4_t5(log, scratch_dir: str):
    '''targets against psi4 cubeprop values, and the grid against the psi4 cube header'''
    failures = []
    table = load_basis_table(BASIS_TABLE, torch.device('cpu'))
    psi4.core.be_quiet()
    psi4.set_memory('4 GB')
    psi4.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    generator = torch.Generator().manual_seed(0)
    for name in ('md17', 'qmugs'):
        for graph, sample in enumerate(load_samples(name)):
            wfn_path = str(sample.wfn_path)
            for old, new in WFN_PREFIXES.items():
                wfn_path = wfn_path.replace(old, new)
            wfn = psi4.core.Wavefunction.from_file(wfn_path)
            cube_dir = os.path.join(scratch_dir, f'{name}_{sample.chembl_id}_conf_{sample.conformer_id}')
            write_cubeprops(wfn, cube_dir, ['density'])
            cube = read_cubeprops(cube_dir, ['density'])['density']
            values = np.asarray(cube['values'], dtype=np.float64) # (n_x, n_y, n_z), electrons per cubic bohr
            metadata = cube['metadata']

            # T5: origin, spacing and shape
            batch = Batch.from_data_list([sample])
            origin, num_points = cube_grid(sample.pos.to(torch.float64) / BOHR_IN_ANGSTROM, 0.2, 4.0)
            same_shape = tuple(num_points) == tuple(metadata['grid_shape'])
            origin_difference = float(np.max(np.abs(np.asarray(origin) - metadata['origin'])))
            spacing_difference = float(np.max(np.abs(np.asarray(metadata['axis_vectors']) - 0.2 * np.eye(3))))
            log.info(f'T5 {name} {sample.chembl_id}: shape {tuple(num_points)} against {tuple(metadata["grid_shape"])}, '
                     f'largest origin difference {origin_difference:.3e} bohr, largest axis vector difference {spacing_difference:.3e} bohr')
            if not same_shape or origin_difference > 1e-5 or spacing_difference > 1e-9:
                failures.append(f'T5 {name} {graph}')
                continue

            # T4: exact density at random grid points against the cube values there
            total = int(np.prod(num_points))
            flat_index = torch.randint(total, (20000,), generator=generator)
            points = grid_points(origin, num_points, 0.2, flat_index)
            ours = true_density_at_points(batch, 0, points, 'delta', table) / PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM
            theirs = torch.from_numpy(values.reshape(-1)[flat_index.numpy()])
            difference = torch.abs(ours - theirs)
            relative = float(torch.max(difference / torch.clamp(torch.abs(theirs), min=1e-6)))
            electrons = float(np.sum(values) * metadata['voxel_volume'])
            log.info(f'T4 {name} {sample.chembl_id}: largest absolute difference {float(difference.max()):.3e} electrons '
                     f'per cubic bohr, largest relative difference {relative:.3e} (densities above 1e-6), largest density '
                     f'{float(theirs.max()):.3e}; cube grid sum {electrons:.6f} electrons, number of electrons {int(sample.n_electrons)}')
            # the cube file prints 5 significant digits; the stored matrices are float32
            if float(torch.max(difference - 1e-5 * torch.abs(theirs))) > 1e-9:
                failures.append(f'T4 {name} {graph}: {float(difference.max()):.3e}')
    return failures


def check_t6(log):
    '''last per-layer state against the node output of Base.encode'''
    failures = []
    for kind, num_layers in (('DeepDFTPaiNN', 3), ('DeepDFTSchNet', 6), ('PAINN', 3), ('SchNet', 6)):
        backbone = build_backbone(kind, num_layers).eval()
        for name in ('md17', 'qmugs'):
            batch = Batch.from_data_list(load_samples(name))
            with torch.no_grad():
                x, _, _, _ = backbone.encode(batch.clone())
                inv_states, _ = backbone.encode_layer_states(batch.clone())
            difference = float(torch.max(torch.abs(x - inv_states[-1])))
            log.info(f'T6 {kind} {name}: {len(inv_states)} layer states, last against encode {difference:.3e}')
            if len(inv_states) != num_layers or difference != 0.0:
                failures.append(f'T6 {kind} {name}: {difference:.3e}')
    return failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--checks', nargs='+', default=['T1', 'T2', 'T3', 'T4', 'T6'])
    args = parser.parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(args.log_dir, 'deepdft_density_test.log'))],
    )
    log = logging.getLogger('deepdft_density_test')
    torch.set_default_dtype(torch.float64)

    failures = []
    if 'T1' in args.checks:
        failures += check_t1(log)
    if 'T2' in args.checks:
        failures += check_t2(log)
    if 'T3' in args.checks:
        failures += check_t3(log)
    if 'T4' in args.checks or 'T5' in args.checks:
        failures += check_t4_t5(log, os.path.join(args.log_dir, 'cubes'))
    if 'T6' in args.checks:
        failures += check_t6(log)
    for failure in failures:
        log.info(f'FAIL: {failure}')
    log.info('ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECKS FAILED')
    sys.exit(1 if failures else 0)
