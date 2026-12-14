###########################################################################################
# Full-grid evaluation of a trained DeepDFT density model on the test set of a pickle dataset in the
# QMugs layout. For every test conformer the model is probed at every point of its psi4 cube grid
# (0.2 bohr, 4 bohr overage, hydragnn/decoders/deepdft/model.py:cube_grid), and the true density is the
# exact density of the stored density matrix at the same points.
#
# The electron density metrics of the 1-RDM downstream evaluation (QMugsInference in examples/qmugs/qmugs.py),
# with the same names, the same formulas and the same units, electrons per cubic bohr on a grid of bohr voxels,
# so the DeepDFT rows compare one to one with the dense and Schur rows:
#   electron_density_absolute_fractional_error   sum of absolute errors times the voxel volume over the
#                                                integral of the true density, Eq. 1 of the npj paper
#   electron_density_integrated_l2_error         square root of the integral of the squared error over the
#                                                square root of the integral of the squared true density
#   electron_density_mean_absolute_voxel_grid_error, ..._mean_squared_..., ..._root_mean_squared_...
#   electron_density_range_normalized_rmse       root mean squared error over the range of the true density
#   electron_density_true_integral, electron_density_predicted_integral   in electrons
# The test subset for perc_downsample below 1 follows qmugs_densmat_inference.py exactly.
#
# Saved for deepdft_density_figs.py, in the same log directory:
#   grids/<id>_conf_<c>.npz  full true and predicted grids of the figure conformers, chosen by the rule of
#                            examples/qmugs/figs.py (seed 0, random molecules), with cube metadata in bohr
#   radial_profile.npz       per conformer and per bin of distance to the nearest atom, exact over every grid point
#   pointwise_sample.npz     a fixed random sample of grid points per conformer, true and predicted density
#
# Run from anywhere with the HydraGNN environment, through scripts/dcc/deepdft_density_inference_dcc.sh.
###########################################################################################

import os, sys, json
import logging
import argparse
from collections import OrderedDict

import numpy as np
import torch
from torch_geometric.data import Batch

import hydragnn
from hydragnn.decoders import DeepDFTDensityModel
from hydragnn.decoders.deepdft.model import (
    BOHR_IN_ANGSTROM,
    PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM,
    conformer_seed,
    cube_grid,
    grid_points,
    true_density_at_points,
)
from hydragnn.domain_losses.electron_density import load_basis_table
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'qmugs'))
from utils.utils import DensityMatrixDataset

DATASETS = {
    'md17': '/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle',
    'qmugs': '/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle',
}
METRICS = [
    'electron_density_absolute_fractional_error',
    'electron_density_integrated_l2_error',
    'electron_density_mean_absolute_voxel_grid_error',
    'electron_density_mean_squared_voxel_grid_error',
    'electron_density_root_mean_squared_voxel_grid_error',
    'electron_density_range_normalized_rmse',
    'electron_density_true_integral',
    'electron_density_predicted_integral',
]
# the guard of QMugsInference against division by zero
EPS = 1e-12
# distance bins of the radial error profile, Angstrom; points beyond the last edge are counted in the last bin
RADIAL_BIN_WIDTH = 0.05
RADIAL_MAX_DISTANCE = 10.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True, help='training run directory with config.json')
    parser.add_argument('--checkpoint', type=str, required=True, help='checkpoint file of that run')
    parser.add_argument('--dataset', type=str, required=True, choices=sorted(DATASETS))
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--perc_downsample', type=float, default=1.0)
    parser.add_argument('--max_conformers', type=int, default=None, help='first conformers only, for smoke tests')
    parser.add_argument('--chunk', type=int, default=20000, help='grid points per forward pass')
    parser.add_argument('--reference_conformers', type=str, default=None,
                        help='json list of [chembl_id, conformer_id] the subset must equal, e.g. of a 1-RDM downstream run')
    parser.add_argument('--figure_num_molecules', type=int, default=None,
                        help='molecules whose full grids are saved, by the rule of figs.py; default 2 for the full test set, else 0')
    parser.add_argument('--figure_seed', type=int, default=0, help='seed of that rule, figs.py default 0')
    parser.add_argument('--pointwise_points', type=int, default=2000, help='grid points per conformer in pointwise_sample.npz')
    args = parser.parse_args()
    if args.figure_num_molecules is None:
        args.figure_num_molecules = 2 if args.perc_downsample >= 1.0 else 0

    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(args.log_dir, 'inference.log'))],
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # the model exactly as trained, from the saved config
    with open(os.path.join(args.model_dir, 'config.json'), 'r') as f:
        config = json.load(f)
    model = hydragnn.models.create_model_config(config=config['NeuralNetwork'], verbosity=0)
    decoder_kwargs = {k: v for k, v in config['NeuralNetwork']['DeepDFTDecoder'].items() if k != 'enable'}
    model = DeepDFTDensityModel(model, **decoder_kwargs)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state = checkpoint.get('model_state_dict', checkpoint)
    state = OrderedDict((k[len('module.'):] if k.startswith('module.') else k, v) for k, v in state.items())
    # strict, so no decoder or backbone weight is left at its random initialization
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    dtype = next(model.parameters()).dtype
    table = load_basis_table(model.basis_table, device)
    logging.info(f'model {args.model_dir}, checkpoint {args.checkpoint}, device {device}, dtype {dtype}')

    # test conformers, the subset rule of qmugs_densmat_inference.py
    testset = SimplePickleDataset(basedir=DATASETS[args.dataset], label='testset')
    indices = list(range(len(testset)))
    if args.perc_downsample < 1.0:
        size = max(1, int(len(testset) * args.perc_downsample))
        indices = sorted(int(i) for i in np.random.default_rng(0).choice(len(testset), size=size, replace=False))
    # figure conformers by the rule of examples/qmugs/figs.py (_select_sample_records, random_molecules):
    # every conformer of the sampled molecules, over the evaluated set before any smoke-test truncation
    all_keys = {i: (str(testset.get(i).chembl_id), str(testset.get(i).conformer_id)) for i in indices}
    figure_indices = []
    if args.figure_num_molecules > 0:
        molecule_ids = sorted({key[0] for key in all_keys.values()})
        size = min(args.figure_num_molecules, len(molecule_ids))
        sampled = set(np.random.default_rng(args.figure_seed).choice(molecule_ids, size=size, replace=False).tolist())
        figure_indices = [i for i in indices if all_keys[i][0] in sampled]
    if args.max_conformers is not None:
        # a smoke test keeps the figure conformers, so their saved grids can be checked
        indices = indices[:args.max_conformers] + [i for i in figure_indices if i not in indices[:args.max_conformers]]
    conformers = [list(all_keys[i]) for i in indices]
    with open(os.path.join(args.log_dir, 'figure_conformers.json'), 'w') as f:
        json.dump([list(all_keys[i]) for i in figure_indices], f)
    logging.info(f'figure conformers, rule of figs.py with seed {args.figure_seed}: {[all_keys[i] for i in figure_indices]}')
    with open(os.path.join(args.log_dir, 'conformers.json'), 'w') as f:
        json.dump(conformers, f)
    if args.reference_conformers is not None:
        # the selected subset before any smoke-test truncation must be the reference list
        with open(args.reference_conformers, 'r') as f:
            reference = sorted(tuple(c) for c in json.load(f))
        same = sorted(all_keys.values()) == reference
        logging.info(f'subset of {len(all_keys)} conformers equals {args.reference_conformers}: {same}')
        assert same, 'the test subset differs from the reference conformer list'

    variables = config['Variables']
    dataset = DensityMatrixDataset(testset, variables)
    voxel_volume = model.grid_spacing_bohr ** 3 # cubic bohr
    os.makedirs(os.path.join(args.log_dir, 'grids'), exist_ok=True)
    num_bins = int(round(RADIAL_MAX_DISTANCE / RADIAL_BIN_WIDTH))
    bin_edges = np.arange(num_bins + 1) * RADIAL_BIN_WIDTH # (num_bins + 1,), Angstrom
    radial = {name: np.zeros((len(indices), num_bins)) for name in ('count', 'abs_error', 'signed_error', 'true', 'squared_error')}
    beyond_last_edge = 0
    pointwise = {'conformer': [], 'true': [], 'predicted': [], 'distance': []}
    rows = []
    for position, index in enumerate(indices):
        data = Batch.from_data_list([dataset[index]]).to(device)
        data.pos = data.pos.to(dtype)
        origin, num_points = model.molecule_grid(data, 0)
        total = num_points[0] * num_points[1] * num_points[2]
        sums = {'abs': 0.0, 'sq': 0.0, 'true': 0.0, 'pred': 0.0, 'true_sq': 0.0, 'true_max': -np.inf, 'true_min': np.inf}
        save_grid = index in figure_indices
        true_grid, predicted_grid = [], []
        atoms_angstrom = data.pos.to(torch.float64) # (n_atoms, 3)
        # the pointwise sample, without replacement, seeded by the conformer like the evaluation probes
        generator = torch.Generator(device='cpu')
        generator.manual_seed(conformer_seed(model.seed, conformers[position][0], conformers[position][1]))
        sample_index = torch.randperm(total, generator=generator)[:args.pointwise_points].to(device)
        with torch.no_grad():
            inv_states, equiv_states = model.backbone.encode_layer_states(data)
            for start in range(0, total, args.chunk):
                flat_index = torch.arange(start, min(start + args.chunk, total), device=device)
                points_bohr = grid_points(origin, num_points, model.grid_spacing_bohr, flat_index) # (n_chunk, 3)
                probe_batch = torch.zeros(flat_index.shape[0], dtype=torch.long, device=device)
                # both densities in electrons per cubic bohr, the unit of the cube files of the 1-RDM evaluation
                predicted = model.probe_density(
                    data, inv_states, equiv_states, (points_bohr * BOHR_IN_ANGSTROM).to(dtype), probe_batch
                ).to(torch.float64) / PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM
                true = true_density_at_points(
                    data, 0, points_bohr, model.stored_target, table, model.point_chunk
                ) / PER_CUBIC_BOHR_TO_PER_CUBIC_ANGSTROM
                sums['true_max'] = max(sums['true_max'], float(true.max()))
                sums['true_min'] = min(sums['true_min'], float(true.min()))
                error = predicted - true
                sums['abs'] += float(torch.sum(torch.abs(error)))
                sums['sq'] += float(torch.sum(error ** 2))
                sums['true'] += float(torch.sum(true))
                sums['pred'] += float(torch.sum(predicted))
                sums['true_sq'] += float(torch.sum(true ** 2))
                if save_grid:
                    true_grid.append(true.cpu())
                    predicted_grid.append(predicted.cpu())

                # exact radial profile: every grid point in the bin of its distance to the nearest atom
                distance = torch.cdist(points_bohr * BOHR_IN_ANGSTROM, atoms_angstrom).min(dim=1).values # (n_chunk,), Angstrom
                beyond_last_edge += int(torch.sum(distance >= RADIAL_MAX_DISTANCE))
                bins = torch.clamp((distance / RADIAL_BIN_WIDTH).long(), max=num_bins - 1).cpu().numpy()
                for name, values in (('count', torch.ones_like(error)), ('abs_error', torch.abs(error)),
                                     ('signed_error', error), ('true', true), ('squared_error', error ** 2)):
                    radial[name][position] += np.bincount(bins, weights=values.cpu().numpy(), minlength=num_bins)

                # the pointwise sample points that fall in this chunk
                in_chunk = (sample_index >= start) & (sample_index < start + flat_index.shape[0])
                local = sample_index[in_chunk] - start
                pointwise['true'].append(true[local].cpu().numpy())
                pointwise['predicted'].append(predicted[local].cpu().numpy())
                pointwise['distance'].append(distance[local].cpu().numpy())
                pointwise['conformer'].append(np.full(int(local.shape[0]), position))
        if save_grid:
            grid_shape = tuple(num_points)
            true_values = torch.cat(true_grid).numpy().reshape(grid_shape) # (n_x, n_y, n_z), z fastest as in a cube file
            predicted_values = torch.cat(predicted_grid).numpy().reshape(grid_shape)
            np.savez(
                os.path.join(args.log_dir, 'grids', f'{conformers[position][0]}_conf_{conformers[position][1]}.npz'),
                true=true_values, predicted=predicted_values,
                origin=np.asarray(origin), axis_vectors=model.grid_spacing_bohr * np.eye(3), grid_shape=np.asarray(grid_shape),
                voxel_volume=voxel_volume, positions_angstrom=data.pos.to(torch.float64).cpu().numpy(),
                atomic_numbers=data.atomic_numbers.reshape(-1).cpu().numpy(),
            )
        row = {
            'chembl_id': conformers[position][0],
            'conformer_id': conformers[position][1],
            'natoms': int(data.pos.shape[0]),
            'grid_shape': list(num_points),
            'n_grid_points': total,
            'electron_density_absolute_fractional_error': sums['abs'] * voxel_volume / (sums['true'] * voxel_volume + EPS),
            'electron_density_integrated_l2_error': float(
                np.sqrt(sums['sq'] * voxel_volume) / (np.sqrt(sums['true_sq'] * voxel_volume) + EPS)
            ),
            'electron_density_mean_absolute_voxel_grid_error': sums['abs'] / total,
            'electron_density_mean_squared_voxel_grid_error': sums['sq'] / total,
            'electron_density_root_mean_squared_voxel_grid_error': float(np.sqrt(sums['sq'] / total)),
            'electron_density_range_normalized_rmse': float(np.sqrt(sums['sq'] / total)) / (sums['true_max'] - sums['true_min'] + EPS),
            'electron_density_true_integral': sums['true'] * voxel_volume,
            'electron_density_predicted_integral': sums['pred'] * voxel_volume,
            'electron_density_voxel_volume_au3': voxel_volume,
            'n_electrons': int(data.n_electrons.reshape(-1)[0]),
        }
        rows.append(row)
        logging.info(f'{position + 1}/{len(indices)} {row["chembl_id"]} conf {row["conformer_id"]}: {total} points, '
                     f'absolute fractional error {row["electron_density_absolute_fractional_error"]:.4e}, '
                     f'integrated L2 error {row["electron_density_integrated_l2_error"]:.4e}')

    with open(os.path.join(args.log_dir, 'per_matrix_metrics.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    if beyond_last_edge > 0:
        logging.info(f'radial profile: {beyond_last_edge} grid points beyond {RADIAL_MAX_DISTANCE} Angstrom, counted in the last bin')
    np.savez(
        os.path.join(args.log_dir, 'radial_profile.npz'), bin_edges=bin_edges, conformers=np.asarray(conformers),
        beyond_last_edge=beyond_last_edge, **radial,
    )
    np.savez(
        os.path.join(args.log_dir, 'pointwise_sample.npz'), conformers=np.asarray(conformers),
        **{name: np.concatenate(values) for name, values in pointwise.items()},
    )
    summary = {name: {'mean': float(np.mean([r[name] for r in rows])), 'std': float(np.std([r[name] for r in rows]))}
               for name in METRICS}
    summary['count'] = len(rows)
    with open(os.path.join(args.log_dir, 'global_evaluation_metrics.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.log_dir, 'inference_run_config.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)
    logging.info('global metrics: ' + json.dumps(summary))
