###########################################################################################
# Figures of one evaluated DeepDFT density run, from the data saved by deepdft_density_inference.py and the
# training run.log; no model is loaded. Output in <full-test inference dir>/figs/:
#   electron_density/<id>_conf_<c>/   isosurfaces as examples/qmugs/figs.py (molecule, true, predicted,
#                                     absolute and signed error), the signed error at plus and minus 0.001
#                                     electrons per cubic bohr as in the npj paper, and a slice through three
#                                     heavy atoms
#   error_distribution                per-conformer absolute fractional error, full test set, and the
#                                     downstream subset against the promolecular (SAD) baseline
#   pointwise                         predicted against true density and absolute error against true density
#   radial_profile                    errors against the distance to the nearest atom
#   electron_count                    predicted against true grid integral
#   training_curves                   probe MSE and MAE per epoch and the learning rate
#   figure_summary.json               every number shown in the figures
# Densities are in electrons per cubic bohr, distances in Angstrom.
#
# Run through scripts/dcc/deepdft_density_figs_dcc.sh.
###########################################################################################

import os, sys, re, json, glob
import logging
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scipy.ndimage import map_coordinates
from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'qmugs'))
from figs.density_visualizers import density_isosurface_visual, density_signed_isosurface_visual, molecule_visual

BOHR_IN_ANGSTROM = 0.52917721067
STRUCTURES = {'md17': '/work/xw262/md17/structures', 'qmugs': '/cwork/xw262/qmugs/structures'}
PROMOLECULAR = {'md17': '/work/xw262/HydraGNN/logs/md17-promolecular-61230363/downstream/per_matrix_metrics.json'}
AFE = 'electron_density_absolute_fractional_error'
# the error level of the npj paper's isosurface figures, electrons per cubic bohr
PAPER_ERROR_LEVEL = 0.001


def save(fig, path: str):
    '''write one figure as png and pdf'''
    fig.savefig(path + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(path + '.pdf', bbox_inches='tight')
    plt.close(fig)


def describe(values):
    '''mean, standard deviation, median, minimum and maximum of a list of numbers'''
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'std': float(values.std()), 'median': float(np.median(values)),
            'min': float(values.min()), 'max': float(values.max()), 'count': int(values.size)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, required=True, help='training run directory with run.log')
    parser.add_argument('--full_dir', type=str, required=True, help='inference directory of the full test set')
    parser.add_argument('--subset_dir', type=str, required=True, help='inference directory of the downstream subset')
    parser.add_argument('--dataset', type=str, required=True, choices=sorted(STRUCTURES))
    parser.add_argument('--best_epoch', type=int, required=True)
    parser.add_argument('--isosurface_percentile', type=float, default=99.0, help='figs.py default')
    args = parser.parse_args()
    out = os.path.join(args.full_dir, 'figs')
    os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out, 'figs.log'))])
    run_name = os.path.basename(args.run_dir.rstrip('/'))
    summary = {'run': run_name, 'best_epoch': args.best_epoch, 'full_dir': args.full_dir, 'subset_dir': args.subset_dir}

    # ------------------------------------------------------------------------------------------
    # isosurfaces and slices of the figure conformers
    figure_conformers = json.load(open(os.path.join(args.full_dir, 'figure_conformers.json')))
    summary['figure_conformers'] = {}
    for chembl_id, conformer_id in figure_conformers:
        base = f'{chembl_id}_conf_{conformer_id}'
        grid = np.load(os.path.join(args.full_dir, 'grids', base + '.npz'))
        true, predicted = grid['true'], grid['predicted'] # (n_x, n_y, n_z), electrons per cubic bohr
        metadata = {'grid_shape': tuple(int(n) for n in grid['grid_shape']), 'origin': grid['origin'],
                    'axis_vectors': grid['axis_vectors'], 'voxel_volume': float(grid['voxel_volume'])}
        assert true.shape == metadata['grid_shape'] == predicted.shape
        positions, numbers = grid['positions_angstrom'], grid['atomic_numbers'].astype(int)
        difference = predicted - true # (n_x, n_y, n_z)
        sample_dir = os.path.join(out, 'electron_density', base)
        os.makedirs(sample_dir, exist_ok=True)

        # bonds for visual context, from the SDF file as figs.py:_load_sdf_bonds
        bonds = None
        sdf_path = os.path.join(STRUCTURES[args.dataset], chembl_id, f'conf_{conformer_id}.sdf')
        if os.path.isfile(sdf_path):
            molecule = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
            bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()]

        # the calls and parameters of figs.py:plot_electron_density_visuals
        common = dict(positions_angstrom=positions, atomic_numbers=numbers, bonds=bonds)
        molecule_visual(output_path=os.path.join(sample_dir, f'{base}_molecule'), title=f'{base} molecule', **common)
        for values, name, title, cmap in (
            (true, 'true_electron_density_isosurface', 'true electron density isosurface', 'viridis'),
            (predicted, 'predicted_electron_density_isosurface', 'predicted electron density isosurface', 'viridis'),
            (np.abs(difference), 'absolute_density_difference_isosurface', 'absolute electron density difference isosurface', 'magma'),
        ):
            density_isosurface_visual(density_values=values, density_metadata=metadata,
                                      output_path=os.path.join(sample_dir, f'{base}_{name}'), title=f'{base} {title}',
                                      isosurface_percentile=args.isosurface_percentile, density_cmap=cmap, **common)
        density_signed_isosurface_visual(density_values=difference, density_metadata=metadata,
                                         output_path=os.path.join(sample_dir, f'{base}_signed_density_difference_isosurface'),
                                         title=f'{base} signed electron density difference isosurface',
                                         isosurface_percentile=args.isosurface_percentile, **common)
        # the npj paper's view; the visualizer falls back to half the largest error if the level is above it
        largest_error = float(np.max(np.abs(difference)))
        paper_level = PAPER_ERROR_LEVEL if PAPER_ERROR_LEVEL < largest_error else 0.5 * largest_error
        density_signed_isosurface_visual(density_values=difference, density_metadata=metadata,
                                         output_path=os.path.join(sample_dir, f'{base}_signed_density_difference_isosurface_paper_level'),
                                         title=f'{base} signed density error at plus and minus {paper_level:.4g} electrons per cubic bohr',
                                         isosurface_absolute_level=PAPER_ERROR_LEVEL, **common)

        # slice through the first three heavy atoms, by trilinear interpolation of the grid
        heavy = np.where(numbers > 1)[0][:3]
        p0, p1, p2 = positions[heavy]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        normal = np.cross(p1 - p0, p2 - p0)
        normal = normal / np.linalg.norm(normal)
        v = np.cross(normal, u)
        center = positions[heavy].mean(axis=0)
        coordinates_u = (positions - center) @ u
        coordinates_v = (positions - center) @ v
        su = np.arange(coordinates_u.min() - 2.5, coordinates_u.max() + 2.5, 0.02) # Angstrom
        sv = np.arange(coordinates_v.min() - 2.5, coordinates_v.max() + 2.5, 0.02)
        plane = center[None, None, :] + su[None, :, None] * u + sv[:, None, None] * v # (n_v, n_u, 3), Angstrom
        fractional = (plane / BOHR_IN_ANGSTROM - grid['origin']) / np.diag(grid['axis_vectors']) # grid index units
        sliced = {name: map_coordinates(values, fractional.reshape(-1, 3).T, order=1, mode='constant', cval=np.nan).reshape(plane.shape[:2])
                  for name, values in (('true', true), ('predicted', predicted), ('error', difference))}
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
        extent = [su[0], su[-1], sv[0], sv[-1]]
        for ax, name, label in ((axes[0], 'true', 'true'), (axes[1], 'predicted', 'predicted')):
            image = ax.imshow(np.log10(np.clip(sliced[name], 1e-6, None)), origin='lower', extent=extent, cmap='viridis', vmin=-4)
            fig.colorbar(image, ax=ax, label='log10 density, e per cubic bohr')
        limit = float(np.nanmax(np.abs(sliced['error'])))
        # the colour scale is clipped at the 99th percentile of the absolute error, so the cores do not wash out the rest
        clip = float(np.nanpercentile(np.abs(sliced['error']), 99.0))
        image = axes[2].imshow(sliced['error'], origin='lower', extent=extent, cmap='RdBu_r', vmin=-clip, vmax=clip)
        fig.colorbar(image, ax=axes[2], label='predicted minus true, e per cubic bohr')
        for ax, title in zip(axes, ('true', 'predicted', f'signed error, clipped at {clip:.3g}')):
            ax.scatter(coordinates_u, coordinates_v, s=12, c='k')
            ax.set_title(f'{base}, {title}')
            ax.set_xlabel('in-plane coordinate, Angstrom')
            ax.set_ylabel('in-plane coordinate, Angstrom')
        save(fig, os.path.join(sample_dir, f'{base}_slice_heavy_atom_plane'))

        summary['figure_conformers'][base] = {
            'true_integral': float(true.sum() * metadata['voxel_volume']),
            'predicted_integral': float(predicted.sum() * metadata['voxel_volume']),
            'largest_absolute_error': largest_error,
            'signed_isosurface_level_paper_view': paper_level,
            'slice_largest_absolute_error': limit,
            'slice_error_colour_clip': clip,
            'slice_atoms': [int(i) for i in heavy],
        }
        logging.info(f'{base}: isosurfaces and slice written')

    # ------------------------------------------------------------------------------------------
    # per-conformer error distribution, and the promolecular baseline on the downstream subset
    full_rows = json.load(open(os.path.join(args.full_dir, 'per_matrix_metrics.json')))
    subset_rows = json.load(open(os.path.join(args.subset_dir, 'per_matrix_metrics.json')))
    full_afe = np.array([r[AFE] for r in full_rows])
    subset_afe = {(r['chembl_id'], str(r['conformer_id'])): r[AFE] for r in subset_rows}
    summary['absolute_fractional_error_full_test'] = describe(full_afe)
    summary['absolute_fractional_error_subset'] = describe(list(subset_afe.values()))
    sad_afe = None
    if args.dataset in PROMOLECULAR:
        sad_rows = json.load(open(PROMOLECULAR[args.dataset]))
        sad = {(r['chembl_id'], str(r['conformer_id'])): r[AFE] for r in sad_rows}
        # equal for the real runs; a smoke test evaluates only part of the subset
        assert set(subset_afe) <= set(sad), 'a subset conformer is missing from the promolecular baseline'
        keys = sorted(subset_afe)
        sad_afe = np.array([sad[k] for k in keys])
        summary['absolute_fractional_error_subset_promolecular'] = describe(sad_afe)
        summary['subset_conformers_below_promolecular'] = int(np.sum(np.array([subset_afe[k] for k in keys]) < sad_afe))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    values = [full_afe, np.array(list(subset_afe.values()))] + ([sad_afe] if sad_afe is not None else [])
    bins = np.logspace(np.log10(min(v.min() for v in values)) - 0.05, np.log10(max(v.max() for v in values)) + 0.05, 60)
    axes[0].hist(full_afe, bins=bins, color='C0')
    axes[0].set_title(f'full test set, {len(full_afe)} conformers')
    axes[1].hist(values[1], bins=bins, color='C0', alpha=0.8, label='DeepDFT')
    if sad_afe is not None:
        axes[1].hist(sad_afe, bins=bins, color='C1', alpha=0.6, label='promolecular (SAD)')
        axes[1].legend()
    axes[1].set_title(f'downstream subset, {len(subset_afe)} conformers')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel('absolute fractional error of the electron density')
        ax.set_ylabel('conformers')
    save(fig, os.path.join(out, 'error_distribution'))

    # ------------------------------------------------------------------------------------------
    # pointwise sample: predicted against true, and the absolute error against the true density
    sample = np.load(os.path.join(args.full_dir, 'pointwise_sample.npz'))
    true_points, predicted_points = sample['true'], sample['predicted']
    positive = (true_points > 0) & (predicted_points > 0)
    summary['pointwise'] = {'points': int(true_points.size), 'nonpositive_predictions': int(np.sum(predicted_points <= 0)),
                            'nonpositive_true': int(np.sum(true_points <= 0))}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    hexbin = axes[0].hexbin(np.log10(true_points[positive]), np.log10(predicted_points[positive]), gridsize=120, bins='log', cmap='viridis')
    fig.colorbar(hexbin, ax=axes[0], label='points')
    low, high = np.log10(true_points[positive]).min(), np.log10(true_points[positive]).max()
    axes[0].plot([low, high], [low, high], 'k--', lw=1)
    axes[0].set_xlabel('log10 of the true density, electrons per cubic bohr')
    axes[0].set_ylabel('log10 of the predicted density')
    axes[0].set_title(f'{int(positive.sum())} points with both densities positive, of {true_points.size}')
    error = np.abs(predicted_points - true_points)
    nonzero = (true_points > 0) & (error > 0)
    hexbin = axes[1].hexbin(np.log10(true_points[nonzero]), np.log10(error[nonzero]), gridsize=120, bins='log', cmap='magma')
    fig.colorbar(hexbin, ax=axes[1], label='points')
    axes[1].set_xlabel('log10 of the true density, electrons per cubic bohr')
    axes[1].set_ylabel('log10 of the absolute error')
    save(fig, os.path.join(out, 'pointwise'))

    # ------------------------------------------------------------------------------------------
    # radial profile: errors against the distance to the nearest atom, exact over the full grids
    radial = np.load(os.path.join(args.full_dir, 'radial_profile.npz'))
    centers = 0.5 * (radial['bin_edges'][1:] + radial['bin_edges'][:-1]) # Angstrom
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_abs = radial['abs_error'] / radial['count'] # (n_conformers, n_bins), nan where a bin is empty
        mean_signed = radial['signed_error'] / radial['count']
    used = np.any(radial['count'] > 0, axis=0)
    fraction = radial['abs_error'].sum(axis=0) / radial['abs_error'].sum()
    cumulative = np.cumsum(fraction)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, values, label in ((axes[0], mean_abs, 'mean absolute error'), (axes[1], mean_signed, 'mean signed error')):
        median = np.nanmedian(values[:, used], axis=0)
        q1, q3 = np.nanpercentile(values[:, used], 25, axis=0), np.nanpercentile(values[:, used], 75, axis=0)
        ax.plot(centers[used], median, color='C0', label='median over conformers')
        ax.fill_between(centers[used], q1, q3, color='C0', alpha=0.3, label='interquartile range')
        ax.set_ylabel(f'{label}, electrons per cubic bohr')
        ax.legend()
    axes[0].set_yscale('log')
    axes[1].axhline(0.0, color='k', lw=0.8)
    axes[2].bar(centers[used], fraction[used], width=radial['bin_edges'][1] - radial['bin_edges'][0], color='C2')
    axes[2].set_ylabel('fraction of the total absolute error')
    for ax in axes:
        ax.set_xlabel('distance to the nearest atom, Angstrom')
    save(fig, os.path.join(out, 'radial_profile'))
    summary['radial_profile'] = {
        'fraction_of_absolute_error_within_0.5_angstrom': float(cumulative[int(round(0.5 / (centers[1] - centers[0]))) - 1]),
        'fraction_of_absolute_error_within_1.0_angstrom': float(cumulative[int(round(1.0 / (centers[1] - centers[0]))) - 1]),
        'grid_points_beyond_last_edge': int(radial['beyond_last_edge']),
    }

    # ------------------------------------------------------------------------------------------
    # electron count: grid integrals of the predicted and the true density
    true_integral = np.array([r['electron_density_true_integral'] for r in full_rows])
    predicted_integral = np.array([r['electron_density_predicted_integral'] for r in full_rows])
    summary['true_integral'] = describe(true_integral)
    summary['predicted_integral'] = describe(predicted_integral)
    summary['predicted_minus_true_integral'] = describe(predicted_integral - true_integral)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(true_integral, predicted_integral, s=4)
    low, high = min(true_integral.min(), predicted_integral.min()), max(true_integral.max(), predicted_integral.max())
    axes[0].plot([low, high], [low, high], 'k--', lw=1)
    axes[0].set_xlabel('true density integral on the grid, electrons')
    axes[0].set_ylabel('predicted density integral, electrons')
    axes[1].hist(predicted_integral - true_integral, bins=60)
    axes[1].set_xlabel('predicted minus true integral, electrons')
    axes[1].set_ylabel('conformers')
    save(fig, os.path.join(out, 'electron_count'))

    # ------------------------------------------------------------------------------------------
    # training curves from run.log
    text = open(os.path.join(args.run_dir, 'run.log'), errors='replace').read()
    epochs = [(int(e), float(tr), float(va), float(te)) for e, tr, va, te in
              re.findall(r'Epoch: (\d+), Train Loss: (\S+), Val Loss: (\S+), Test Loss: (\S+)', text)]
    mae = {}
    for e, split, value in re.findall(r'LossComponents epoch=(\d+)\s+split=(\w+)\s.*?diagnostic\.probe_mae\.raw=(\S+)', text):
        mae[(int(e), split)] = float(value)
    rates = {int(e): float(lr) for e, lr in re.findall(r'DeepDFT learning rate after epoch (\d+): (\S+)', text)}
    epoch_index = [e for e, _, _, _ in epochs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for column, label in ((1, 'training'), (2, 'validation'), (3, 'test')):
        axes[0].plot(epoch_index, [row[column] for row in epochs], label=label)
    for split in ('train', 'validation', 'test'):
        points = [(e, mae[(e, split)]) for e in epoch_index if (e, split) in mae]
        if points:
            axes[1].plot(*zip(*points), label=split)
    for ax, label in ((axes[0], 'probe MSE, electrons squared per Angstrom to the sixth'), (axes[1], 'probe MAE, electrons per cubic Angstrom')):
        ax.axvline(args.best_epoch, color='k', ls=':', lw=1, label='selected epoch')
        ax.set_yscale('log')
        ax.set_xlabel('epoch')
        ax.set_ylabel(label)
        ax.legend()
    if rates:
        twin = axes[0].twinx()
        twin.plot(sorted(rates), [rates[e] for e in sorted(rates)], color='grey', ls='--')
        twin.set_ylabel('learning rate after the epoch')
    save(fig, os.path.join(out, 'training_curves'))
    summary['training'] = {'epochs_logged': len(epochs), 'best_epoch_validation_mse': dict((e, va) for e, _, va, _ in epochs).get(args.best_epoch),
                           'final_learning_rate': rates[max(rates)] if rates else None}

    with open(os.path.join(out, 'figure_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    logging.info('figure summary: ' + json.dumps(summary))
