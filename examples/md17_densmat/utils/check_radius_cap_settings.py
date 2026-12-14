###########################################################################################
# Effect of the radius and max_neighbours settings of several HydraGNN examples on molecules
#
# The non-periodic examples build edges with torch_geometric.transforms.RadiusGraph, whose
# torch_cluster backend returns arbitrary neighbours, not the nearest, when an atom has more
# candidates within the radius than max_num_neighbors. The datasets of the other examples are
# not on disk, so their settings are applied to stored geometries of MD17 ethanol and of QMugs
# drug-like molecules. For each setting this reports the fraction of atoms that receive from
# exactly their nearest candidates and the fraction of directed edges shorter than 1.6 Angstrom,
# covalent bonds, that are missing. It first checks that rebuilding with radius 7 and
# max_neighbours 7 reproduces the stored edges.
#
# Run from the repository root with the HydraGNN environment:
#   python examples/md17_densmat/utils/check_radius_cap_settings.py --log_dir ...
###########################################################################################

import os
import logging
import argparse

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import RadiusGraph
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

DATASETS = {
    'MD17 ethanol': '/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle',
    'QMugs001_max800': '/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle',
}
# radius in Angstrom and max_neighbours, from the example configs
SETTINGS = {
    'qmugs, md17_densmat': (7.0, 7),
    'md17 (upstream, uracil)': (7.0, 5),
    'ani1_x, qcml, open_molecules_2025': (10.0, 10),
    'ani1_x mlip, qm7x, transition1x': (5.0, 50),
    'nabla2_dft': (5.0, 40),
    'multibranch GFM260, multidataset_hpo_sc26 mlip': (5.0, 20),
    'pubchem_gaussian': (11.3383567527, 64),
}
BOND_LENGTH = 1.6


def edge_statistics(pos: torch.Tensor, edge_index: torch.Tensor, radius: float):
    '''fraction of targets with exactly their nearest candidates, and missing and total directed edges shorter than the bond length'''
    n_atoms = pos.shape[0]
    distance = torch.cdist(pos.double(), pos.double()) # (n_atoms, n_atoms), Angstrom
    sources = {t: set() for t in range(n_atoms)}
    for s, t in edge_index.t().tolist():
        sources[t].add(s)
    n_nearest = 0
    n_bonds = 0
    n_missing = 0
    for t in range(n_atoms):
        candidates = [j for j in range(n_atoms) if j != t and float(distance[t, j]) <= radius]
        nearest = set(sorted(candidates, key=lambda j: float(distance[t, j]))[: len(sources[t])])
        n_nearest += int(nearest == sources[t])
        bonded = [j for j in candidates if float(distance[t, j]) < BOND_LENGTH]
        n_bonds += len(bonded)
        n_missing += sum(1 for j in bonded if j not in sources[t])
    return n_nearest / n_atoms, n_missing, n_bonds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--n_samples', type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, 'radius_cap_settings.log'))],
    )

    for dataset_name, basedir in DATASETS.items():
        dataset = SimplePickleDataset(basedir=basedir, label='testset')
        samples = [dataset.get(i) for i in range(min(args.n_samples, dataset.len()))]
        n_atoms = [s.pos.shape[0] for s in samples]
        logging.info(f'===== {dataset_name}: {len(samples)} test samples, {min(n_atoms)} to {max(n_atoms)} atoms =====')

        # rebuilding with the stored setting must give the stored edges
        rebuild = RadiusGraph(7.0, loop=False, max_num_neighbors=7)
        n_same = sum(
            int(torch.equal(rebuild(Data(pos=s.pos.clone())).edge_index, s.edge_index))
            for s in samples
        )
        logging.info(f'rebuilt edges equal to the stored edges in {n_same} of {len(samples)} samples')

        for setting_name, (radius, max_neighbours) in SETTINGS.items():
            transform = RadiusGraph(radius, loop=False, max_num_neighbors=max_neighbours)
            nearest_fractions = []
            missing_fractions = []
            for s in samples:
                edge_index = transform(Data(pos=s.pos.clone())).edge_index
                nearest_fraction, n_missing, n_bonds = edge_statistics(s.pos, edge_index, radius)
                nearest_fractions.append(nearest_fraction)
                missing_fractions.append(n_missing / n_bonds)
            logging.info(f'{setting_name} (radius {radius:.2f}, max_neighbours {max_neighbours}): '
                         f'targets with exactly their nearest candidates {np.mean(nearest_fractions):.3f}, '
                         f'missing edges shorter than {BOND_LENGTH} {np.mean(missing_fractions):.3f}, '
                         f'samples with a missing short edge {int(np.sum(np.asarray(missing_fractions) > 0))}')
