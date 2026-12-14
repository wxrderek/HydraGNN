###########################################################################################
# Which edges the radius graph keeps under the max_neighbours cap, on stored pickle samples
#
# Every conformer is preprocessed with RadiusGraph(radius, max_num_neighbors=max_neighbours),
# radius 7.0 and max_neighbours 7 in qmugs_schur.json and md17_schur.json. For each sample this
# reports the stored directed edges, the candidate edges within the radius, how many targets
# receive messages from exactly their nearest candidates, and how many candidate edges shorter
# than --bond_length (Angstrom, a covalent bond) are missing.
#
# Run from the repository root with the HydraGNN environment:
#   python examples/md17_densmat/utils/check_neighbour_cap.py --basedir <dataset>.pickle --log_dir ...
###########################################################################################

import os
import logging
import argparse

import numpy as np
import torch
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--basedir', type=str, required=True)
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--label', type=str, default='testset')
    parser.add_argument('--n_samples', type=int, default=50)
    parser.add_argument('--radius', type=float, default=7.0)
    parser.add_argument('--bond_length', type=float, default=1.6)
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    name = os.path.basename(args.basedir.rstrip('/')).replace('.pickle', '')
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, f'neighbour_cap_{name}.log'))],
    )

    dataset = SimplePickleDataset(basedir=args.basedir, label=args.label)
    rows = []
    for i in range(min(args.n_samples, dataset.len())):
        sample = dataset.get(i)
        n_atoms = sample.pos.shape[0]
        distance = torch.cdist(sample.pos.double(), sample.pos.double()) # (n_atoms, n_atoms), Angstrom

        # edge_index row 0 is the source atom, row 1 the target atom that receives the message
        sources = {t: set() for t in range(n_atoms)}
        for s, t in sample.edge_index.t().tolist():
            sources[t].add(s)

        n_candidates = 0
        n_nearest_targets = 0
        n_missing_bonds = 0
        n_bonds = 0
        for t in range(n_atoms):
            candidates = [j for j in range(n_atoms) if j != t and float(distance[t, j]) <= args.radius]
            n_candidates += len(candidates)
            nearest = set(sorted(candidates, key=lambda j: float(distance[t, j]))[: len(sources[t])])
            n_nearest_targets += int(nearest == sources[t])
            bonded = [j for j in candidates if float(distance[t, j]) < args.bond_length]
            n_bonds += len(bonded)
            n_missing_bonds += sum(1 for j in bonded if j not in sources[t])

        rows.append([n_atoms, sample.edge_index.shape[1], n_candidates, n_nearest_targets, n_bonds, n_missing_bonds])
        logging.info(f'{sample.chembl_id}: {n_atoms} atoms, {sample.edge_index.shape[1]} edges of {n_candidates} candidates, '
                     f'{n_nearest_targets} targets with exactly their nearest candidates, '
                     f'{n_missing_bonds} of {n_bonds} directed edges shorter than {args.bond_length} missing')

    rows = np.asarray(rows, dtype=np.float64)
    logging.info(f'{name} {args.label}, {len(rows)} samples: '
                 f'mean fraction of targets with exactly their nearest candidates {np.mean(rows[:, 3] / rows[:, 0]):.3f}, '
                 f'mean fraction of edges shorter than {args.bond_length} that are missing {np.mean(rows[:, 5] / rows[:, 4]):.3f}, '
                 f'samples with at least one missing short edge {int(np.sum(rows[:, 5] > 0))}')
