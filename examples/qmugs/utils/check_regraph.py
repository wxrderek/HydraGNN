###########################################################################################
# Checks of a dataset preprocessed again with --nearest_neighbours against the stored one
#
# --mode nearest: the new pickle must hold the same samples in the same order as the old one, with every
#   field identical except the graph (edge_index, edge_attr, edge_shifts), natoms (uninitialized in
#   qmugs.py, shape only) and the root of promolecular_density_matrix_path. Its graph must be, for every
#   receiving atom, the nearest min(max_neighbours, candidates) atoms within the radius, recomputed here
#   in numpy float64 with ties ordered by the lower source index. Also checks, on --n_radius samples,
#   that the candidates within the radius equal those of torch_geometric RadiusGraph without a cap, and
#   that the old graph caps the receiving atom (row 1), and counts ties at the cap.
# --mode identical: every sample of the new pickle (a small preprocessing run without the flag) must
#   equal the old sample with the same chembl_id and conformer_id in every field, graph included,
#   except natoms and the path root. Checks that the default path is unchanged.
#
# Run from the repository root with the HydraGNN environment:
#   python examples/qmugs/utils/check_regraph.py --mode nearest --old <old>.pickle --new <new>.pickle --log_dir ...
###########################################################################################

import os
import sys
import pickle
import logging
import argparse

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import RadiusGraph
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

SPLITS = ['trainset', 'valset', 'testset']
GRAPH_FIELDS = {'edge_index', 'edge_attr', 'edge_shifts'}
# the raw QMugs data moved from /work to /cwork on 2026-10-29, the dataset name is in the artifacts path
PATH_FIELDS = {'promolecular_density_matrix_path', 'wfn_path'}


def path_tail(path: str):
    '''path below the artifacts directory or below the raw data root, from the wfns directory on'''
    parts = path.split('/')
    for i, part in enumerate(parts):
        if part.startswith('DCC_MODEL-'):
            return '/'.join(parts[i + 1:])
        if part == 'wfns':
            return '/'.join(parts[i:])
    return path


def compare_fields(x, y, skip: set):
    '''names of the fields that differ between two samples, ignoring the fields in skip'''
    differ = []
    if sorted(x.keys()) != sorted(y.keys()):
        return ['field names']
    for key in x.keys():
        if key in skip:
            continue
        u, v = x[key], y[key]
        if key == 'natoms':
            # uninitialized tensor of length the number of atoms, see the qmugs-natoms memory note
            n = int(x['natoms_int'])
            same = u.shape == (n,) and v.shape == (n,) and u.dtype == v.dtype
        elif key in PATH_FIELDS:
            same = path_tail(str(u)) == path_tail(str(v))
        elif torch.is_tensor(u):
            same = u.dtype == v.dtype and u.shape == v.shape and torch.equal(u, v)
        else:
            same = u == v
        if not same:
            differ.append(key)
    return differ


def same_meta(a, b) -> bool:
    """True when two metadata items are equal, numpy arrays compared by dtype and value"""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_meta(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    return type(a) == type(b) and a == b


def nearest_edges(pos: np.ndarray, radius: float, max_neighbours: int):
    '''(source, receiving) pairs of the nearest max_neighbours atoms within the radius, distances, ties at the cap'''
    n_atoms = pos.shape[0]
    difference = pos[None, :, :] - pos[:, None, :] # (receiving atom, source atom, 3)
    distance = np.sqrt((difference ** 2).sum(axis=2)) # (receiving atom, source atom), Angstrom
    edges, ties = set(), 0
    for t in range(n_atoms):
        candidates = np.array([j for j in range(n_atoms) if j != t and distance[t, j] <= radius], dtype=np.int64)
        # sort by distance, then by source index
        order = candidates[np.lexsort((candidates, distance[t, candidates]))]
        if len(order) > max_neighbours and distance[t, order[max_neighbours]] - distance[t, order[max_neighbours - 1]] < 1e-6:
            ties += 1
        edges.update((int(s), t) for s in order[:max_neighbours])
    return edges, distance, ties


def check_graph(sample, radius: float, max_neighbours: int):
    '''problems of the stored graph of one sample, and its number of ties at the cap'''
    problems = []
    pos32 = sample.pos # (number of atoms, 3), float32, Angstrom
    expected, _, ties = nearest_edges(pos32.double().numpy(), radius, max_neighbours)
    edge_index = sample.edge_index # (2, number of edges)
    if edge_index.dtype != torch.int64 or edge_index.dim() != 2 or edge_index.shape[0] != 2:
        problems.append(f'edge_index dtype {edge_index.dtype} shape {tuple(edge_index.shape)}')
        return problems, ties
    stored = set(map(tuple, edge_index.t().tolist()))
    if len(stored) != edge_index.shape[1]:
        problems.append('duplicate edges')
    if stored != expected:
        problems.append(f'{len(stored - expected)} edges not among the nearest, {len(expected - stored)} nearest edges missing')
    # edge_attr as the Distance transform computes it, from the float32 positions
    length = (pos32[edge_index[0]] - pos32[edge_index[1]]).norm(p=2, dim=-1).view(-1, 1) # (number of edges, 1)
    if sample.edge_attr.shape != length.shape or sample.edge_attr.dtype != torch.float32:
        problems.append(f'edge_attr shape {tuple(sample.edge_attr.shape)} dtype {sample.edge_attr.dtype}')
    elif not torch.equal(sample.edge_attr, length):
        problems.append(f'edge_attr differs from the edge lengths by up to {float((sample.edge_attr - length).abs().max()):.3e}')
    if sample.edge_shifts.shape != (edge_index.shape[1], 3) or bool(sample.edge_shifts.abs().max() > 0):
        problems.append('edge_shifts not zeros of shape (number of edges, 3)')
    return problems, ties


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['nearest', 'identical'], required=True)
    parser.add_argument('--old', type=str, required=True)
    parser.add_argument('--new', type=str, required=True)
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--radius', type=float, default=7.0)
    parser.add_argument('--max_neighbours', type=int, default=7)
    parser.add_argument('--n_radius', type=int, default=50)
    # nearest mode on a small preprocessing run: match new samples to old ones by chembl_id and conformer_id
    parser.add_argument('--subset', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    name = os.path.basename(args.new.rstrip('/')).replace('.pickle', '')
    logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(args.log_dir, f'check_regraph_{args.mode}_{name}.log'))])
    logging.info(f'mode {args.mode}, old {args.old}, new {args.new}, radius {args.radius}, max_neighbours {args.max_neighbours}')
    failures = []

    old_index = {}
    if args.mode == 'identical' or args.subset:
        for label in SPLITS:
            old = SimplePickleDataset(basedir=args.old, label=label)
            for k in range(old.len()):
                s = old.get(k)
                old_index[(s.chembl_id, s.conformer_id)] = (label, k)

    if args.mode == 'identical':
        n = 0
        for label in SPLITS:
            new = SimplePickleDataset(basedir=args.new, label=label)
            for k in range(new.len()):
                y = new.get(k)
                key = (y.chembl_id, y.conformer_id)
                if key not in old_index:
                    failures.append(f'{label} {k} {key}: not in the old dataset')
                    continue
                old_label, old_k = old_index[key]
                differ = compare_fields(SimplePickleDataset(basedir=args.old, label=old_label).get(old_k), y, skip=set())
                if differ:
                    failures.append(f'{label} {k} {key}: fields differ: {differ}')
                n += 1
        logging.info(f'compared {n} samples of the new dataset with the old one, graph included')

    if args.mode == 'nearest':
        n_ties, n_conformers, n_atoms_total, n_edges = 0, 0, 0, {'old': 0, 'new': 0}
        for label in SPLITS:
            old = SimplePickleDataset(basedir=args.old, label=label)
            new = SimplePickleDataset(basedir=args.new, label=label)
            if old.len() != new.len() and not args.subset:
                failures.append(f'{label}: {old.len()} old samples, {new.len()} new')
                continue
            for k in range(new.len()):
                y = new.get(k)
                if args.subset:
                    old_label, old_k = old_index[(y.chembl_id, y.conformer_id)]
                    x = SimplePickleDataset(basedir=args.old, label=old_label).get(old_k)
                else:
                    x = old.get(k)
                if (x.chembl_id, x.conformer_id) != (y.chembl_id, y.conformer_id):
                    failures.append(f'{label} {k}: sample order differs')
                    continue
                differ = compare_fields(x, y, skip=GRAPH_FIELDS)
                if differ:
                    failures.append(f'{label} {k} {y.chembl_id}: fields differ: {differ}')
                problems, ties = check_graph(y, args.radius, args.max_neighbours)
                failures.extend(f'{label} {k} {y.chembl_id}: {p}' for p in problems)
                n_ties += ties
                n_conformers += 1
                n_atoms_total += y.pos.shape[0]
                n_edges['old'] += x.edge_index.shape[1]
                n_edges['new'] += y.edge_index.shape[1]
            logging.info(f'{label}: compared {new.len()} samples')
        logging.info(f'{n_conformers} conformers, {n_atoms_total} atoms; edges old {n_edges["old"]}, new {n_edges["new"]}')
        logging.info(f'receiving atoms with a tie at the cap (within 1e-6 Angstrom): {n_ties}')

        # candidates within the radius against RadiusGraph without a cap, and the cap direction of the old graph
        test_old = SimplePickleDataset(basedir=args.old, label='testset')
        mismatch, wrong_direction = 0, 0
        for k in range(min(args.n_radius, test_old.len())):
            s = test_old.get(k)
            n_atoms = s.pos.shape[0]
            full = RadiusGraph(args.radius, loop=False, max_num_neighbors=10 * n_atoms)(Data(pos=s.pos.clone()))
            pyg = set(map(tuple, full.edge_index.t().tolist()))
            _, distance, _ = nearest_edges(s.pos.double().numpy(), args.radius, n_atoms)
            ours = {(j, t) for t in range(n_atoms) for j in range(n_atoms) if j != t and distance[t, j] <= args.radius}
            mismatch += len(pyg ^ ours)
            # torch_cluster caps the incoming edges of each receiving atom, row 1 of edge_index
            incoming = np.bincount(s.edge_index[1].numpy(), minlength=n_atoms)
            candidates = np.array([sum(1 for j in range(n_atoms) if j != t and distance[t, j] <= args.radius) for t in range(n_atoms)])
            wrong_direction += int((incoming != np.minimum(candidates, args.max_neighbours)).sum())
        logging.info(f'{min(args.n_radius, test_old.len())} test samples: {mismatch} candidate pairs differ from RadiusGraph without a cap, '
                     f'{wrong_direction} receiving atoms of the old graph without min(cap, candidates) incoming edges')
        if mismatch:
            failures.append(f'{mismatch} candidate pairs differ from RadiusGraph')
        if wrong_direction:
            failures.append(f'{wrong_direction} receiving atoms of the old graph not capped on row 1')

    # metadata of each split
    for label in SPLITS:
        meta = []
        for basedir in (args.old, args.new):
            with open(os.path.join(basedir, f'{label}-meta.pkl'), 'rb') as f:
                meta.append([pickle.load(f) for _ in range(6)])
        if args.mode == 'nearest' and not args.subset:
            differs = [i for i in range(6) if not same_meta(meta[0][i], meta[1][i])]
            if differs:
                failures.append(f'{label}: metadata items {differs} differ: {meta[0]} and {meta[1]}')
            else:
                logging.info(f'{label}: metadata identical')

    for failure in failures[:200]:
        logging.info(f'FAIL: {failure}')
    logging.info(f'{len(failures)} failures')
    if failures:
        raise SystemExit(1)
    logging.info('ALL PASSED')
