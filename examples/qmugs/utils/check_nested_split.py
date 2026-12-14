###########################################################################################
# Checks of the nested datasets written by scripts/dcc/qmugs_nested_pre_dcc.sh
#
# For every nested dataset found under the dataset directory:
#   1. nested_split.json is recomputed from its definition (sorted molecule IDs, seeded
#      shuffle, prefix, size cap, position modulo 10 labels) and must agree molecule by molecule
#   2. no molecule is in two splits, and no molecule is above the cap
#   3. every sample of every split is read with SimplePickleDataset; the set of molecules of
#      each split must equal the record, conformer IDs must be unique per molecule, and the
#      sample count must equal the count in the split metadata
#   4. on a few samples per split, the electron count from the stored density matrix and
#      overlap matrix must equal the stored number of electrons within 1e-5 (the tolerance of
#      the overlap dataset build, job 59252299); the idempotency defect is reported only,
#      since it is not zero for open-shell conformers
# Across all datasets found:
#   5. each split of a dataset must be contained in the same split of every dataset with a
#      larger or equal fraction and a larger or equal cap
#   6. a molecule must have the same label in every dataset
#
# Read-only on the datasets. Writes summary.json to --log_dir and exits 1 if any check fails.
# Run from examples/qmugs with the HydraGNN environment:
#   python -m utils.check_nested_split --log_dir ../../logs/nested-check
###########################################################################################

import os, json
import logging
import argparse
import itertools
import random
import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hydragnn.utils.datasets.pickledataset import SimplePickleDataset
from utils.add_overlap import unfold_stored_matrix, ground_truth_metrics
from utils import triangular_side

SPLITS = ['trainset', 'valset', 'testset']
POSITION_LABELS = ['trainset'] * 8 + ['valset', 'testset']
NESTED_NAMES = [
    'QMugs001_max500_delta_uptr_nested',
    'QMugs005_max500_delta_uptr_nested',
    'QMugs01_max500_delta_uptr_nested',
    'QMugs001_max800_delta_uptr_nested',
    'QMugs005_max800_delta_uptr_nested',
    'QMugs01_max800_delta_uptr_nested',
    'QMugs001_max1600_delta_uptr_nested',
]
ELECTRON_COUNT_TOLERANCE = 1e-5


def read_ids(task):
    '''molecule and conformer ID of samples start to stop of one split'''
    basedir, label, start, stop = task
    dataset = SimplePickleDataset(basedir=basedir, label=label)
    pairs = []
    for k in range(start, stop):
        data_object = dataset.read(k)
        pairs.append((str(data_object.chembl_id), str(data_object.conformer_id)))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', required=True, help='directory for summary.json')
    parser.add_argument('--names', nargs='*', default=NESTED_NAMES, help='dataset names to check, missing ones are skipped')
    parser.add_argument('--num_workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    parser.add_argument('--electron_checks_per_split', type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, 'check.log'))],
    )

    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'utils', 'download_data.json')) as f:
        download_config = json.load(f)
    dataset_root = download_config['data_dir']
    # raw files come from qmugs_data_dir when the key exists, as in QMugsDataset
    raw_root = download_config.get('qmugs_data_dir', dataset_root)
    eda_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'eda', 'densmat_eda.json')
    with open(eda_path) as f:
        sizes = json.load(f)['sizes']
    all_ids_sorted = sorted(pd.read_csv(os.path.join(raw_root, 'tarball_assignment.csv'))['chembl_id'].astype(str))

    failures = []
    summary = {'dataset_root': dataset_root, 'datasets': {}}
    records = {}

    for name in args.names:
        basedir = os.path.join(dataset_root, f'{name}.pickle')
        record_path = os.path.join(basedir, 'nested_split.json')
        if not os.path.isfile(record_path):
            logging.info(f'{name}: no nested_split.json, skipped')
            continue
        with open(record_path) as f:
            record = json.load(f)
        records[name] = record
        result = {}
        logging.info(f"===== {name}: fraction {record['perc_load']}, cap {record['max_density_matrix_size']} =====")

        # 1. recompute the selection from the definition
        order = list(all_ids_sorted)
        random.Random(record['seed']).shuffle(order)
        expected = []
        for position, chembl_id in enumerate(order[: int(len(order) * record['perc_load'])]):
            if chembl_id in sizes and int(sizes[chembl_id]) <= record['max_density_matrix_size']:
                expected.append([chembl_id, position, POSITION_LABELS[position % 10], int(sizes[chembl_id])])
        if expected != record['molecules']:
            failures.append(f'{name}: nested_split.json differs from the recomputed selection')
        result['record_matches_definition'] = expected == record['molecules']

        # 2. disjoint splits and cap
        record_split = {label: {m[0] for m in record['molecules'] if m[2] == label} for label in SPLITS}
        for a, b in itertools.combinations(SPLITS, 2):
            if record_split[a] & record_split[b]:
                failures.append(f'{name}: {a} and {b} share molecules')
        if any(m[3] > record['max_density_matrix_size'] for m in record['molecules']):
            failures.append(f'{name}: molecule above the cap')

        # 3. every sample of every split
        result['splits'] = {}
        for label in SPLITS:
            with open(os.path.join(basedir, f'{label}-meta.pkl'), 'rb') as f:
                for _ in range(2):
                    pickle.load(f)
                ntotal = pickle.load(f)
            chunk = max(1, ntotal // (4 * args.num_workers))
            tasks = [(basedir, label, start, min(start + chunk, ntotal)) for start in range(0, ntotal, chunk)]
            with Pool(args.num_workers) as pool:
                pairs = [pair for part in pool.map(read_ids, tasks) for pair in part]
            conformers = defaultdict(list)
            for chembl_id, conformer_id in pairs:
                conformers[chembl_id].append(conformer_id)
            duplicated = [c for c, ids in conformers.items() if len(ids) != len(set(ids))]
            if set(conformers) != record_split[label]:
                failures.append(f'{name} {label}: molecules in the pickle differ from nested_split.json '
                                f'({len(set(conformers) - record_split[label])} extra, {len(record_split[label] - set(conformers))} missing)')
            if duplicated:
                failures.append(f'{name} {label}: {len(duplicated)} molecules with duplicated conformer IDs')
            if len(pairs) != ntotal:
                failures.append(f'{name} {label}: read {len(pairs)} samples, metadata says {ntotal}')
            result['splits'][label] = {'molecules': len(conformers), 'conformers': len(pairs)}
            logging.info(f'{name} {label}: {len(conformers)} molecules, {len(pairs)} conformers')

        # 4. electron count from stored fields on a few samples per split
        electron_rows = []
        for label in SPLITS:
            dataset = SimplePickleDataset(basedir=basedir, label=label)
            n = dataset.len()
            for k in sorted(set(np.linspace(0, n - 1, args.electron_checks_per_split).astype(int).tolist())):
                data_object = dataset.read(k)
                dim = int(data_object.density_matrix_dim)
                promolecular_vector = data_object.promolecular_upper_triangle.numpy() # (T(n_pad),)
                n_pad = triangular_side(promolecular_vector.size)
                assert n_pad == record['max_density_matrix_size'], f'padding {n_pad} is not the cap'
                promolecular = unfold_stored_matrix(promolecular_vector, n_pad, dim) # (dim, dim)
                density = unfold_stored_matrix(data_object.y.reshape(-1).numpy(), n_pad, dim) + promolecular # (dim, dim)
                overlap = unfold_stored_matrix(data_object.overlap_upper_triangle.numpy(), n_pad, dim) # (dim, dim)
                metrics = ground_truth_metrics(density, overlap, promolecular, 'stored', int(data_object.n_electrons))
                electron_rows.append({
                    'split': label,
                    'index': k,
                    'chembl_id': str(data_object.chembl_id),
                    'multiplicity': int(data_object.multiplicity),
                    'electron_count_error': metrics['stored_electron_count_error'],
                    'idempotency_relative_defect': metrics['stored_idempotency_relative_defect'],
                })
        max_error = max(abs(r['electron_count_error']) for r in electron_rows)
        if max_error > ELECTRON_COUNT_TOLERANCE:
            failures.append(f'{name}: electron count error {max_error:.3e} above {ELECTRON_COUNT_TOLERANCE:.0e}')
        result['electron_count_max_abs_error'] = max_error
        result['idempotency_relative_defect_max'] = max(r['idempotency_relative_defect'] for r in electron_rows)
        result['electron_checks'] = electron_rows
        logging.info(f"{name}: {len(electron_rows)} electron checks, max error {max_error:.3e}, "
                     f"max idempotency defect {result['idempotency_relative_defect_max']:.3e}")
        summary['datasets'][name] = result

    # 5. nesting across datasets, per split
    for (a, ra), (b, rb) in itertools.permutations(records.items(), 2):
        if ra['perc_load'] <= rb['perc_load'] and ra['max_density_matrix_size'] <= rb['max_density_matrix_size']:
            for label in SPLITS:
                sa = {m[0] for m in ra['molecules'] if m[2] == label}
                sb = {m[0] for m in rb['molecules'] if m[2] == label}
                if not sa <= sb:
                    failures.append(f'{label} of {a} is not contained in {label} of {b}')

    # 6. one label per molecule
    labels = {}
    for name, record in records.items():
        for chembl_id, _, label, _ in record['molecules']:
            if labels.setdefault(chembl_id, label) != label:
                failures.append(f'{chembl_id} has two labels')

    summary['datasets_checked'] = list(records)
    summary['failures'] = failures
    with open(os.path.join(args.log_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    if failures:
        for failure in failures:
            logging.info(f'FAIL: {failure}')
        raise SystemExit(1)
    logging.info(f'ALL CHECKS PASSED for {len(records)} datasets: {list(records)}')


if __name__ == '__main__':
    main()
