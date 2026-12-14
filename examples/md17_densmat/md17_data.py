###########################################################################################
# Data pipeline of the MD17 ethanol dataset (not QMugs data), in four stages
#
#   inspect:  rows, keys, dtypes and metadata of the raw SchNOrb ASE database, and whether every
#             row has the same atomic numbers in the same order
#   build:    psi4 wavefunctions and SDF files of the snapshots in [--start, --stop), written in
#             the QMugs layout read by QMugsDataset, with one row of ground-truth checks against
#             the published SchNOrb matrices per snapshot
#   finalize: requires every snapshot to be present and to pass the checks, then writes the two
#             index files QMugsDataset reads, tarball_assignment.csv and densmat_sizes.json
#   check:    checks of the preprocessed pickle dataset, and the split record split_<dataset>.json
#
# Preprocessing, training, inference and figures use the QMugs scripts in examples/qmugs, see
# README.md. Merged on 2026-11-19 from utils/inspect_raw.py, utils/build_wfns.py,
# utils/finalize_md17.py and utils/check_md17_pickle.py, with the code of each stage unchanged.
#
# Run from examples/md17_densmat with the HydraGNN environment, for example:
#   python md17_data.py --stage inspect --config utils/md17_data.json
#   python md17_data.py --stage build --config utils/md17_data.json --start 0 --stop 20 --log_dir ...
#   python md17_data.py --stage finalize --config utils/md17_data.json --log_dir <build log dir>
#   python md17_data.py --stage check --basedir /work/xw262/md17/<dataset>.pickle --log_dir ...
# The SLURM wrapper for all four stages is scripts/dcc/md17_data_dcc.sh.
###########################################################################################

import os, sys, json, glob, time
import logging
import argparse
from collections import deque

import numpy as np
import pandas as pd
import scipy.linalg
from ase.db import connect
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

import psi4
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset

# reuse the QMugs helpers so the checks match what preprocessing stores
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'qmugs'))
from utils import overlap_matrix, number_of_electrons, symmetric_matrix_from_upper_triangle_vector, promolecular_density_matrix

POSITION_DECIMALS = 4

# tolerances of the finalize checks, in the units of the stored matrices
ELECTRON_COUNT_TOLERANCE = 1e-6
IDEMPOTENCY_TOLERANCE = 1e-6
OVERLAP_TOLERANCE = 1e-5

# expected contents of the pickle dataset
SPLITS = ['trainset', 'valset', 'testset']
N_BASIS = 72
N_ELECTRONS = 26
# QMugsDataset._train_val_test_ids takes int(30000 * 0.09999999999999998) = 2999 for validation, the rest is test
EXPECTED_COUNTS = {'trainset': 24000, 'valset': 2999, 'testset': 3001}


def psi4_molecule(numbers: np.ndarray, positions: np.ndarray):
    '''neutral singlet psi4 molecule in Angstrom, without recentering, reorientation or symmetry'''
    # positions are written with 8 decimals so that unrounded positions stay unrounded
    lines = ['0 1']
    for z, (x, y, w) in zip(numbers, positions):
        lines.append(f'{Chem.GetPeriodicTable().GetElementSymbol(int(z))} {x:.8f} {y:.8f} {w:.8f}')
    lines += ['units angstrom', 'no_com', 'no_reorient', 'symmetry c1']
    return psi4.geometry('\n'.join(lines))


def orca_to_psi4_map(overlap_psi4: np.ndarray, overlap_orca: np.ndarray):
    '''orbital permutation and signs with overlap_psi4 equal to the mapped overlap_orca, from overlap row fingerprints'''
    n_basis = overlap_psi4.shape[0]

    # sorted absolute values of a row do not depend on the order or the signs of the other orbitals
    fingerprint_psi4 = np.sort(np.abs(overlap_psi4), axis=1) # (n_basis, n_basis)
    fingerprint_orca = np.sort(np.abs(overlap_orca), axis=1) # (n_basis, n_basis)
    distance = np.abs(fingerprint_psi4[:, None, :] - fingerprint_orca[None, :, :]).max(axis=2) # (n_basis, n_basis)
    perm = distance.argmin(axis=1) # psi4 orbital a is ORCA orbital perm[a]
    if len(set(perm.tolist())) != n_basis:
        raise ValueError('overlap fingerprints do not give a one to one orbital map')
    best = distance[np.arange(n_basis), perm]
    second = np.sort(distance, axis=1)[:, 1]

    # signs spread from orbital 0 along overlap entries that are clearly nonzero
    permuted = overlap_orca[np.ix_(perm, perm)]
    sign = np.zeros(n_basis)
    sign[0] = 1.0
    queue = deque([0])
    while queue:
        b = queue.popleft()
        for a in np.where((sign == 0) & (np.abs(overlap_psi4[:, b]) > 1e-3))[0]:
            sign[a] = np.sign(overlap_psi4[a, b]) * np.sign(permuted[a, b]) * sign[b]
            queue.append(a)
    if np.any(sign == 0):
        raise ValueError('some orbital signs could not be fixed from the overlap matrix')
    return perm, sign, float(best.max()), float(second.min())


def to_psi4_order(matrix_orca: np.ndarray, perm: np.ndarray, sign: np.ndarray):
    '''ORCA ordered symmetric matrix in psi4 orbital order and signs'''
    return sign[:, None] * sign[None, :] * matrix_orca[np.ix_(perm, perm)]


def orca_density(hamiltonian: np.ndarray, overlap: np.ndarray, n_occupied: int):
    '''closed shell total density matrix from the lowest occupied generalized eigenvectors of the Hamiltonian'''
    _, coefficients = scipy.linalg.eigh(hamiltonian, overlap) # (n_basis, n_basis), ascending eigenvalues
    occupied = coefficients[:, :n_occupied] # (n_basis, n_occupied)
    return 2.0 * occupied @ occupied.T


def run_scf(numbers: np.ndarray, positions: np.ndarray, settings: dict):
    '''psi4 energy and wavefunction of one geometry'''
    molecule = psi4_molecule(numbers, positions)
    energy, wfn = psi4.energy(settings['method'], molecule=molecule, return_wfn=True)
    return energy, wfn


def inspect(config: dict):
    '''report the contents of every ASE database under the raw directory'''
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    db_paths = sorted(glob.glob(os.path.join(config['raw_dir'], '**', '*.db'), recursive=True))
    logging.info(f'database files in {config["raw_dir"]}: {db_paths}')

    for db_path in db_paths:
        db = connect(db_path)
        n_rows = db.count()
        logging.info(f'===== {db_path}: {n_rows} rows =====')
        logging.info(f'metadata: {db.metadata}')

        first = db.get(id=1)
        logging.info(f'atomic numbers of row 1: {first.numbers.tolist()}')
        logging.info(f'positions of row 1 (as stored): {first.positions.tolist()}')
        logging.info(f'key value pairs of row 1: {first.key_value_pairs}')
        for key, value in first.data.items():
            value = np.asarray(value)
            logging.info(f'data[{key}]: shape {value.shape}, dtype {value.dtype}')

        # every snapshot must contain the same atoms in the same order
        n_mismatch = 0
        for row in db.select():
            if not np.array_equal(row.numbers, first.numbers):
                n_mismatch += 1
        logging.info(f'rows whose atomic numbers differ from row 1: {n_mismatch}')


def build(config: dict, args):
    '''psi4 wavefunction, SDF file and check row of every snapshot in [args.start, args.stop)'''
    # 1. positions rounded to 4 decimals in Angstrom, the precision of an SDF file, so the stored
    #    positions and the geometry of the density matrix are identical
    # 2. psi4 RKS PBE/def2-SVP with exact integrals, in the frame of the given positions
    # 3. wfns/<archive_name>/<molecule>_<index>/conf_00.npy and structures/<molecule>_<index>/conf_00.sdf
    # 4. one row of ground-truth checks against the published SchNOrb matrices
    # The ORCA to psi4 orbital order and signs are found by matching the overlap matrices of the
    # first snapshot and then checked on every snapshot
    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, f'build_{args.start}_{args.stop}.log'))],
    )
    settings = config['psi4']

    psi4.set_memory(settings['memory'])
    psi4.set_num_threads(args.threads)
    if args.psi4_output is None:
        psi4.core.be_quiet()
    else:
        psi4.core.set_output_file(args.psi4_output, True)
    psi4.set_options({
        'basis': settings['basis'],
        'reference': settings['reference'],
        'scf_type': settings['scf_type'],
        'e_convergence': settings['e_convergence'],
        'd_convergence': settings['d_convergence'],
        'dft_radial_points': settings['dft_radial_points'],
        'dft_spherical_points': settings['dft_spherical_points'],
        'ints_tolerance': settings['ints_tolerance'],
    })

    db = connect(config['raw_db'])
    n_rows = db.count()
    if not 0 <= args.start < args.stop <= n_rows:
        raise ValueError(f'snapshot range [{args.start}, {args.stop}) is outside the {n_rows} rows')

    # the orbital map and the bonds come from the first snapshot of the dataset, the same for every task
    first = db.get(id=1)
    numbers = np.asarray(first.numbers)
    first_positions = np.round(np.asarray(first.positions, dtype=np.float64), POSITION_DECIMALS)
    first_basis = psi4.core.BasisSet.build(psi4_molecule(numbers, first.positions), 'ORBITAL', settings['basis'])
    first_overlap_psi4 = np.asarray(psi4.core.MintsHelper(first_basis).ao_overlap()) # (n_basis, n_basis)
    first_overlap_orca = np.asarray(first.data['overlap'], dtype=np.float64) # (n_basis, n_basis)
    perm, sign, best_distance, second_distance = orca_to_psi4_map(first_overlap_psi4, first_overlap_orca)
    logging.info(f'ORCA to psi4 orbital map: {perm.tolist()}')
    logging.info(f'orbital signs: {sign.astype(int).tolist()}')
    logging.info(f'fingerprint distance, largest matched {best_distance:.3e}, smallest unmatched {second_distance:.3e}')

    xyz_block = f'{len(numbers)}\n\n' + '\n'.join(
        f'{Chem.GetPeriodicTable().GetElementSymbol(int(z))} {x:.{POSITION_DECIMALS}f} {y:.{POSITION_DECIMALS}f} {w:.{POSITION_DECIMALS}f}'
        for z, (x, y, w) in zip(numbers, first_positions)
    )
    bond_mol = Chem.MolFromXYZBlock(xyz_block)
    rdDetermineBonds.DetermineConnectivity(bond_mol)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bond_mol.GetBonds()]
    logging.info(f'bonds from the first snapshot: {bonds}')

    n_electrons_expected = int(numbers.sum()) # neutral molecule
    n_occupied = n_electrons_expected // 2

    rows = []
    for index in range(args.start, args.stop):
        t0 = time.time()
        row = db.get(id=index + 1)
        if not np.array_equal(np.asarray(row.numbers), numbers):
            raise ValueError(f'snapshot {index} has different atomic numbers than the first snapshot')
        positions = np.round(np.asarray(row.positions, dtype=np.float64), POSITION_DECIMALS) # (n_atoms, 3), Angstrom

        # overlap at the published unrounded geometry, compared with SchNOrb below, no SCF needed
        exact_basis = psi4.core.BasisSet.build(psi4_molecule(numbers, row.positions), 'ORBITAL', settings['basis'])
        exact_overlap_psi4 = np.asarray(psi4.core.MintsHelper(exact_basis).ao_overlap()) # (n_basis, n_basis)

        energy, wfn = run_scf(numbers, positions, settings)
        density = np.asarray(wfn.Da()) + np.asarray(wfn.Db()) # (n_basis, n_basis)
        overlap = overlap_matrix(wfn) # (n_basis, n_basis)
        n_electrons = number_of_electrons(wfn)
        assert n_electrons == n_electrons_expected

        # published matrices in psi4 orbital order
        overlap_orca = to_psi4_order(np.asarray(row.data['overlap'], dtype=np.float64), perm, sign)
        hamiltonian_orca = to_psi4_order(np.asarray(row.data['hamiltonian'], dtype=np.float64), perm, sign)
        density_orca = orca_density(hamiltonian_orca, overlap_orca, n_occupied)

        record = {
            'index': index,
            'n_basis': int(density.shape[0]),
            'energy_psi4': energy,
            'energy_schnorb': float(np.asarray(row.data['energy']).ravel()[0]),
            'electron_count_error': abs(float(np.trace(density @ overlap)) - n_electrons_expected),
            'idempotency_max_error': float(np.abs(density @ overlap @ density - 2.0 * density).max()),
            'overlap_vs_schnorb_max': float(np.abs(exact_overlap_psi4 - overlap_orca).max()),
            'rounded_overlap_vs_schnorb_max': float(np.abs(overlap - overlap_orca).max()),
            'density_vs_schnorb_max': float(np.abs(density - density_orca).max()),
            'density_vs_schnorb_mean': float(np.abs(density - density_orca).mean()),
            'schnorb_density_electron_count_error': abs(float(np.trace(density_orca @ overlap_orca)) - n_electrons_expected),
        }
        if args.unrounded_check:
            exact_positions = np.asarray(row.positions, dtype=np.float64)
            psi4.core.clean()
            _, exact_wfn = run_scf(numbers, exact_positions, settings)
            exact_density = np.asarray(exact_wfn.Da()) + np.asarray(exact_wfn.Db())
            record['unrounded_density_vs_schnorb_max'] = float(np.abs(exact_density - density_orca).max())
            record['unrounded_density_vs_schnorb_mean'] = float(np.abs(exact_density - density_orca).mean())
            record['rounding_density_change_max'] = float(np.abs(exact_density - density).max())
            record['rounding_density_change_mean'] = float(np.abs(exact_density - density).mean())

        # write the wavefunction and the SDF in the QMugs layout
        snapshot_id = f"{config['molecule']}_{index:05d}"
        wfn_dir = os.path.join(config['qmugs_data_dir'], config['wfns_subdir'], config['archive_name'], snapshot_id)
        sdf_dir = os.path.join(config['qmugs_data_dir'], 'structures', snapshot_id)
        os.makedirs(wfn_dir, exist_ok=True)
        os.makedirs(sdf_dir, exist_ok=True)
        wfn_path = os.path.join(wfn_dir, 'conf_00.npy')
        wfn.to_file(wfn_path)

        sdf_mol = Chem.RWMol()
        for z in numbers:
            sdf_mol.AddAtom(Chem.Atom(int(z)))
        for i, j in bonds:
            sdf_mol.AddBond(i, j, Chem.BondType.SINGLE)
        conformer = Chem.Conformer(len(numbers))
        for i, (x, y, w) in enumerate(positions):
            conformer.SetAtomPosition(i, (float(x), float(y), float(w)))
        sdf_mol.AddConformer(conformer, assignId=True)
        # no xTB energy exists for MD17, the property is only read and never stored by QMugsDataset
        sdf_mol.SetProp('DFT:TOTAL_ENERGY', f'{energy:.10f}')
        sdf_mol.SetProp('GFN2:TOTAL_ENERGY', 'nan')
        writer = Chem.SDWriter(os.path.join(sdf_dir, 'conf_00.sdf'))
        writer.write(sdf_mol)
        writer.close()

        # the stored geometry must be the geometry of the density matrix
        geometry = np.asarray(wfn.molecule().geometry()) * psi4.constants.bohr2angstroms # (n_atoms, 3)
        record['wfn_vs_rounded_positions_max'] = float(np.abs(geometry - positions).max())

        record['seconds'] = time.time() - t0
        rows.append(record)
        logging.info(f'snapshot {index}: ' + ', '.join(f'{k} {v:.3e}' for k, v in record.items() if k != 'index'))
        psi4.core.clean()

    pd.DataFrame(rows).to_csv(os.path.join(args.log_dir, f'checks_{args.start}_{args.stop}.csv'), index=False)
    logging.info(f'wrote {len(rows)} snapshots')


def finalize(config: dict, args):
    '''check every build row, then write tarball_assignment.csv and densmat_sizes.json'''
    # tarball_assignment.csv: one row per snapshot, columns chembl_id and archive_name; the chembl_id
    #     column holds the snapshot ID, e.g. ethanol_00000, NOT a ChEMBL ID
    # densmat_sizes.json: the number of basis functions per snapshot, in the format of
    #     examples/qmugs/eda/densmat_eda.json
    # with --output_dir both files and finalize.log go there instead of their usual places
    if args.output_dir is None:
        assignment_path = os.path.join(config['qmugs_data_dir'], 'tarball_assignment.csv')
        sizes_path = config['densmat_sizes_path']
        finalize_log = os.path.join(args.log_dir, 'finalize.log')
    else:
        os.makedirs(args.output_dir, exist_ok=True)
        assignment_path = os.path.join(args.output_dir, 'tarball_assignment.csv')
        sizes_path = os.path.join(args.output_dir, os.path.basename(config['densmat_sizes_path']))
        finalize_log = os.path.join(args.output_dir, 'finalize.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(finalize_log)],
    )

    checks = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.log_dir, 'checks_*.csv')))])
    checks = checks.sort_values('index').reset_index(drop=True)
    logging.info(f'{len(checks)} check rows from {args.log_dir}')

    failures = []
    if not np.array_equal(checks['index'].to_numpy(), np.arange(args.n_snapshots)):
        failures.append(f'snapshot indices are not exactly 0 to {args.n_snapshots - 1}')

    # summary of every check column
    for column in checks.columns:
        if column == 'index':
            continue
        values = checks[column].to_numpy(dtype=np.float64)
        logging.info(f'{column}: min {values.min():.3e}, mean {values.mean():.3e}, max {values.max():.3e}')

    if checks['electron_count_error'].max() > ELECTRON_COUNT_TOLERANCE:
        failures.append(f"electron count error {checks['electron_count_error'].max():.3e} above {ELECTRON_COUNT_TOLERANCE}")
    if checks['idempotency_max_error'].max() > IDEMPOTENCY_TOLERANCE:
        failures.append(f"idempotency error {checks['idempotency_max_error'].max():.3e} above {IDEMPOTENCY_TOLERANCE}")
    if checks['overlap_vs_schnorb_max'].max() > OVERLAP_TOLERANCE:
        failures.append(f"overlap difference to SchNOrb {checks['overlap_vs_schnorb_max'].max():.3e} above {OVERLAP_TOLERANCE}")
    if checks['wfn_vs_rounded_positions_max'].max() > 1e-8:
        failures.append('wavefunction geometry differs from the stored positions')
    if checks['n_basis'].nunique() != 1:
        failures.append(f"more than one basis size: {sorted(checks['n_basis'].unique())}")

    # every snapshot must have its wavefunction and its SDF file
    snapshot_ids = [f"{config['molecule']}_{index:05d}" for index in checks['index']]
    for snapshot_id in snapshot_ids:
        wfn_path = os.path.join(config['qmugs_data_dir'], config['wfns_subdir'], config['archive_name'], snapshot_id, 'conf_00.npy')
        sdf_path = os.path.join(config['qmugs_data_dir'], 'structures', snapshot_id, 'conf_00.sdf')
        if not (os.path.isfile(wfn_path) and os.path.isfile(sdf_path)):
            failures.append(f'missing files for {snapshot_id}')

    if failures:
        for failure in failures:
            logging.info(f'FAIL: {failure}')
        raise SystemExit(1)

    pd.DataFrame({
        'chembl_id': snapshot_ids,
        'archive_name': [f"{config['archive_name']}.tar.gz"] * len(snapshot_ids),
    }).to_csv(assignment_path, index=False)

    sizes = {snapshot_id: int(n) for snapshot_id, n in zip(snapshot_ids, checks['n_basis'])}
    with open(sizes_path, 'w', encoding='utf-8') as f:
        json.dump({'source': 'examples/md17_densmat/md17_data.py --stage finalize', 'sizes': sizes}, f)

    logging.info(f'ALL CHECKS PASSED, wrote {assignment_path} and {sizes_path} for {len(snapshot_ids)} snapshots')


def check(args):
    '''checks of every sample of the pickle dataset, and the split record'''
    # every sample: dataset_name md17, upper triangles of a padded dimension of 72, density_matrix_dim 72,
    # n_electrons 26, and the right number of electrons from the stored float32 fields;
    # the first --n_compare samples of each split are also compared with the float64 wavefunction files
    os.makedirs(args.log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.log_dir, 'check_pickle.log'))],
    )
    psi4.core.be_quiet()

    failures = []
    split_ids = {}
    n_triangle = N_BASIS * (N_BASIS + 1) // 2
    for split in SPLITS:
        dataset = SimplePickleDataset(basedir=args.basedir, label=split)
        split_ids[split] = []
        electron_errors = []
        compare = {'density': 0.0, 'overlap': 0.0, 'promolecular': 0.0, 'positions': 0.0}
        for i in range(dataset.len()):
            sample = dataset.get(i)
            split_ids[split].append(str(sample.chembl_id))

            if sample.dataset_name != 'md17':
                failures.append(f'{split} {i}: dataset_name {sample.dataset_name}')
            if int(sample.density_matrix_dim) != N_BASIS or int(sample.n_electrons) != N_ELECTRONS:
                failures.append(f'{split} {i}: density_matrix_dim {int(sample.density_matrix_dim)}, n_electrons {int(sample.n_electrons)}')
            for name in ['y', 'promolecular_upper_triangle', 'overlap_upper_triangle']:
                if tuple(getattr(sample, name).shape) != (n_triangle,):
                    failures.append(f'{split} {i}: {name} has shape {tuple(getattr(sample, name).shape)}')

            # stored float32 fields, rebuilt in float64
            delta = symmetric_matrix_from_upper_triangle_vector(sample.y.numpy().astype(np.float64), N_BASIS)
            promolecular = symmetric_matrix_from_upper_triangle_vector(sample.promolecular_upper_triangle.numpy().astype(np.float64), N_BASIS)
            overlap = symmetric_matrix_from_upper_triangle_vector(sample.overlap_upper_triangle.numpy().astype(np.float64), N_BASIS)
            density = delta + promolecular # (n_basis, n_basis)
            electron_errors.append(abs(float(np.trace(density @ overlap)) - N_ELECTRONS))

            # float64 matrices of the wavefunction file
            if i < args.n_compare:
                wfn = psi4.core.Wavefunction.from_file(str(sample.wfn_path))
                true_density = np.asarray(wfn.Da()) + np.asarray(wfn.Db())
                compare['density'] = max(compare['density'], float(np.abs(density - true_density).max()))
                compare['overlap'] = max(compare['overlap'], float(np.abs(overlap - overlap_matrix(wfn)).max()))
                compare['promolecular'] = max(compare['promolecular'], float(np.abs(promolecular - promolecular_density_matrix(wfn)).max()))
                geometry = np.asarray(wfn.molecule().geometry()) * psi4.constants.bohr2angstroms
                compare['positions'] = max(compare['positions'], float(np.abs(sample.pos.numpy() - geometry).max()))

        electron_errors = np.asarray(electron_errors)
        logging.info(f'{split}: {dataset.len()} samples, electron count error from stored fields '
                     f'mean {electron_errors.mean():.3e}, max {electron_errors.max():.3e}')
        logging.info(f'{split}: first {args.n_compare} samples against the wavefunction files, max abs difference ' +
                     ', '.join(f'{k} {v:.3e}' for k, v in compare.items()))
        if dataset.len() != EXPECTED_COUNTS[split]:
            failures.append(f'{split}: {dataset.len()} samples, expected {EXPECTED_COUNTS[split]}')
        # float32 storage of entries of order one and a sum over 72 squared terms
        if electron_errors.max() > 1e-3:
            failures.append(f'{split}: electron count error {electron_errors.max():.3e}')
        if max(compare['density'], compare['overlap'], compare['promolecular']) > 1e-6 or compare['positions'] > 1e-5:
            failures.append(f'{split}: stored fields differ from the wavefunction files by more than float32 rounding')

    all_ids = [s for split in SPLITS for s in split_ids[split]]
    if len(set(all_ids)) != len(all_ids):
        failures.append('a snapshot appears twice or in two splits')
    if len(set(all_ids)) != sum(EXPECTED_COUNTS.values()):
        failures.append(f'{len(set(all_ids))} distinct snapshots')

    name = os.path.basename(args.basedir.rstrip('/')).replace('.pickle', '')
    with open(os.path.join(args.log_dir, f'split_{name}.json'), 'w') as f:
        json.dump({'basedir': args.basedir, 'counts': {s: len(split_ids[s]) for s in SPLITS}, 'split': split_ids}, f, indent=1)

    for failure in failures:
        logging.info(f'FAIL: {failure}')
    if failures:
        raise SystemExit(1)
    logging.info(f'ALL CHECKS PASSED for {args.basedir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=str, required=True, choices=['inspect', 'build', 'finalize', 'check'])
    parser.add_argument('--config', type=str, default='utils/md17_data.json')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='build and check: output log directory; finalize: log directory of the build array job')
    # build
    parser.add_argument('--start', type=int, default=None, help='first snapshot index, zero based')
    parser.add_argument('--stop', type=int, default=None, help='one past the last snapshot index')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--unrounded_check', action='store_true',
                        help='also run psi4 on the unrounded positions, to separate rounding from program differences')
    parser.add_argument('--psi4_output', type=str, default=None, help='psi4 output file; quiet when not given')
    # finalize
    parser.add_argument('--n_snapshots', type=int, default=30000)
    parser.add_argument('--output_dir', type=str, default=None,
                        help='write the index files and finalize.log here instead of their usual places')
    # check
    parser.add_argument('--basedir', type=str, default=None, help='pickle dataset directory')
    parser.add_argument('--n_compare', type=int, default=20)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = json.load(f)

    if args.stage == 'inspect':
        inspect(config)
    elif args.stage == 'build':
        assert args.start is not None and args.stop is not None and args.log_dir is not None, 'build needs --start, --stop, --log_dir'
        build(config, args)
    elif args.stage == 'finalize':
        assert args.log_dir is not None, 'finalize needs --log_dir'
        finalize(config, args)
    else:
        assert args.basedir is not None and args.log_dir is not None, 'check needs --basedir, --log_dir'
        check(args)
