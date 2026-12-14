'''
Writes the def2-SVP basis table read by the electron density loss terms
(hydragnn/domain_losses/electron_density.py): for every element in QMugs, the angular momentum,
exponents and contraction coefficients of each shell in psi4's shell order, and one angular
transform from monomials to psi4's spherical harmonic basis functions.

The angular transform is fitted to basis function values computed by psi4 itself, so the ordering
and normalization of the spherical harmonics are psi4's and not assumed. The fit is checked on
every shell of every element.

Run from examples/qmugs:
    python -m utils.make_basis_table --output utils/def2-svp_shells.json
'''

import os, json
import logging
import argparse

import numpy as np
import psi4

from utils.inference_utils import _ao_values_on_grid_block

psi4.core.be_quiet()

# elements of the QMugs dataset (Isert et al. 2022)
QMUGS_ELEMENTS = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}
# monomials of the displacement from the atom, the order of NUM_MONOMIALS in electron_density.py
MONOMIAL_POWERS = [
    (0, 0, 0),
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2),
]
MONOMIALS_OF_DEGREE = {0: [0], 1: [1, 2, 3], 2: [4, 5, 6, 7, 8, 9]}
FIT_TOLERANCE = 1e-10


def psi4_basis_values(basis, points):
    '''values of all basis functions at points in bohr, as psi4 evaluates them for DFT and cube files'''
    values = np.zeros((points.shape[0], basis.nbf()), dtype=np.float64) # (n_points, n_basis)
    phi_local, function_map = _ao_values_on_grid_block(basis=basis, grid_points=points) # (n_points, n_local)
    values[:, function_map] = phi_local
    return values


def monomial_values(displacement):
    '''the ten monomials at each displacement'''
    columns = [
        displacement[:, 0] ** a * displacement[:, 1] ** b * displacement[:, 2] ** c
        for a, b, c in MONOMIAL_POWERS
    ]
    return np.stack(columns, axis=1) # (n_points, 10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--num_points', type=int, default=400)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    rng = np.random.default_rng(args.seed)
    elements = {}
    fitted = {} # angular momentum to list of fitted transforms, one per shell
    for symbol, atomic_number in QMUGS_ELEMENTS.items():
        # a single atom at the origin, so displacements are the points themselves
        molecule = psi4.geometry(f'{symbol} 0.0 0.0 0.0\nsymmetry c1\nno_com\nno_reorient\nunits bohr')
        basis = psi4.core.BasisSet.build(molecule, 'ORBITAL', args.basis)
        if not basis.has_puream():
            raise ValueError(f'{args.basis} for {symbol} is not spherical')

        # points at distances spread on a log scale from 0.001 to 3 bohr, so tight and diffuse shells both have resolved points
        points = rng.normal(size=(args.num_points, 3)) # (n_points, 3)
        distances = np.exp(rng.uniform(np.log(1e-3), np.log(3.0), size=(args.num_points, 1))) # (n_points, 1)
        points *= distances / np.linalg.norm(points, axis=1, keepdims=True)
        values = psi4_basis_values(basis, points) # (n_points, n_basis)
        squared_distance = np.sum(points ** 2, axis=1) # (n_points,)
        monomials = monomial_values(points) # (n_points, 10)

        shells = []
        for shell_index in range(basis.nshell()):
            shell = basis.shell(shell_index)
            exponents = [float(shell.exp(i)) for i in range(shell.nprimitive)]
            coefficients = [float(shell.coef(i)) for i in range(shell.nprimitive)]
            shells.append({'l': int(shell.am), 'exponents': exponents, 'coefficients': coefficients})

            # basis function values divided by the contracted Gaussian are polynomials of degree l
            radial = np.sum(
                np.asarray(coefficients)[None, :] * np.exp(-np.asarray(exponents)[None, :] * squared_distance[:, None]),
                axis=1,
            ) # (n_points,)
            # tight shells vanish far from the nucleus, so the fit uses only points where the radial part is resolved
            # absolute values, since psi4 gives some shells negative normalized coefficients
            kept = np.abs(radial) > 1e-8 * np.max(np.abs(radial)) # (n_points,)
            if int(kept.sum()) < 50:
                raise ValueError(f'{symbol} shell {shell_index}: only {int(kept.sum())} points with a resolved radial part')
            columns = MONOMIALS_OF_DEGREE[int(shell.am)]
            first = int(shell.function_index)
            for m in range(int(shell.nfunction)):
                target = values[kept, first + m] / radial[kept] # (n_kept,)
                solution, _, _, _ = np.linalg.lstsq(monomials[kept][:, columns], target, rcond=None)
                residual = np.max(np.abs(monomials[kept][:, columns] @ solution - target)) / np.max(np.abs(target))
                # written so that a NaN residual fails
                if not residual <= FIT_TOLERANCE:
                    raise ValueError(f'{symbol} shell {shell_index} function {m}: relative fit residual {residual:.3e}')
                row = np.zeros(len(MONOMIAL_POWERS))
                row[columns] = solution
                fitted.setdefault(int(shell.am), {}).setdefault(m, []).append(row)
        elements[str(atomic_number)] = shells
        logging.info(f'{symbol}: {len(shells)} shells, {basis.nbf()} functions, angular momenta {[s["l"] for s in shells]}')

    # one transform per angular momentum, the same for every shell up to the fit tolerance
    transform = []
    max_deviation = 0.0
    for l in sorted(fitted):
        for m in sorted(fitted[l]):
            rows = np.stack(fitted[l][m]) # (n_shells of this l, 10)
            deviation = float(np.max(np.abs(rows - rows[0])))
            max_deviation = max(max_deviation, deviation)
            if not deviation <= 1e-8:
                raise ValueError(f'angular momentum {l} function {m}: transforms of different shells differ by {deviation:.3e}')
            transform.append(rows[0].tolist())
    logging.info(f'angular transform rows {len(transform)}, largest difference between shells {max_deviation:.3e}')
    for row in transform:
        logging.info('  ' + ' '.join(f'{v:+.6f}' for v in row))

    table = {
        'basis': args.basis,
        'psi4_version': psi4.__version__,
        'puream': True,
        'definition': (
            'basis function = sum of coefficients times exp(-exponent times squared distance to the atom), '
            'times the angular transform row of its angular momentum and position within the shell applied to the '
            'monomials 1, x, y, z, xx, xy, xz, yy, yz, zz of the displacement in bohr; coefficients are psi4 shell.coef'
        ),
        'angular_transform_max_shell_difference': max_deviation,
        'angular_transform': transform,
        'elements': elements,
    }
    with open(args.output, 'w') as f:
        json.dump(table, f, indent=1)
    logging.info(f'wrote {os.path.abspath(args.output)}')


if __name__ == '__main__':
    main()
