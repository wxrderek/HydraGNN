###########################################################################################
# Electron density loss terms for the composite loss
# The density error is evaluated at points drawn around the atoms of each molecule, and the
# integrals of its square and of its absolute value are estimated by importance sampling
# Author: Derek Wang
###########################################################################################

import json
import math

import torch
import torch.distributed as dist

from hydragnn.domain_losses.density_matrix import density_matrix_views

# same constant as BOHR_TO_ANGSTROM in examples/qmugs
BOHR_PER_ANGSTROM = 1.0 / 0.52917721092
MAX_ANGULAR_MOMENTUM = 2
# monomials of the displacement from the atom: constant, x, y, z, xx, xy, xz, yy, yz, zz
NUM_MONOMIALS = 10
# first row of each angular momentum in the angular transform of the basis table
ANGULAR_ROW_OFFSET = (0, 1, 4)

_TABLES = {} # basis tables moved to a device, by path and device
_GENERATORS = {} # training point generators, by device and seed


def load_basis_table(path: str, device):
    '''lookup tensors of a basis table written by examples/qmugs/utils/make_basis_table.py'''

    key = (path, str(device))
    if key in _TABLES:
        return _TABLES[key]

    with open(path) as f:
        table = json.load(f)
    if not table['puream']:
        raise ValueError(f'basis table {path} is not for spherical harmonic basis functions')

    transform = torch.tensor(table['angular_transform'], dtype=torch.float64) # (9, 10)
    assert transform.shape == (ANGULAR_ROW_OFFSET[-1] + 2 * MAX_ANGULAR_MOMENTUM + 1, NUM_MONOMIALS)

    # one row per shell of every element, in the shell order of each atom
    shells = []
    row_of = torch.full((119, max(len(s) for s in table['elements'].values())), -1, dtype=torch.int64)
    for atomic_number, element_shells in table['elements'].items():
        for shell_ordinal, shell in enumerate(element_shells):
            row_of[int(atomic_number), shell_ordinal] = len(shells)
            shells.append(shell)
    max_primitives = max(len(shell['exponents']) for shell in shells)

    # primitives beyond a shell's own count have coefficient zero
    exponents = torch.zeros(len(shells), max_primitives, dtype=torch.float64) # (n_shells, max_primitives)
    coefficients = torch.zeros(len(shells), max_primitives, dtype=torch.float64) # (n_shells, max_primitives)
    angular_momentum = torch.zeros(len(shells), dtype=torch.int64) # (n_shells,)
    for row, shell in enumerate(shells):
        n_primitives = len(shell['exponents'])
        assert len(shell['coefficients']) == n_primitives
        exponents[row, :n_primitives] = torch.tensor(shell['exponents'], dtype=torch.float64)
        coefficients[row, :n_primitives] = torch.tensor(shell['coefficients'], dtype=torch.float64)
        angular_momentum[row] = int(shell['l'])
    if int(angular_momentum.max()) > MAX_ANGULAR_MOMENTUM:
        raise ValueError(f'basis table {path} has angular momentum above {MAX_ANGULAR_MOMENTUM}')

    # width of the square of each element's tightest primitive, the scale of its core density
    core_width = torch.full((119,), float('nan'), dtype=torch.float64)
    for atomic_number, element_shells in table['elements'].items():
        largest_exponent = max(max(shell['exponents']) for shell in element_shells)
        core_width[int(atomic_number)] = math.sqrt(1.0 / (8.0 * largest_exponent))

    entry = {
        'row_of': row_of.to(device),
        'exponents': exponents.to(device),
        'coefficients': coefficients.to(device),
        'angular_momentum': angular_momentum.to(device),
        'transform': transform.to(device),
        'row_offset': torch.tensor(ANGULAR_ROW_OFFSET, dtype=torch.int64, device=device),
        'core_width': core_width.to(device),
        'smallest_exponent': min(min(shell['exponents']) for shell in shells),
    }
    _TABLES[key] = entry
    return entry


def basis_values(
    points,
    atom_positions,
    atomic_numbers,
    orbital_to_atom,
    orbital_angular_momentum,
    orbital_within_shell,
    orbital_shell,
    table,
    point_chunk: int = 2048,
    dtype=torch.float64,
):
    '''values of every basis function of one molecule at every point, positions and points in bohr, returned in dtype
    displacements and squared distances are always float64, the exponentials and harmonics are evaluated in dtype'''

    n_points = int(points.shape[0])
    n_basis = int(orbital_to_atom.shape[0])
    assert points.shape == (n_points, 3)
    assert atom_positions.shape == (int(atomic_numbers.shape[0]), 3)
    orbital_to_atom = orbital_to_atom.to(torch.int64)
    orbital_angular_momentum = orbital_angular_momentum.to(torch.int64)
    orbital_within_shell = orbital_within_shell.to(torch.int64)

    # basis table row of every orbital, from its element and its shell ordinal on the atom
    rows = table['row_of'][atomic_numbers.to(torch.int64)[orbital_to_atom], orbital_shell.to(torch.int64)] # (n_basis,)
    if int(rows.min()) < 0:
        raise ValueError('a basis function has no shell in the basis table; rebuild the table for this dataset')
    if not torch.equal(table['angular_momentum'][rows], orbital_angular_momentum):
        raise ValueError('the angular momentum of the stored orbital metadata differs from the basis table')
    if bool((orbital_within_shell >= 2 * orbital_angular_momentum + 1).any()):
        raise ValueError('a position within a shell exceeds the number of functions of its shell')

    exponents = table['exponents'][rows].to(dtype) # (n_basis, max_primitives)
    coefficients = table['coefficients'][rows].to(dtype) # (n_basis, max_primitives)
    transform_rows = table['transform'][table['row_offset'][orbital_angular_momentum] + orbital_within_shell].to(dtype) # (n_basis, 10)
    points = points.to(torch.float64)
    atom_positions = atom_positions.to(torch.float64)

    values = torch.empty(n_points, n_basis, dtype=dtype, device=points.device) # (n_points, n_basis)
    for start in range(0, n_points, point_chunk):
        stop = min(start + point_chunk, n_points)
        # float64 here, since a point close to its atom is the difference of two much larger coordinates
        displacement = points[start:stop, None, :] - atom_positions[None, :, :] # (n_chunk, n_atoms, 3)
        squared_distance = torch.sum(displacement ** 2, dim=-1).to(dtype) # (n_chunk, n_atoms)
        x, y, z = displacement.to(dtype).unbind(dim=-1) # each (n_chunk, n_atoms)
        monomials = torch.stack(
            [torch.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], dim=-1
        ) # (n_chunk, n_atoms, 10)

        # contracted Gaussian of each orbital at its own atom
        radial = torch.sum(
            coefficients[None, :, :] * torch.exp(-exponents[None, :, :] * squared_distance[:, orbital_to_atom, None]),
            dim=-1,
        ) # (n_chunk, n_basis)
        # spherical harmonic of each orbital as a combination of monomials, in psi4 order and normalization
        angular = torch.einsum('pkc,kc->pk', monomials[:, orbital_to_atom, :], transform_rows) # (n_chunk, n_basis)
        values[start:stop] = radial * angular

    return values


def sampler_widths(atomic_numbers, widths, core_rungs: int, table):
    '''widths of the Gaussians of every atom: a ladder of core widths of its element, then the shared widths'''

    n_atoms = int(atomic_numbers.shape[0])
    shared = widths.reshape(1, -1).expand(n_atoms, -1) # (n_atoms, n_widths)
    if core_rungs == 0:
        return shared
    # geometric ladder from the element's core width up to the smallest shared width, which is not repeated
    core = table['core_width'][atomic_numbers.to(torch.int64)] # (n_atoms,)
    if bool(torch.isnan(core).any()):
        raise ValueError('an element of the molecule is missing from the basis table')
    fractions = torch.arange(core_rungs, dtype=torch.float64, device=widths.device) / core_rungs # (core_rungs,)
    ladder = core[:, None] * (widths.min() / core[:, None]) ** fractions[None, :] # (n_atoms, core_rungs)
    return torch.cat([ladder, shared], dim=1) # (n_atoms, core_rungs + n_widths)


def sample_points(atom_positions, widths, num_points: int, generator):
    '''points drawn from an equal mixture of isotropic Gaussians, one per atom and width, and the mixture density at each point
    widths has one row per atom, so the widths can differ between elements'''

    n_atoms = int(atom_positions.shape[0])
    n_widths = int(widths.shape[1])
    assert widths.shape == (n_atoms, n_widths)
    device = atom_positions.device

    # one mixture component per point, then a Gaussian displacement from its atom
    atom_choice = torch.randint(n_atoms, (num_points,), generator=generator, device=device) # (num_points,)
    width_choice = torch.randint(n_widths, (num_points,), generator=generator, device=device) # (num_points,)
    noise = torch.randn(num_points, 3, generator=generator, device=device, dtype=torch.float64) # (num_points, 3)
    points = atom_positions[atom_choice] + widths[atom_choice, width_choice][:, None] * noise # (num_points, 3)

    # mixture density summed in log space, each Gaussian normalized to one
    squared_distance = torch.sum((points[:, None, :] - atom_positions[None, :, :]) ** 2, dim=-1) # (num_points, n_atoms)
    log_components = (
        -squared_distance[:, :, None] / (2.0 * widths[None, :, :] ** 2)
        - 1.5 * torch.log(2.0 * math.pi * widths[None, :, :] ** 2)
    ) # (num_points, n_atoms, n_widths)
    log_density = torch.logsumexp(log_components.reshape(num_points, -1), dim=-1) - math.log(n_atoms * n_widths)

    return points, torch.exp(log_density) # (num_points, 3), (num_points,)


def _training_generator(device, seed: int):
    '''one point generator per device and seed for training, offset by the rank so ranks draw different points'''
    key = (str(device), seed)
    if key not in _GENERATORS:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + rank)
        _GENERATORS[key] = generator
    return _GENERATORS[key]


def electron_density_views(pred, data, model, options):
    '''density error, true density and sampling density at points drawn around the atoms of each conformer'''

    density_options = options.get('electron_density')
    if density_options is None:
        raise ValueError('electron density loss terms need an electron_density block inside the density_matrix options')
    for key in ('basis_table', 'num_points', 'sampler_widths_bohr'):
        if key not in density_options:
            raise ValueError(f'density_matrix.electron_density needs {key}')

    base_views = density_matrix_views(pred, data, model, options)
    sizes = data.density_matrix_dim.reshape(-1).to(torch.int64) # (num_graphs,)
    num_graphs = int(sizes.shape[0])
    # the Schur decoder returns only the conformers it kept, the dense head all of them
    graph_indices = [int(g) for g in pred['graph_index']] if isinstance(pred, dict) else list(range(num_graphs))
    assert len(graph_indices) == len(base_views)

    device = data.pos.device
    table = load_basis_table(density_options['basis_table'], device)
    widths = torch.tensor(density_options['sampler_widths_bohr'], dtype=torch.float64, device=device) # (n_widths,)
    # the estimates have finite variance only if the widest Gaussian decays slower than the square of the density error
    smallest_exponent = table['smallest_exponent']
    if float(widths.max()) ** 2 <= 1.0 / (8.0 * smallest_exponent):
        raise ValueError(
            f'the widest sampler width {float(widths.max())} bohr must exceed {math.sqrt(1.0 / (8.0 * smallest_exponent))} '
            f'bohr, from the smallest exponent {smallest_exponent} of the basis table'
        )
    num_points = int(density_options['num_points'])
    core_rungs = int(density_options.get('core_rungs', 0))
    seed = int(density_options.get('seed', 0))
    point_chunk = int(density_options.get('point_chunk', 2048))
    training = getattr(model, 'training', True)

    zero = torch.zeros(1, dtype=torch.int64, device=device)
    orbital_ptr = torch.cat([zero, torch.cumsum(sizes.to(device), dim=0)]) # (num_graphs + 1,)
    node_ptr = getattr(data, 'ptr', None)
    if node_ptr is None:
        node_ptr = torch.cat([zero, torch.cumsum(data.natoms_int.reshape(-1).to(torch.int64), dim=0)])

    views = []
    for view, graph in zip(base_views, graph_indices):
        dtype = view['D_hat'].dtype
        if training:
            generator = _training_generator(device, seed)
        else:
            # the same draws for every conformer in evaluation, so values do not depend on batch order
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        node_low, node_high = int(node_ptr[graph]), int(node_ptr[graph + 1])
        orbital_low, orbital_high = int(orbital_ptr[graph]), int(orbital_ptr[graph + 1])
        n_basis = orbital_high - orbital_low
        assert view['D'].shape == (n_basis, n_basis)

        with torch.no_grad():
            atom_positions = data.pos[node_low:node_high].to(torch.float64) * BOHR_PER_ANGSTROM # (n_atoms, 3)
            atomic_numbers = data.atomic_numbers[node_low:node_high].reshape(-1) # (n_atoms,)
            atom_widths = sampler_widths(atomic_numbers, widths, core_rungs, table) # (n_atoms, n_components per atom)
            points, sampling_density = sample_points(atom_positions, atom_widths, num_points, generator)
            phi = basis_values(
                points,
                atom_positions,
                atomic_numbers,
                data.orbital_to_atom[orbital_low:orbital_high],
                data.orbital_angular_momentum[orbital_low:orbital_high],
                data.orbital_within_shell[orbital_low:orbital_high],
                data.orbital_shell[orbital_low:orbital_high],
                table,
                point_chunk=point_chunk,
                dtype=dtype,
            ) # (num_points, n_basis)
            true_density = torch.sum((phi @ view['D']) * phi, dim=-1) # (num_points,)

        # the only part with a gradient, through the predicted density matrix
        density_error = torch.sum((phi @ (view['D_hat'] - view['D'])) * phi, dim=-1) # (num_points,)

        views.append({
            'density_error': density_error,
            'true_density': true_density,
            'sampling_density': sampling_density.to(dtype),
            'n_electrons': view['n_electrons'],
        })
    return views


def density_l2_term(views):
    '''squared relative integrated L2 error of the electron density, importance-sampling estimate, mean over molecules'''
    values = []
    for view in views:
        error_integral = torch.mean(view['density_error'] ** 2 / view['sampling_density'])
        true_integral = torch.mean(view['true_density'] ** 2 / view['sampling_density'])
        values.append(error_integral / true_integral)
    return torch.stack(values).mean()


def density_afe_term(views):
    '''integral of the absolute density error over the number of electrons, importance-sampling estimate, mean over molecules'''
    values = []
    for view in views:
        values.append(torch.mean(torch.abs(view['density_error']) / view['sampling_density']) / view['n_electrons'])
    return torch.stack(values).mean()
