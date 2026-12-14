'''
Verification of the PhiSNet backbone (hydragnn/models/PhiSNetStack.py) and matrix head
(hydragnn/decoders/phisnet/model.py).

Everything runs in float64 on CPU, on real molecules from the MD17 ethanol and QMugs baseline pickles.
The checks are, in order:

  1. psi4 orbital order: psi4's pure p and d functions equal PhiSNet's harmonics after the permutation
     in PSI4_POSITION, with one positive factor per degree; the copied Clebsch-Gordan table equals the
     reference file
  2. equivalence with the reference code in references/phisnet/phisnet_code: same weights give the
     same atomic features, diagonal features, pair features and matrix
  3. equivariance under a proper rotation and a translation: invariant degree-0 features, rotating
     higher-degree features, a matrix that transforms with psi4's own basis functions, exact symmetry,
     and atom permutations that permute the blocks
  4. forces: minus the gradient of an energy head matches central finite differences, the energy is
     invariant and the forces rotate, and the interatomic potential provider gives the same forces
  5. phisnet_graph 'stored' on the complete graph equals 'within_cutoff', and 'stored_reversed' gives PaiNN's direction
  6. the triplet chunk size does not change the result
  7. head options: delta target at initialization, trace normalization, losses, and the refusals

Run it from the qmugs example directory, or through scripts/dcc/qmugs_phisnet_test_dcc.sh.
'''

import argparse
import importlib.util
import json
import logging
import math
import os
import sys

import numpy as np
import torch
from torch_geometric.data import Batch

from hydragnn.decoders.phisnet.model import PSI4_POSITION, PhiSNetMatrixModel
from hydragnn.domain_losses.interatomic import InteratomicPotentialDomainLoss
from hydragnn.models.create import create_model
from hydragnn.utils.datasets.pickledataset import SimplePickleDataset
from hydragnn.utils.model.phisnet.layers import BOHR_IN_ANGSTROM, spherical_harmonics

WORKING_DTYPE = torch.float64
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
REFERENCE_DIR = os.path.join(EXAMPLE_DIR, '..', '..', 'references', 'phisnet', 'phisnet_code')
BASIS_TABLE = os.path.join(EXAMPLE_DIR, 'utils', 'def2-svp_shells.json')
MD17_PICKLE = '/work/xw262/md17/MD17ethanol_pbe_def2svp_delta_uptr_overlap.pickle'
QMUGS_PICKLE = '/work/xw262/qmugs/QMugs001_max800_delta_uptr_decodercmp_overlap.pickle'
CUTOFF = 15.0 * BOHR_IN_ANGSTROM # the paper's 15 bohr, in Angstrom
# the reference precomputes its pair index table for molecules of up to 62 atoms
REFERENCE_MAX_ATOMS = 62


def report(name: str, passed: bool, detail: str):
    '''one log line per check'''
    logging.info(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")
    return passed


def relative_difference(a, b):
    '''largest absolute difference over the largest absolute entry of b'''
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def species_orbitals():
    '''angular momentum of each def2-SVP shell per atomic number, from the basis table fitted to psi4'''
    with open(BASIS_TABLE) as f:
        table = json.load(f)
    return {int(z): [shell['l'] for shell in shells] for z, shells in table['elements'].items()}


def to_working_dtype(sample):
    '''a copy of one stored sample with its floating point fields in the working dtype'''
    sample = sample.clone()
    for key in sample.keys():
        value = sample[key]
        if torch.is_tensor(value) and value.is_floating_point():
            sample[key] = value.to(WORKING_DTYPE)
    return sample


def load_molecules():
    '''one MD17 ethanol snapshot, three QMugs conformers for the reference, and conformers covering all ten elements'''
    md17 = to_working_dtype(SimplePickleDataset(basedir=MD17_PICKLE, label='testset')[0])

    # scanned in stored order so the choice is reproducible; the reference needs at most 62 atoms
    wanted_for_reference = {16: None, 17: None, 35: None} # one conformer with S, one with Cl, one with Br
    cover, covered = [], set()
    for label in ('testset', 'trainset'):
        dataset = SimplePickleDataset(basedir=QMUGS_PICKLE, label=label)
        for index in range(len(dataset)):
            sample = dataset[index]
            elements = set(int(z) for z in sample.atomic_numbers.reshape(-1).tolist())
            for z in wanted_for_reference:
                if wanted_for_reference[z] is None and z in elements and int(sample.natoms_int) <= REFERENCE_MAX_ATOMS:
                    wanted_for_reference[z] = to_working_dtype(sample)
            if not elements <= covered:
                cover.append(to_working_dtype(sample))
                covered |= elements
            if len(covered) == 10 and all(v is not None for v in wanted_for_reference.values()):
                break
        if len(covered) == 10 and all(v is not None for v in wanted_for_reference.values()):
            break
    assert all(v is not None for v in wanted_for_reference.values()), 'no QMugs conformer found for the reference'
    reference = list(wanted_for_reference.values())
    logging.info(
        'molecules: MD17 %s; reference QMugs %s; element cover %s covering %s',
        md17.chembl_id, [(s.chembl_id, s.conformer_id, int(s.natoms_int)) for s in reference],
        [(s.chembl_id, s.conformer_id) for s in cover], sorted(covered),
    )
    return md17, reference, cover


def build_backbone(num_features: int, order: int, num_radial: int, num_modules: int, graph: str = 'within_cutoff',
                   pooling: str = 'mean', loss: str = 'mae', **overrides):
    '''a PhiSNet backbone with one scalar graph head, through create_model as the training script builds it'''
    heads = {'graph': [{'type': 'branch-0', 'architecture': {
        'num_sharedlayers': 1, 'dim_sharedlayers': 8, 'num_headlayers': 1, 'dim_headlayers': [8]}}]}
    arguments = dict(
        mpnn_type='PhiSNet', input_dim=1, hidden_dim=num_features, output_dim=[1], pe_dim=0, global_attn_engine=None,
        global_attn_type=None, global_attn_heads=1, output_type=['graph'], output_heads=heads,
        activation_function='relu', loss_function_type=loss, task_weights=[1.0], num_conv_layers=num_modules,
        num_radial=num_radial, radius=CUTOFF, max_ell=order, phisnet_graph=graph, graph_pooling=pooling,
        use_gpu=False,
    )
    arguments.update(overrides)
    return create_model(**arguments)


def perturb(model, scale: float, seed: int):
    '''add scale times standard normal noise to every trainable parameter, so zero-initialized layers act'''
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(scale * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype).to(parameter.device))


def capture(module, store: dict, key: str, inputs: bool = False):
    '''record the per-degree features entering or leaving a module'''
    def hook(_, args, output):
        features = args[0] if inputs else output
        store[key] = [x.detach().reshape(x.shape[-3:]) for x in features]
    return module.register_forward_hook(hook)


def psi4_angular_functions(u):
    '''psi4's pure s, p and d functions at unit vectors u, from the angular transforms of the basis table'''
    with open(BASIS_TABLE) as f:
        transform = torch.tensor(json.load(f)['angular_transform'], dtype=WORKING_DTYPE) # (9, 10)
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    monomials = torch.stack([torch.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], dim=1)
    values = monomials @ transform.T # (n, 9), rows s, p in psi4 order, d in psi4 order
    return {0: values[:, 0:1], 1: values[:, 1:4], 2: values[:, 4:9]}


def random_rotation(generator):
    '''a uniformly random proper rotation matrix'''
    Q, R = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=WORKING_DTYPE))
    Q = Q * torch.sign(torch.diagonal(R))
    return Q if torch.det(Q) > 0 else -Q


# ----------------------------------------------------------------------------------------------------

def check_psi4_order():
    '''check 1'''
    generator = torch.Generator().manual_seed(1)
    u = torch.randn(2000, 3, generator=generator, dtype=WORKING_DTYPE)
    u = u / u.norm(dim=1, keepdim=True)
    psi4 = psi4_angular_functions(u)
    Y = spherical_harmonics(2, u)
    worst, ratios = 0.0, {}
    for l in (1, 2):
        ordered = psi4[l][:, PSI4_POSITION[l]] # column k holds the psi4 function of PhiSNet order k
        factor = (ordered * Y[l]).sum(dim=0) / (ordered * ordered).sum(dim=0) # least squares factor per order
        worst = max(worst, float((ordered * factor - Y[l]).abs().max()))
        ratios[l] = factor.tolist()
    same_factor = all(max(r) - min(r) < 1e-12 and min(r) > 0 for r in ratios.values())

    ours = np.load(os.path.join(os.path.dirname(spherical_harmonics.__code__.co_filename),
                                'clebsch_gordan_coefficients_L10.npz'), allow_pickle=True)['cg'][()]
    theirs = np.load(os.path.join(REFERENCE_DIR, 'nn', 'modules', 'clebsch_gordan_coefficients_L10.npz'),
                     allow_pickle=True)['cg'][()]
    same_table = ours.keys() == theirs.keys() and all(np.array_equal(ours[k], theirs[k]) for k in ours)
    passed = worst < 1e-13 and same_factor and same_table
    return report('1 psi4 order', passed,
                  f'largest residual {worst:.2e}, factors {[(l, round(r[0], 12)) for l, r in ratios.items()]}, '
                  f'one positive factor per degree {same_factor}, Clebsch-Gordan table identical {same_table}')


def load_reference():
    '''the reference NeuralNetwork class, imported from references/ under its own package name'''
    path = os.path.join(REFERENCE_DIR, 'nn', '__init__.py')
    spec = importlib.util.spec_from_file_location('phisnet_reference', path,
                                                  submodule_search_locations=[os.path.dirname(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['phisnet_reference'] = module
    spec.loader.exec_module(module)
    return module.NeuralNetwork


def copy_into_reference(model, reference):
    '''copy our weights into the reference model; output channels are matched by their key, not their index'''
    ours = dict(model.named_parameters())
    copied, skipped = 0, []
    unused = ('core', 'over', 'mix_s', 'angular_fn.', 'energy_predictor', 'activation_energy', 'output_full')
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if name.startswith('module.'):
                mapped = 'backbone.graph_convs.' + name.split('.', 2)[1] + '.block.' + name.split('.', 2)[2]
            elif name.startswith(('embedding.', 'radial_basis_functions.')):
                mapped = 'backbone.' + name
            else:
                mapped = name
            if name.startswith('output_full_') and '.linear.' in name:
                continue
            if mapped in ours:
                assert ours[mapped].shape == parameter.shape, name
                parameter.copy_(ours[mapped])
                copied += 1
            elif not any(word in name for word in unused) or name.startswith('output_full_'):
                skipped.append(name)
        # output layers: row of channel key in the reference takes our row of the same key
        for side, our_irreps, their_irreps in (('ii', model.irreps_ii, reference.irreps_ii),
                                               ('ij', model.irreps_ij, reference.irreps_ij)):
            our_layer = getattr(model, f'output_full_{side}')
            their_layer = getattr(reference, f'output_full_{side}')
            for key, their_channel in their_irreps.items():
                L = key[4]
                our_channel = our_irreps[key]
                their_layer.linear[L].weight[their_channel] = our_layer.linear[L].weight[our_channel]
                if L == 0:
                    their_layer.linear[0].bias[their_channel] = our_layer.linear[0].bias[our_channel]
                copied += 1
    assert not skipped, f'reference parameters without a counterpart: {skipped}'
    return copied


def check_reference_equivalence(md17, reference_molecules, orbitals_by_species):
    '''check 2'''
    NeuralNetwork = load_reference()
    sizes = [('small', 8, 4, 8, 2, [md17] + reference_molecules), ('paper', 128, 4, 128, 5, [md17])]
    outcomes = []
    for size_name, F_, L_, K_, M_, molecules in sizes:
        for sample in molecules:
            Z = [int(z) for z in sample.atomic_numbers.reshape(-1).tolist()]
            elements = sorted(set(Z))
            backbone = build_backbone(F_, L_, K_, M_)
            model = PhiSNetMatrixModel(backbone, {z: orbitals_by_species[z] for z in elements})
            perturb(model, 0.05, seed=2)

            max_orbitals = tuple(tuple((z, l) for l in orbitals_by_species[z]) for z in Z)
            reference = NeuralNetwork(
                max_orbitals=max_orbitals, order=L_, num_features=F_, num_basis_functions=K_, num_modules=M_,
                num_residual_pre_x=1, num_residual_post_x=1, num_residual_pre_vi=1, num_residual_pre_vj=1,
                num_residual_post_v=1, num_residual_output=1, num_residual_pc=1, num_residual_pn=1,
                num_residual_ii=1, num_residual_ij=1, num_residual_full_ii=2, num_residual_full_ij=2,
                num_residual_core_ii=1, num_residual_core_ij=1, num_residual_over_ij=1,
                basis_functions='exp-bernstein', cutoff=CUTOFF, activation='swish',
            ).to(WORKING_DTYPE)
            reference.calculate_core_hamiltonian = False
            reference.calculate_overlap_matrix = False
            copy_into_reference(model, reference)

            ours_store, theirs_store, hooks = {}, {}, []
            hooks.append(capture(model.residual_pc, ours_store, 'f', inputs=True))
            hooks.append(capture(model.residual_ii, ours_store, 'fii'))
            hooks.append(capture(model.residual_ij, ours_store, 'fij'))
            hooks.append(capture(reference.residual_pc, theirs_store, 'f', inputs=True))
            hooks.append(capture(reference.residual_ii, theirs_store, 'fii'))
            hooks.append(capture(reference.residual_ij, theirs_store, 'fij'))
            with torch.no_grad():
                ours = model(Batch.from_data_list([sample]))['D_hat'][0]
                theirs = reference({
                    'positions': sample.pos.unsqueeze(0),
                    'atomic_numbers': torch.tensor(Z, dtype=torch.int64).unsqueeze(0),
                    'orbitals': [list(o) for o in max_orbitals],
                    'molecule_size': torch.tensor([len(Z)]),
                })['full_hamiltonian'][0]
            for hook in hooks:
                hook.remove()

            # the reference matrix in psi4 order: psi4 position w of a shell holds PhiSNet order k with PSI4_POSITION[l][k] = w
            index, start = [], 0
            for z in Z:
                for l in orbitals_by_species[z]:
                    inverse = np.argsort(PSI4_POSITION[l])
                    index.extend(start + int(k) for k in inverse)
                    start += 2 * l + 1
            index = torch.tensor(index)
            theirs = theirs[index][:, index]

            differences = {key: max(relative_difference(a, b) for a, b in zip(ours_store[key], theirs_store[key]))
                           for key in ('f', 'fii', 'fij')}
            differences['matrix'] = relative_difference(ours, theirs)
            distances = torch.cdist(sample.pos, sample.pos)
            beyond = int((distances >= CUTOFF).sum())
            passed = all(value <= 1e-10 for value in differences.values())
            outcomes.append(report(
                f'2 reference equivalence, {size_name}, {sample.chembl_id}', passed,
                ', '.join(f'{k} {v:.2e}' for k, v in differences.items())
                + f', largest matrix entry {float(theirs.abs().max()):.3e}, ordered pairs beyond the cutoff {beyond}',
            ))
    return all(outcomes)


def check_equivariance(cover, orbitals_by_species):
    '''check 3'''
    generator = torch.Generator().manual_seed(3)
    elements = sorted({int(z) for s in cover for z in s.atomic_numbers.reshape(-1).tolist()})
    backbone = build_backbone(8, 4, 8, 2)
    model = PhiSNetMatrixModel(backbone, {z: orbitals_by_species[z] for z in elements})
    perturb(model, 0.05, seed=4)
    model.eval()

    Q = random_rotation(generator)
    shift = torch.tensor([1.7, -2.3, 0.4], dtype=WORKING_DTYPE)
    rotated = []
    for sample in cover:
        copy = sample.clone()
        copy.pos = sample.pos @ Q.T + shift
        rotated.append(copy)

    store, store_rotated = {}, {}
    with torch.no_grad():
        hook = capture(model.residual_pc, store, 'f', inputs=True)
        D = model(Batch.from_data_list(cover))['D_hat']
        hook.remove()
        hook = capture(model.residual_pc, store_rotated, 'f', inputs=True)
        D_rotated = model(Batch.from_data_list(rotated))['D_hat']
        hook.remove()

    # Wigner matrices of PhiSNet's harmonics and of psi4's functions, fitted at random points, Y(Q u) = W Y(u)
    u = torch.randn(500, 3, generator=generator, dtype=WORKING_DTYPE)
    u = u / u.norm(dim=1, keepdim=True)
    Y, Y_rotated = spherical_harmonics(4, u), spherical_harmonics(4, u @ Q.T)
    wigner = [torch.linalg.lstsq(Y[l], Y_rotated[l]).solution.T for l in range(5)]
    psi4, psi4_rotated = psi4_angular_functions(u), psi4_angular_functions(u @ Q.T)
    psi4_wigner = {l: torch.linalg.lstsq(psi4[l], psi4_rotated[l]).solution.T for l in range(3)}

    feature_error = max(
        relative_difference(store_rotated['f'][l], torch.einsum('ab,nbf->naf', wigner[l], store['f'][l]))
        for l in range(5)
    )
    invariant_error = relative_difference(store_rotated['f'][0], store['f'][0])
    matrix_error, symmetry_error = 0.0, 0.0
    for sample, D_one, D_one_rotated in zip(cover, D, D_rotated):
        Z = [int(z) for z in sample.atomic_numbers.reshape(-1).tolist()]
        W = torch.block_diag(*[psi4_wigner[l] for z in Z for l in orbitals_by_species[z]])
        matrix_error = max(matrix_error, relative_difference(D_one_rotated, W @ D_one @ W.T))
        symmetry_error = max(symmetry_error, float((D_one - D_one.T).abs().max()))

    # permutation: reverse the atoms of the first conformer and rebuild its orbital metadata
    sample = cover[0]
    Z = [int(z) for z in sample.atomic_numbers.reshape(-1).tolist()]
    order = list(range(len(Z)))[::-1]
    starts = np.cumsum([0] + [sum(2 * l + 1 for l in orbitals_by_species[z]) for z in Z])
    orbital_index = torch.tensor([o for a in order for o in range(starts[a], starts[a + 1])])
    permuted = sample.clone()
    for key in ('pos', 'x', 'atomic_numbers'):
        permuted[key] = sample[key][order]
    permuted.orbital_to_atom = torch.tensor(
        [new for new, a in enumerate(order) for _ in range(starts[a], starts[a + 1])], dtype=torch.int32
    )
    for key in ('orbital_angular_momentum', 'orbital_within_shell', 'orbital_shell'):
        permuted[key] = sample[key][orbital_index]
    with torch.no_grad():
        D_permuted = model(Batch.from_data_list([permuted]))['D_hat'][0]
    permutation_error = relative_difference(D_permuted, D[0][orbital_index][:, orbital_index])

    passed = max(feature_error, invariant_error, matrix_error, permutation_error) <= 1e-10 and symmetry_error == 0.0
    return report('3 equivariance', passed,
                  f'degree-0 features {invariant_error:.2e}, all degrees {feature_error:.2e}, matrix with psi4 '
                  f'rotation {matrix_error:.2e}, symmetry {symmetry_error:.1e}, atom permutation {permutation_error:.2e}')


def check_forces(md17, cover):
    '''check 4'''
    generator = torch.Generator().manual_seed(5)
    model = build_backbone(8, 4, 8, 2, pooling='add', loss='mse')
    perturb(model, 0.05, seed=6)
    model.eval()
    outcomes = []
    for sample in (md17, cover[0]):
        def energy(positions):
            copy = sample.clone()
            copy.pos = positions
            return model(Batch.from_data_list([copy]))[0].sum()

        positions = sample.pos.clone().requires_grad_(True)
        forces = -torch.autograd.grad(energy(positions), positions)[0]
        step = 1e-4
        worst = 0.0
        for _ in range(6):
            atom = int(torch.randint(len(positions), (1,), generator=generator))
            axis = int(torch.randint(3, (1,), generator=generator))
            plus, minus = sample.pos.clone(), sample.pos.clone()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            with torch.no_grad():
                finite_difference = -(energy(plus) - energy(minus)) / (2 * step)
            worst = max(worst, abs(float(finite_difference - forces[atom, axis])) / float(forces.abs().max()))

        Q = random_rotation(generator)
        rotated = (sample.pos @ Q.T).requires_grad_(True)
        energy_rotated = energy(rotated)
        forces_rotated = -torch.autograd.grad(energy_rotated, rotated)[0]
        energy_error = abs(float(energy_rotated) - float(energy(sample.pos))) / abs(float(energy(sample.pos)))
        rotation_error = relative_difference(forces_rotated, forces @ Q.T)

        # the interatomic potential provider differentiates the same energy
        provider = InteratomicPotentialDomainLoss(model, {'supervised': {'terms': [
            {'variable': 'energy', 'weight': 1.0},
            {'variable': 'forces', 'weight': 1.0,
             'prediction': {'operator': 'negative_gradient', 'of': 'energy', 'with_respect_to': 'positions'}},
        ]}})
        batch = Batch.from_data_list([sample])
        batch.pos = batch.pos.clone().requires_grad_(True)
        batch.energy = torch.zeros(1, dtype=WORKING_DTYPE)
        batch.forces = torch.zeros_like(batch.pos)
        pairs = provider.prediction_target_pairs(provider(batch), batch)
        provider_error = relative_difference(pairs['forces'][0].reshape(-1, 3), forces)

        passed = worst <= 1e-6 and energy_error <= 1e-12 and rotation_error <= 1e-10 and provider_error <= 1e-12
        outcomes.append(report(f'4 forces, {sample.chembl_id}', passed,
                               f'finite differences {worst:.2e}, energy rotation {energy_error:.2e}, '
                               f'force rotation {rotation_error:.2e}, provider {provider_error:.2e}'))
    return all(outcomes)


def check_stored_graph(md17, reference_molecules, orbitals_by_species):
    '''check 5'''
    sample = reference_molecules[0]
    elements = sorted({int(z) for z in sample.atomic_numbers.reshape(-1).tolist()})
    within = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2), {z: orbitals_by_species[z] for z in elements})
    perturb(within, 0.05, seed=7)
    stored = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2, graph='stored'), {z: orbitals_by_species[z] for z in elements})
    stored.load_state_dict(within.state_dict())

    complete = sample.clone()
    n = int(sample.natoms_int)
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij')
    distinct = i != j
    complete.edge_index = torch.stack([j[distinct], i[distinct]])
    complete.edge_shifts = torch.zeros(complete.edge_index.shape[1], 3, dtype=WORKING_DTYPE)
    complete.edge_attr = torch.zeros(complete.edge_index.shape[1], 1, dtype=WORKING_DTYPE)
    with torch.no_grad():
        D_within = within(Batch.from_data_list([sample]))['D_hat'][0]
        D_stored = stored(Batch.from_data_list([complete]))['D_hat'][0]
    beyond = int((torch.cdist(sample.pos, sample.pos) >= CUTOFF).sum())
    difference = relative_difference(D_stored, D_within)
    passed_complete = report('5 stored complete graph', difference <= 1e-12,
                             f'relative difference {difference:.2e}, ordered pairs beyond the cutoff in the stored graph {beyond}')

    # stored_reversed on the real capped MD17 graph: row 0 receives, as in PAINNStack
    elements = sorted({int(z) for z in md17.atomic_numbers.reshape(-1).tolist()})
    species = {z: orbitals_by_species[z] for z in elements}
    stored_md17 = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2, graph='stored'), species)
    perturb(stored_md17, 0.05, seed=17)
    reversed_md17 = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2, graph='stored_reversed'), species)
    reversed_md17.load_state_dict(stored_md17.state_dict())
    edge_index = md17.edge_index.to(torch.long)
    n = int(md17.natoms_int)
    pairs = set(map(tuple, edge_index.t().tolist()))
    asymmetric = sum(1 for (a, b) in pairs if (b, a) not in pairs)
    flipped = md17.clone()
    flipped.edge_index = edge_index.flip(0)
    batch = Batch.from_data_list([md17])
    receivers = reversed_md17.backbone.edges(batch)[1]
    same_receivers = torch.equal(torch.bincount(receivers, minlength=n), torch.bincount(edge_index[0], minlength=n))
    with torch.no_grad():
        D_reversed = reversed_md17(batch)['D_hat'][0]
        D_flipped = stored_md17(Batch.from_data_list([flipped]))['D_hat'][0]
    reversed_difference = relative_difference(D_reversed, D_flipped)
    passed_reversed = report('5 stored_reversed on the capped MD17 graph', same_receivers and reversed_difference <= 1e-12 and asymmetric > 0,
                             f'edges without reverse {asymmetric} of {len(pairs)}, in-degrees equal those of row 0 {same_receivers}, '
                             f'difference to stored on the flipped graph {reversed_difference:.2e}, '
                             f'messages received per atom {torch.bincount(receivers, minlength=n).tolist()}')
    return passed_complete and passed_reversed


def check_chunks(reference_molecules, orbitals_by_species):
    '''check 6'''
    batch = Batch.from_data_list(reference_molecules)
    elements = sorted({int(z) for s in reference_molecules for z in s.atomic_numbers.reshape(-1).tolist()})
    model = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2), {z: orbitals_by_species[z] for z in elements})
    perturb(model, 0.05, seed=8)
    results = []
    for chunk in (1, 1000, 10 ** 9):
        model.triplet_chunk_size = chunk
        with torch.no_grad():
            results.append(model(batch)['D_hat'])
    difference = max(relative_difference(a, b) for result in results[:2] for a, b in zip(result, results[2]))
    return report('6 triplet chunks', difference <= 1e-12, f'chunk sizes 1, 1000, 1e9, largest relative difference {difference:.2e}')


def check_head_options(md17, reference_molecules, orbitals_by_species):
    '''check 7'''
    # two conformers of one dataset, since a batch needs targets padded to one length
    molecules = reference_molecules[:2]
    batch = Batch.from_data_list(molecules)
    elements = sorted({int(z) for s in molecules for z in s.atomic_numbers.reshape(-1).tolist()})
    species = {z: orbitals_by_species[z] for z in elements}

    # at initialization the output layers are zero, so the delta prediction is the promolecular matrix
    delta = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2), species, target='delta')
    with torch.no_grad():
        pred = delta(batch)
    initial_exact = all(torch.equal(D_hat, P) for D_hat, P in zip(pred['D_hat'], pred['promolecular']))

    normalized = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2), species, target='delta', trace_normalization=True)
    perturb(normalized, 0.05, seed=9)
    from hydragnn.decoders.schur.model import dense_from_padded_target
    with torch.no_grad():
        pred = normalized(batch)
    overlap_rows = batch.overlap_upper_triangle.reshape(len(molecules), -1)
    count_error = max(
        abs(float((dense_from_padded_target(overlap_rows[g], D_hat.shape[0]) * D_hat).sum()) - float(batch.n_electrons[g]))
        / float(batch.n_electrons[g])
        for g, D_hat in enumerate(pred['D_hat'])
    )

    loss_errors = []
    for loss_type, function_type in (('entrywise', 'mae'), ('entrywise', 'mse'), ('frobenius', 'mae')):
        model = PhiSNetMatrixModel(build_backbone(8, 4, 8, 2, loss=function_type), species, loss=loss_type)
        perturb(model, 0.05, seed=10)
        with torch.no_grad():
            pred = model(batch)
            value, _ = model.loss(pred, None)
        errors = [D_hat - D for D_hat, D in zip(pred['D_hat'], pred['D'])]
        if loss_type == 'frobenius':
            expected = np.mean([float((e ** 2).sum()) for e in errors])
        elif function_type == 'mae':
            expected = np.mean([float(e.abs().mean()) for e in errors])
        else:
            expected = np.mean([float((e ** 2).mean()) for e in errors])
        loss_errors.append(abs(float(value) - expected) / expected)

    refusals = {}
    attempts = {
        'trace normalization with total target': lambda: PhiSNetMatrixModel(build_backbone(8, 4, 8, 1), species, trace_normalization=True),
        'backbone that is not PhiSNet': lambda: PhiSNetMatrixModel(torch.nn.Linear(1, 1), species),
        'max_ell below the basis': lambda: PhiSNetMatrixModel(build_backbone(8, 1, 8, 1), species),
        'periodic boundary conditions': lambda: build_backbone(8, 4, 8, 1, periodic_boundary_conditions=True),
        'edge features': lambda: build_backbone(8, 4, 8, 1, edge_dim=2),
        'global attention': lambda: build_backbone(8, 4, 8, 1, global_attn_engine='GPS', global_attn_type='multihead'),
    }
    for name, attempt in attempts.items():
        try:
            attempt()
            refusals[name] = False
        except ValueError:
            refusals[name] = True

    passed = initial_exact and count_error <= 1e-12 and max(loss_errors) <= 1e-12 and all(refusals.values())
    return report('7 head options', passed,
                  f'delta at initialization exact {initial_exact}, electron count after normalization {count_error:.2e}, '
                  f'losses {max(loss_errors):.2e}, refusals {refusals}')


def main():
    parser = argparse.ArgumentParser(description='verification of the PhiSNet backbone and matrix head')
    parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    torch.set_default_dtype(WORKING_DTYPE)
    torch.manual_seed(0)
    orbitals_by_species = species_orbitals()
    md17, reference_molecules, cover = load_molecules()

    outcomes = [
        check_psi4_order(),
        check_reference_equivalence(md17, reference_molecules, orbitals_by_species),
        check_equivariance(cover, orbitals_by_species),
        check_forces(md17, cover),
        check_stored_graph(md17, reference_molecules, orbitals_by_species),
        check_chunks(reference_molecules, orbitals_by_species),
        check_head_options(md17, reference_molecules, orbitals_by_species),
    ]
    logging.info('ALL PASS' if all(outcomes) else 'SOME CHECKS FAILED')
    sys.exit(0 if all(outcomes) else 1)


if __name__ == '__main__':
    main()
