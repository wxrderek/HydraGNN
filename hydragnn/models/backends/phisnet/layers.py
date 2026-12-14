###########################################################################################
# SE(3)-equivariant building blocks of PhiSNet
# Reference: Unke et al., NeurIPS 2021 (references/phisnet/), Section 3.1 and supplement S2
# Source: nablaDFT PhiSNet, nn/ and nn/modules/, MIT license, see LICENSE_nablaDFT.txt
# Ported by: Derek Wang
###########################################################################################

# Features of n atoms or pairs are a list with one tensor of shape (n, 2l + 1, F) per degree l from 0 to L
# The leading batch dimension of the reference is dropped, since HydraGNN concatenates the molecules of a batch
# Parameter names follow the reference, so the equivalence test in examples/qmugs/phisnet_test.py can copy weights
#
# Differences from the reference, all checked by that test:
#   - tensor products are written with torch.einsum, which forms the same sums in a different order
#     and does not keep the five-index outer product for the backward pass
#   - radial basis buffers and parameters are in the default dtype, not always float64
#   - Clebsch-Gordan buffers are not persistent, so they are not written into every checkpoint

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hydragnn.models.backends.phisnet.electron_configurations import electron_configurations

# psi4's value, psi4.constants.bohr2angstroms, used to convert the paper's defaults from bohr
BOHR_IN_ANGSTROM = 0.52917721067

# the closed forms below cover degrees 0 to 5
MAX_SUPPORTED_DEGREE = 5


def softplus_inverse(x: float):
    '''inverse of the softplus function, for initializing parameters kept positive by softplus'''
    x = torch.as_tensor(x, dtype=torch.get_default_dtype())
    return x + torch.log(-torch.expm1(-x))


def cutoff_function(r, cutoff: float):
    '''smooth cutoff, one at zero distance and exactly zero from the cutoff on, supplement Section S2.2'''

    # the masked copy keeps the zero-over-zero at the cutoff out of the gradient
    zeros = torch.zeros_like(r)
    r_inside = torch.where(r < cutoff, r, zeros)
    return torch.where(r < cutoff, torch.exp(-(r_inside ** 2) / ((cutoff - r_inside) * (cutoff + r_inside))), zeros)


def intra_molecule_pairs(batch):
    '''all ordered pairs of distinct atoms within each molecule, as (first atom, second atom)'''

    # for molecule m with n_m atoms starting at s_m, the pairs are (s_m + a, s_m + b) for a not equal to b,
    # listed row by row, the same order as fill_idx in the reference code
    num_atoms = int(batch.shape[0])
    counts = torch.bincount(batch) # (num_graphs,)
    first_atom = torch.cumsum(counts, dim=0) - counts # (num_graphs,)

    partners_per_atom = counts[batch] # (num_atoms,), each atom is paired with every atom of its molecule
    first = torch.repeat_interleave(torch.arange(num_atoms, device=batch.device), partners_per_atom)
    block_start = torch.cumsum(partners_per_atom, dim=0) - partners_per_atom # (num_atoms,)
    position = torch.arange(int(partners_per_atom.sum()), device=batch.device)
    position = position - torch.repeat_interleave(block_start, partners_per_atom)
    second = first_atom[batch[first]] + position

    distinct = first != second
    return first[distinct], second[distinct]


def pack_degrees(xs):
    '''concatenate a list of per-degree features into one tensor of shape (n, (L + 1) squared, F)'''
    return torch.cat(xs, dim=1)


def unpack_degrees(x, max_degree: int):
    '''split a tensor of shape (n, (L + 1) squared, F) into the list of per-degree features'''
    assert x.shape[1] == (max_degree + 1) ** 2
    return list(torch.split(x, [2 * l + 1 for l in range(max_degree + 1)], dim=1))


# ----------------------------------------------------------------------------------------------------
# radial and angular functions of the interatomic displacement

class ExponentialBernsteinRadialBasisFunctions(nn.Module):
    '''exponential Bernstein polynomials times the smooth cutoff, supplement Section S2.2'''

    def __init__(self, num_basis_functions: int, cutoff: float, ini_alpha: float):
        super().__init__()
        self.num_basis_functions = num_basis_functions
        self.ini_alpha = ini_alpha
        self.cutoff = cutoff

        # logarithm of the binomial coefficients, so large K does not overflow
        logfactorial = np.zeros((num_basis_functions))
        for i in range(2, num_basis_functions):
            logfactorial[i] = logfactorial[i - 1] + np.log(i)
        v = np.arange(0, num_basis_functions)
        n = (num_basis_functions - 1) - v
        logbinomial = logfactorial[-1] - logfactorial[v] - logfactorial[n]

        dtype = torch.get_default_dtype()
        self.register_buffer('logc', torch.tensor(logbinomial, dtype=dtype))
        self.register_buffer('n', torch.tensor(n, dtype=dtype))
        self.register_buffer('v', torch.tensor(v, dtype=dtype))
        # the learnable inverse length scale gamma, kept positive by softplus
        self.register_parameter('_alpha', nn.Parameter(torch.tensor(1.0, dtype=dtype)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self._alpha, softplus_inverse(self.ini_alpha))

    def forward(self, r):
        # r is (E, 1), the output is (E, K)
        alpha = F.softplus(self._alpha)
        x = -alpha * r
        x = self.logc + self.n * x + self.v * torch.log(-torch.expm1(x))
        return cutoff_function(r, self.cutoff) * torch.exp(x)


def spherical_harmonics(max_degree: int, u):
    '''real spherical harmonics of unit vectors u of shape (E, 3), one (E, 2l + 1) tensor per degree'''

    # copied from the reference: no factor 1/sqrt(4 pi), orders from -l to l, Condon-Shortley phase included
    # degree 1 is ordered (y, z, x); psi4's pure functions equal these up to a permutation, see PSI4_POSITION
    assert max_degree <= MAX_SUPPORTED_DEGREE, f'closed forms exist up to degree {MAX_SUPPORTED_DEGREE}'
    x, y, z = u[:, 0:1], u[:, 1:2], u[:, 2:3]
    Y = [torch.ones_like(x)]
    if max_degree >= 1:
        Y.append(math.sqrt(3) * torch.cat((y, z, x), dim=-1))
    if max_degree >= 2:
        x2, y2, z2 = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        x2my2 = x2 - y2
        _3z2m1 = 3 * z2 - 1
        Y.append(torch.cat((
            math.sqrt(15) * xy,
            math.sqrt(15) * yz,
            math.sqrt(5) / 2 * _3z2m1,
            math.sqrt(15) * xz,
            math.sqrt(15) / 2 * x2my2,
        ), dim=-1))
    if max_degree >= 3:
        xyz = xy * z
        _3x2my2 = 3 * x2 - y2
        x2m3y2 = x2 - 3 * y2
        _5z2 = 5 * z2
        _5z2m1 = _5z2 - 1
        Y.append(torch.cat((
            math.sqrt(70) / 4 * y * _3x2my2,
            math.sqrt(105) * xyz,
            math.sqrt(42) / 4 * y * _5z2m1,
            math.sqrt(7) / 2 * z * (_5z2 - 3),
            math.sqrt(42) / 4 * x * _5z2m1,
            math.sqrt(105) / 2 * z * x2my2,
            math.sqrt(70) / 4 * x * x2m3y2,
        ), dim=-1))
    if max_degree >= 4:
        x4, y4, x2y2 = x2 * x2, y2 * y2, x2 * y2
        _7z2 = 7 * z2
        _7z2m1 = _7z2 - 1
        _7z2m3 = _7z2 - 3
        Y.append(torch.cat((
            math.sqrt(35) * 3 / 2 * xy * x2my2,
            math.sqrt(70) * 9 / 4 * yz * (x2 - y2 / 3),
            math.sqrt(45) / 2 * xy * _7z2m1,
            math.sqrt(10) * 3 / 4 * yz * _7z2m3,
            1 / 8 * (z2 * (105 * z2 - 90) + 9),
            math.sqrt(10) * 3 / 4 * xz * _7z2m3,
            math.sqrt(45) / 4 * _7z2m1 * x2my2,
            math.sqrt(70) * 3 / 4 * xz * x2m3y2,
            math.sqrt(35) * 3 / 8 * (x4 - 6 * x2y2 + y4),
        ), dim=-1))
    if max_degree >= 5:
        z4 = z2 * z2
        _9z2m1 = 9 * z2 - 1
        _21z4m14z2p1 = 21 * z4 - 14 * z2 + 1
        Y.append(torch.cat((
            math.sqrt(154) * 3 / 16 * y * (5 * x4 - 10 * x2y2 + y4),
            math.sqrt(385) * 3 / 2 * xyz * x2my2,
            math.sqrt(770) / 16 * y * _3x2my2 * _9z2m1,
            math.sqrt(1155) / 2 * xyz * _3z2m1,
            math.sqrt(165) / 8 * y * _21z4m14z2p1,
            math.sqrt(11) / 8 * z * (63 * z4 - 70 * z2 + 15),
            math.sqrt(165) / 8 * x * _21z4m14z2p1,
            math.sqrt(1155) / 4 * z * _3z2m1 * x2my2,
            math.sqrt(770) / 16 * x * x2m3y2 * _9z2m1,
            math.sqrt(385) * 3 / 8 * z * (x4 - 6 * x2y2 + y4),
            math.sqrt(154) * 3 / 16 * x * (x4 - 10 * x2y2 + 5 * y4),
        ), dim=-1))
    return Y


class ClebschGordan(nn.Module):
    '''the authors' Clebsch-Gordan coefficients, one buffer of shape (2l1 + 1, 2l2 + 1, 2l3 + 1) per degree triple'''

    def __init__(self, max_degree: int):
        super().__init__()
        path = os.path.join(os.path.dirname(__file__), 'clebsch_gordan_coefficients_L10.npz')
        table = np.load(path, allow_pickle=True)['cg'][()]
        dtype = torch.get_default_dtype()
        # the file stores l1 <= l2 <= l3 only; the other orderings are transposes
        for l123, coefficients in table.items():
            if max(l123) > max_degree:
                continue
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                name = f'cg_{l123[a]}_{l123[b]}_{l123[c]}'
                if not hasattr(self, name):
                    tensor = torch.tensor(coefficients.transpose(a, b, c), dtype=dtype)
                    self.register_buffer(name, tensor, persistent=False)

    def forward(self, l1: int, l2: int, l3: int):
        return getattr(self, f'cg_{l1}_{l2}_{l3}')


def coupled(x1, x2, cg):
    '''the degree-l3 part of the tensor product of features of degrees l1 and l2, paper Equation 7'''
    # x1 is (n, 2l1 + 1, F), x2 is (n, 2l2 + 1, F), cg is (2l1 + 1, 2l2 + 1, 2l3 + 1), the output is (n, 2l3 + 1, F)
    return torch.einsum('naf,nbf,abc->ncf', x1, x2, cg)


# ----------------------------------------------------------------------------------------------------
# activation, embedding and linear layers

class Swish(nn.Module):
    '''generalized SiLU with learnable per-channel alpha and beta, paper Equation 5'''

    def __init__(self, num_features: int, initial_alpha: float = 1.0, initial_beta: float = 1.702):
        super().__init__()
        self.num_features = num_features
        self.initial_alpha = initial_alpha
        self.initial_beta = initial_beta
        self.register_parameter('alpha', nn.Parameter(torch.empty(num_features)))
        self.register_parameter('beta', nn.Parameter(torch.empty(num_features)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.alpha, self.initial_alpha)
        nn.init.constant_(self.beta, self.initial_beta)

    def forward(self, x):
        return self.alpha * x * torch.sigmoid(self.beta * x)


class Embedding(nn.Module):
    '''element vector plus a linear map of the electron configuration descriptor, paper Equation 14'''

    def __init__(self, num_features: int, Zmax: int = 87):
        super().__init__()
        self.num_features = num_features
        self.Zmax = Zmax
        self.register_buffer(
            'electron_config', torch.tensor(electron_configurations, dtype=torch.get_default_dtype())
        )
        self.register_parameter('element_embedding', nn.Parameter(torch.empty(Zmax, num_features)))
        self.config_linear = nn.Linear(self.electron_config.size(1), num_features, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.element_embedding, -np.sqrt(3), np.sqrt(3))
        nn.init.orthogonal_(self.config_linear.weight)

    def forward(self, Z):
        # Z is (n,) integer atomic numbers, the output is (n, F)
        table = self.element_embedding + self.config_linear(self.electron_config) # (Zmax, F)
        return table[Z]


class SphericalEmbedding(nn.Module):
    '''initial atomic features: the embedding at degree 0 and zeros at higher degrees'''

    def __init__(self, order: int, num_features: int, Zmax: int = 87):
        super().__init__()
        self.order = order
        self.num_features = num_features
        self.embedding = Embedding(num_features, Zmax)

    def forward(self, Z):
        x0 = self.embedding(Z).unsqueeze(1) # (n, 1, F)
        return [x0] + [x0.new_zeros(x0.shape[0], 2 * l + 1, self.num_features) for l in range(1, self.order + 1)]


class SelfMixing(nn.Module):
    '''selfmix layer, products of different degrees of one feature, paper Equation 9'''

    def __init__(self, order_in: int, order_out: int, num_features: int, clebsch_gordan):
        super().__init__()
        self.order_in = order_in
        self.order_out = order_out
        self.num_features = num_features
        self.clebsch_gordan = clebsch_gordan
        for l1 in range(order_in + 1):
            for l2 in range(l1 + 1, order_in + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, order_out) + 1):
                    self.register_parameter(f'mixcoeff_{l1}_{l2}_{L}', nn.Parameter(torch.empty(num_features)))
        for L in range(min(order_in, order_out) + 1):
            self.register_parameter(f'keepcoeff_{L}', nn.Parameter(torch.empty(num_features)))
        self.reset_parameters()

    def reset_parameters(self):
        # uniform with variance one over the number of terms that add up in each output degree
        count = [0 for L in range(self.order_out + 1)]
        for L in range(min(self.order_in, self.order_out) + 1):
            count[L] += 1
        for l1 in range(self.order_in + 1):
            for l2 in range(l1 + 1, self.order_in + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, self.order_out) + 1):
                    count[L] += 1
        for L in range(min(self.order_in, self.order_out) + 1):
            bound = np.sqrt(3 / count[L])
            nn.init.uniform_(self.keepcoeff(L), a=-bound, b=bound)
        for l1 in range(self.order_in + 1):
            for l2 in range(l1 + 1, self.order_in + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, self.order_out) + 1):
                    bound = np.sqrt(3 / count[L])
                    nn.init.uniform_(self.mixcoeff(l1, l2, L), a=-bound, b=bound)

    def keepcoeff(self, L: int):
        return getattr(self, f'keepcoeff_{L}')

    def mixcoeff(self, l1: int, l2: int, L: int):
        return getattr(self, f'mixcoeff_{l1}_{l2}_{L}')

    def forward(self, xs):
        n = xs[0].shape[0]
        ys = [
            self.keepcoeff(L) * xs[L] if L <= self.order_in
            else xs[0].new_zeros(n, 2 * L + 1, self.num_features)
            for L in range(self.order_out + 1)
        ]
        for l1 in range(self.order_in + 1):
            for l2 in range(l1 + 1, self.order_in + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, self.order_out) + 1):
                    ys[L] = ys[L] + self.mixcoeff(l1, l2, L) * coupled(xs[l1], xs[l2], self.clebsch_gordan(l1, l2, L))
        return ys


class PairMixing(nn.Module):
    '''pairmix layer, products of two features weighted by learned radial functions, paper Equation 12'''

    def __init__(self, order_in1: int, order_in2: int, order_out: int, num_basis_functions: int,
                 num_features: int, clebsch_gordan):
        super().__init__()
        self.order_in1 = order_in1
        self.order_in2 = order_in2
        self.order_out = order_out
        self.num_basis_functions = num_basis_functions
        self.num_features = num_features
        self.clebsch_gordan = clebsch_gordan
        for l1 in range(order_in1 + 1):
            for l2 in range(order_in2 + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, order_out) + 1):
                    self.add_module(f'coeff_{l1}_{l2}_{L}', nn.Linear(num_basis_functions, num_features, bias=False))
        self.reset_parameters()

    def reset_parameters(self):
        for l1 in range(self.order_in1 + 1):
            for l2 in range(self.order_in2 + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, self.order_out) + 1):
                    nn.init.orthogonal_(self.coeff(l1, l2, L).weight)

    def coeff(self, l1: int, l2: int, L: int):
        return getattr(self, f'coeff_{l1}_{l2}_{L}')

    def forward(self, x1s, x2s, rbf):
        # x1s and x2s are per-degree features of the same n pairs, rbf is (n, 1, K)
        n = x1s[0].shape[0]
        ys = [x1s[0].new_zeros(n, 2 * L + 1, self.num_features) for L in range(self.order_out + 1)]
        for l1 in range(self.order_in1 + 1):
            for l2 in range(self.order_in2 + 1):
                for L in range(abs(l1 - l2), min(l1 + l2, self.order_out) + 1):
                    radial = self.coeff(l1, l2, L)(rbf) # (n, 1, F)
                    ys[L] = ys[L] + radial * coupled(x1s[l1], x2s[l2], self.clebsch_gordan(l1, l2, L))
        return ys


class SphericalLinear(nn.Module):
    '''selfmix followed by one linear map per degree, bias at degree 0 only, paper Equation 10'''

    def __init__(self, order_in: int, num_in: int, order_out: int, num_out: int, clebsch_gordan=None,
                 mix_orders: bool = True, bias: bool = True, zero_init: bool = False):
        super().__init__()
        self.order_in = order_in
        self.num_in = num_in
        self.order_out = order_out
        self.num_out = num_out
        self.bias = bias
        self.mix_orders = mix_orders
        self.zero_init = zero_init
        if mix_orders:
            assert clebsch_gordan is not None
            self.mixing = SelfMixing(order_in, order_out, num_in, clebsch_gordan)
        else:
            # the degree can change only through mixing
            assert order_in == order_out
        self.linear = nn.ModuleList(
            [nn.Linear(num_in, num_out, bias=(bias and L == 0)) for L in range(order_out + 1)]
        )
        self.reset_parameters()

    def reset_parameters(self):
        for L in range(self.order_out + 1):
            if self.zero_init:
                nn.init.zeros_(self.linear[L].weight)
            else:
                nn.init.orthogonal_(self.linear[L].weight)
        if self.bias:
            nn.init.zeros_(self.linear[0].bias)

    def forward(self, xs):
        ys = self.mixing(xs) if self.mix_orders else xs
        return [self.linear[L](ys[L]) for L in range(self.order_out + 1)]


class ResidualBlock(nn.Module):
    '''pre-activation residual block of two spherical linear layers, paper Equation 11'''

    def __init__(self, order: int, num_features: int, clebsch_gordan=None, mix_orders: bool = True):
        super().__init__()
        self.order = order
        self.num_features = num_features
        self.activation_pre = Swish(num_features)
        self.activation_post = Swish(num_features)
        self.linear1 = SphericalLinear(order, num_features, order, num_features, clebsch_gordan, mix_orders)
        self.linear2 = SphericalLinear(order, num_features, order, num_features, clebsch_gordan, mix_orders,
                                       zero_init=True)

    def forward(self, xs):
        # the activation acts on degree 0 only, paper Equation 4
        ys = [self.activation_pre(xs[0])] + xs[1:]
        ys = self.linear1(ys)
        ys = [self.activation_post(ys[0])] + ys[1:]
        ys = self.linear2(ys)
        return [x + y for x, y in zip(xs, ys)]


class ResidualStack(nn.Module):
    '''a sequence of residual blocks; with zero blocks it returns its input'''

    def __init__(self, num_blocks: int, order: int, num_features: int, clebsch_gordan=None,
                 mix_orders: bool = True):
        super().__init__()
        self.num_blocks = num_blocks
        self.stack = nn.ModuleList(
            [ResidualBlock(order, num_features, clebsch_gordan, mix_orders) for i in range(num_blocks)]
        )

    def forward(self, xs):
        for block in self.stack:
            xs = block(xs)
        return list(xs)


# ----------------------------------------------------------------------------------------------------
# message passing

class InteractionBlock(nn.Module):
    '''central atom features plus messages from neighbours, paper Equation 13'''

    def __init__(self, order: int, num_features: int, num_basis_functions: int, num_residual_pre_vi: int,
                 num_residual_pre_vj: int, num_residual_post_v: int, clebsch_gordan=None, mix_orders: bool = True):
        super().__init__()
        self.order = order
        self.num_features = num_features
        self.activation_i = Swish(num_features)
        self.activation_j = Swish(num_features)
        self.activation_v = Swish(num_features)
        # the spherical harmonics have one channel, mapped to F channels per degree
        self.angular_fn1 = SphericalLinear(order, 1, order, num_features, clebsch_gordan, mix_orders=False)
        self.angular_fn2 = SphericalLinear(order, 1, order, num_features, clebsch_gordan, mix_orders=False)
        self.radial_fn = nn.ModuleList(
            [nn.Linear(num_basis_functions, num_features, bias=False) for L in range(order + 1)]
        )
        self.mixing = PairMixing(order, order, order, num_basis_functions, num_features, clebsch_gordan)
        self.linear_i = SphericalLinear(order, num_features, order, num_features, clebsch_gordan, mix_orders)
        self.linear_j = SphericalLinear(order, num_features, order, num_features, clebsch_gordan, mix_orders)
        self.linear_v = SphericalLinear(order, num_features, order, num_features, clebsch_gordan, mix_orders)
        self.residual_pre_vi = ResidualStack(num_residual_pre_vi, order, num_features, clebsch_gordan, mix_orders)
        self.residual_pre_vj = ResidualStack(num_residual_pre_vj, order, num_features, clebsch_gordan, mix_orders)
        self.residual_post_v = ResidualStack(num_residual_post_v, order, num_features, clebsch_gordan, mix_orders)
        self.reset_parameters()

    def reset_parameters(self):
        for L in range(self.order + 1):
            nn.init.orthogonal_(self.radial_fn[L].weight)

    def forward(self, xs, rbf, sph, idx_i, idx_j):
        # rbf is (E, 1, K), sph is a per-degree list of (E, 2l + 1, 1), edge e carries a message from
        # atom idx_j[e] to atom idx_i[e]
        yi = self.residual_pre_vi(xs)
        yi = self.linear_i([self.activation_i(yi[0])] + yi[1:])
        yj = self.residual_pre_vj(xs)
        yj = self.linear_j([self.activation_j(yj[0])] + yj[1:])
        yj = [y[idx_j] for y in yj] # per degree (E, 2l + 1, F)

        vs = self.mixing(yj, self.angular_fn1(sph), rbf)
        a = self.angular_fn2(sph)
        vs = [
            yi[L].index_add(0, idx_i, vs[L] + self.radial_fn[L](rbf) * a[L] * yj[0])
            for L in range(self.order + 1)
        ]

        vs = self.residual_post_v(vs)
        vs = self.linear_v([self.activation_v(vs[0])] + vs[1:])
        return [x + v for x, v in zip(xs, vs)]


class ModularBlock(nn.Module):
    '''one refinement step of the atomic features, returns the next input and this block's output, paper Equation 15'''

    def __init__(self, order: int, num_features: int, num_basis_functions: int, num_residual_pre_x: int,
                 num_residual_post_x: int, num_residual_pre_vi: int, num_residual_pre_vj: int,
                 num_residual_post_v: int, num_residual_output: int, clebsch_gordan=None, mix_orders: bool = True):
        super().__init__()
        self.interaction = InteractionBlock(
            order, num_features, num_basis_functions, num_residual_pre_vi, num_residual_pre_vj,
            num_residual_post_v, clebsch_gordan, mix_orders,
        )
        self.residual_pre_x = ResidualStack(num_residual_pre_x, order, num_features, clebsch_gordan, mix_orders)
        self.residual_post_x = ResidualStack(num_residual_post_x, order, num_features, clebsch_gordan, mix_orders)
        self.residual_out = ResidualStack(num_residual_output, order, num_features, clebsch_gordan, mix_orders)

    def forward(self, xs, rbf, sph, idx_i, idx_j):
        xs = self.residual_pre_x(xs)
        xs = self.interaction(xs, rbf, sph, idx_i, idx_j)
        xs = self.residual_post_x(xs)
        ys = self.residual_out(xs)
        return xs, ys
