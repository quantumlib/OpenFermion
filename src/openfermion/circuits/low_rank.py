#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""This module provides tools for simulating rank deficient operators."""

import itertools
import numpy

from openfermion.config import EQ_TOLERANCE
import openfermion.utils as utils


def get_chemist_two_body_coefficients(two_body_coefficients, spin_basis=True):
    r"""Convert two-body operator coefficients to low rank tensor.

    The input is a two-body fermionic Hamiltonian expressed as
    $\sum_{pqrs} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s$

    We will convert this to the chemistry convention expressing it as
    $\sum_{pqrs} g_{pqrs} a^\dagger_p a_q a^\dagger_r a_s$
    but without the spin degree of freedom.

    In the process of performing this conversion, constants and one-body
    terms come out, which will be returned as well.

    The same two-body operator can be stored in $h_{pqrs}$ under several
    index orders, because swapping the two creation operators or the two
    annihilation operators only flips the sign of a term. The result does not
    depend on which index orders the input uses, so tensors made by
    `get_interaction_operator` (which stores each term in one index order) are
    handled correctly.

    Args:
        two_body_coefficients (ndarray): an N x N x N x N
            numpy array giving the $h_{pqrs}$ tensor.
        spin_basis (bool): True if the two-body terms are passed in spin
            orbital basis. False if already in spatial orbital basis.

    Returns:
        one_body_correction (ndarray): an N x N array of floats giving
            coefficients of the $a^\dagger_p a_q$ terms that come out.
        chemist_two_body_coefficients (ndarray): an N x N x N x N numpy array
            giving the $g_{pqrs}$ tensor in chemist notation.

    Raises:
        ValueError: Input two-body tensor is not spin-symmetric. When
            spin_basis=True, the two-body operator must be spin-independent,
            meaning it can be written as
            $\sum_{pqrs} g_{pqrs} \sum_{\sigma \tau}
            a^\dagger_{p\sigma} a_{q\sigma} a^\dagger_{r\tau} a_{s\tau}$
            plus one-body terms. Interactions that depend on spin, such as
            a spin-flip term on its own, cannot be written this way.
            (spin_basis=False reads the tensor as a spatial-orbital tensor,
            so it is not a workaround for such interactions.)
        ValueError: spin_basis=True and the tensor has an odd number of
            spin orbitals.
    """
    # Initialize.
    n_orbitals = two_body_coefficients.shape[0]

    if spin_basis:
        # Reduce to spatial orbitals, then check that the spatial tensor
        # reproduces the input operator exactly, so that no terms are dropped.
        if n_orbitals % 2:
            raise ValueError(
                'spin_basis=True requires an even number of spin orbitals (an alpha '
                'and a beta orbital for each spatial orbital), but the two-body '
                'tensor has {}.'.format(n_orbitals)
            )
        n_orbitals = n_orbitals // 2
        chemist_two_body_coefficients = _spatial_chemist_coefficients(two_body_coefficients)
        residual = _spin_free_residual(two_body_coefficients, chemist_two_body_coefficients)
        if residual > EQ_TOLERANCE:
            raise ValueError(
                'The two-body tensor is not spin-symmetric. When spin_basis=True, '
                'the LOW_RANK decomposition requires a spin-independent '
                'interaction, sum_{pqrs} g_{pqrs} sum_{sigma, tau} '
                'a^dagger_{p sigma} a_{q sigma} a^dagger_{r tau} a_{s tau}. '
                'Spin-dependent interactions, such as a spin-flip exchange term '
                'on its own, cannot be written in this form.'
            )
    else:
        # Average the two index orders that describe the same operator
        # (a^p a^r a_s a_q == a^r a^p a_q a_s). This leaves the operator
        # unchanged and makes the chemist tensor satisfy g[p,q,r,s] == g[r,s,p,q].
        symmetrized = 0.5 * (
            two_body_coefficients + numpy.transpose(two_body_coefficients, [1, 0, 3, 2])
        )
        chemist_two_body_coefficients = numpy.transpose(symmetrized, [0, 3, 1, 2])

    # Determine a one body correction in the spin basis from spatial basis:
    # moving a_q past a^dagger_r gives -delta_{qr} sum_q g[p,q,q,s] a^dagger_{p sigma} a_{s sigma}.
    one_body_correction = -numpy.kron(
        numpy.einsum('pqqs->ps', chemist_two_body_coefficients), numpy.eye(2)
    ).astype(complex)

    # Return.
    return one_body_correction, chemist_two_body_coefficients


def _spatial_chemist_coefficients(two_body_coefficients):
    r"""Return the spatial chemist tensor of a spin-orbital two-body tensor.

    A spin-independent two-body operator can be written as
    $\sum_{pqrs} g_{pqrs} \sum_{\sigma \tau}
    a^\dagger_{p\sigma} a_{q\sigma} a^\dagger_{r\tau} a_{s\tau}$
    plus one-body terms. When $g_{pqrs} = g_{rspq}$, its opposite-spin part is
    $\sum_{pqrs} 2 g_{pqrs}
    a^\dagger_{p\alpha} a^\dagger_{r\beta} a_{s\beta} a_{q\alpha}$,
    so $g_{pqrs}$ is half the total coefficient of that operator.

    The input can store each of these operators under four index orders,
    which differ by swapping the two creation or the two annihilation
    operators. All four are added up here, with their signs, so the result
    does not depend on the order used. For example, `get_interaction_operator`
    stores the Hubbard term $U n_{0\alpha} n_{0\beta}$ as h[1, 0, 1, 0] = -U.
    Spin orbitals are ordered alpha, beta, alpha, beta, and so on.
    """
    alpha = slice(0, None, 2)
    beta = slice(1, None, 2)
    h = two_body_coefficients
    # Total coefficient of a^dagger_{p alpha} a^dagger_{r beta} a_{s beta} a_{q alpha},
    # indexed as [p, r, s, q].
    opposite_spin = (
        h[alpha, beta, beta, alpha]
        - numpy.transpose(h[beta, alpha, beta, alpha], [1, 0, 2, 3])
        - numpy.transpose(h[alpha, beta, alpha, beta], [0, 1, 3, 2])
        + numpy.transpose(h[beta, alpha, alpha, beta], [1, 0, 3, 2])
    )
    return 0.5 * numpy.transpose(opposite_spin, [0, 3, 1, 2])


def _spin_free_residual(two_body_coefficients, chemist_two_body_coefficients):
    r"""Return how far a spin-orbital tensor is from the spin-free form of g.

    Two tensors describe the same operator
    $\sum_{PQRS} h_{PQRS} a^\dagger_P a^\dagger_Q a_R a_S$
    if and only if their antisymmetric parts,
    $\frac{1}{4}(h_{PQRS} - h_{QPRS} - h_{PQSR} + h_{QPSR})$, are equal.
    This compares the antisymmetric part of the input with that of the
    two-body part of
    $\sum_{pqrs} g_{pqrs} \sum_{\sigma \tau}
    a^\dagger_{p\sigma} a_{q\sigma} a^\dagger_{r\tau} a_{s\tau}$,
    over every entry of the full spin-orbital tensor. Because both sides are
    antisymmetrized, the result does not depend on the index order used to
    store the input.

    The comparison is done one spin block at a time, so the extra memory is a
    few blocks of size $(N/2)^4$ rather than copies of the full $N^4$ tensor.

    Args:
        two_body_coefficients (ndarray): the N x N x N x N spin-orbital tensor.
        chemist_two_body_coefficients (ndarray): the N/2 x N/2 x N/2 x N/2
            spatial chemist tensor $g_{pqrs}$.

    Returns:
        The largest absolute entry of the difference of antisymmetric parts.
    """
    # In the spin-free tensor, entry [p sigma, r tau, s tau, q sigma] is
    # g[p, q, r, s]; every other spin block is zero.
    spin_free_block = numpy.transpose(chemist_two_body_coefficients, [0, 2, 3, 1])

    def difference(spins):
        block = two_body_coefficients[tuple(slice(spin, None, 2) for spin in spins)]
        if spins[0] == spins[3] and spins[1] == spins[2]:
            return block - spin_free_block
        return block

    largest = 0.0
    for s0, s1, s2, s3 in itertools.product(range(2), repeat=4):
        antisymmetric_block = 0.25 * (
            difference((s0, s1, s2, s3))
            - numpy.transpose(difference((s1, s0, s2, s3)), [1, 0, 2, 3])
            - numpy.transpose(difference((s0, s1, s3, s2)), [0, 1, 3, 2])
            + numpy.transpose(difference((s1, s0, s3, s2)), [1, 0, 3, 2])
        )
        largest = max(largest, float(numpy.amax(numpy.absolute(antisymmetric_block))))
    return largest


def low_rank_two_body_decomposition(
    two_body_coefficients, truncation_threshold=1e-8, final_rank=None, spin_basis=True
):
    r"""Convert two-body operator into sum of squared one-body operators.

    As in arXiv:1808.02625, this function decomposes
    $\sum_{pqrs} h_{pqrs} a^\dagger_p a^\dagger_q a_r a_s$ as
    $\sum_{l} \lambda_l (\sum_{pq} g_{lpq} a^\dagger_p a_q)^2$
    l is truncated to take max value L so that
    $\sum_{l=0}^{L-1} (\sum_{pq} |g_{lpq}|)^2 |\lambda_l| < x$

    Args:
        two_body_coefficients (ndarray): an N x N x N x N
            numpy array giving the $h_{pqrs}$ tensor.
            This tensor must be 8-fold symmetric (real integrals).
        truncation_threshold (optional Float): the value of x, above.
        final_rank (optional int): if provided, this specifies the value of
            L at which to truncate. This overrides truncation_threshold.
        spin_basis (bool): True if the two-body terms are passed in spin
            orbital basis.  False if already in spatial orbital basis.

    Returns:
        eigenvalues (ndarray of floats): length L array
            giving the $\lambda_l$.
        one_body_squares (ndarray of floats): L x N x N array of floats
            corresponding to the value of $g_{pql}$.
        one_body_correction (ndarray): One-body correction terms that result
            from reordering to chemist ordering, in spin-orbital basis.
        truncation_value (float): after truncation, this is the value
            $\sum_{l=0}^{L-1} (\sum_{pq} |g_{lpq}|)^2 |\lambda_l| < x$

    Raises:
        ValueError: The two-body tensor failed symmetry or reality checks
            required for the low-rank decomposition. When spin_basis=True,
            the tensor must be spin-symmetric (see
            get_chemist_two_body_coefficients()). When spin_basis=False,
            the chemist-ordered tensor must be real and symmetric.
    """
    # Initialize N^2 by N^2 interaction array.
    one_body_correction, chemist_two_body_coefficients = get_chemist_two_body_coefficients(
        two_body_coefficients, spin_basis
    )
    n_orbitals = chemist_two_body_coefficients.shape[0]
    full_rank = n_orbitals**2
    interaction_array = numpy.reshape(chemist_two_body_coefficients, (full_rank, full_rank))

    # Make sure interaction array is symmetric and real.
    asymmetry = numpy.amax(numpy.absolute(interaction_array - interaction_array.transpose()))
    imaginary_norm = numpy.amax(numpy.absolute(interaction_array.imag))
    if asymmetry > EQ_TOLERANCE or imaginary_norm > EQ_TOLERANCE:
        raise ValueError(
            'The two-body coefficient tensor failed the symmetry or reality '
            'checks required by the low-rank decomposition. If spin_basis=True, '
            'ensure the Hamiltonian is spin-symmetric. If spin_basis=False, '
            'ensure the chemist-ordered two-body tensor is real and symmetric.'
        )

    # Decompose with exact diagonalization.
    eigenvalues, eigenvectors = numpy.linalg.eigh(interaction_array)

    # Get one-body squares and compute weights.
    term_weights = numpy.zeros(full_rank)
    one_body_squares = numpy.zeros((full_rank, 2 * n_orbitals, 2 * n_orbitals), complex)

    # Reshape and add spin back in.
    for l in range(full_rank):
        one_body_squares[l] = numpy.kron(
            numpy.reshape(eigenvectors[:, l], (n_orbitals, n_orbitals)), numpy.eye(2)
        )
        term_weights[l] = abs(eigenvalues[l]) * numpy.sum(numpy.absolute(one_body_squares[l])) ** 2

    # Sort by weight.
    indices = numpy.argsort(term_weights)[::-1]
    eigenvalues = eigenvalues[indices]
    term_weights = term_weights[indices]
    one_body_squares = one_body_squares[indices]

    # Determine upper-bound on truncation errors that would occur.
    cumulative_error_sum = numpy.cumsum(term_weights)
    truncation_errors = cumulative_error_sum[-1] - cumulative_error_sum

    # Optionally truncate rank and return.
    if final_rank is None:
        max_rank = 1 + numpy.argmax(truncation_errors <= truncation_threshold)
    else:
        max_rank = final_rank
    truncation_value = truncation_errors[max_rank - 1]
    return (
        eigenvalues[:max_rank],
        one_body_squares[:max_rank],
        one_body_correction,
        truncation_value,
    )


def prepare_one_body_squared_evolution(one_body_matrix, spin_basis=True):
    r"""Get Givens angles and DiagonalHamiltonian to simulate squared one-body.

    The goal here will be to prepare to simulate evolution under
    $(\sum_{pq} h_{pq} a^\dagger_p a_q)^2$ by decomposing as
    $R e^{-i \sum_{pq} V_{pq} n_p n_q} R^\dagger$ where
    $R$ is a basis transformation matrix.

    TODO: Add option for truncation based on one-body eigenvalues.

    Args:
        one_body_matrix (ndarray of floats): an N by N array storing the
            coefficients of a one-body operator to be squared. For instance,
            in the above the elements of this matrix are $h_{pq}$.
        spin_basis (bool): Whether the matrix is passed in the
            spin orbital basis.

    Returns:
        density_density_matrix(ndarray of floats) an N by N array storing
            the diagonal two-body coefficients $V_{pq}$ above.
        basis_transformation_matrix (ndarray of floats) an N by N array
            storing the values of the basis transformation.

    Raises:
        ValueError: one_body_matrix is not Hermitian.
    """
    # If the specification was in spin-orbitals, chop back down to spatial orbs
    # assuming a spin-symmetric interaction
    if spin_basis:
        n_modes = one_body_matrix.shape[0]
        alpha_indices = list(range(0, n_modes, 2))
        one_body_matrix = one_body_matrix[numpy.ix_(alpha_indices, alpha_indices)]

    # Diagonalize the one-body matrix.
    if utils.is_hermitian(one_body_matrix):
        eigenvalues, eigenvectors = numpy.linalg.eigh(one_body_matrix)
    else:
        raise ValueError('one_body_matrix is not Hermitian.')
    basis_transformation_matrix = numpy.conjugate(eigenvectors.transpose())

    # If the specification was in spin-orbitals, expand back
    if spin_basis:
        basis_transformation_matrix = numpy.kron(basis_transformation_matrix, numpy.eye(2))
        eigenvalues = numpy.kron(eigenvalues, numpy.ones(2))

    # Obtain the diagonal two-body matrix.
    density_density_matrix = numpy.outer(eigenvalues, eigenvalues)

    # Return.
    return density_density_matrix, basis_transformation_matrix
