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

import itertools
import os
import unittest
import numpy

from openfermion.config import DATA_DIRECTORY
from openfermion.chem import MolecularData
from openfermion.hamiltonians import fermi_hubbard
from openfermion.ops.operators import FermionOperator
from openfermion.ops.representations import InteractionOperator
from openfermion.transforms.opconversions import get_fermion_operator, normal_ordered
from openfermion.transforms.repconversions import get_interaction_operator
from openfermion.linalg import eigenspectrum, jordan_wigner_sparse
from openfermion.utils.operator_utils import is_hermitian
from openfermion.testing.testing_utils import random_interaction_operator
from openfermion.circuits.low_rank import (
    get_chemist_two_body_coefficients,
    low_rank_two_body_decomposition,
    prepare_one_body_squared_evolution,
)


class ChemistTwoBodyTest(unittest.TestCase):
    def test_operator_consistency_w_spin(self):
        # Initialize a random InteractionOperator and FermionOperator.
        n_orbitals = 3
        n_qubits = 2 * n_orbitals
        random_interaction = random_interaction_operator(
            n_orbitals, expand_spin=True, real=False, seed=8
        )
        random_fermion = get_fermion_operator(random_interaction)

        # Convert to chemist ordered tensor.
        one_body_correction, chemist_tensor = get_chemist_two_body_coefficients(
            random_interaction.two_body_tensor, spin_basis=True
        )

        # Convert output to FermionOperator.
        output_operator = FermionOperator((), random_interaction.constant)

        # Convert one-body.
        one_body_coefficients = random_interaction.one_body_tensor + one_body_correction
        for p, q in itertools.product(range(n_qubits), repeat=2):
            term = ((p, 1), (q, 0))
            coefficient = one_body_coefficients[p, q]
            output_operator += FermionOperator(term, coefficient)

        # Convert two-body.
        for p, q, r, s in itertools.product(range(n_orbitals), repeat=4):
            coefficient = chemist_tensor[p, q, r, s]

            # Mixed spin.
            term = ((2 * p, 1), (2 * q, 0), (2 * r + 1, 1), (2 * s + 1, 0))
            output_operator += FermionOperator(term, coefficient)

            term = ((2 * p + 1, 1), (2 * q + 1, 0), (2 * r, 1), (2 * s, 0))
            output_operator += FermionOperator(term, coefficient)

            # Same spin.
            term = ((2 * p, 1), (2 * q, 0), (2 * r, 1), (2 * s, 0))
            output_operator += FermionOperator(term, coefficient)

            term = ((2 * p + 1, 1), (2 * q + 1, 0), (2 * r + 1, 1), (2 * s + 1, 0))
            output_operator += FermionOperator(term, coefficient)

        # Check that difference is small.
        difference = normal_ordered(random_fermion - output_operator)
        self.assertAlmostEqual(0.0, difference.induced_norm())


class LowRankTest(unittest.TestCase):
    def test_random_operator_consistency(self):
        # Initialize a random InteractionOperator and FermionOperator.
        n_orbitals = 3
        n_qubits = 2 * n_orbitals
        random_interaction = random_interaction_operator(
            n_orbitals, expand_spin=True, real=True, seed=8
        )
        random_fermion = get_fermion_operator(random_interaction)

        # Decompose.
        eigenvalues, one_body_squares, one_body_correction, error = low_rank_two_body_decomposition(
            random_interaction.two_body_tensor
        )
        self.assertFalse(error)

        # Build back operator constant and one-body components.
        decomposed_operator = FermionOperator((), random_interaction.constant)
        one_body_coefficients = random_interaction.one_body_tensor + one_body_correction
        for p, q in itertools.product(range(n_qubits), repeat=2):
            term = ((p, 1), (q, 0))
            coefficient = one_body_coefficients[p, q]
            decomposed_operator += FermionOperator(term, coefficient)

        # Build back two-body component.
        for l in range(n_orbitals**2):
            one_body_operator = FermionOperator()
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (q, 0))
                coefficient = one_body_squares[l, p, q]
                one_body_operator += FermionOperator(term, coefficient)
            decomposed_operator += eigenvalues[l] * (one_body_operator**2)

        # Test for consistency.
        difference = normal_ordered(decomposed_operator - random_fermion)
        self.assertAlmostEqual(0.0, difference.induced_norm())

    def test_molecular_operator_consistency(self):
        # Initialize H2 InteractionOperator.
        n_qubits = 4
        filename = os.path.join(DATA_DIRECTORY, 'H2_sto-3g_singlet_0.7414')
        molecule = MolecularData(filename=filename)
        molecule_interaction = molecule.get_molecular_hamiltonian()
        molecule_operator = get_fermion_operator(molecule_interaction)

        constant = molecule_interaction.constant
        one_body_coefficients = molecule_interaction.one_body_tensor
        two_body_coefficients = molecule_interaction.two_body_tensor

        # Perform decomposition.
        eigenvalues, one_body_squares, one_body_corrections, trunc_error = (
            low_rank_two_body_decomposition(two_body_coefficients)
        )
        self.assertAlmostEqual(trunc_error, 0.0)

        # Build back operator constant and one-body components.
        decomposed_operator = FermionOperator((), constant)
        for p, q in itertools.product(range(n_qubits), repeat=2):
            term = ((p, 1), (q, 0))
            coefficient = one_body_coefficients[p, q] + one_body_corrections[p, q]
            decomposed_operator += FermionOperator(term, coefficient)

        # Build back two-body component.
        for l in range(one_body_squares.shape[0]):
            one_body_operator = FermionOperator()
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (q, 0))
                coefficient = one_body_squares[l, p, q]
                if abs(eigenvalues[l]) > 1e-6:
                    self.assertTrue(is_hermitian(one_body_squares[l]))
                one_body_operator += FermionOperator(term, coefficient)
            decomposed_operator += eigenvalues[l] * (one_body_operator**2)

        # Test for consistency.
        difference = normal_ordered(decomposed_operator - molecule_operator)
        self.assertAlmostEqual(0.0, difference.induced_norm())

        # Decompose with slightly negative operator that must use eigen
        molecule = MolecularData(filename=filename)
        molecule.two_body_integrals[0, 0, 0, 0] -= 1

        eigenvalues, one_body_squares, one_body_corrections, trunc_error = (
            low_rank_two_body_decomposition(two_body_coefficients)
        )
        self.assertAlmostEqual(trunc_error, 0.0)

        # Check for property errors — imaginary tensor should raise ValueError.
        # Scale the tensor rather than adding a constant: adding the same
        # constant to every entry leaves the operator unchanged.
        with self.assertRaises(ValueError):
            eigenvalues, one_body_squares, _, trunc_error = low_rank_two_body_decomposition(
                two_body_coefficients * (1 + 0.01j), truncation_threshold=1.0, final_rank=1
            )

    def test_rank_reduction(self):
        # Initialize H2 InteractionOperator.
        n_qubits = 4
        n_orbitals = 2
        filename = os.path.join(DATA_DIRECTORY, 'H2_sto-3g_singlet_0.7414')
        molecule = MolecularData(filename=filename)
        molecule_interaction = molecule.get_molecular_hamiltonian()
        fermion_operator = get_fermion_operator(molecule_interaction)

        constant = molecule_interaction.constant
        two_body_coefficients = molecule_interaction.two_body_tensor

        # Rank reduce with threshold.
        errors = []
        for truncation_threshold in [1.0, 0.1, 0.01, 0.001]:
            # Decompose with threshold.
            test_eigenvalues, one_body_squares, one_body_correction, trunc_error = (
                low_rank_two_body_decomposition(
                    two_body_coefficients, truncation_threshold=truncation_threshold
                )
            )

            # Make sure error is below truncation specification.
            self.assertTrue(trunc_error > 0.0)
            self.assertTrue(trunc_error < truncation_threshold)
            self.assertTrue(len(test_eigenvalues) < n_orbitals**2)
            self.assertTrue(len(one_body_squares) == len(test_eigenvalues))

            # Build back operator constant and one-body components.
            decomposed_operator = FermionOperator((), constant)
            one_body_coefficients = molecule_interaction.one_body_tensor + one_body_correction
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (q, 0))
                coefficient = one_body_coefficients[p, q]
                decomposed_operator += FermionOperator(term, coefficient)

            # Build back two-body component.
            for l in range(len(test_eigenvalues)):
                one_body_operator = FermionOperator()
                for p, q in itertools.product(range(n_qubits), repeat=2):
                    term = ((p, 1), (q, 0))
                    coefficient = one_body_squares[l, p, q]
                    one_body_operator += FermionOperator(term, coefficient)
                decomposed_operator += test_eigenvalues[l] * one_body_operator**2

            # Test for consistency.
            difference = normal_ordered(decomposed_operator - fermion_operator)
            errors += [difference.induced_norm()]
            self.assertTrue(errors[-1] <= trunc_error)
        self.assertTrue(errors[3] <= errors[2] <= errors[1] <= errors[0])

        # Rank reduce by imposing final rank.
        errors = []
        for final_rank in [1, 2, 3, 4]:
            # Decompose with threshold.
            test_eigenvalues, one_body_squares, one_body_correction, trunc_error = (
                low_rank_two_body_decomposition(two_body_coefficients, final_rank=final_rank)
            )

            # Make sure error is below truncation specification.
            self.assertTrue(len(test_eigenvalues) == final_rank)

            # Build back operator constant and one-body components.
            decomposed_operator = FermionOperator((), constant)
            one_body_coefficients = molecule_interaction.one_body_tensor + one_body_correction
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (q, 0))
                coefficient = one_body_coefficients[p, q]
                decomposed_operator += FermionOperator(term, coefficient)

            # Build back two-body component.
            for l in range(final_rank):
                one_body_operator = FermionOperator()
                for p, q in itertools.product(range(n_qubits), repeat=2):
                    term = ((p, 1), (q, 0))
                    coefficient = one_body_squares[l, p, q]
                    one_body_operator += FermionOperator(term, coefficient)
                decomposed_operator += test_eigenvalues[l] * one_body_operator**2

            # Test for consistency.
            difference = normal_ordered(decomposed_operator - fermion_operator)
            errors += [difference.induced_norm()]
        self.assertTrue(errors[3] <= errors[2] <= errors[1] <= errors[0])

    def test_one_body_square_decomposition(self):
        # Initialize H2 InteractionOperator.
        n_qubits = 4
        filename = os.path.join(DATA_DIRECTORY, 'H2_sto-3g_singlet_0.7414')
        molecule = MolecularData(filename=filename)
        molecule_interaction = molecule.get_molecular_hamiltonian()
        get_fermion_operator(molecule_interaction)

        two_body_coefficients = molecule_interaction.two_body_tensor

        # Decompose.
        eigenvalues, one_body_squares, _, _ = low_rank_two_body_decomposition(
            two_body_coefficients, truncation_threshold=0
        )
        rank = eigenvalues.size
        for l in range(rank):
            one_body_operator = FermionOperator()
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (q, 0))
                coefficient = one_body_squares[l, p, q]
                one_body_operator += FermionOperator(term, coefficient)
            one_body_squared = one_body_operator**2

            # Get the squared one-body operator via one-body decomposition.
            if abs(eigenvalues[l]) < 1e-6:
                with self.assertRaises(ValueError):
                    prepare_one_body_squared_evolution(one_body_squares[l])
                continue
            else:
                density_density_matrix, basis_transformation_matrix = (
                    prepare_one_body_squared_evolution(one_body_squares[l])
                )
            two_body_operator = FermionOperator()
            for p, q in itertools.product(range(n_qubits), repeat=2):
                term = ((p, 1), (p, 0), (q, 1), (q, 0))
                coefficient = density_density_matrix[p, q]
                two_body_operator += FermionOperator(term, coefficient)

            # Confirm that the rotations diagonalize the one-body squares.
            hopefully_diagonal = basis_transformation_matrix.dot(
                numpy.dot(
                    one_body_squares[l],
                    numpy.transpose(numpy.conjugate(basis_transformation_matrix)),
                )
            )
            diagonal = numpy.diag(hopefully_diagonal)
            difference = hopefully_diagonal - numpy.diag(diagonal)
            self.assertAlmostEqual(0.0, numpy.amax(numpy.absolute(difference)))
            density_density_alternative = numpy.outer(diagonal, diagonal)
            difference = density_density_alternative - density_density_matrix
            self.assertAlmostEqual(0.0, numpy.amax(numpy.absolute(difference)))

            # Test spectra.
            one_body_squared_spectrum = eigenspectrum(one_body_squared)
            two_body_spectrum = eigenspectrum(two_body_operator)
            difference = two_body_spectrum - one_body_squared_spectrum
            self.assertAlmostEqual(0.0, numpy.amax(numpy.absolute(difference)))

    def test_one_body_squared_nonhermitian_raises_error(self):
        one_body_matrix = numpy.array([[0, 1], [0, 0]])
        with self.assertRaises(ValueError):
            prepare_one_body_squared_evolution(one_body_matrix, spin_basis=False)


class SpinExchangeTest(unittest.TestCase):
    """Tests for spin-symmetry validation in the low-rank decomposition."""

    def _make_spin_exchange_tensor(self):
        """Return the two_body_tensor for H = a^dag_0 a^dag_3 a_1 a_2 + h.c."""
        from openfermion import get_interaction_operator

        h_sf = FermionOperator('0^ 3^ 1 2', 1.0) + FermionOperator('2^ 1^ 3 0', 1.0)
        return get_interaction_operator(h_sf, n_qubits=4).two_body_tensor

    def test_get_chemist_two_body_coefficients_raises_for_spin_exchange(self):
        """Non-spin-symmetric input raises ValueError with informative message."""
        two_body_tensor = self._make_spin_exchange_tensor()
        with self.assertRaises(ValueError) as ctx:
            get_chemist_two_body_coefficients(two_body_tensor, spin_basis=True)
        self.assertIn('spin-symmetric', str(ctx.exception))

    def test_low_rank_decomposition_raises_for_spin_exchange(self):
        """Non-spin-symmetric input raises ValueError with informative message."""
        two_body_tensor = self._make_spin_exchange_tensor()
        with self.assertRaises(ValueError) as ctx:
            low_rank_two_body_decomposition(two_body_tensor, spin_basis=True)
        self.assertIn('spin-symmetric', str(ctx.exception))

    def test_spin_symmetric_hamiltonian_succeeds(self):
        """Spin-symmetric Hamiltonians decompose without error."""
        filename = os.path.join(DATA_DIRECTORY, 'H2_sto-3g_singlet_0.7414')
        molecule = MolecularData(filename=filename)
        two_body_coefficients = molecule.get_molecular_hamiltonian().two_body_tensor
        _, _ = get_chemist_two_body_coefficients(two_body_coefficients, spin_basis=True)
        eigenvalues, _, _, _ = low_rank_two_body_decomposition(
            two_body_coefficients, spin_basis=True
        )
        self.assertGreater(len(eigenvalues), 0)


def _two_body_matrix(two_body_tensor):
    """Sparse matrix of sum_{pqrs} h_{pqrs} a^p a^q a_r a_s."""
    n_qubits = two_body_tensor.shape[0]
    operator = InteractionOperator(0.0, numpy.zeros((n_qubits, n_qubits)), two_body_tensor)
    return jordan_wigner_sparse(get_fermion_operator(operator), n_qubits)


def _one_body_matrix(one_body_tensor):
    """Sparse matrix of sum_{pq} t_{pq} a^p a_q."""
    n_qubits = one_body_tensor.shape[0]
    operator = InteractionOperator(0.0, one_body_tensor, numpy.zeros((n_qubits,) * 4))
    return jordan_wigner_sparse(get_fermion_operator(operator), n_qubits)


def _decomposition_error(two_body_tensor):
    """Largest matrix-element error of the untruncated low-rank decomposition."""
    eigenvalues, one_body_squares, one_body_correction, _ = low_rank_two_body_decomposition(
        two_body_tensor, truncation_threshold=0.0
    )
    rebuilt = _one_body_matrix(one_body_correction)
    for eigenvalue, one_body_square in zip(eigenvalues, one_body_squares):
        square = _one_body_matrix(one_body_square)
        rebuilt = rebuilt + eigenvalue * (square @ square)
    difference = rebuilt - _two_body_matrix(two_body_tensor)
    return numpy.max(numpy.abs(difference.toarray()))


def _random_spin_free_interaction(n_orbitals, seed):
    """Random real g_{pqrs} and the FermionOperator of its spin-free interaction.

    g satisfies g[p,q,r,s] == g[r,s,p,q] == g[q,p,s,r], so the operator
    sum_{pqrs} g_{pqrs} sum_{sigma tau} a^_{p sigma} a_{q sigma} a^_{r tau} a_{s tau}
    is Hermitian.
    """
    rng = numpy.random.default_rng(seed)
    g = rng.standard_normal((n_orbitals,) * 4)
    g = g + numpy.transpose(g, [2, 3, 0, 1])
    g = g + numpy.transpose(g, [1, 0, 3, 2])
    operator = FermionOperator()
    for p, q, r, s in itertools.product(range(n_orbitals), repeat=4):
        for sigma, tau in itertools.product(range(2), repeat=2):
            term = ((2 * p + sigma, 1), (2 * q + sigma, 0), (2 * r + tau, 1), (2 * s + tau, 0))
            operator += FermionOperator(term, g[p, q, r, s])
    return g, operator


class IndexOrderTest(unittest.TestCase):
    """Tests for issue #1478: the result must not depend on the index order."""

    def test_hubbard_interaction_is_kept(self):
        for (x_dimension, y_dimension), coulomb in itertools.product(
            [(2, 1), (3, 1), (2, 2)], [1.0, 4.0]
        ):
            with self.subTest(lattice=(x_dimension, y_dimension), coulomb=coulomb):
                hubbard = fermi_hubbard(x_dimension, y_dimension, 1.0, coulomb, periodic=False)
                two_body_tensor = get_interaction_operator(hubbard).two_body_tensor
                self.assertAlmostEqual(_decomposition_error(two_body_tensor), 0.0)

    def test_hubbard_eigenvalues(self):
        # The reproducer from issue #1478. Before the fix, the U term was
        # dropped and the only eigenvalue was 0.
        hubbard = fermi_hubbard(2, 1, tunneling=1.0, coulomb=4.0, periodic=False)
        two_body_tensor = get_interaction_operator(hubbard).two_body_tensor
        eigenvalues, _, _, _ = low_rank_two_body_decomposition(two_body_tensor)
        numpy.testing.assert_allclose(numpy.sort(eigenvalues), [2.0, 2.0])

    def test_random_spin_free_interactions(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                g, operator = _random_spin_free_interaction(n_orbitals=3, seed=seed)
                two_body_tensor = get_interaction_operator(normal_ordered(operator)).two_body_tensor
                _, chemist_tensor = get_chemist_two_body_coefficients(two_body_tensor)
                numpy.testing.assert_allclose(chemist_tensor, g, atol=1e-12)
                self.assertAlmostEqual(_decomposition_error(two_body_tensor), 0.0)

    def test_equivalent_tensors_give_the_same_result(self):
        filename = os.path.join(DATA_DIRECTORY, 'H2_sto-3g_singlet_0.7414')
        h = MolecularData(filename=filename).get_molecular_hamiltonian().two_body_tensor
        _, expected = get_chemist_two_body_coefficients(h)
        # Each of these tensors describes the same operator as h.
        equivalent_tensors = [
            numpy.transpose(h, [1, 0, 3, 2]),
            -numpy.transpose(h, [1, 0, 2, 3]),
            -numpy.transpose(h, [0, 1, 3, 2]),
            h + 0.5,
        ]
        for tensor in equivalent_tensors:
            _, chemist_tensor = get_chemist_two_body_coefficients(tensor)
            numpy.testing.assert_allclose(chemist_tensor, expected, atol=1e-12)

    def test_molecular_chemist_tensor_is_unchanged(self):
        # For molecular Hamiltonians the result must match the old behavior,
        # which read the alpha-alpha-beta-beta block directly.
        for name in ['H2_sto-3g_singlet_0.7414', 'H1-Li1_sto-3g_singlet_1.45']:
            with self.subTest(molecule=name):
                molecule = MolecularData(filename=os.path.join(DATA_DIRECTORY, name))
                h = molecule.get_molecular_hamiltonian().two_body_tensor
                old_chemist_tensor = numpy.transpose(h, [0, 3, 1, 2])[::2, ::2, 1::2, 1::2]
                _, chemist_tensor = get_chemist_two_body_coefficients(h)
                numpy.testing.assert_allclose(chemist_tensor, old_chemist_tensor, atol=1e-12)

    def test_terms_outside_the_opposite_spin_block_are_checked(self):
        # The spatial tensor is read from the opposite-spin block, so the check
        # must look at the whole tensor. Spin orbital 2p is alpha, 2p + 1 is beta.
        same_spin_only = FermionOperator('2^ 0^ 2 0')  # -n_{0 alpha} n_{1 alpha}
        spin_changing = FermionOperator('2^ 0^ 4 1') + FermionOperator('1^ 4^ 0 2')
        for operator in [same_spin_only, spin_changing]:
            with self.subTest(operator=str(operator)):
                two_body_tensor = get_interaction_operator(operator, n_qubits=6).two_body_tensor
                with self.assertRaisesRegex(ValueError, 'spin-symmetric'):
                    get_chemist_two_body_coefficients(two_body_tensor)

    def test_odd_number_of_spin_orbitals_raises(self):
        # Spin orbital 4 is the alpha orbital of spatial orbital 2, so this
        # tensor has 5 spin orbitals. The term on orbital 4 used to be ignored
        # without an error.
        operator = FermionOperator('4^ 1^ 4 1')
        two_body_tensor = get_interaction_operator(operator).two_body_tensor
        self.assertEqual(two_body_tensor.shape[0], 5)
        with self.assertRaisesRegex(ValueError, 'even number of spin orbitals'):
            get_chemist_two_body_coefficients(two_body_tensor)

    def test_heisenberg_exchange_is_supported(self):
        # S_0 . S_1 is spin-independent (SU(2) invariant), so it can be
        # decomposed, unlike the bare spin-flip term in SpinExchangeTest.
        def spin_operators(site):
            up, down = 2 * site, 2 * site + 1
            s_plus = FermionOperator(((up, 1), (down, 0)))
            s_minus = FermionOperator(((down, 1), (up, 0)))
            s_z = 0.5 * (
                FermionOperator(((up, 1), (up, 0))) - FermionOperator(((down, 1), (down, 0)))
            )
            return s_plus, s_minus, s_z

        plus_0, minus_0, z_0 = spin_operators(0)
        plus_1, minus_1, z_1 = spin_operators(1)
        heisenberg = 0.5 * (plus_0 * minus_1 + minus_0 * plus_1) + z_0 * z_1
        two_body_tensor = get_interaction_operator(normal_ordered(heisenberg)).two_body_tensor
        self.assertAlmostEqual(_decomposition_error(two_body_tensor), 0.0)

    def test_spatial_basis_result_does_not_depend_on_index_order(self):
        rng = numpy.random.default_rng(1478)
        n_orbitals = 3
        h = rng.standard_normal((n_orbitals,) * 4)
        # Give h the symmetries of real two-electron integrals.
        h = h + numpy.transpose(h, [1, 0, 3, 2])
        h = h + numpy.transpose(h, [3, 2, 1, 0])
        h = h + numpy.transpose(h, [2, 3, 0, 1])
        # Adding d and subtracting its particle-exchanged copy leaves the
        # operator unchanged.
        d = rng.standard_normal((n_orbitals,) * 4)
        equivalent = h + d - numpy.transpose(d, [1, 0, 3, 2])

        expected_correction, expected_chemist = get_chemist_two_body_coefficients(
            h, spin_basis=False
        )
        correction, chemist_tensor = get_chemist_two_body_coefficients(equivalent, spin_basis=False)
        numpy.testing.assert_allclose(chemist_tensor, expected_chemist, atol=1e-12)
        numpy.testing.assert_allclose(correction, expected_correction, atol=1e-12)
