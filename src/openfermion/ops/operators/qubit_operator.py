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
"""QubitOperator stores a sum of Pauli operators acting on qubits."""

from operator import itemgetter
import numpy

from openfermion.ops.operators.symbolic_operator import SymbolicOperator

# Define products of all Pauli operators for symbolic multiplication.
_PAULI_OPERATOR_PRODUCTS = {
    ('I', 'I'): (1.0, 'I'),
    ('I', 'X'): (1.0, 'X'),
    ('X', 'I'): (1.0, 'X'),
    ('I', 'Y'): (1.0, 'Y'),
    ('Y', 'I'): (1.0, 'Y'),
    ('I', 'Z'): (1.0, 'Z'),
    ('Z', 'I'): (1.0, 'Z'),
    ('X', 'X'): (1.0, 'I'),
    ('Y', 'Y'): (1.0, 'I'),
    ('Z', 'Z'): (1.0, 'I'),
    ('X', 'Y'): (1.0j, 'Z'),
    ('X', 'Z'): (-1.0j, 'Y'),
    ('Y', 'X'): (-1.0j, 'Z'),
    ('Y', 'Z'): (1.0j, 'X'),
    ('Z', 'X'): (1.0j, 'Y'),
    ('Z', 'Y'): (-1.0j, 'X'),
}


class QubitOperator(SymbolicOperator):
    """
    A sum of terms acting on qubits, e.g., 0.5 * 'X0 X5' + 0.3 * 'Z1 Z2'.

    A term is an operator acting on n qubits and can be represented as:

    coefficient * local_operator[0] x ... x local_operator[n-1]

    where x is the tensor product. A local operator is a Pauli operator
    ('I', 'X', 'Y', or 'Z') which acts on one qubit. In math notation a term
    is, for example, 0.5 * 'X0 X5', which means that a Pauli X operator acts
    on qubit 0 and 5, while the identity operator acts on all other qubits.

    A QubitOperator represents a sum of terms acting on qubits and overloads
    operations for easy manipulation of these objects by the user.

    Note for a QubitOperator to be a Hamiltonian which is a hermitian
    operator, the coefficients of all terms must be real.

    .. code-block:: python

        hamiltonian = 0.5 * QubitOperator('X0 X5') + 0.3 * QubitOperator('Z0')

    QubitOperator is a subclass of SymbolicOperator. Importantly, it has
    attributes set as follows::

        actions = ('X', 'Y', 'Z')
        action_strings = ('X', 'Y', 'Z')
        action_before_index = True
        different_indices_commute = True

    See the documentation of SymbolicOperator for more details.

    Example:
        .. code-block:: python

            ham = ((QubitOperator('X0 Y3', 0.5)
                    + 0.6 * QubitOperator('X0 Y3')))
            # Equivalently
            ham2 = QubitOperator('X0 Y3', 0.5)
            ham2 += 0.6 * QubitOperator('X0 Y3')

    Note:
        Adding QubitOperators is faster using += (as this
        is done by in-place addition). Specifying the coefficient
        during initialization is faster than multiplying a QubitOperator
        with a scalar.
    """

    @property
    def actions(self):
        """The allowed actions."""
        return ('X', 'Y', 'Z')

    @property
    def action_strings(self):
        """The string representations of the allowed actions."""
        return ('X', 'Y', 'Z')

    @property
    def action_before_index(self):
        """Whether action comes before index in string representations."""
        return True

    @property
    def different_indices_commute(self):
        """Whether factors acting on different indices commute."""
        return True

    def renormalize(self):
        """Fix the trace norm of an operator to 1"""
        norm = self.induced_norm(2)
        if numpy.isclose(norm, 0.0):
            raise ZeroDivisionError('Cannot renormalize empty or zero operator')
        else:
            self /= norm

    def __imul__(self, multiplier):
        """Fast in-place multiply for QubitOperator using two-pointer merge of sorted terms."""
        if type(multiplier) is not type(self):
            return super().__imul__(multiplier)

        products = _PAULI_OPERATOR_PRODUCTS
        result_terms = {}
        right_items = list(multiplier.terms.items())
        for left_term, left_coeff in self.terms.items():
            n_left = len(left_term)
            for right_term, right_coeff in right_items:
                coeff = left_coeff * right_coeff
                n_right = len(right_term)
                if not n_left:
                    new_term = right_term
                elif not n_right:
                    new_term = left_term
                else:
                    i = 0
                    j = 0
                    merged = []
                    append = merged.append
                    while i < n_left and j < n_right:
                        lf = left_term[i]
                        rf = right_term[j]
                        li = lf[0]
                        ri = rf[0]
                        if li < ri:
                            append(lf)
                            i += 1
                        elif ri < li:
                            append(rf)
                            j += 1
                        else:
                            la = lf[1]
                            ra = rf[1]
                            if la != ra:
                                c_prod, new_act = products[(la, ra)]
                                coeff *= c_prod
                                if new_act != 'I':
                                    append((li, new_act))
                            i += 1
                            j += 1
                    if i < n_left:
                        merged.extend(left_term[i:])
                    elif j < n_right:
                        merged.extend(right_term[j:])
                    new_term = tuple(merged)

                if new_term in result_terms:
                    result_terms[new_term] += coeff
                else:
                    result_terms[new_term] = coeff
        self.terms = result_terms
        return self

    def _simplify(self, term, coefficient=1.0):
        """Simplify a term using commutator and anti-commutator relations."""
        if not term:
            return coefficient, term

        term = sorted(term, key=itemgetter(0))
        products = _PAULI_OPERATOR_PRODUCTS

        new_term = []
        append = new_term.append
        left_index, left_action = term[0]
        for right_index, right_action in term[1:]:
            if left_index == right_index:
                if left_action == right_action:
                    left_action = 'I'
                elif left_action == 'I':
                    left_action = right_action
                else:
                    new_coefficient, left_action = products[(left_action, right_action)]
                    coefficient *= new_coefficient
            else:
                if left_action != 'I':
                    append((left_index, left_action))
                left_index, left_action = right_index, right_action

        if left_action != 'I':
            append((left_index, left_action))

        return coefficient, tuple(new_term)
