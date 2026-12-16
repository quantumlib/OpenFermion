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
"""Jordan-Wigner transform on fermionic operators."""

import itertools

import numpy

from openfermion.ops.operators import FermionOperator, MajoranaOperator, QubitOperator
from openfermion.ops.representations import DiagonalCoulombHamiltonian, InteractionOperator
from openfermion.utils.operator_utils import count_qubits


def jordan_wigner(operator):
    r"""Apply the Jordan-Wigner transform to a FermionOperator,
    InteractionOperator, or DiagonalCoulombHamiltonian to convert
    to a QubitOperator.

    Operators are mapped as follows:

    $$
        a_j^\dagger -> Z_0 .. Z_{j-1} (X_j - iY_j) / 2
        a_j -> Z_0 .. Z_{j-1} (X_j + iY_j) / 2
    $$

    Returns:
        transformed_operator: An instance of the QubitOperator class.

    Warning:
        The runtime of this method is exponential in the maximum locality
        of the original FermionOperator.

    Raises:
        TypeError: Operator must be a FermionOperator,
            DiagonalCoulombHamiltonian, or InteractionOperator.
    """
    if isinstance(operator, FermionOperator):
        return _jordan_wigner_fermion_operator(operator)
    if isinstance(operator, MajoranaOperator):
        return _jordan_wigner_majorana_operator(operator)
    if isinstance(operator, DiagonalCoulombHamiltonian):
        return _jordan_wigner_diagonal_coulomb_hamiltonian(operator)
    if isinstance(operator, InteractionOperator):
        return _jordan_wigner_interaction_op(operator)
    raise TypeError(
        "Operator must be a FermionOperator, "
        "MajoranaOperator, "
        "DiagonalCoulombHamiltonian, or "
        "InteractionOperator."
    )


_M_TO_PAULI_PHASE = (1, -1j, -1, 1j)


def _xz_to_pauli_tuple(x_mask, z_mask):
    """Convert symplectic bitmasks (x_mask, z_mask) to a sorted Pauli tuple."""
    both = x_mask | z_mask
    factors = []
    while both:
        lsb = both & -both
        idx = lsb.bit_length() - 1
        if x_mask & lsb:
            factors.append((idx, 'Y' if (z_mask & lsb) else 'X'))
        else:
            factors.append((idx, 'Z'))
        both ^= lsb
    return tuple(factors)


def _jordan_wigner_fermion_operator(operator):
    # Work in the M(x, z) = X^x Z^z basis where M(x1, z1) * M(x2, z2) =
    # (-1)^popcount(z1 & x2) * M(x1 ^ x2, z1 ^ z2).
    # In this basis, a_j^dag = 0.5 * (M(1<<j, z_lt) + M(1<<j, z_le))
    # and a_j = 0.5 * (M(1<<j, z_lt) - M(1<<j, z_le)), since Y_j = i X_j Z_j.
    # Because every ladder factor contributes a single x bit (1<<j), all 2^m
    # products from one term share the same x_mask = XOR_k (1<<j_k).
    op_terms = operator.terms
    if not op_terms:
        return QubitOperator()

    max_q = -1
    for term in op_terms:
        for j, _ in term:
            if j > max_q:
                max_q = j
    shift = max_q + 1
    z_mask_all = (1 << shift) - 1

    # Precompute bitmasks for each mode 0..max_q
    x_bits = [1 << j for j in range(shift)]
    z_lts = [(1 << j) - 1 for j in range(shift)]
    z_les = [(1 << (j + 1)) - 1 for j in range(shift)]

    result_xz = {}
    res_get = result_xz.get

    for term, coeff in op_terms.items():
        n = len(term)
        if n == 0:
            result_xz[0] = res_get(0, 0) + coeff
            continue

        if n == 2:
            (j0, a0), (j1, a1) = term
            if j0 == j1:
                if a0 == a1:
                    continue
                c_half = 0.5 * coeff
                result_xz[0] = res_get(0, 0) + c_half
                k = x_bits[j0]
                result_xz[k] = res_get(k, 0) + (-c_half if a0 else c_half)
                continue
            x0 = x_bits[j0]
            x1 = x_bits[j1]
            xs = (x0 ^ x1) << shift
            z0a = z_lts[j0]
            z0b = z_les[j0]
            z1a = z_lts[j1]
            z1b = z_les[j1]
            c0 = 0.25 * coeff
            c0b = c0 if a0 else -c0

            # Branch from z0a
            ca = -c0 if (z0a & x1) else c0
            k = xs | (z0a ^ z1a)
            result_xz[k] = res_get(k, 0) + ca
            k = xs | (z0a ^ z1b)
            result_xz[k] = res_get(k, 0) + (ca if a1 else -ca)

            # Branch from z0b
            cb = -c0b if (z0b & x1) else c0b
            k = xs | (z0b ^ z1a)
            result_xz[k] = res_get(k, 0) + cb
            k = xs | (z0b ^ z1b)
            result_xz[k] = res_get(k, 0) + (cb if a1 else -cb)
            continue

        if n == 4:
            (j0, a0), (j1, a1), (j2, a2), (j3, a3) = term
            if (j0 == j1 and a0 == a1) or (j1 == j2 and a1 == a2) or (j2 == j3 and a2 == a3):
                continue
            if j0 != j1 and j0 != j2 and j0 != j3 and j1 != j2 and j1 != j3 and j2 != j3:
                x0 = x_bits[j0]
                x1 = x_bits[j1]
                x2 = x_bits[j2]
                x3 = x_bits[j3]
                xs = (x0 ^ x1 ^ x2 ^ x3) << shift
                z0a = z_lts[j0]
                z0b = z_les[j0]
                z1a = z_lts[j1]
                z1b = z_les[j1]
                z2a = z_lts[j2]
                z2b = z_les[j2]
                z3a = z_lts[j3]
                z3b = z_les[j3]
                c0 = 0.0625 * coeff
                c0b = c0 if a0 else -c0

                ca = -c0 if (z0a & x1) else c0
                cb = -c0b if (z0b & x1) else c0b

                # 4 states after first 2 factors
                s_z0 = z0a ^ z1a
                s_c0 = ca
                s_z1 = z0a ^ z1b
                s_c1 = ca if a1 else -ca
                s_z2 = z0b ^ z1a
                s_c2 = cb
                s_z3 = z0b ^ z1b
                s_c3 = cb if a1 else -cb

                for sz, sc in ((s_z0, s_c0), (s_z1, s_c1), (s_z2, s_c2), (s_z3, s_c3)):
                    c2 = -sc if (sz & x2) else sc
                    z2_0 = sz ^ z2a
                    z2_1 = sz ^ z2b
                    c2_1 = c2 if a2 else -c2

                    c3 = -c2 if (z2_0 & x3) else c2
                    k = xs | (z2_0 ^ z3a)
                    result_xz[k] = res_get(k, 0) + c3
                    k = xs | (z2_0 ^ z3b)
                    result_xz[k] = res_get(k, 0) + (c3 if a3 else -c3)

                    c3b = -c2_1 if (z2_1 & x3) else c2_1
                    k = xs | (z2_1 ^ z3a)
                    result_xz[k] = res_get(k, 0) + c3b
                    k = xs | (z2_1 ^ z3b)
                    result_xz[k] = res_get(k, 0) + (c3b if a3 else -c3b)
                continue

        # General length n (and n == 4 with repeated mode indices):
        # collapse duplicate z masks per term before adding into result_xz so
        # canceling branches do not introduce floating-point drift.
        x_total = 0
        for j, _ in term:
            x_total ^= x_bits[j]
        xs = x_total << shift

        acc = {0: coeff * (0.5**n)}
        for j, action in term:
            xj = x_bits[j]
            z_lt = z_lts[j]
            z_le = z_les[j]
            nxt = {}
            nxt_get = nxt.get
            for z1, c1 in acc.items():
                ce = -c1 if (z1 & xj) else c1
                z_a = z1 ^ z_lt
                nxt[z_a] = nxt_get(z_a, 0) + ce
                z_b = z1 ^ z_le
                nxt[z_b] = nxt_get(z_b, 0) + (ce if action else -ce)
            acc = {z: c for z, c in nxt.items() if c}
            if not acc:
                break

        for z, c in acc.items():
            k = xs | z
            result_xz[k] = res_get(k, 0) + c

    issmall = QubitOperator._issmall
    terms = {}
    for k, c in result_xz.items():
        if issmall(c):
            continue
        x = k >> shift
        z = k & z_mask_all
        phase = _M_TO_PAULI_PHASE[(x & z).bit_count() & 3]
        terms[_xz_to_pauli_tuple(x, z)] = c * phase

    transformed_operator = QubitOperator()
    transformed_operator.terms = terms
    return transformed_operator


_POW_I = (1, 1j, -1, -1j)


def _jordan_wigner_majorana_operator(operator):
    # Each Majorana operator is a single Pauli string in M(x, z) = X^x Z^z:
    #   gamma_{2q}   = M(1<<q, (1<<q)-1)
    #   gamma_{2q+1} = i * M(1<<q, (1<<(q+1))-1)
    op_terms = operator.terms
    if not op_terms:
        return QubitOperator()

    result_xz = {}
    res_get = result_xz.get
    for term, coeff in op_terms.items():
        x = 0
        z = 0
        # Phase exponent of i (mod 4)
        phase_exp = 0
        for majorana_index in term:
            q = majorana_index >> 1
            b = majorana_index & 1
            xq = 1 << q
            if z & xq:
                phase_exp += 2
            x ^= xq
            if b:
                z ^= (xq << 1) - 1
                phase_exp += 1
            else:
                z ^= xq - 1
        c = coeff * _POW_I[phase_exp & 3]
        k = (x, z)
        result_xz[k] = res_get(k, 0) + c

    issmall = QubitOperator._issmall
    terms = {}
    for (x, z), c in result_xz.items():
        if issmall(c):
            continue
        phase = _M_TO_PAULI_PHASE[(x & z).bit_count() & 3]
        terms[_xz_to_pauli_tuple(x, z)] = c * phase

    transformed_operator = QubitOperator()
    transformed_operator.terms = terms
    return transformed_operator


def _jordan_wigner_diagonal_coulomb_hamiltonian(operator):
    n_qubits = count_qubits(operator)
    one_body = operator.one_body
    two_body = operator.two_body
    terms = {}
    const_term = operator.constant
    z_coeffs = [0.0] * n_qubits

    # Transform diagonal one-body terms
    for p in range(n_qubits):
        half_coeff = 0.5 * (one_body[p, p] + two_body[p, p])
        z_coeffs[p] -= half_coeff
        const_term += half_coeff

    # Transform other one-body terms and two-body terms
    z_factors = [(i, 'Z') for i in range(n_qubits)]
    issmall = QubitOperator._issmall
    for p in range(n_qubits):
        px = ((p, 'X'),)
        py = ((p, 'Y'),)
        for q in range(p + 1, n_qubits):
            # One-body
            ob = one_body[p, q]
            real_part = 0.5 * numpy.real(ob)
            imag_part = 0.5 * numpy.imag(ob)
            if not (issmall(real_part) and issmall(imag_part)):
                parity_string = tuple(z_factors[p + 1 : q])
                qx = ((q, 'X'),)
                qy = ((q, 'Y'),)
                if not issmall(real_part):
                    terms[px + parity_string + qx] = real_part
                    terms[py + parity_string + qy] = real_part
                if not issmall(imag_part):
                    terms[py + parity_string + qx] = imag_part
                    terms[px + parity_string + qy] = -imag_part

            # Two-body
            half_tb = 0.5 * two_body[p, q]
            if not issmall(half_tb):
                terms[((p, 'Z'), (q, 'Z'))] = half_tb
                z_coeffs[p] -= half_tb
                z_coeffs[q] -= half_tb
                const_term += half_tb

    if not issmall(const_term):
        terms[()] = const_term
    for p, c in enumerate(z_coeffs):
        if not issmall(c):
            terms[((p, 'Z'),)] = c

    qubit_operator = QubitOperator()
    qubit_operator.terms = terms
    return qubit_operator


def _add_term(terms, key, coefficient):
    """Add a single Pauli term into a dict, dropping it if it becomes negligible.

    This mirrors QubitOperator.__iadd__ and __isub__ for one term, so that
    accumulating Pauli strings into a dict matches building and summing
    single-term QubitOperators.

    Args:
        terms: The dict of Pauli string to coefficient to update in place.
        key: The Pauli string to add to, as a sorted tuple of (index, action)
            pairs.
        coefficient: The value to add to the coefficient stored under key.
    """
    value = terms.get(key, 0) + coefficient
    if QubitOperator._issmall(value):
        terms.pop(key, None)
    else:
        terms[key] = value


def _merge_terms(terms, contribution):
    """Add every Pauli term of a contribution dict into an accumulator dict.

    Args:
        terms: The dict of Pauli string to coefficient to update in place.
        contribution: The dict of Pauli string to coefficient to add into terms.
    """
    for key, value in contribution.items():
        _add_term(terms, key, value)


def _toggle_z(operators, index):
    """Multiply a contiguous Pauli string by a Z on the given qubit.

    The caller passes a string whose factors cover a contiguous run of qubits in
    increasing order. If index falls outside that run the Z is prepended or
    appended, and if it falls inside, the factor there is a parity Z which the
    new Z cancels; Z squared is the identity and introduces no phase.

    Args:
        operators: The Pauli string, as a tuple of (index, action) pairs whose
            indices are consecutive and increasing.
        index: The qubit to multiply a Z onto.

    Returns:
        The resulting Pauli string, as a sorted tuple of (index, action) pairs.
    """
    if index < operators[0][0]:
        return ((index, 'Z'),) + operators
    if index > operators[-1][0]:
        return operators + ((index, 'Z'),)
    position = index - operators[0][0]
    return operators[:position] + operators[position + 1 :]


def _jordan_wigner_interaction_op(iop, n_qubits=None):
    """Output InteractionOperator as QubitOperator class under JW transform.

    One could accomplish this very easily by first mapping to fermions and
    then mapping to qubits. We skip the middle step for the sake of speed.

    This only works for real InteractionOperators (no complex numbers).

    Returns:
        qubit_operator: An instance of the QubitOperator class.
    """
    if n_qubits is None:
        n_qubits = count_qubits(iop)
    if n_qubits < count_qubits(iop):
        raise ValueError('Invalid number of qubits specified.')

    # Accumulate Pauli terms in a dict and build one QubitOperator at the end.
    terms = {(): iop.constant}
    one_body = iop.one_body_tensor
    two_body = iop.two_body_tensor
    issmall = QubitOperator._issmall

    # Transform diagonal one-body terms
    for p in range(n_qubits):
        coefficient = one_body[p, p]
        if not issmall(coefficient):
            _merge_terms(terms, _one_body_terms(p, p, coefficient))

    # Transform other one-body terms and "diagonal" two-body terms
    for p, q in itertools.combinations(range(n_qubits), 2):
        # One-body
        coefficient = 0.5 * (one_body[p, q] + one_body[q, p].conjugate())
        if not issmall(coefficient):
            _merge_terms(terms, _one_body_terms(p, q, coefficient))

        # Two-body
        coefficient = (
            two_body[p, q, p, q]
            - two_body[p, q, q, p]
            - two_body[q, p, p, q]
            + two_body[q, p, q, p]
        )
        if not issmall(coefficient):
            _merge_terms(terms, _two_body_terms(p, q, p, q, coefficient))

    # Transform the rest of the two-body terms
    for (p, q), (r, s) in itertools.combinations(itertools.combinations(range(n_qubits), 2), 2):
        coefficient = 0.5 * (
            two_body[p, q, r, s]
            + two_body[s, r, q, p].conjugate()
            - two_body[p, q, s, r]
            - two_body[r, s, q, p].conjugate()
            - two_body[q, p, r, s]
            - two_body[s, r, p, q].conjugate()
            + two_body[q, p, s, r]
            + two_body[r, s, p, q].conjugate()
        )
        if not issmall(coefficient):
            _merge_terms(terms, _two_body_terms(p, q, r, s, coefficient))

    qubit_operator = QubitOperator()
    qubit_operator.terms = terms
    return qubit_operator


def jordan_wigner_one_body(p, q, coefficient=1.0):
    r"""Map the term a^\dagger_p a_q + h.c. to QubitOperator.

    Note that the diagonal terms are divided by a factor of 2
    because they are equal to their own Hermitian conjugate.
    """
    qubit_operator = QubitOperator()
    qubit_operator.terms = _one_body_terms(p, q, coefficient)
    return qubit_operator


def _one_body_terms(p, q, coefficient):
    r"""Terms of $a^\dagger_p a_q + \text{h.c.}$ under Jordan-Wigner, as a dict.

    Args:
        p: The index of the raising operator.
        q: The index of the lowering operator.
        coefficient: The coefficient of the fermionic term.

    Returns:
        A dict mapping each Pauli string to its coefficient, leaving out the
        strings whose coefficient is negligible.
    """
    # No string below takes more than half the coefficient, so a negligible
    # coefficient leaves nothing behind.
    if QubitOperator._issmall(coefficient):
        return {}

    terms = {}
    # Handle off-diagonal terms.
    if p != q:
        if p > q:
            p, q = q, p
            coefficient = coefficient.conjugate()
        parity_string = tuple((z, 'Z') for z in range(p + 1, q))
        for c, (op_a, op_b) in [
            (coefficient.real, 'XX'),
            (coefficient.real, 'YY'),
            (coefficient.imag, 'YX'),
            (-coefficient.imag, 'XY'),
        ]:
            operators = ((p, op_a),) + parity_string + ((q, op_b),)
            _add_term(terms, operators, 0.5 * c)

    # Handle diagonal terms.
    else:
        _add_term(terms, (), 0.5 * coefficient)
        _add_term(terms, ((p, 'Z'),), -0.5 * coefficient)

    return terms


def jordan_wigner_two_body(p, q, r, s, coefficient=1.0):
    r"""Map the term a^\dagger_p a^\dagger_q a_r a_s + h.c. to QubitOperator.

    Note that the diagonal terms are divided by a factor of two
    because they are equal to their own Hermitian conjugate.
    """
    qubit_operator = QubitOperator()
    qubit_operator.terms = _two_body_terms(p, q, r, s, coefficient)
    return qubit_operator


def _two_body_terms(p, q, r, s, coefficient):
    r"""Terms of $a^\dagger_p a^\dagger_q a_r a_s + \text{h.c.}$ under JW, as a dict.

    Args:
        p: The index of the first raising operator.
        q: The index of the second raising operator.
        r: The index of the first lowering operator.
        s: The index of the second lowering operator.
        coefficient: The coefficient of the fermionic term.

    Returns:
        A dict mapping each Pauli string to its coefficient, leaving out the
        strings whose coefficient is negligible.
    """
    # No string below takes more than a quarter of the coefficient, so a
    # negligible coefficient leaves nothing behind.
    if QubitOperator._issmall(coefficient):
        return {}

    terms = {}

    # Return zero terms.
    if (p == q) or (r == s):
        return terms

    # Handle case of four unique indices.
    elif len(set([p, q, r, s])) == 4:
        if (p > q) ^ (r > s):
            coefficient *= -1
        # Loop through different operators which act on each tensor factor.
        for ops in itertools.product('XY', repeat=4):
            # Get coefficients.
            if ops.count('X') % 2:
                coeff = 0.125 * coefficient.imag
                if ''.join(ops) in ['XYXX', 'YXXX', 'YYXY', 'YYYX']:
                    coeff *= -1
            else:
                coeff = 0.125 * coefficient.real
                if ''.join(ops) not in ['XXYY', 'YYXX']:
                    coeff *= -1
            if not coeff:
                continue

            # Sort operators.
            [(a, operator_a), (b, operator_b), (c, operator_c), (d, operator_d)] = sorted(
                zip([p, q, r, s], ops)
            )

            # Compute operator strings.
            operators = ((a, operator_a),)
            operators += tuple((z, 'Z') for z in range(a + 1, b))
            operators += ((b, operator_b),)
            operators += ((c, operator_c),)
            operators += tuple((z, 'Z') for z in range(c + 1, d))
            operators += ((d, operator_d),)

            # Add term.
            _add_term(terms, operators, coeff)

    # Handle case of three unique indices.
    elif len(set([p, q, r, s])) == 3:
        # Identify equal tensor factors.
        if p == r:
            if q > s:
                a, b = s, q
                coefficient = -coefficient.conjugate()
            else:
                a, b = q, s
                coefficient = -coefficient
            z_index = p
        elif p == s:
            if q > r:
                a, b = r, q
                coefficient = coefficient.conjugate()
            else:
                a, b = q, r
            z_index = p
        elif q == r:
            if p > s:
                a, b = s, p
                coefficient = coefficient.conjugate()
            else:
                a, b = p, s
            z_index = q
        elif q == s:
            if p > r:
                a, b = r, p
                coefficient = -coefficient.conjugate()
            else:
                a, b = p, r
                coefficient = -coefficient
            z_index = q

        # Get operators. The hopping term appears twice: once as is, and once
        # multiplied by a Z on the shared qubit z_index.
        parity_string = tuple((z, 'Z') for z in range(a + 1, b))
        for c, (op_a, op_b) in [
            (coefficient.real, 'XX'),
            (coefficient.real, 'YY'),
            (coefficient.imag, 'YX'),
            (-coefficient.imag, 'XY'),
        ]:
            operators = ((a, op_a),) + parity_string + ((b, op_b),)
            if not c:
                continue

            # Add term.
            _add_term(terms, _toggle_z(operators, z_index), -c / 4)
            _add_term(terms, operators, c / 4)

    # Handle case of two unique indices.
    elif len(set([p, q, r, s])) == 2:
        # Get coefficient.
        if p == s:
            coeff = -0.25 * coefficient
        else:
            coeff = 0.25 * coefficient

        # Add terms.
        _add_term(terms, (), -coeff)
        _add_term(terms, ((p, 'Z'),), coeff)
        _add_term(terms, ((q, 'Z'),), coeff)
        _add_term(terms, ((min(q, p), 'Z'), (max(q, p), 'Z')), -coeff)

    return terms
