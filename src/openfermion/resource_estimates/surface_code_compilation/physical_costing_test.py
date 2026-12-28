# Copyright 2026 The OpenFermion Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import datetime
from typing import Any

import pytest

from openfermion.resource_estimates.surface_code_compilation import physical_costing
from openfermion.resource_estimates.surface_code_compilation.physical_costing import (
    AlgorithmParameters,
    CostEstimate,
    MagicStateFactory,
    _spacetime_volume_microseconds,
    cost_estimator,
)


@pytest.mark.parametrize(
    ("num_logical_qubits", "num_toffoli", "physical_error_rate", "qubits", "duration"),
    [
        # Regular input regression.
        (
            2000,
            10**11,
            1e-3,
            8124000,
            datetime.timedelta(days=41, hours=22, minutes=56, seconds=40),
        ),
        # Original Issue #1499 reproducer.
        (
            2000,
            2 * 10**11,
            1e-3,
            8124000,
            datetime.timedelta(days=83, hours=21, minutes=53, seconds=20),
        ),
        # Optimal solution whose spacetime product itself exceeds timedelta.max.
        (
            2000,
            3 * 10**11,
            1e-3,
            8124000,
            datetime.timedelta(days=125, hours=20, minutes=50, seconds=0),
        ),
        # Some candidates exceed timedelta.max duration, but a feasible solution remains.
        (2000, 2 * 10**18, 1e-5, 1765376, datetime.timedelta(days=434027777, hours=18, minutes=40)),
    ],
)
def test_cost_estimator_feasible_cases(
    num_logical_qubits: int,
    num_toffoli: int,
    physical_error_rate: float,
    qubits: int,
    duration: datetime.timedelta,
) -> None:
    cost, params = cost_estimator(
        num_logical_qubits=num_logical_qubits,
        num_toffoli=num_toffoli,
        physical_error_rate=physical_error_rate,
    )
    assert cost is not None
    assert params is not None
    assert cost.physical_qubit_count == qubits
    assert cost.duration == duration
    assert params.estimate_cost() == cost
    assert cost.algorithm_failure_probability <= 0.1


def test_cost_estimator_optimal_spacetime_product_overflows_timedelta() -> None:
    cost, params = cost_estimator(
        num_logical_qubits=2000, num_toffoli=3 * 10**11, physical_error_rate=1e-3
    )
    assert cost is not None
    assert params is not None
    assert cost.physical_qubit_count == 8124000
    assert cost.duration == datetime.timedelta(days=125, hours=20, minutes=50, seconds=0)
    with pytest.raises(OverflowError):
        _ = cost.physical_qubit_count * cost.duration


@pytest.mark.parametrize(
    ("num_logical_qubits", "num_toffoli", "physical_error_rate"),
    [
        # No feasible solution due to failure probability.
        (2000, 10**12, 1e-3),
        # All candidates exceed timedelta.max duration.
        (2000, 10**19, 1e-6),
    ],
)
def test_cost_estimator_returns_none_when_no_feasible_candidate(
    num_logical_qubits: int, num_toffoli: int, physical_error_rate: float
) -> None:
    assert cost_estimator(
        num_logical_qubits=num_logical_qubits,
        num_toffoli=num_toffoli,
        physical_error_rate=physical_error_rate,
    ) == (None, None)


def test_algorithm_parameters_estimate_cost_preserves_overflow_error() -> None:
    cycle_time = datetime.timedelta(microseconds=1)
    max_rounds = datetime.timedelta.max // cycle_time
    factory = MagicStateFactory(
        details="overflow-test", physical_qubit_footprint=100, rounds=1.0, failure_rate=0.0
    )
    params = AlgorithmParameters(
        physical_error_rate=1e-3,
        surface_code_cycle_time=cycle_time,
        logical_data_qubit_distance=7,
        magic_state_factory=factory,
        toffoli_count=max_rounds + 1,
        max_allocated_logical_qubits=10,
        factory_count=1,
        routing_overhead_proportion=0.0,
    )
    with pytest.raises(OverflowError):
        params.estimate_cost()


def test_spacetime_volume_microseconds_exact_integer_precision() -> None:
    small_duration = datetime.timedelta(microseconds=2**53)
    large_duration = datetime.timedelta(microseconds=2**53 + 1)
    small_cost = CostEstimate(
        physical_qubit_count=1, duration=small_duration, algorithm_failure_probability=0.0
    )
    large_cost = CostEstimate(
        physical_qubit_count=1, duration=large_duration, algorithm_failure_probability=0.0
    )

    assert _spacetime_volume_microseconds(small_cost) == 2**53
    assert _spacetime_volume_microseconds(large_cost) == 2**53 + 1
    assert _spacetime_volume_microseconds(small_cost) < _spacetime_volume_microseconds(large_cost)


def test_cost_estimator_strict_less_than_tie_breaking_and_exact_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Check tie-breaking keeps the first candidate encountered.
    first_factory = MagicStateFactory(
        details="first", physical_qubit_footprint=1, rounds=100.0, failure_rate=0.0
    )
    second_factory = MagicStateFactory(
        details="second", physical_qubit_footprint=1, rounds=100.0, failure_rate=0.0
    )
    monkeypatch.setattr(
        physical_costing,
        "iter_known_factories",
        lambda physical_error_rate: iter([first_factory, second_factory]),
    )
    cost, params = cost_estimator(num_logical_qubits=0, num_toffoli=4, physical_error_rate=1e-3)
    assert cost is not None
    assert params is not None
    assert params.magic_state_factory == first_factory
    assert params.logical_data_qubit_distance == 7

    # Check exact integer comparison distinguishes volumes beyond float64 precision.
    larger_factory = MagicStateFactory(
        details="larger", physical_qubit_footprint=2**53 + 1, rounds=1.0, failure_rate=0.0
    )
    smaller_factory = MagicStateFactory(
        details="smaller", physical_qubit_footprint=2**53, rounds=1.0, failure_rate=0.0
    )
    monkeypatch.setattr(
        physical_costing,
        "iter_known_factories",
        lambda physical_error_rate: iter([larger_factory, smaller_factory]),
    )
    cost, params = cost_estimator(num_logical_qubits=0, num_toffoli=4, physical_error_rate=1e-3)
    assert cost is not None
    assert params is not None
    assert params.magic_state_factory == smaller_factory
    assert _spacetime_volume_microseconds(cost) == 4 * 2**53


@pytest.mark.parametrize(
    ("num_logical_qubits", "num_toffoli"), [(2000, 10**400), (10**400, 10**11)]
)
def test_cost_estimator_propagates_input_conversion_overflow(
    num_logical_qubits: int, num_toffoli: int
) -> None:
    with pytest.raises(OverflowError):
        cost_estimator(
            num_logical_qubits=num_logical_qubits, num_toffoli=num_toffoli, physical_error_rate=1e-3
        )


def test_cost_estimator_accepts_exact_timedelta_max_rounds_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Choose a 10 ms cycle time so max_rounds and max_rounds + 1 are exact in float64 (< 2**53).
    cycle_time = datetime.timedelta(milliseconds=10)
    max_rounds = datetime.timedelta.max // cycle_time
    assert max_rounds == 8_639_999_999_999_999
    assert max_rounds + 1 < 2**53

    factory = MagicStateFactory(
        details="test", physical_qubit_footprint=100, rounds=1.0, failure_rate=0.0
    )
    orig_params_cls = AlgorithmParameters

    def _make_params(**kwargs: Any) -> AlgorithmParameters:
        kwargs["surface_code_cycle_time"] = cycle_time
        kwargs["factory_count"] = 1
        return orig_params_cls(**kwargs)

    monkeypatch.setattr(
        physical_costing, "iter_known_factories", lambda physical_error_rate: iter([factory])
    )
    monkeypatch.setattr(physical_costing, "AlgorithmParameters", _make_params)

    cost, params = cost_estimator(
        num_logical_qubits=10, num_toffoli=max_rounds, physical_error_rate=0.0
    )
    assert cost is not None
    assert params is not None
    assert params.surface_code_cycle_time == cycle_time
    assert params.factory_count == 1
    assert params.logical_data_qubit_distance == 7
    assert cost.duration == max_rounds * cycle_time
    assert cost.duration <= datetime.timedelta.max
    assert cost.algorithm_failure_probability == 0.0

    assert cost_estimator(
        num_logical_qubits=10, num_toffoli=max_rounds + 1, physical_error_rate=0.0
    ) == (None, None)

    boundary_params = orig_params_cls(
        physical_error_rate=0.0,
        surface_code_cycle_time=cycle_time,
        logical_data_qubit_distance=7,
        magic_state_factory=factory,
        toffoli_count=max_rounds,
        max_allocated_logical_qubits=10,
        factory_count=1,
        routing_overhead_proportion=0.5,
    )
    assert boundary_params.estimate_cost() == cost

    overflow_params = dataclasses.replace(boundary_params, toffoli_count=max_rounds + 1)
    with pytest.raises(OverflowError):
        overflow_params.estimate_cost()
