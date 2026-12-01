import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claims/duffing_fig4/src"))
from evaluate_duffing import (  # noqa: E402
    adaptive,
    distances_to_polyline,
    duffing_field,
    exceedance,
    max_trajectory_error,
    reference_separatrix,
    rk4,
)


@pytest.mark.parametrize("epsilon", [0.05, 0.10, 0.20])
def test_exceedance_preserves_exact_threshold_boundary(epsilon):
    errors = np.array([np.nextafter(epsilon, 0), epsilon, np.nextafter(epsilon, np.inf)])
    assert exceedance(errors, epsilon) == {
        "strict_count": 1,
        "inclusive_count": 2,
        "equal_count": 1,
        "strict_fraction": 1 / 3,
        "inclusive_fraction": 2 / 3,
    }


def test_max_trajectory_error_uses_euclidean_norm_then_time_maximum():
    reference = np.zeros((3, 2, 2))
    prediction = np.array([[[0, 0], [0, 0]], [[3, 4], [0, 2]], [[0, 2], [5, 12]]])
    np.testing.assert_array_equal(max_trajectory_error(reference, prediction), [5, 13])


def test_duffing_is_odd_and_has_three_equilibria():
    equilibria = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    states = np.array([[2.0, 1.0], [-0.25, 0.5]])
    np.testing.assert_array_equal(duffing_field(equilibria), np.zeros_like(equilibria))
    np.testing.assert_array_equal(duffing_field(-states), -duffing_field(states))
    np.testing.assert_array_equal(duffing_field(states[0]), [1.0, -6.5])


def test_solvers_return_states_on_the_same_sample_grid():
    starts = np.array([[1.0, 2.0], [-1.0, 0.0]])
    times = np.linspace(0, 0.2, 5)
    expected = np.exp(-times[:, None, None]) * starts

    def field(states):
        return -states

    for trajectory in (rk4(field, starts, times, 0.01), rk4(field, starts, times, 0.005),
                       adaptive(field, starts, times)):
        np.testing.assert_allclose(trajectory, expected, rtol=1e-8, atol=1e-12)


def test_distance_uses_line_segments_and_clamps_at_endpoints():
    curve = np.array([[0.0, 0.0], [2.0, 0.0]])
    starts = np.array([[1.0, 0.0], [1.0, 2.0], [3.0, 0.0]])
    np.testing.assert_array_equal(distances_to_polyline(starts, curve), [0.0, 2.0, 1.0])


def test_reference_separatrix_is_symmetric_and_passes_through_the_saddle():
    curve = reference_separatrix()
    assert np.isfinite(curve).all()
    np.testing.assert_array_equal(curve, -curve[::-1])
    np.testing.assert_array_equal(distances_to_polyline(np.zeros((1, 2)), curve), [0.0])
