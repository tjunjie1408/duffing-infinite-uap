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
    summarize,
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


def _synthetic_summary_columns(switches=3, dop_sign_mismatch=False, dop_threshold_mismatch=False):
    n_starts = 8100
    distances = np.full(n_starts, 0.5, dtype=np.float64)
    distances[:534] = 0.01
    errors = np.full(n_starts, 0.001, dtype=np.float64)
    errors[:32] = 0.25
    errors[32:54] = 0.12
    errors[54:113] = 0.06
    errors[534] = 0.06

    ref_x = np.ones(n_starts, dtype=np.float64)
    learned_x = np.ones(n_starts, dtype=np.float64)
    learned_x[:switches] = -1.0
    switch_flags = np.zeros(n_starts, dtype=bool)
    switch_flags[:switches] = True

    columns = {
        "x0": np.zeros(n_starts, dtype=np.float64),
        "y0": np.zeros(n_starts, dtype=np.float64),
        "reference_separatrix_distance": distances,
        "reference_rk4_step_halving_gap": np.full(n_starts, 1e-6, dtype=np.float64),
        "reference_rk4_half_to_dop853_gap": np.full(n_starts, 1e-6, dtype=np.float64),
        "reference_rk4_to_dop853_gap": np.full(n_starts, 1e-6, dtype=np.float64),
        "learned_rk4_step_halving_gap": np.full(n_starts, 1e-5, dtype=np.float64),
        "learned_rk4_half_to_dop853_gap": np.full(n_starts, 1e-6, dtype=np.float64),
        "learned_rk4_to_dop853_gap": np.full(n_starts, 1e-5, dtype=np.float64),
    }
    for method in ("rk4", "rk4_half", "dop853"):
        method_errors = errors.copy()
        method_learned_x = learned_x.copy()
        if method == "dop853" and dop_threshold_mismatch:
            method_errors[200] = 0.08
        if method == "dop853" and dop_sign_mismatch:
            method_learned_x[10] = -1.0
        columns[f"{method}_max_error"] = method_errors
        columns[f"{method}_reference_final_x"] = ref_x.copy()
        columns[f"{method}_learned_final_x"] = method_learned_x
        columns[f"{method}_basin_switch"] = switch_flags.copy()
    return columns


def test_summarize_emits_verified_refuted_and_inconclusive_verdicts():
    verified = summarize(_synthetic_summary_columns(switches=3), 1.25, "cpu")
    assert verified["verdict"] == "verified"
    assert verified["run"]["tolerance_basis"]
    qty_by_key = {item["key"]: item for item in verified["quantities"]}
    assert qty_by_key["basin_switches"]["tolerance"] == {"abs": 0}
    assert qty_by_key["strict_exceedance_0.05"]["tolerance"] == {"abs": 0.0005}
    assert qty_by_key["strict_exceedance_0.10"]["tolerance"] == {"abs": 0.0005}
    assert qty_by_key["strict_exceedance_0.20"]["tolerance"] == {"abs": 0.0005}

    sep = verified["separatrix_enrichment"]
    assert sep["within_band"] == 534
    assert sep["outside_band"] == 7566
    assert sep["thresholds_strict"]["0.05"]["exceeding_within"] == 113
    assert sep["thresholds_strict"]["0.05"]["exceeding_outside"] == 1
    assert sep["thresholds_strict"]["0.10"]["exceeding_within"] == 54
    assert sep["thresholds_strict"]["0.10"]["enrichment_vs_outside"] is None
    assert sep["thresholds_strict"]["0.20"]["exceeding_within"] == 32

    inconclusive_sign = summarize(_synthetic_summary_columns(dop_sign_mismatch=True), 1.0, "cpu")
    assert inconclusive_sign["verdict"] == "inconclusive"
    inconclusive_thresh = summarize(_synthetic_summary_columns(dop_threshold_mismatch=True), 1.0, "cpu")
    assert inconclusive_thresh["verdict"] == "inconclusive"

    refuted = summarize(_synthetic_summary_columns(switches=5), 1.0, "cpu")
    assert refuted["verdict"] == "refuted"
