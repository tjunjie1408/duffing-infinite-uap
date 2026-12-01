import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duffing_retrain as retrain


def test_grid_summary_counts_threshold_equality_and_enrichment():
    columns = {"reference_separatrix_distance": np.array([0.0, 0.01, 0.1, 0.2])}
    for method in retrain.METHODS:
        columns[f"{method}_max_error"] = np.array([0.05, 0.20, 0.25, 0.01])
        columns[f"{method}_terminal_error"] = np.array([0.01, 0.02, 0.03, 0.04])
        columns[f"{method}_basin_switch"] = np.array([False, False, True, False])
    result = retrain.summarize_grid(columns)
    assert result["band_count"] == 2
    for solver in result["methods"].values():
        assert solver["basin_agreement_fraction"] == 0.75
        assert solver["mean_terminal_error"] == pytest.approx(0.025)
        threshold = solver["exceedance"]["0.20"]
        assert threshold["strict_count"] == 1
        assert threshold["inclusive_count"] == 2
        assert threshold["strict_band_enrichment"] == 0
        assert threshold["inclusive_band_enrichment"] == 1


@pytest.mark.parametrize("arm", retrain.ARMS)
def test_resume_matches_pinned_upstream_training(tmp_path, monkeypatch, arm):
    import torch

    upstream = Path(__file__).resolve().parents[1] / "data/upstream"
    monkeypatch.syspath_prepend(str(upstream))
    harness = pytest.importorskip("uap.common.harness")
    system = harness._duffing()
    monkeypatch.setattr(retrain, "EPOCHS", 12)
    monkeypatch.setattr(retrain, "N_SAMPLES", 32)
    monkeypatch.setattr(retrain, "CHECKPOINT_INTERVAL", 4)
    checkpoint = tmp_path / "last.ckpt"

    def interrupt():
        raise RuntimeError("interrupted after checkpoint")

    with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
        retrain.train_model(system, harness, arm, 3, checkpoint, interrupt, lambda _: None)

    saved_epochs = []

    def committed():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved_epochs.append(state["epoch"])

    resumed, elapsed = retrain.train_model(system, harness, arm, 3, checkpoint, committed, lambda _: None)
    expected = harness.train_field(system, n_samples=32, c1=retrain.ARMS[arm], epochs=12, seed=3, verbose=False)
    assert saved_epochs == [8, 12]
    assert elapsed > 0
    for actual, reference in zip(resumed.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
