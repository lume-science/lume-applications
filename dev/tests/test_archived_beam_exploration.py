from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dev.analysis.archived_beam_exploration import (
    BEAM_SCALE_MULTIPLIERS,
    CONSTRAINT,
    OFFSET_FRACTIONS,
    SCALE_MULTIPLIERS,
    load_models,
    make_testbed,
    perturbation_report,
    print_step_status,
    summarize_violations,
    transverse_beam_source,
)


def test_rates_separate_initialization_and_count_evaluations_not_planes():
    data = pd.DataFrame(
        {
            "sigma_x_mm": [1.2, 1.0, 1.4, 0.8, 0.9],
            "sigma_y_mm": [1.3, 0.9, 1.2, 0.7, 0.6],
        }
    )
    data[CONSTRAINT] = data.max(axis=1)
    summary = summarize_violations(data, n_initial=2, size_limit_mm=1.0)
    assert summary["initial_violations"] == 1
    assert summary["initial_violation_rate"] == 0.5
    assert summary["exploration_evaluations"] == 3
    assert summary["exploration_violations"] == 1
    assert summary["exploration_violation_rate"] == pytest.approx(1 / 3)
    assert summary["total_violations"] == 2
    assert summary["total_violation_rate"] == 0.4


def test_status_reports_current_result_and_phase_rate(capsys):
    data = pd.DataFrame(
        {
            "sigma_x_mm": [1.2, 1.0],
            "sigma_y_mm": [0.8, 0.9],
            CONSTRAINT: [1.2, 1.0],
        }
    )
    print_step_status(
        "with_prior",
        "exploration",
        1,
        5,
        data.iloc[:1],
        size_limit_mm=1.0,
        elapsed=0.25,
    )
    print_step_status(
        "with_prior",
        "exploration",
        2,
        5,
        data,
        size_limit_mm=1.0,
        elapsed=0.5,
    )
    output = capsys.readouterr().out
    assert "exploration 1/5: VIOLATION" in output
    assert "violations=1/1 (100.0%)" in output
    assert "exploration 2/5: OK" in output
    assert "violations=1/2 (50.0%)" in output
    assert "x=1.0000 mm, y=0.9000 mm, max=1.0000 mm" in output
    assert "0.50 s" in output


@pytest.mark.parametrize("sizes", [[0.5], [0.5, np.nan], [0.5, np.inf]])
def test_incomplete_or_nonfinite_results_are_not_counted_as_safe(sizes):
    with pytest.raises(ValueError):
        summarize_violations(
            pd.DataFrame({CONSTRAINT: sizes}), n_initial=1, size_limit_mm=1.0
        )


@pytest.fixture
def archived_prior():
    archive = Path(__file__).resolve().parents[1] / "staged" / "cu_inj_otr2_staged_calibration.h5"
    if not archive.exists():
        pytest.skip("local calibrated injector archive is required")
    prior, _ = load_models(archive)
    return prior


def test_perturbations_preserve_prior_and_use_native_strengths(archived_prior):
    prior = archived_prior
    before = {name: value.clone() for name, value in prior.state_dict().items()}
    native_nominal = prior.model.get(list(SCALE_MULTIPLIERS))
    testbed = make_testbed(prior)
    for name in SCALE_MULTIPLIERS:
        original = prior.transforms[name]
        changed = testbed.transforms[name]
        torch.testing.assert_close(
            changed.scale, original.scale * SCALE_MULTIPLIERS[name]
        )
        torch.testing.assert_close(
            changed.offset,
            original.offset + OFFSET_FRACTIONS[name] * native_nominal[name].abs(),
        )
        assert changed.scale.data_ptr() != original.scale.data_ptr()
        assert changed.offset.data_ptr() != original.offset.data_ptr()
    for name, value in prior.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    report = perturbation_report(prior, testbed)
    assert len(report) == 16
    np.testing.assert_allclose(report["change"], report["testbed"] - report["prior"])


def test_beam_perturbation_preserves_positive_definiteness(archived_prior):
    prior = archived_prior
    testbed = make_testbed(prior)
    reference_source = transverse_beam_source(prior)
    changed_source = transverse_beam_source(testbed)
    inputs = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.3, 0.4]], dtype=torch.float64)
    with torch.no_grad():
        centroid, covariance, energy = reference_source(inputs)
        changed_centroid, changed_covariance, changed_energy = changed_source(inputs)
    factors = covariance.new_tensor([*BEAM_SCALE_MULTIPLIERS, 1.0, 1.0])
    expected = factors[:, None] * covariance * factors[None, :]
    torch.testing.assert_close(changed_covariance, expected)
    assert torch.linalg.cholesky_ex(changed_covariance).info.eq(0).all()
    torch.testing.assert_close(changed_centroid, centroid)
    torch.testing.assert_close(changed_energy, energy)
    assert (
        changed_source.initial_scales.data_ptr()
        != reference_source.initial_scales.data_ptr()
    )
