from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.axes import Axes

from dev.analysis import analyze_staged_svi_calibration as analysis
from lume_applications.model_calibration.svi import predict_model_svi


class BeamSource(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.action_variables = [
            SimpleNamespace(name="first"),
            SimpleNamespace(name="second"),
        ]
        self.settings = {}

    @property
    def cheetah_final_particles(self):
        first, second = self.settings["first"], self.settings["second"]
        return SimpleNamespace(
            normalized_emittance_x=(first + 2 * second + 4) * self.scale**2 * 1e-6,
            normalized_emittance_y=(2 * first + second + 4) * self.scale**2 * 1e-6,
            cov_xpy=(first - second) * self.scale * 1e-9,
        )


class StagedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.stage_0 = BeamSource()
        self.model.lume_model_instances = [self.model.stage_0]

    def set(self, settings):
        self.model.stage_0.settings.update(settings)

    def get(self, names):
        return {
            name: self.model.stage_0.settings["first"] * self.model.stage_0.scale
            for name in names
        }


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.setattr(
        analysis, "build_staged_calibration_model", lambda *args: StagedModel()
    )
    reference = {"first": 0.25, "second": 0.75}
    bounds = {"first": (-1.0, 1.0), "second": (0.0, 2.0)}
    prior_scales = {"model.stage_0.scale": 0.1}
    model = analysis.build_analysis_model(reference, bounds, prior_scales)
    return model, reference, bounds


def test_analysis_model_replays_checkpoint_sites_and_regular_outputs(calibration):
    model, _, _ = calibration
    samples = {"model.parameter_0": torch.tensor([1.0, 2.0], dtype=torch.float64)}
    prediction = predict_model_svi(
        model,
        {"first": torch.tensor([[2.0, 3.0]], dtype=torch.float64)},
        ["screen"],
        samples,
    )
    torch.testing.assert_close(
        prediction["screen"],
        torch.tensor([[[2.0, 3.0]], [[4.0, 6.0]]], dtype=torch.float64),
    )
    prior = model._pyro_samples["parameter_0"]
    assert prior.mean.item() == 1.0
    assert prior.stddev.item() == 0.1
    with pytest.raises(ValueError, match="prior_scales"):
        analysis.build_analysis_model({}, {}, {})


@pytest.mark.parametrize("scales", [[1.0, 2.0, 4.0], [2.0, 2.0, 2.0]])
def test_scan_means_and_bands_replay_draws_at_fixed_reference(
    calibration, monkeypatch, scales
):
    model, reference, bounds = calibration
    model.set({"first": 100.0, "second": 100.0})
    samples = {"model.parameter_0": torch.tensor(scales, dtype=torch.float64)}
    bands = {}
    original_fill = Axes.fill_between

    def capture_band(axis, x, lower, upper, **kwargs):
        bands.setdefault(axis, []).append((lower, upper))
        return original_fill(axis, x, lower, upper, **kwargs)

    monkeypatch.setattr(Axes, "fill_between", capture_band)
    fig = analysis.plot_emittance_vs_pv(model, samples, reference, bounds)
    try:
        for index, name in enumerate(reference):
            axis = fig.axes[index]
            covariance_axis = fig.axes[index + len(reference)]
            scan = axis.lines[0].get_xdata()
            np.testing.assert_allclose(scan[[0, -1]], bounds[name])
            first = scan if name == "first" else reference["first"]
            second = scan if name == "second" else reference["second"]
            scale = np.asarray(scales)[:, None]
            expected = (
                (axis, 0, (first + 2 * second + 4) * scale**2),
                (axis, 1, (2 * first + second + 4) * scale**2),
                (covariance_axis, 0, (first - second) * scale * 1e-9),
            )
            for target_axis, line_index, draws in expected:
                np.testing.assert_allclose(
                    target_axis.lines[line_index].get_ydata(), draws.mean(axis=0)
                )
                lower, upper = bands[target_axis][line_index]
                np.testing.assert_allclose(lower, np.quantile(draws, 0.05, axis=0))
                np.testing.assert_allclose(upper, np.quantile(draws, 0.95, axis=0))
    finally:
        plt.close(fig)
    torch.testing.assert_close(
        samples["model.parameter_0"], torch.tensor(scales, dtype=torch.float64)
    )


@pytest.mark.parametrize("invalid", [(1.0, 1.0), (float("nan"), 1.0)])
def test_scan_rejects_invalid_bounds(calibration, invalid):
    model, reference, bounds = calibration
    bounds["first"] = invalid
    with pytest.raises(ValueError, match="finite and increasing"):
        analysis.plot_emittance_vs_pv(model, {}, reference, bounds)
