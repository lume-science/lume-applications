import subprocess
import sys

import numpy as np
import pytest
import torch
from lume.model import LUMEModel
from lume.variables import NDVariable, ScalarVariable
from xopt.errors import XoptError

from lume_applications.model_calibration import (
    AffineTransform,
    BlackBoxCalibration,
    ModelWithTransforms,
    calibrate_model_black_box,
)


class ScalarModel(LUMEModel):
    def __init__(self):
        self.x = 0.0
        self.curvature = 0.0
        self.calls = []
        self.variables = {
            "x": ScalarVariable(name="x"),
            "y": ScalarVariable(name="y", read_only=True),
            "z": ScalarVariable(name="z", read_only=True),
        }

    @property
    def supported_variables(self):
        return self.variables

    def _set(self, values):
        assert isinstance(values["x"], float)
        self.x = values["x"]
        self.calls.append(self.x)

    def _get(self, names):
        y = self.x + self.curvature * self.x**2
        return {name: y if name == "y" else 2 * y for name in names}

    def reset(self):
        self.x = 0.0


def test_sequential_scan_affine_and_custom_parameters():
    base = ScalarModel()
    model = ModelWithTransforms(base, {"x": AffineTransform(), "y": AffineTransform()})
    callbacks = []

    def set_curvature(wrapped, parameters):
        assert wrapped is model
        callbacks.append(dict(parameters))
        wrapped.model.curvature = parameters["curvature"]

    inputs = {"x": np.array([1.0, 2.0])}
    targets = {"y": np.array([2.0, 3.0]), "z": np.array([10.0, 20.0])}
    calibration = BlackBoxCalibration(
        model,
        inputs,
        targets,
        transform_bounds={
            "x": {"scale": (1.0, 3.0), "offset": (0.0, 2.0)},
            "y": {"scale": (-3.0, -1.0), "offset": (0.0, 2.0)},
        },
        parameter_bounds={"curvature": (0.0, 1.0)},
        parameter_setter=set_curvature,
        loss_weights={"y": 2.0},
    )
    inputs["x"][:] = 100
    targets["y"][:] = 100
    result = calibration.evaluate(
        {
            "x.scale": 2.0,
            "x.offset": 1.0,
            "y.scale": -2.0,
            "y.offset": 1.0,
            "curvature": 0.5,
        }
    )
    assert base.calls == [3.0, 5.0]
    assert callbacks == [{"curvature": 0.5}]
    # Raw y = [7.5, 17.5], inverse-transformed y = [-3.25, -8.25].
    expected_y = 2 * ((-3.25 - 2) ** 2 + (-8.25 - 3) ** 2)
    expected_z = (15 - 10) ** 2 + (35 - 20) ** 2
    assert result == {
        "loss": expected_y + expected_z,
        "loss/y": expected_y,
        "loss/z": expected_z,
    }


def test_custom_loss_preserves_per_sample_reduction():
    class ArrayModel(ScalarModel):
        def __init__(self):
            super().__init__()
            self.variables = {
                "x": NDVariable(name="x", shape=(2,)),
                "y": NDVariable(name="y", shape=(2,), read_only=True),
            }

        def _set(self, values):
            self.x = values["x"].copy()
            values["x"][:] = 100

    model = ArrayModel()
    calibration = BlackBoxCalibration(
        model,
        {"x": [[1.0, 2.0], [3.0, 4.0]]},
        {"y": np.zeros((2, 2))},
        parameter_bounds={"curvature": (0.0, 1.0)},
        parameter_setter=lambda model, p: setattr(model, "curvature", p["curvature"]),
        loss_fn=lambda prediction, target: np.abs(prediction - target).sum(),
    )
    assert calibration.evaluate({"curvature": 0.5})["loss"] == 25.0
    np.testing.assert_array_equal(calibration.inputs["x"], [[1, 2], [3, 4]])


@pytest.mark.parametrize(
    "bounds, message",
    [
        ({"scale": (-1.0, 1.0)}, "exclude zero"),
        ({"offset": (1.0, 1.0)}, "strictly increasing"),
        ({"offset": (0.0, np.inf)}, "finite"),
        ({"other": (0.0, 1.0)}, "scale and/or offset"),
    ],
)
def test_invalid_transform_bounds(bounds, message):
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    with pytest.raises(ValueError, match=message):
        BlackBoxCalibration(
            model, {"x": [1.0]}, {"y": [1.0]}, transform_bounds={"x": bounds}
        )
    assert model.model.calls == []


@pytest.mark.parametrize(
    "inputs, targets, message",
    [
        ({"x": [1, 2]}, {"y": [1]}, "counts must match"),
        ({"x": []}, {"y": []}, "nonempty sample"),
        ({"x": [np.nan]}, {"y": [1]}, "finite"),
        ({"x": [1]}, {"y": [np.inf]}, "finite"),
        ({"y": [1]}, {"y": [1]}, "writable"),
    ],
)
def test_invalid_scans(inputs, targets, message):
    with pytest.raises(ValueError, match=message):
        BlackBoxCalibration(ScalarModel(), inputs, targets)


def test_shape_nonfinite_and_callback_errors_are_not_hidden():
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    bounds = {"x": {"scale": (0.5, 1.5)}}
    bad_shape = BlackBoxCalibration(
        model, {"x": [1]}, {"y": [[1]]}, transform_bounds=bounds
    )
    with pytest.raises(ValueError, match="match target shape"):
        bad_shape.evaluate({"x.scale": 1.0})
    calibration = BlackBoxCalibration(
        model,
        {"x": [1]},
        {"y": [1]},
        transform_bounds=bounds,
        loss_fn=lambda prediction, target: np.nan,
    )
    with pytest.raises(ValueError, match="finite real scalar"):
        calibration.evaluate({"x.scale": 1.0})
    calibration.loss_fn = lambda prediction, target: np.array([0.0])
    with pytest.raises(ValueError, match="finite real scalar"):
        calibration.evaluate({"x.scale": 1.0})

    def fail(model, parameters):
        raise RuntimeError("simulation failed")

    calibration = BlackBoxCalibration(
        model,
        {"x": [1]},
        {"y": [1]},
        parameter_bounds={"custom": (0, 1)},
        parameter_setter=fail,
    )
    with pytest.raises(XoptError, match="simulation failed"):
        calibration.create_xopt().evaluate_data([{"custom": 0.5}])


def test_invalid_candidate_does_not_mutate_parameters():
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    calibration = BlackBoxCalibration(
        model,
        {"x": [1]},
        {"y": [1]},
        transform_bounds={"x": {"scale": (0.5, 2.0), "offset": (-1, 1)}},
    )
    with pytest.raises(ValueError, match="within bounds"):
        calibration.evaluate({"x.scale": 1.5, "x.offset": 10.0})
    assert model.transforms["x"].get_transform_params() == {"scale": 1.0, "offset": 0.0}
    assert model.model.calls == []
    with pytest.raises(ValueError, match="exactly"):
        calibration.apply_parameters({"x.scale": 1.0})


def test_parameter_configuration_errors():
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    with pytest.raises(ValueError, match="callable parameter_setter"):
        BlackBoxCalibration(
            model, {"x": [1]}, {"y": [1]}, parameter_bounds={"custom": (0, 1)}
        )
    with pytest.raises(ValueError, match="duplicate"):
        BlackBoxCalibration(
            model,
            {"x": [1]},
            {"y": [1]},
            transform_bounds={"x": {"scale": (0.5, 2.0)}},
            parameter_bounds={"x.scale": (0.5, 2.0)},
            parameter_setter=lambda model, p: None,
        )
    shared = AffineTransform()
    shared_model = ModelWithTransforms(ScalarModel(), {"x": shared, "y": shared})
    with pytest.raises(ValueError, match="shared affine coefficient"):
        BlackBoxCalibration(
            shared_model,
            {"x": [1]},
            {"y": [1]},
            transform_bounds={"x": {"scale": (0.5, 2.0)}, "y": {"scale": (0.5, 2.0)}},
        )


def test_real_bo_improves_loss_and_restores_best_without_extra_scan():
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    inputs = {"x": np.array([-1.0, 0.5, 2.0])}
    targets = {"y": 1.23 * inputs["x"]}
    bounds = {"x": {"scale": (0.5, 1.8)}}
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            result = calibrate_model_black_box(
                model,
                inputs,
                targets,
                steps=4,
                n_initial=3,
                transform_bounds=bounds,
                seed=4,
                generator_options={
                    "numerical_optimizer": {
                        "name": "LBFGS",
                        "n_restarts": 2,
                        "max_iter": 50,
                    }
                },
            )
    finally:
        torch.set_num_threads(previous_threads)
    data = result.data
    assert len(data) == 7
    assert len(model.model.calls) == 21
    assert not data["xopt_error"].any()
    np.testing.assert_allclose(data["loss"], data["loss/y"])
    best = data.loc[data["loss"].idxmin()]
    assert best["loss"] < 1e-3
    assert best["loss"] < 0.1 * data.iloc[:3]["loss"].min()
    assert model.transforms["x"].scale == best["x.scale"]
    # Returning Xopt keeps the bound evaluator usable for further optimization.
    result.evaluate_data([{"x.scale": 0.5}])
    evaluator = result.evaluator.function.__self__
    evaluator.apply_parameters({"x.scale": float(best["x.scale"])})
    assert model.transforms["x"].scale == best["x.scale"]


def test_restores_best_not_last_candidate(monkeypatch):
    model = ModelWithTransforms(ScalarModel(), {"x": AffineTransform()})
    from xopt import Xopt

    def bad_step(xopt):
        xopt.evaluate_data([{"x.scale": 0.5, "curvature": 0.0}])

    def initial_design(xopt, n_samples, seed):
        xopt.evaluate_data(
            [
                {"x.scale": 1.1, "curvature": 0.1},
                {"x.scale": 1.0, "curvature": 0.0},
            ]
        )

    monkeypatch.setattr(Xopt, "step", bad_step)
    monkeypatch.setattr(Xopt, "random_evaluate", initial_design)
    result = calibrate_model_black_box(
        model,
        {"x": [1]},
        {"y": [1.2]},
        steps=1,
        n_initial=2,
        transform_bounds={"x": {"scale": (0.5, 1.8)}},
        seed=4,
        parameter_bounds={"curvature": (0.0, 0.2)},
        parameter_setter=lambda wrapped, p: setattr(
            wrapped.model, "curvature", p["curvature"]
        ),
    )
    assert result.data.iloc[-1]["x.scale"] == 0.5
    best = result.data.loc[result.data["loss"].idxmin()]
    assert best["x.scale"] != 0.5
    assert model.transforms["x"].scale == best["x.scale"]
    assert model.model.curvature == best["curvature"]


def test_xopt_import_and_construction_preserve_torch_default_dtype():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
dtype = torch.get_default_dtype()
from lume_applications.model_calibration import BlackBoxCalibration
assert torch.get_default_dtype() == dtype
from lume_applications.tests.test_black_box import ScalarModel
calibration = BlackBoxCalibration(
    ScalarModel(), {"x": [1]}, {"y": [1]},
    parameter_bounds={"curvature": (0, 1)},
    parameter_setter=lambda model, p: setattr(model, "curvature", p["curvature"]),
)
calibration.create_xopt()
assert torch.get_default_dtype() == dtype
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
