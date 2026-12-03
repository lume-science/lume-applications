"""Fit quadrupole calibration and initial optics to synthetic Bmad beamsizes.

Run from the repository root in an environment with Tao and lume-bmad:
    python examples/bmad_triplet_calibration/calibrate.py --steps 35

This fast example uses Bmad's propagated Twiss optics, not macroparticle tracking.
For an uncoupled, dispersion-free line, sigma = sqrt(beta * geometric_emittance).
The same scalar set/get calibration API works with expensive beam-tracking models.
"""

import argparse
from collections.abc import Mapping
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from lume.actions import ReadOnlyActionMixin
from lume.model import LUMEModel
from lume.variables import ScalarVariable
from lume_bmad.actions import EleScalarVariable
from lume_bmad.model import LUMEBmadModel
from pytao import Tao

from lume_applications.model_calibration import (
    AffineTransform,
    BlackBoxCalibration,
    ModelWithTransforms,
    calibrate_model_black_box,
)


class BeamSizeVariable(ScalarVariable, ReadOnlyActionMixin):
    """RMS size from linear optics, with a fixed geometric emittance in m rad."""

    plane: str
    emittance: float = 1e-7

    def _get(self, simulator: Tao) -> float:
        beta = simulator.ele_twiss("SCREEN")[f"beta_{self.plane}"]
        return float(np.sqrt(beta * self.emittance))


def set_initial_optics(model: LUMEModel, parameters: Mapping[str, float]) -> None:
    """Example of a custom parameter applied through a simulator-specific API."""
    if not isinstance(model, ModelWithTransforms) or not isinstance(
        model.model, LUMEBmadModel
    ):
        raise TypeError("expected a wrapped LUMEBmadModel")
    model.model.simulator.cmd(f"set ele BEGINNING beta_a = {parameters['beta_x']}")


def run_calibration(lattice: Path, *, steps: int, n_initial: int, seed: int):
    tao = Tao(lattice_file=str(lattice), noinit=True, noplot=True)
    tao.cmd("set beam track_start = Q1")
    base_model = LUMEBmadModel(
        tao,
        action_variables=[
            EleScalarVariable(name=f"Q{i}_k1", element_name=f"Q{i}", property_name="K1")
            for i in range(1, 4)
        ]
        + [
            BeamSizeVariable(name="sigma_x", plane="a"),
            BeamSizeVariable(name="sigma_y", plane="b"),
        ],
    )
    transform = AffineTransform()
    model = ModelWithTransforms(base_model, {"Q1_k1": transform})
    rng = np.random.default_rng(seed)
    inputs = {
        "Q1_k1": rng.uniform(0.4, 1.8, 15),
        "Q2_k1": rng.uniform(-2.0, -0.6, 15),
        "Q3_k1": rng.uniform(0.2, 1.4, 15),
    }
    truth = {"Q1_k1.scale": 1.08, "Q1_k1.offset": 0.12, "beta_x": 3.8}
    transform.scale = truth["Q1_k1.scale"]
    transform.offset = truth["Q1_k1.offset"]
    set_initial_optics(model, {"beta_x": truth["beta_x"]})
    measurements = []
    for index in range(15):
        model.set({name: float(values[index]) for name, values in inputs.items()})
        measurements.append(model.get(["sigma_x", "sigma_y"]))
    targets = {
        name: np.array([point[name] for point in measurements])
        for name in ("sigma_x", "sigma_y")
    }
    transform.reset_to_identity()
    set_initial_optics(model, {"beta_x": 3.0})

    # Normalize meter-scale residuals by a representative 100 um measurement scale.
    loss_weights = {"sigma_x": 1 / (100e-6) ** 2, "sigma_y": 1 / (100e-6) ** 2}
    transform_bounds = {"Q1_k1": {"scale": (0.85, 1.15), "offset": (-0.25, 0.25)}}
    parameter_bounds = {"beta_x": (2.0, 5.0)}
    evaluator = BlackBoxCalibration(
        model,
        inputs,
        targets,
        transform_bounds=transform_bounds,
        parameter_bounds=parameter_bounds,
        parameter_setter=set_initial_optics,
        loss_weights=loss_weights,
    )
    baseline = evaluator.evaluate(
        {"Q1_k1.scale": 1.0, "Q1_k1.offset": 0.0, "beta_x": 3.0}
    )["loss"]
    result = calibrate_model_black_box(
        model,
        inputs,
        targets,
        steps=steps,
        n_initial=n_initial,
        transform_bounds=transform_bounds,
        parameter_bounds=parameter_bounds,
        parameter_setter=set_initial_optics,
        loss_weights=loss_weights,
        seed=seed,
    )
    if result.data is None:
        raise RuntimeError("calibration produced no data")
    best = result.data.loc[result.data["loss"].idxmin()]
    # Fresh inputs are required after the helper restores the best coefficients.
    verified = evaluator.evaluate({name: float(best[name]) for name in truth})["loss"]
    np.testing.assert_allclose(verified, best["loss"], rtol=1e-8, atol=1e-12)
    print(f"Baseline loss: {baseline:.6g}; fitted loss: {verified:.6g}")
    for name, value in truth.items():
        print(f"{name}: fitted={best[name]:.6g}, truth={value:.6g}")
    return result, baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--n-initial", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, help="Optional Xopt history CSV path")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    # Tao can write digested lattices; keep generated files out of the source tree.
    with TemporaryDirectory(prefix="bmad-triplet-") as directory:
        lattice = Path(shutil.copy(Path(__file__).with_name("triplet.bmad"), directory))
        result, _ = run_calibration(
            lattice, steps=args.steps, n_initial=args.n_initial, seed=args.seed
        )
        if args.output is not None:
            if result.data is None:
                raise RuntimeError("calibration produced no data")
            result.data.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
