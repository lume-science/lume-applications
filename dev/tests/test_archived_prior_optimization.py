"""Local archived-calibration smoke test; no lattice or online PVs are needed.

Run after cu_inj_staged_calibration.py has written its HDF5 archive:
    OMP_NUM_THREADS=1 conda run -n lume python -m pytest \
        dev/tests/test_archived_prior_optimization.py -q

Load and refresh the frozen model under no_grad before copying to avoid
non-leaf tensors cached by tracking. Backend modules are cached outside actions.
Gradients with respect to candidate inputs remain enabled during optimization.
"""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from lume_cheetah.model import LUMECheetahModel
from xopt import Evaluator, VOCS, Xopt
from xopt.generators.bayesian.expected_improvement import ExpectedImprovementGenerator
from xopt.generators.bayesian.models.standard import StandardModelConstructor
from xopt.numerical_optimizer import LBFGSOptimizer

from lume_applications.model_calibration import TorchModelWithTransforms
from lume_applications.model_calibration.surrogate_models.beam_surrogate import (
    NeuralNetworkBeamSurrogate,
)
from lume_applications.online_control import (
    GeneralizedLUMEPrior,
    GeneralizedTaylorPrior,
    generalized_taylor,
)


@pytest.mark.parametrize("prior_kind", ["taylor", "full_model"])
def test_archived_prior_optimization(prior_kind):
    archive = Path(__file__).resolve().parents[1] / "staged" / "cu_inj_otr2_staged_calibration.h5"
    if not archive.is_file():
        pytest.skip(f"Run python -m dev.staged.cu_inj_staged_calibration to create {archive}")
    with torch.no_grad():
        model = TorchModelWithTransforms.from_archive(
            archive,
            model_registry={
                "NeuralNetworkBeamSurrogate": NeuralNetworkBeamSurrogate,
                "LUMECheetahModel": LUMECheetahModel,
            },
        )
        model.requires_grad_(False)
        model.set({})
    input_names = sorted(model.transforms)[:2]
    output_names = ["beam:otr2:sigma_x", "beam:otr2:sigma_y"]
    nominal = {name: value.item() for name, value in model.get(input_names).items()}

    def objective(outputs):
        return torch.sqrt(sum(outputs[name].square() for name in output_names)) * 1e3

    def evaluate(settings):
        with torch.no_grad():
            model.set(
                {
                    name: torch.tensor(settings[name], dtype=torch.float64)
                    for name in input_names
                }
            )
            return {"size_mm": objective(model.get(output_names)).item()}

    # Plain deepcopy must work before either prior constructor or Xopt copies it.
    copied = deepcopy(model)
    torch.testing.assert_close(copied.get(input_names), model.get(input_names))
    if prior_kind == "taylor":
        prior = GeneralizedTaylorPrior(
            *generalized_taylor(model, input_names, output_names, objective)
        )
    else:
        prior = GeneralizedLUMEPrior(model, input_names, output_names, objective)
    vocs = VOCS(
        variables={name: [value - 0.1, value + 0.1] for name, value in nominal.items()},
        objectives={"size_mm": "MINIMIZE"},
    )
    optimizer = Xopt(
        generator=ExpectedImprovementGenerator(
            vocs=vocs,
            gp_constructor=StandardModelConstructor(
                mean_modules={"size_mm": prior}, use_low_noise_prior=True
            ),
            numerical_optimizer=LBFGSOptimizer(n_restarts=2, max_iter=20),
        ),
        evaluator=Evaluator(function=evaluate),
    )
    optimizer.evaluate_data(
        [
            nominal,
            {name: value + 0.05 for name, value in nominal.items()},
        ]
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        optimizer.step()
    assert len(optimizer.data) == 3
    assert not optimizer.data["xopt_error"].any()
    assert torch.isfinite(torch.tensor(optimizer.data["size_mm"].to_numpy())).all()
    candidate = optimizer.data.iloc[-1]
    for name, value in nominal.items():
        assert value - 0.1 <= candidate[name] <= value + 0.1
