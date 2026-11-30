from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from lightning.pytorch import Trainer
from cheetah.accelerator import Drift, Quadrupole, Screen, Segment
from cheetah.particles import ParticleBeam
from lume_cheetah.actions import (
    CheetahReadOnlyNDVariable,
    CheetahWritableScalarVariable,
)
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator

from lume_applications.model_calibration import (
    CalibrationModule,
    TorchAffineTransform,
    TorchModelWithTransforms,
    calibrate_model,
    get_trainable_parameters,
)


@pytest.fixture
def model() -> LUMECheetahModel:
    segment = Segment(
        [
            Quadrupole(name="Q1", length=torch.tensor(0.5), k1=torch.tensor(1.0)),
            Drift(name="D1", length=torch.tensor(1.0)),
            Screen(
                name="SCR1",
                resolution=(64, 64),
                pixel_size=torch.tensor([1e-4, 1e-4]),
                method="cloud-in-cell",
                is_active=True,
            ),
        ]
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        particle_beam = ParticleBeam.from_twiss(
            beta_x=torch.tensor(1.0),
            beta_y=torch.tensor(1.0),
            emittance_x=torch.tensor(1e-7),
            emittance_y=torch.tensor(1e-7),
            num_particles=1000,
            energy=torch.tensor(100e6),
            total_charge=torch.tensor(1e-12),
        )

    simulator = CheetahSimulator(
        segment=segment, initial_beam_distribution=particle_beam
    )
    variables = [
        CheetahWritableScalarVariable(
            name="Q1_k", element_name="Q1", element_attribute="k1"
        ),
        CheetahReadOnlyNDVariable(
            name="screen_image",
            element_name="SCR1",
            element_attribute="reading",
            shape=(64, 64),
        ),
    ]
    return LUMECheetahModel(simulator, action_variables=variables)


@pytest.fixture
def quadrupole_scan_dataset(model) -> dict[str, torch.Tensor]:
    """Screen images versus k1 (m^-2), with a known transverse offset in meters."""
    offset = torch.tensor([2e-3, -3e-3])
    pixel_size = torch.tensor([2e-4, 2e-4])
    model.simulator.segment.Q1.misalignment = offset.clone()
    model.simulator.segment.SCR1.pixel_size = pixel_size.clone()
    strengths = torch.linspace(-2.0, 2.0, 9)
    images = []
    for strength in strengths:
        model.set({"Q1_k": strength})
        images.append(model.get(["screen_image"])["screen_image"].detach().clone())

    return {
        "quadrupole_k1": strengths,
        "quadrupole_offset_m": offset,
        "pixel_size_m": pixel_size,
        "images": torch.stack(images),
    }


def test_quadrupole_scan_dataset(quadrupole_scan_dataset, model):
    dataset = quadrupole_scan_dataset
    images = dataset["images"]
    assert images.shape == (9, 64, 64)
    torch.testing.assert_close(dataset["quadrupole_k1"], torch.linspace(-2.0, 2.0, 9))
    torch.testing.assert_close(
        dataset["quadrupole_offset_m"], torch.tensor([2e-3, -3e-3])
    )
    assert torch.isfinite(images).all()
    assert (images >= 0).all()
    assert (images.sum(dim=(-2, -1)) > 0).all()
    assert ((images[1:] - images[:-1]).abs().sum(dim=(-2, -1)) > 0).all()

    model.simulator.segment.Q1.misalignment = torch.zeros(2)
    model.set({"Q1_k": dataset["quadrupole_k1"][-1]})
    aligned_image = model.get(["screen_image"])["screen_image"]
    assert not torch.equal(images[-1], aligned_image)


def test_get_trainable_parameters(model):
    assert get_trainable_parameters(model) == []
    quadrupole = model.simulator.segment.Q1
    screen = model.simulator.segment.SCR1
    quadrupole.misalignment = torch.nn.Parameter(torch.zeros(2))
    screen.misalignment = torch.nn.Parameter(torch.zeros(2))
    screen.pixel_size = torch.nn.Parameter(screen.pixel_size, requires_grad=False)
    quadrupole.k1.requires_grad_(True)
    model.shared_offset = quadrupole.misalignment

    parameters = get_trainable_parameters(model)
    assert len(parameters) == 2
    assert {id(parameter) for parameter in parameters} == {
        id(quadrupole.misalignment),
        id(screen.misalignment),
    }
    quadrupole.misalignment.requires_grad_(False)
    screen.misalignment.requires_grad_(False)
    assert get_trainable_parameters(model) == []


def test_calibration_single_step(quadrupole_scan_dataset, model):
    dataset = quadrupole_scan_dataset
    original_data = {name: value.clone() for name, value in dataset.items()}
    original_state = {name: value.clone() for name, value in model.state_dict().items()}
    fitting_model = deepcopy(model)
    assert fitting_model.simulator.segment is not model.simulator.segment
    source_beam = model.simulator.beam_distribution.particles
    fitting_beam = fitting_model.simulator.beam_distribution.particles
    assert source_beam.data_ptr() != fitting_beam.data_ptr()
    initial_beam = fitting_beam.clone()
    fixed_geometry = [
        fitting_model.simulator.segment.Q1.length,
        fitting_model.simulator.segment.D1.length,
        fitting_model.simulator.segment.SCR1.pixel_size,
        fitting_model.simulator.segment.SCR1.misalignment,
    ]
    original_geometry = [value.clone() for value in fixed_geometry]
    offset = torch.nn.Parameter(
        torch.zeros_like(fitting_model.simulator.segment.Q1.misalignment)
    )
    fitting_model.simulator.segment.Q1.misalignment = offset
    assert (
        dict(fitting_model.simulator.segment.Q1.named_parameters())["misalignment"]
        is offset
    )
    assert any(parameter is offset for parameter in fitting_model.parameters())
    assert offset.data_ptr() != model.simulator.segment.Q1.misalignment.data_ptr()
    optimizer = torch.optim.Adam(get_trainable_parameters(fitting_model), lr=1e-4)
    scale = dataset["images"].abs().max()
    assert torch.isfinite(scale) and scale > 0

    def image_loss(prediction, target):
        return torch.nn.functional.mse_loss(prediction / scale, target / scale)

    history = calibrate_model(
        fitting_model,
        {"Q1_k": dataset["quadrupole_k1"]},
        {"screen_image": dataset["images"]},
        optimizer,
        steps=1,
        loss_fn=image_loss,
    )
    assert optimizer.param_groups[0]["params"][0] is offset
    assert fitting_model.simulator.segment.Q1.misalignment is offset
    assert len(history) == 2
    assert all(isinstance(loss, float) for loss in history)
    assert torch.isfinite(torch.tensor(history)).all()
    assert offset.grad is not None
    assert torch.isfinite(offset.grad).all()
    assert (offset.grad != 0).all()
    assert (offset.detach() != 0).all()
    with torch.no_grad():
        final_losses = []
        for strength, target in zip(dataset["quadrupole_k1"], dataset["images"]):
            fitting_model.set({"Q1_k": strength})
            final_losses.append(
                image_loss(fitting_model.get(["screen_image"])["screen_image"], target)
            )
    assert history[-1] == pytest.approx(torch.stack(final_losses).sum().item())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original_state[name], equal_nan=True)
    for name, value in dataset.items():
        torch.testing.assert_close(value, original_data[name])
    torch.testing.assert_close(fitting_beam, initial_beam)
    for value, original in zip(fixed_geometry, original_geometry):
        torch.testing.assert_close(value, original)


def test_transform_and_misalignment_calibration(model):
    model.simulator.segment.SCR1.pixel_size = torch.tensor([2e-4, 2e-4])
    reference = deepcopy(model)
    reference.simulator.segment.Q1.misalignment = torch.tensor([1e-3, -2e-3])
    # Cheetah's current complex-sqrt backward returns NaN at exactly k1=0.
    strengths = torch.linspace(-2.0, 2.0, 8)
    images = []
    for strength in strengths:
        reference.set({"Q1_k": 1.1 * strength + 0.15})
        images.append(reference.get(["screen_image"])["screen_image"].detach().clone())
    images = torch.stack(images)
    model.simulator.segment.Q1.misalignment = torch.nn.Parameter(torch.zeros(2))
    wrapper = TorchModelWithTransforms(model, {"Q1_k": TorchAffineTransform()})
    transform = wrapper.transforms["Q1_k"]
    optimizer = torch.optim.Adam(
        [
            {"params": [model.simulator.segment.Q1.misalignment], "lr": 1e-4},
            {"params": wrapper.transform_parameters, "lr": 1e-2},
        ]
    )
    image_scale = images.abs().max()
    history = calibrate_model(
        wrapper,
        {"Q1_k": strengths},
        {"screen_image": images},
        optimizer,
        steps=150,
        loss_fn=lambda prediction, target: torch.nn.functional.mse_loss(
            prediction / image_scale, target / image_scale
        ),
    )
    assert history[-1] < history[0] * 0.1
    assert transform.scale.item() != 1.0
    assert transform.offset.item() != 0.0
    for parameter in get_trainable_parameters(wrapper):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert (parameter.grad != 0).all()
    strength = torch.tensor(0.5, requires_grad=True)
    wrapper.set({"Q1_k": strength})
    torch.testing.assert_close(model.simulator.segment.Q1.k1, transform(strength))
    wrapper.get(["screen_image"])["screen_image"].square().sum().backward()
    assert strength.grad is not None and torch.isfinite(strength.grad)


def test_svi_misalignment(quadrupole_scan_dataset, model):
    import pyro
    import pyro.distributions as dist
    from pyro.nn import PyroSample
    from lume_applications.model_calibration.svi import (
        BayesianModel,
        infer_model_svi,
        predict_model_svi,
        _ObservationModel,
    )

    dataset = quadrupole_scan_dataset
    fitting_model = BayesianModel(
        deepcopy(model),
        {"misalignment": "simulator.segment.Q1.misalignment"},
    )
    fitting_model.misalignment = PyroSample(
        dist.Normal(torch.zeros(2), torch.full((2,), 3e-3)).to_event(1)
    )
    inputs = {"Q1_k": dataset["quadrupole_k1"]}
    targets = {"screen_image": dataset["images"]}
    noise_scales = {"screen_image": 0.05 * dataset["images"].max()}
    with pyro.get_param_store().scope(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        marker = pyro.param("unrelated", torch.tensor(1.0))
        observation_model = _ObservationModel(
            fitting_model, inputs, targets, noise_scales
        )
        trace = pyro.poutine.trace(observation_model).get_trace()
        latents = [
            name
            for name, site in trace.nodes.items()
            if site["type"] == "sample" and not site["is_observed"]
        ]
        assert len(latents) == 1
        assert (
            len([site for site in trace.nodes.values() if site.get("is_observed")]) == 9
        )
        torch.testing.assert_close(
            fitting_model.model.simulator.segment.Q1.misalignment,
            trace.nodes[latents[0]]["value"],
        )
        result = infer_model_svi(
            fitting_model,
            inputs,
            targets,
            noise_scales,
            steps=2,
            num_samples=8,
            init_scale=1e-4,
            optimizer=pyro.optim.Adam({"lr": 1e-4}),
        )
        images = predict_model_svi(
            fitting_model,
            inputs,
            ["screen_image"],
            result.posterior_samples,
            num_samples=2,
        )["screen_image"]
        assert images.shape == (2, 9, 64, 64)
        assert not images.requires_grad
        assert torch.isfinite(images).all()
        known_images = predict_model_svi(
            fitting_model,
            inputs,
            ["screen_image"],
            {
                "model.misalignment": torch.stack(
                    [
                        dataset["quadrupole_offset_m"],
                        torch.zeros(2),
                    ]
                )
            },
        )["screen_image"]
        torch.testing.assert_close(
            known_images[0], dataset["images"], atol=0, rtol=1e-5
        )
        assert not torch.equal(known_images[0], known_images[1])
        assert list(pyro.get_param_store().keys()) == ["unrelated"]
        assert pyro.param("unrelated") is marker
    assert len(result.losses) == 2
    assert torch.isfinite(torch.tensor(result.losses)).all()
    assert len(result.posterior_samples) == 1
    samples = next(iter(result.posterior_samples.values()))
    assert samples.shape == (8, 2)
    assert torch.isfinite(samples).all()
    assert (samples.std(dim=0) > 0).all()
    torch.testing.assert_close(
        model.simulator.segment.Q1.misalignment, dataset["quadrupole_offset_m"]
    )


@pytest.mark.parametrize(
    "inputs, targets, steps, message",
    [
        ({}, {"screen_image": torch.zeros(1, 64, 64)}, 1, "nonempty"),
        ({"Q1_k": torch.ones(1)}, {}, 1, "nonempty"),
        (
            {"Q1_k": torch.ones(2)},
            {"screen_image": torch.zeros(1, 64, 64)},
            1,
            "sample counts",
        ),
        (
            {"Q1_k": torch.ones(0)},
            {"screen_image": torch.zeros(0, 64, 64)},
            1,
            "sample counts",
        ),
        (
            {"Q1_k": torch.tensor(1.0)},
            {"screen_image": torch.zeros(1, 64, 64)},
            1,
            "sample dimension",
        ),
        (
            {"Q1_k": torch.ones(1)},
            {"screen_image": torch.zeros(1, 64, 64)},
            0,
            "positive integer",
        ),
        (
            {"Q1_k": torch.ones(1)},
            {"screen_image": torch.zeros(1, 1, 64)},
            1,
            "target shape",
        ),
    ],
)
def test_calibration_invalid_data(model, inputs, targets, steps, message):
    offset = torch.nn.Parameter(torch.zeros(2))
    model.simulator.segment.Q1.misalignment = offset
    optimizer = torch.optim.SGD([offset], lr=1e-4)
    with pytest.raises(ValueError, match=message):
        calibrate_model(model, inputs, targets, optimizer, steps=steps)
    torch.testing.assert_close(offset.detach(), torch.zeros(2))


@pytest.fixture
def additive_model():
    class AdditiveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(0.0))
            self.gain = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)

        def set(self, inputs):
            self.prediction = (
                self.gain * inputs["first"] + inputs["second"] + self.offset
            )

        def get(self, names):
            outputs = {"value": self.prediction, "double": 2 * self.prediction}
            return {name: outputs[name] for name in names}

    return AdditiveModel()


@pytest.mark.parametrize("samples", [1, 3])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_calibration_batches_set_get_without_changing_loss(
    additive_model, samples, reduction
):
    inputs = {
        "first": torch.arange(samples * 2, dtype=torch.float32).reshape(samples, 2),
        "second": torch.ones(samples, 2),
    }
    targets = {"value": torch.zeros(samples, 2), "double": torch.ones(samples, 2)}

    def loss_fn(prediction, target):
        return torch.nn.functional.mse_loss(prediction, target, reduction=reduction)

    calibration = CalibrationModule(
        additive_model,
        inputs,
        targets,
        torch.optim.SGD([additive_model.offset], lr=0.01),
        loss_fn=loss_fn,
        loss_weights={"double": 0.25},
    )
    expected_prediction = inputs["first"] + inputs["second"] + additive_model.offset
    expected = sum(
        loss_fn(prediction, target) + 0.25 * loss_fn(2 * prediction, double_target)
        for prediction, target, double_target in zip(
            expected_prediction, targets["value"], targets["double"], strict=True
        )
    )
    expected_gradient = torch.autograd.grad(expected, additive_model.offset)[0]
    with (
        patch.object(additive_model, "set", wraps=additive_model.set) as set_values,
        patch.object(additive_model, "get", wraps=additive_model.get) as get_values,
    ):
        total, _ = calibration.evaluate_loss(calibration.inputs, calibration.targets)
    set_values.assert_called_once()
    get_values.assert_called_once_with(["value", "double"])
    for name in inputs:
        torch.testing.assert_close(set_values.call_args.args[0][name], inputs[name])
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(
        torch.autograd.grad(total, additive_model.offset)[0], expected_gradient
    )


@pytest.mark.parametrize("use_trainer", [False, True])
@pytest.mark.parametrize(
    "loss_weights, expected_terms",
    [
        (None, {"value": 8.0, "double": 32.0}),
        ({"double": 0.25}, {"value": 8.0, "double": 8.0}),
        ({"value": 0.0}, {"value": 0.0, "double": 32.0}),
    ],
)
def test_calibration_default_loss(
    additive_model, use_trainer, loss_weights, expected_terms
):
    inputs = {
        "first": torch.tensor([1.0, 2.0], requires_grad=True),
        "second": torch.tensor([3.0, 4.0], requires_grad=True),
    }
    targets = {
        "value": torch.tensor([6.0, 8.0], requires_grad=True),
        "double": torch.tensor([12.0, 16.0], requires_grad=True),
    }
    initial_loss = sum(expected_terms.values())
    optimizer = torch.optim.SGD([additive_model.offset], lr=1.0 / initial_loss)
    if use_trainer:
        calibration = CalibrationModule(
            additive_model,
            inputs,
            targets,
            optimizer,
            loss_weights=loss_weights,
        )
        total_loss, target_losses = calibration.evaluate_loss(
            calibration.inputs, calibration.targets
        )
        assert total_loss.item() == pytest.approx(initial_loss)
        assert {
            name: loss.item() for name, loss in target_losses.items()
        } == expected_terms
        assert all(loss.requires_grad for loss in target_losses.values())
        assert torch.autograd.grad(total_loss, additive_model.offset)[
            0
        ].item() == pytest.approx(-initial_loss)
        trainer = Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=2,
            max_epochs=-1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(calibration)
        history = calibration.loss_history.copy()
        assert calibration.automatic_optimization
        assert trainer.global_step == 2
        assert "train_loss" in trainer.callback_metrics
        for name, values in calibration.target_loss_history.items():
            assert values == pytest.approx(
                [expected_terms[name] * factor for factor in (1.0, 0.25, 0.0625)]
            )
            assert all(isinstance(value, float) for value in values)
            assert trainer.callback_metrics[
                f"train_loss/{name}"
            ].item() == pytest.approx(values[-2])
        assert history == pytest.approx(
            [
                sum(contributions)
                for contributions in zip(*calibration.target_loss_history.values())
            ]
        )
        calibration.on_train_start()
        assert calibration.loss_history == []
        assert calibration.target_loss_history == {"value": [], "double": []}
    else:
        history = calibrate_model(
            additive_model,
            inputs,
            targets,
            optimizer,
            steps=2,
            loss_weights=loss_weights,
        )
    assert history == pytest.approx(
        [initial_loss * factor for factor in (1.0, 0.25, 0.0625)]
    )
    assert additive_model.offset.item() == pytest.approx(1.5)
    assert additive_model.gain.item() == 1.0
    assert additive_model.gain.grad is None
    assert all(value.grad is None for value in [*inputs.values(), *targets.values()])


@pytest.mark.parametrize(
    "weights, message",
    [
        ({"missing": 1.0}, "unknown target"),
        ({"value": -1.0}, "finite nonnegative"),
        ({"value": float("nan")}, "finite nonnegative"),
        ({"value": float("inf")}, "finite nonnegative"),
        ({"value": True}, "finite nonnegative"),
        ({"value": "1"}, "finite nonnegative"),
        ({"value": 0.0, "double": 0.0}, "at least one"),
    ],
)
def test_calibration_invalid_loss_weights(additive_model, weights, message):
    optimizer = torch.optim.SGD([additive_model.offset], lr=0.01)
    with pytest.raises(ValueError, match=message):
        CalibrationModule(
            additive_model,
            {"first": torch.ones(1), "second": torch.ones(1)},
            {"value": torch.zeros(1), "double": torch.zeros(1)},
            optimizer,
            loss_weights=weights,
        )


def test_calibration_copies_loss_weights(additive_model):
    weights = {"double": 0.25}
    calibration = CalibrationModule(
        additive_model,
        {"first": torch.ones(1), "second": torch.ones(1)},
        {"value": torch.zeros(1), "double": torch.zeros(1)},
        torch.optim.SGD([additive_model.offset], lr=0.01),
        loss_weights=weights,
    )
    weights["double"] = 100.0
    total, terms = calibration.evaluate_loss(calibration.inputs, calibration.targets)
    assert calibration.loss_weights == {"value": 1.0, "double": 0.25}
    assert total.item() == pytest.approx(8.0)
    assert {name: term.item() for name, term in terms.items()} == {
        "value": 4.0,
        "double": 4.0,
    }


@pytest.fixture
def bayesian_additive_model(additive_model):
    import pyro.distributions as dist
    from pyro.nn import PyroSample
    from lume_applications.model_calibration.svi import BayesianModel

    model = BayesianModel(additive_model, {"offset": "offset"})
    model.offset = PyroSample(dist.Normal(torch.tensor(0.0), torch.tensor(1.0)))
    return model


@pytest.mark.parametrize("batched", [False, True])
def test_svi_predictions(bayesian_additive_model, batched):
    from lume_applications.model_calibration.svi import predict_model_svi

    inputs = {
        "first": torch.tensor([1.0, 2.0], requires_grad=True),
        "second": torch.tensor([3.0, 4.0], requires_grad=True),
    }
    draws = {"model.offset": torch.tensor([0.0, 1.0, 2.0], requires_grad=True)}
    prior = bayesian_additive_model._pyro_samples["offset"]
    prior_mean = prior.mean.clone()
    predictions = predict_model_svi(
        bayesian_additive_model,
        inputs,
        ["value", "double"],
        draws,
        num_samples=2,
        batched=batched,
    )
    expected = torch.tensor([[4.0, 6.0], [5.0, 7.0]])
    torch.testing.assert_close(predictions["value"], expected)
    torch.testing.assert_close(predictions["double"], 2 * expected)
    assert all(not value.requires_grad for value in predictions.values())
    torch.testing.assert_close(
        draws["model.offset"].detach(), torch.tensor([0.0, 1.0, 2.0])
    )
    torch.testing.assert_close(inputs["first"].detach(), torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(inputs["second"].detach(), torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(prior.mean, prior_mean)
    assert all(value.grad is None for value in [*inputs.values(), *draws.values()])


@pytest.mark.parametrize(
    "samples, num_samples, message",
    [
        ({}, None, "latent sites"),
        ({"model.wrong": torch.zeros(2)}, None, "latent sites"),
        ({"model.offset": torch.zeros(0)}, None, "draw counts"),
        ({"model.offset": torch.tensor(0.0)}, None, "draw dimension"),
        ({"model.offset": torch.zeros(2)}, 3, "num_samples"),
        ({"model.offset": torch.zeros(2)}, 0, "num_samples"),
    ],
)
def test_svi_prediction_invalid_samples(
    bayesian_additive_model, samples, num_samples, message
):
    from lume_applications.model_calibration.svi import predict_model_svi

    with pytest.raises(ValueError, match=message):
        predict_model_svi(
            bayesian_additive_model,
            {"first": torch.zeros(1), "second": torch.zeros(1)},
            ["value"],
            samples,
            num_samples=num_samples,
        )


@pytest.mark.parametrize("batched", [False, True])
def test_svi_gaussian_posterior(bayesian_additive_model, batched):
    import pyro
    from lume_applications.model_calibration.svi import infer_model_svi

    prior = bayesian_additive_model._pyro_samples["offset"]
    prior_mean = prior.mean.clone()
    prior_scale = prior.stddev.clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        result = infer_model_svi(
            bayesian_additive_model,
            {"first": torch.zeros(2), "second": torch.zeros(2)},
            {"value": torch.full((2,), 2.0)},
            {"value": 0.5},
            steps=2000,
            num_samples=2000,
            init_scale=0.2,
            optimizer=pyro.optim.Adam({"lr": 0.01}),
            batched=batched,
        )
    samples = result.posterior_samples["model.offset"]
    assert samples.shape == (2000,)
    assert not samples.requires_grad
    assert samples.mean().item() == pytest.approx(16 / 9, abs=0.15)
    assert samples.std().item() == pytest.approx(1 / 3, abs=0.1)
    assert sum(result.losses[-50:]) < sum(result.losses[:50])
    assert "offset" not in dict(bayesian_additive_model.model.named_parameters())
    torch.testing.assert_close(prior.mean, prior_mean)
    torch.testing.assert_close(prior.stddev, prior_scale)


def test_svi_discovers_nested_parameters_and_aliases():
    import pyro
    import pyro.distributions as dist
    from lume_applications.model_calibration.svi import (
        BayesianModel,
        infer_model_svi,
        predict_model_svi,
    )

    class NestedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = torch.nn.Sequential(torch.nn.Linear(2, 1))
            self.transforms = torch.nn.ModuleDict(
                {"QUAD:BCTRL": TorchAffineTransform()}
            )
            self.shared_weight = self.network[0].weight
            self.network[0].bias.requires_grad_(False)
            self.register_buffer("fixed", torch.ones(1, requires_grad=True))

        def set(self, inputs):
            self.prediction = self.transforms["QUAD:BCTRL"](self.network(inputs["x"]))

        def get(self, names):
            return {"y": self.prediction}

    raw = NestedModel().double()
    expected = {n for n, p in raw.named_parameters() if p.requires_grad}
    seen = []

    def prior_fn(name, value):
        seen.append(name)
        assert not value.requires_grad
        return dist.Normal(value, torch.full_like(value, 0.2))

    model = BayesianModel.from_parameters(raw, prior_fn)
    assert set(seen) == expected == set(model.parameter_paths.values())
    assert len(seen) == 3
    frozen = raw.network[0].bias.detach().clone()
    with pyro.get_param_store().scope(), torch.random.fork_rng(devices=[]):
        pyro.param("unrelated", torch.tensor(3.0))
        torch.manual_seed(3)
        result = infer_model_svi(
            model,
            {"x": torch.ones(3, 2, dtype=torch.float64)},
            {"y": torch.zeros(3, 1, dtype=torch.float64)},
            {"y": 0.2},
            steps=3,
            num_samples=4,
            batched=True,
        )
        assert list(pyro.get_param_store()) == ["unrelated"]
        predictions = predict_model_svi(
            model,
            {"x": torch.ones(3, 2, dtype=torch.float64)},
            ["y"],
            result.posterior_samples,
            batched=True,
        )
    assert predictions["y"].shape == (4, 3, 1)
    assert raw.shared_weight is raw.network[0].weight
    assert raw.network[0].weight.dtype == torch.float64
    torch.testing.assert_close(raw.network[0].bias, frozen)
    assert not any(p.requires_grad for p in raw.parameters())
    assert result.guide_state is not None
    assert any(
        not torch.equal(loc, model._pyro_samples[name].mean)
        for name, loc in result.guide_state["locs"].items()
    )


def test_svi_batched_likelihood_and_gradients(bayesian_additive_model):
    import pyro
    from lume_applications.model_calibration.svi import _ObservationModel

    inputs = {"first": torch.arange(6.0).reshape(3, 2), "second": torch.ones(3, 2)}
    targets = {"value": torch.zeros(3, 2), "double": torch.ones(3, 2)}
    log_probs, gradients = [], []
    for batched in (False, True):
        value = torch.tensor(0.3, requires_grad=True)
        observation = _ObservationModel(
            bayesian_additive_model,
            inputs,
            targets,
            {"value": 0.4, "double": 0.7},
            batched=batched,
        )
        with (
            pyro.get_param_store().scope(),
            patch.object(
                bayesian_additive_model.model,
                "set",
                wraps=bayesian_additive_model.model.set,
            ) as set_model,
        ):
            trace = pyro.poutine.trace(
                pyro.poutine.condition(observation, data={"model.offset": value})
            ).get_trace()
            log_prob = trace.log_prob_sum()
            log_probs.append(log_prob.detach())
            gradients.append(torch.autograd.grad(log_prob, value)[0])
        assert set_model.call_count == (1 if batched else 3)
    torch.testing.assert_close(*log_probs)
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize("positive", [False, True])
def test_svi_guide_roundtrip_and_future_prior(additive_model, tmp_path, positive):
    import pyro
    import pyro.distributions as dist
    from lume_applications.model_calibration.svi import BayesianModel, infer_model_svi

    initial = deepcopy(additive_model)

    def prior_fn(name, value):
        distribution = dist.LogNormal if positive else dist.Normal
        return distribution(torch.zeros_like(value), torch.ones_like(value))

    model = BayesianModel.from_parameters(additive_model, prior_fn)
    result = infer_model_svi(
        model,
        {"first": torch.zeros(2), "second": torch.zeros(2)},
        {"value": torch.ones(2)},
        {"value": 0.2},
        steps=5,
        num_samples=3,
        batched=True,
    )
    path = tmp_path / "guide.pt"
    torch.save(result.guide_state, path)
    state = torch.load(path, weights_only=True)
    restored = BayesianModel.from_parameters(initial, prior_fn)
    distributions = restored.posterior_distributions(state)
    loc, scale = state["locs"]["parameter_0"], state["scales"]["parameter_0"]
    expected = (dist.LogNormal if positive else dist.Normal)(loc, scale)
    values = torch.tensor([0.1, 0.5, 1.0])
    torch.testing.assert_close(
        distributions["parameter_0"].log_prob(values), expected.log_prob(values)
    )
    restored.load_posterior(state)
    with pyro.get_param_store().scope():
        restored.bind_parameters()
        if positive:
            assert initial.offset > 0
    updated = infer_model_svi(
        restored,
        {"first": torch.zeros(1), "second": torch.zeros(1)},
        {"value": torch.ones(1)},
        {"value": 0.2},
        steps=2,
        num_samples=2,
        batched=True,
    )
    assert updated.posterior_samples["model.parameter_0"].shape == (2,)
    with pytest.raises(ValueError, match="parameter_paths"):
        restored.load_posterior({**state, "parameter_paths": {}})


@pytest.mark.parametrize("kind", ["shape", "type", "discrete", "empty"])
def test_svi_discovery_rejects_invalid_priors(additive_model, kind):
    import pyro.distributions as dist
    from lume_applications.model_calibration.svi import BayesianModel

    if kind == "empty":
        additive_model.offset.requires_grad_(False)
    priors = {
        "shape": dist.Normal(torch.zeros(2), torch.ones(2)),
        "type": None,
        "discrete": dist.Bernoulli(torch.tensor(0.5)),
        "empty": dist.Normal(0.0, 1.0),
    }
    with pytest.raises(
        TypeError if kind == "type" else ValueError,
        match={
            "shape": "shape",
            "type": "distribution",
            "discrete": "continuous",
            "empty": "trainable",
        }[kind],
    ):
        BayesianModel.from_parameters(additive_model, lambda name, value: priors[kind])


@pytest.mark.parametrize("noise_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_svi_invalid_noise(bayesian_additive_model, noise_scale):
    from lume_applications.model_calibration.svi import infer_model_svi

    with pytest.raises(ValueError, match="noise scales"):
        infer_model_svi(
            bayesian_additive_model,
            {"first": torch.zeros(1), "second": torch.zeros(1)},
            {"value": torch.zeros(1)},
            {"value": noise_scale},
            steps=1,
        )


def test_svi_requires_prior(additive_model):
    from lume_applications.model_calibration.svi import BayesianModel, infer_model_svi

    with pytest.raises(ValueError, match="PyroSample"):
        infer_model_svi(
            BayesianModel(additive_model, {"offset": "offset"}),
            {"first": torch.zeros(1), "second": torch.zeros(1)},
            {"value": torch.zeros(1)},
            {"value": 1.0},
            steps=1,
        )


@pytest.mark.parametrize(
    "loss_fn, message",
    [
        (lambda prediction, target: prediction.square().reshape(1), "scalar tensor"),
        (lambda prediction, target: prediction * float("nan"), "loss must be finite"),
        (lambda prediction, target: prediction.detach(), "disconnected"),
        (lambda prediction, target: prediction.sqrt(), "gradients must be finite"),
    ],
)
def test_calibration_invalid_loss(additive_model, loss_fn, message):
    optimizer = torch.optim.SGD([additive_model.offset], lr=0.1)
    with pytest.raises(ValueError, match=message):
        calibrate_model(
            additive_model,
            {"first": torch.zeros(1), "second": torch.zeros(1)},
            {"value": torch.zeros(1)},
            optimizer,
            steps=1,
            loss_fn=loss_fn,
        )
    assert additive_model.offset.item() == 0.0


def test_calibration_disconnected_parameter(additive_model):
    unrelated = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([additive_model.offset, unrelated], lr=0.1)
    with pytest.raises(ValueError, match="optimizer parameter is disconnected"):
        calibrate_model(
            additive_model,
            {"first": torch.ones(1), "second": torch.zeros(1)},
            {"value": torch.zeros(1)},
            optimizer,
            steps=1,
        )
    assert additive_model.offset.item() == 0.0


def test_model_tracks_to_screen(model):
    assert [element.name for element in model.simulator.segment.elements] == [
        "Q1",
        "D1",
        "SCR1",
    ]

    model.set({"Q1_k": torch.tensor(2.0)})

    values = model.get(["Q1_k", "screen_image"])
    assert values["Q1_k"] == torch.tensor(2.0)
    image = values["screen_image"]
    assert image.shape == (64, 64)
    assert torch.isfinite(image).all()
    assert image.sum() > 0
