import math

import pytest
import torch

from lume_applications.online_control import (
    GeneralizedTaylorPrior,
    evaluate_prior_mean,
    find_model_optimum,
)
from lume_applications.tests.test_prior_mean import AnalyticModel

pd = pytest.importorskip("pandas")


@pytest.fixture
def botorch_optim():
    return pytest.importorskip("botorch.optim")


@pytest.mark.parametrize("target", [[0.3, -0.4], [4.0, -4.0]])
@pytest.mark.parametrize("batched", [True, False])
def test_model_optimum_respects_bounds_order_and_preserves_model(
    target, batched, botorch_optim
):
    target = torch.tensor(target, dtype=torch.float64)
    initial = torch.tensor([0.8, 1.2], dtype=torch.float64)
    model = AnalyticModel(
        lambda x: (x.movedim(0, -1) - target).square().movedim(-1, 0), initial, 2
    )
    optimum = find_model_optimum(
        model,
        ["x1", "x0"],
        model.output_names,
        lambda outputs: sum(outputs.values()),
        {"x0": [-1.0, 1.0], "x1": [-2.0, 2.0]},
        batched=batched,
    )
    expected = target.clamp(torch.tensor([-1.0, -2.0]), torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(
        torch.stack([optimum["x0"], optimum["x1"]]), expected, atol=5e-6, rtol=1e-4
    )
    assert not any(value.requires_grad for value in optimum.values())
    state = model.get(model.input_names)
    torch.testing.assert_close(
        torch.stack([state[name] for name in model.input_names]),
        initial,
        atol=5e-6,
        rtol=1e-4,
    )


def test_model_optimum_accepts_explicit_start_without_mutating_it(botorch_optim):
    model = AnalyticModel(
        lambda x: x.square(), torch.tensor([5.0], dtype=torch.float64), 1
    )
    start = {"x0": torch.tensor(0.5, dtype=torch.float64, requires_grad=True)}
    optimum = find_model_optimum(
        model,
        model.input_names,
        model.output_names,
        lambda outputs: outputs["y0"],
        {"x0": [-1.0, 1.0]},
        x0=start,
    )
    assert optimum["x0"].item() == pytest.approx(0.0, abs=1e-5)
    assert start["x0"].item() == 0.5
    assert start["x0"].grad is None
    assert model.get(["x0"])["x0"].item() == 5.0


def test_model_optimum_normalizes_controls_with_different_scales(botorch_optim):
    scales = torch.tensor([1e-6, 1e6], dtype=torch.float64)
    target = torch.tensor([0.3, 0.7], dtype=torch.float64)
    model = AnalyticModel(
        lambda x: (x.movedim(0, -1) / scales - target).square().movedim(-1, 0),
        scales * torch.tensor([0.8, 0.2], dtype=torch.float64),
        2,
    )
    optimum = find_model_optimum(
        model,
        model.input_names,
        model.output_names,
        lambda outputs: sum(outputs.values()),
        {"x0": [0.0, 1e-6], "x1": [0.0, 1e6]},
        n_restarts=1,
        max_iter=20,
    )
    torch.testing.assert_close(
        torch.stack([optimum[name] for name in model.input_names]) / scales, target
    )


@pytest.mark.parametrize("batched", [True, False])
def test_model_optimum_warns_and_retains_start_when_optimizer_returns_worse(
    batched, monkeypatch, botorch_optim
):
    model = AnalyticModel(lambda x: x.square(), torch.ones(1, dtype=torch.float64), 1)
    start = {"x0": torch.tensor(0.25, dtype=torch.float64, requires_grad=True)}

    def worse_candidate(*args, **kwargs):
        return torch.tensor([[0.9]], dtype=torch.float64), torch.tensor(1000.0)

    monkeypatch.setattr(botorch_optim, "optimize_acqf", worse_candidate)
    with pytest.warns(RuntimeWarning, match="worse.*returning initial inputs"):
        optimum = find_model_optimum(
            model,
            model.input_names,
            model.output_names,
            lambda outputs: outputs["y0"],
            {"x0": [-1.0, 1.0]},
            x0=start,
            batched=batched,
        )
    torch.testing.assert_close(optimum["x0"], start["x0"])
    assert not optimum["x0"].requires_grad
    assert start["x0"].grad is None
    assert model.get(["x0"])["x0"].item() == 1.0


@pytest.mark.parametrize(
    "objective, message",
    [
        (lambda y: y["y0"] * float("nan"), "finite"),
        (lambda y: y["y0"].unsqueeze(0), "finite"),
        (lambda y: y["y0"].detach(), "disconnected"),
        (lambda y: y["y0"].sqrt(), "gradients must be finite"),
    ],
)
@pytest.mark.parametrize("batched", [True, False])
def test_model_optimum_rejects_invalid_objective_or_gradient(
    objective, message, batched, botorch_optim
):
    model = AnalyticModel(lambda x: x, torch.zeros(1, dtype=torch.float64), 1)
    with pytest.raises(ValueError, match=message):
        find_model_optimum(
            model,
            model.input_names,
            model.output_names,
            objective,
            {"x0": [-1.0, 1.0]},
            batched=batched,
        )


def test_model_optimum_batches_by_default_and_preserves_acquisition_gradients(
    monkeypatch, botorch_optim
):
    evaluations = []

    def response(x):
        evaluations.append(x.shape)
        return x.square()

    model = AnalyticModel(response, torch.zeros(2, dtype=torch.float64), 2)
    evaluations.clear()

    def check_optimization(function, **kwargs):
        assert evaluations == [(2, 1)]
        for shape in [(1, 2), (1, 1, 2), (3, 1, 2), (2, 3, 1, 2)]:
            points = (
                torch.linspace(0.1, 0.9, math.prod(shape), dtype=torch.float64)
                .reshape(shape)
                .requires_grad_()
            )
            before = len(evaluations)
            values = function(points)
            assert len(evaluations) == before + 1
            assert evaluations[-1] == (2, math.prod(shape[:-1]))
            physical_points = 2 * points - 1
            torch.testing.assert_close(
                values, -physical_points.square().sum(-1).squeeze(-1)
            )
            (gradient,) = torch.autograd.grad(values.sum(), points)
            torch.testing.assert_close(gradient, -4 * physical_points)
        return torch.full((1, 2), 0.5, dtype=torch.float64), torch.tensor(0.0)

    monkeypatch.setattr(botorch_optim, "optimize_acqf", check_optimization)
    find_model_optimum(
        model,
        model.input_names,
        model.output_names,
        lambda outputs: sum(outputs.values()),
        {"x0": [-1.0, 1.0], "x1": [-1.0, 1.0]},
    )


def test_model_optimum_scalar_only_mode_is_explicit(botorch_optim):
    def response(x):
        if x.ndim != 1:
            raise ValueError("scalar-only model")
        return x.square()

    model = AnalyticModel(response, torch.ones(1, dtype=torch.float64), 1)
    args = (
        model,
        model.input_names,
        model.output_names,
        lambda outputs: outputs["y0"],
        {"x0": [-2.0, 2.0]},
    )
    with pytest.raises(ValueError, match="scalar-only model"):
        find_model_optimum(*args)
    optimum = find_model_optimum(*args, batched=False, n_restarts=3)
    assert optimum["x0"].item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(
    "invalid_batch",
    [
        lambda values: values.sum(),
        lambda values: values.unsqueeze(-1),
        lambda values: values * float("inf"),
        lambda values: values.tolist(),
    ],
)
def test_model_optimum_rejects_invalid_batched_results(
    invalid_batch, monkeypatch, botorch_optim
):
    model = AnalyticModel(lambda x: x.square(), torch.ones(1, dtype=torch.float64), 1)

    def objective(outputs):
        values = outputs["y0"]
        return values if values.shape == (1,) else invalid_batch(values)

    def check_optimization(function, **kwargs):
        function(torch.ones(2, 1, 1, dtype=torch.float64))
        pytest.fail("Invalid batched objective was accepted")

    monkeypatch.setattr(botorch_optim, "optimize_acqf", check_optimization)
    with pytest.raises(ValueError, match=r"finite tensor with shape \(2,\)"):
        find_model_optimum(
            model, model.input_names, model.output_names, objective, {"x0": [-2.0, 2.0]}
        )


@pytest.mark.parametrize("n_restarts", [1, 7])
def test_model_optimum_seeds_botorch_with_start_and_propagates_errors(
    n_restarts, monkeypatch, botorch_optim
):
    model = AnalyticModel(lambda x: x.square(), torch.ones(1, dtype=torch.float64), 1)

    def fail_optimization(
        function,
        bounds,
        q,
        num_restarts,
        options,
        timeout_sec,
        batch_initial_conditions,
        **kwargs,
    ):
        assert num_restarts == n_restarts
        assert options == {"maxiter": 17}
        assert timeout_sec == 1.25
        assert q == 1
        torch.testing.assert_close(
            bounds, torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        )
        assert batch_initial_conditions.shape == (n_restarts, 1, 1)
        torch.testing.assert_close(
            batch_initial_conditions[0], torch.tensor([[0.75]], dtype=torch.float64)
        )
        assert torch.all(
            (batch_initial_conditions >= 0) & (batch_initial_conditions <= 1)
        )
        points = torch.tensor(
            [[[0.2]], [[0.8]]], dtype=torch.float64, requires_grad=True
        )
        values = function(points)
        physical_points = 4 * points - 2
        torch.testing.assert_close(values, -physical_points[:, 0, 0].square())
        (gradient,) = torch.autograd.grad(values.sum(), points)
        torch.testing.assert_close(gradient, -8 * physical_points)
        raise RuntimeError("BoTorch optimizer failed")

    monkeypatch.setattr(botorch_optim, "optimize_acqf", fail_optimization)
    with pytest.raises(RuntimeError, match="BoTorch optimizer failed"):
        find_model_optimum(
            model,
            model.input_names,
            model.output_names,
            lambda outputs: outputs["y0"],
            {"x0": [-2.0, 2.0]},
            n_restarts=n_restarts,
            max_iter=17,
            max_time=1.25,
        )


@pytest.mark.parametrize("limits", [[1.0, -1.0], [-1.0, float("inf")], [-1.0, 0.0]])
def test_model_optimum_rejects_invalid_bounds_or_start(limits, botorch_optim):
    model = AnalyticModel(lambda x: x.square(), torch.ones(1, dtype=torch.float64), 1)
    with pytest.raises(ValueError, match="bound"):
        find_model_optimum(
            model,
            model.input_names,
            model.output_names,
            lambda outputs: outputs["y0"],
            {"x0": limits},
        )


@pytest.mark.parametrize(
    "options",
    [
        {"n_restarts": 0},
        {"max_iter": 0},
        {"max_time": 0.0},
        {"max_time": float("nan")},
    ],
)
def test_model_optimum_rejects_invalid_optimizer_options(options, botorch_optim):
    model = AnalyticModel(lambda x: x.square(), torch.ones(1, dtype=torch.float64), 1)
    with pytest.raises(ValueError, match=next(iter(options))):
        find_model_optimum(
            model,
            model.input_names,
            model.output_names,
            lambda outputs: outputs["y0"],
            {"x0": [-2.0, 2.0]},
            **options,
        )


def test_prior_metrics_use_named_column_order_and_physical_units():
    data = pd.DataFrame(
        {"b": [1.0, 2.0, 3.0], "a": [2.0, 3.0, 5.0], "size": [5.0, 8.0, 13.0]},
        index=[4, 4, 10],
    )
    prior = GeneralizedTaylorPrior(
        torch.zeros(2), torch.tensor(0.0), torch.tensor([2.0, 1.0])
    )
    assert evaluate_prior_mean(prior, data, ["a", "b"], "size") == pytest.approx(
        {"mse": 0.0, "correlation": 1.0}
    )


def test_metrics_preserve_correlation_sign_and_accept_column_predictions():
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})

    def prior(x):
        assert not torch.is_grad_enabled()
        assert x.dtype == torch.float32
        return -x

    result = evaluate_prior_mean(prior, data, ["x"], "y", dtype=torch.float32)
    assert result == pytest.approx({"mse": 56 / 3, "correlation": -1.0})


def test_metrics_with_imperfect_correlation():
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 3.0, 2.0]})
    result = evaluate_prior_mean(lambda x: x[:, 0], data, ["x"], "y")
    assert result == pytest.approx({"mse": 2 / 3, "correlation": 0.5})


@pytest.mark.parametrize(
    "x,y",
    [([1.0], [2.0]), ([1.0, 1.0], [2.0, 3.0]), ([1.0, 2.0], [3.0, 3.0])],
)
def test_undefined_correlation_warns_but_returns_mse(x, y):
    data = pd.DataFrame({"x": x, "y": y})
    with pytest.warns(RuntimeWarning, match="Pearson correlation is undefined"):
        result = evaluate_prior_mean(lambda x: x[:, 0], data, ["x"], "y")
    assert math.isnan(result["correlation"])
    assert result["mse"] == pytest.approx(
        sum((a - b) ** 2 for a, b in zip(x, y, strict=True)) / len(x)
    )


@pytest.mark.parametrize(
    "prior",
    [
        lambda x: x[0, 0],
        lambda x: x.expand(-1, 2),
        lambda x: torch.full_like(x, float("nan")),
    ],
)
def test_rejects_invalid_predictions(prior):
    data = pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 3.0]})
    with pytest.raises(ValueError, match="prior"):
        evaluate_prior_mean(prior, data, ["x"], "y")


@pytest.mark.parametrize(
    "values",
    [
        {"x": [], "y": []},
        {"x": [float("nan")], "y": [1.0]},
        {"x": [1.0], "y": [float("inf")]},
    ],
)
def test_rejects_empty_or_nonfinite_measurements(values):
    with pytest.raises(ValueError, match="nonempty|finite"):
        evaluate_prior_mean(lambda x: x[:, 0], pd.DataFrame(values), ["x"], "y")


def test_missing_columns_raise():
    with pytest.raises(KeyError):
        evaluate_prior_mean(
            lambda x: x[:, 0], pd.DataFrame({"x": [1.0]}), ["x"], "missing"
        )
