from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import TYPE_CHECKING
import warnings

import torch
from lume.model import LUMEModel

from lume_applications.model_calibration.utils import validate_positive_integer

from lume_applications.online_control.prior_mean import GeneralizedLUMEPrior

if TYPE_CHECKING:
    import pandas as pd


@torch.enable_grad()
def find_model_optimum(
    model: LUMEModel,
    input_names: Sequence[str],
    output_names: Sequence[str],
    g: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    bounds: Mapping[str, Sequence[float]],
    *,
    x0: Mapping[str, torch.Tensor] | None = None,
    n_restarts: int = 20,
    max_iter: int = 1000,
    max_time: float | None = None,
    batched: bool = True,
) -> dict[str, torch.Tensor]:
    """Minimize ``g(model(x))`` using BoTorch's multistart ``optimize_acqf``.

    Parameters
    ----------
    model : LUMEModel
        The model to optimize.
    input_names : Sequence[str]
        Names of the model inputs to optimize.
    output_names : Sequence[str]
        Names of the model outputs used in the objective.
    g : Callable[[dict[str, torch.Tensor]], torch.Tensor]
        Objective function mapping model outputs to a scalar tensor.
    bounds : Mapping[str, Sequence[float]]
        Lower and upper bounds for each input.
    x0 : Mapping[str, torch.Tensor] | None, optional
        Initial guess for the inputs. If None, uses the current model inputs.
    n_restarts : int, optional
        Number of multistart restarts for the optimizer.
    max_iter : int, optional
        Maximum number of iterations for the optimizer.
    max_time : float | None, optional
        Maximum time allowed for the optimization. None disables the timeout.
    batched : bool, optional
        Whether to evaluate candidates in batches.


    Returns
    -------
    dict[str, torch.Tensor]
        The optimized input values as scalar tensors.

    Notes
    -----
    BoTorch maximizes the negative prior using bounded L-BFGS-B in normalized
    [0, 1] coordinates, with ``n_restarts`` restarts (the remaining starts are
    Sobol samples), ``max_iter`` iterations, and a ``max_time``-second timeout
    (None disables it). The model and objective still receive physical inputs.

    By default, ``batched=True`` evaluates all candidates in one model call:
    each model input is a tensor of shape ``(N,)`` and ``g`` must return a
    finite tensor of shape ``(N,)``, including when N is 1. Acquisition batch
    dimensions are flattened for the model and restored on return. Candidates
    must be evaluated independently. Use ``batched=False`` for scalar-only
    models/objectives; each candidate is then evaluated individually and
    ``g`` must return a finite scalar tensor. Batched evaluation errors
    propagate without automatic scalar fallback.

    """
    from botorch.acquisition import AcquisitionFunction
    from botorch.optim import optimize_acqf
    from botorch.utils.sampling import draw_sobol_samples
    from botorch.utils.transforms import normalize, unnormalize

    if not input_names or len(set(input_names)) != len(input_names):
        raise ValueError("input_names must be nonempty and unique")
    validate_positive_integer(n_restarts, "n_restarts")
    validate_positive_integer(max_iter, "max_iter")
    if max_time is not None and (not math.isfinite(max_time) or max_time <= 0):
        raise ValueError("max_time must be finite and positive")

    objective = GeneralizedLUMEPrior(model, list(input_names), list(output_names), g)
    initial = objective.model.get(list(input_names)) if x0 is None else x0
    if any(
        not isinstance(initial[name], torch.Tensor)
        or initial[name].ndim != 0
        or not initial[name].is_floating_point()
        for name in input_names
    ):
        raise ValueError("initial inputs must be scalar floating-point tensors")
    physical = torch.stack([initial[name] for name in input_names]).detach()
    limits = torch.as_tensor(
        [bounds[name] for name in input_names],
        dtype=physical.dtype,
        device=physical.device,
    )
    if limits.shape != (len(input_names), 2) or not torch.isfinite(limits).all():
        raise ValueError("bounds must contain finite (lower, upper) pairs")
    lower, upper = limits.unbind(dim=1)
    if not torch.all(lower < upper):
        raise ValueError("each lower bound must be strictly less than its upper bound")
    if (
        not torch.isfinite(physical).all()
        or torch.any(physical < lower)
        or torch.any(physical > upper)
    ):
        raise ValueError("initial inputs must be finite and inside bounds")

    def evaluate(point: torch.Tensor) -> torch.Tensor:
        value = objective(point)
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != point.shape[:-1]
            or not torch.isfinite(value).all()
        ):
            description = (
                "scalar tensor"
                if point.ndim == 1
                else f"tensor with shape {tuple(point.shape[:-1])} for batched inputs"
            )
            raise ValueError(f"model objective must return a finite {description}")
        return value

    point = physical.clone().requires_grad_(True)
    value = evaluate(point.unsqueeze(0) if batched else point)
    if not value.requires_grad:
        raise ValueError("model objective is disconnected from the inputs")
    (gradient,) = torch.autograd.grad(value.sum(), point, allow_unused=True)
    if gradient is None:
        raise ValueError("model objective is disconnected from the inputs")
    if not torch.isfinite(gradient).all():
        raise ValueError("model objective gradients must be finite")

    class NegativePrior(AcquisitionFunction):
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            points = unnormalize(X.reshape(-1, len(input_names)), limits.T)
            values = (
                evaluate(points)
                if batched
                else torch.stack([evaluate(point) for point in points])
            )
            return -values.reshape(X.shape[:-2])

    unit_bounds = torch.stack([torch.zeros_like(physical), torch.ones_like(physical)])
    starts = draw_sobol_samples(bounds=unit_bounds, n=n_restarts, q=1)
    starts[0, 0] = normalize(physical, limits.T)
    candidates, _ = optimize_acqf(
        NegativePrior(model=None),
        bounds=unit_bounds,
        q=1,
        num_restarts=n_restarts,
        batch_initial_conditions=starts,
        options={"maxiter": max_iter},
        timeout_sec=max_time,
    )
    optimum = candidates.squeeze(0)
    if (
        optimum.shape != physical.shape
        or not torch.isfinite(optimum).all()
        or torch.any(optimum < 0)
        or torch.any(optimum > 1)
    ):
        raise ValueError("optimizer returned invalid or out-of-bounds inputs")
    optimum = unnormalize(optimum, limits.T)
    with torch.no_grad():
        optimum_value = evaluate(optimum.unsqueeze(0) if batched else optimum)
    if optimum_value > value.detach():
        warnings.warn(
            f"Optimizer returned a worse objective ({optimum_value.item():.6g}) "
            f"than the initial value ({value.item():.6g}); returning initial inputs.",
            RuntimeWarning,
            stacklevel=2,
        )
        optimum = physical
    return {name: optimum[i].detach().clone() for i, name in enumerate(input_names)}


def evaluate_prior_mean(
    prior_mean: Callable[[torch.Tensor], torch.Tensor],
    data: pd.DataFrame,
    input_names: Sequence[str],
    objective_name: str,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate a scalar prior's MSE and Pearson correlation against Xopt data.

    Parameters
    ----------
    prior_mean : Callable[[torch.Tensor], torch.Tensor]
        The prior mean function to evaluate. It should accept an (N, D) tensor and return an (N,) or (N, 1) tensor.
    data : pd.DataFrame
        The dataset containing input and objective columns.
    input_names : Sequence[str]
        The names of the input columns in `data`.
    objective_name : str
        The name of the objective column in `data`.
    dtype : torch.dtype, optional
        The data type for the input and target tensors. Default is torch.float64.
    device : torch.device | str | None, optional
        The device on which to place the input and target tensors. Default is None (CPU).

    Returns
    -------
    dict[str, float]
        A dictionary containing the mean squared error ('mse') and
        Pearson correlation ('correlation') of the prior predictions against the data.

    """
    if not input_names or len(set(input_names)) != len(input_names):
        raise ValueError("input_names must be nonempty and unique")
    if data.empty:
        raise ValueError("measured data must be nonempty")
    if not data.columns.is_unique:
        raise ValueError("data columns must be unique")
    if not dtype.is_floating_point:
        raise ValueError("dtype must be floating point")

    inputs = torch.as_tensor(
        data.loc[:, list(input_names)].to_numpy(copy=True), dtype=dtype, device=device
    )
    targets = torch.as_tensor(
        data[objective_name].to_numpy(copy=True), dtype=dtype, device=device
    )
    if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise ValueError("inputs and measured targets must be finite")

    with torch.no_grad():
        predictions = prior_mean(inputs)
        if not isinstance(predictions, torch.Tensor):
            raise ValueError("prior_mean must return a tensor")
        if predictions.shape == (len(data), 1):
            predictions = predictions.squeeze(-1)
        if predictions.shape != targets.shape:
            raise ValueError("prior_mean must return shape (N,) or (N, 1)")
        if not predictions.is_floating_point() or not torch.isfinite(predictions).all():
            raise ValueError("prior predictions must be finite floating-point values")

        predictions = predictions.to(device=targets.device, dtype=torch.float64)
        targets = targets.to(dtype=torch.float64)
        mse = (predictions - targets).square().mean().item()
        if (
            len(data) < 2
            or torch.all(predictions == predictions[0])
            or torch.all(targets == targets[0])
        ):
            warnings.warn(
                "Pearson correlation is undefined for fewer than two measurements "
                "or constant predictions/targets.",
                RuntimeWarning,
                stacklevel=2,
            )
            correlation = float("nan")
        else:
            correlation = torch.corrcoef(torch.stack((predictions, targets)))[
                0, 1
            ].item()

    return {"mse": mse, "correlation": correlation}
