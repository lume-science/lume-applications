"""Sequential, derivative-free model calibration using Xopt Bayesian optimization."""

from collections.abc import Callable, Mapping, Sequence
import math
from numbers import Real
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from lume.model import LUMEModel
from xopt import Evaluator, VOCS, Xopt

from .transforms import AffineTransform, ModelWithTransforms, TorchAffineTransform
from .utils import validate_loss_weights, validate_positive_integer


def mean_squared_error(prediction: NDArray, target: NDArray) -> float:
    """Mean squared error within a single scan point's output."""
    return float(np.mean(np.square(prediction - target)))


def _copy_scan(values: Mapping[str, ArrayLike]) -> dict[str, NDArray]:
    result = {}
    for name, value in values.items():
        array = np.array(value, dtype=float, copy=True)
        if array.ndim == 0 or len(array) == 0:
            raise ValueError(f"{name!r} must have a nonempty sample dimension")
        if not np.isfinite(array).all():
            raise ValueError(f"scan data for {name!r} must be finite")
        result[name] = array
    return result


class BlackBoxCalibration:
    """Full-scan loss evaluator for a non-differentiable LUME model.

    Inputs and targets have a common leading sample dimension. Each evaluation
    applies one candidate, then calls set/get sequentially for every scan point.
    Losses are reduced within an output by ``loss_fn``, summed across samples,
    and weighted across targets, matching the gradient-descent workflow.

    ``transform_bounds`` selects coefficients on an existing ModelWithTransforms:
    ``{"Q1_k": {"scale": (0.9, 1.1), "offset": (-0.1, 0.1)}}``. Omitted
    coefficients remain fixed. Xopt variable names are ``Q1_k.scale`` and
    ``Q1_k.offset``. Scale bounds must not include zero.

    ``parameter_bounds`` adds arbitrary named scalar variables. The callback
    ``parameter_setter(model, parameters)`` receives the model passed here and
    only these custom parameters, once before each scan, after updating affine
    coefficients. It must set absolute values (not increment state), invalidate
    simulator caches as needed, and avoid parameters overwritten by scan inputs.

    This evaluator mutates the model and is not thread/process safe.
    """

    def __init__(
        self,
        model: LUMEModel,
        inputs: Mapping[str, ArrayLike],
        targets: Mapping[str, ArrayLike],
        *,
        transform_bounds: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        parameter_bounds: Mapping[str, Sequence[float]] | None = None,
        parameter_setter: Callable[[LUMEModel, Mapping[str, float]], None]
        | None = None,
        loss_fn: Callable[[NDArray, NDArray], float] = mean_squared_error,
        loss_weights: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(model, LUMEModel):
            raise TypeError("model must be a LUMEModel")
        if not inputs or not targets:
            raise ValueError("inputs and targets must both be nonempty")
        self.inputs = _copy_scan(inputs)
        self.targets = _copy_scan(targets)
        counts = {
            len(value) for value in (*self.inputs.values(), *self.targets.values())
        }
        if len(counts) != 1:
            raise ValueError("input and target sample counts must match")
        self.n_samples = counts.pop()
        supported = model.supported_variables
        if (inputs.keys() | targets.keys()) - supported.keys():
            raise ValueError("inputs or targets contain unknown model variables")
        if any(supported[name].read_only for name in inputs):
            raise ValueError("scan inputs must be writable")
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        self.model = model
        self.loss_fn = loss_fn
        self.loss_weights = validate_loss_weights(loss_weights, targets)
        self._bounds: dict[str, list[float]] = {}
        self._affine_parameters: dict[str, tuple[AffineTransform, str]] = {}
        for name, coefficients in (transform_bounds or {}).items():
            if (
                not isinstance(model, ModelWithTransforms)
                or name not in model.transforms
            ):
                raise ValueError(f"no configured transform for {name!r}")
            transform = model.transforms[name]
            if not isinstance(transform, AffineTransform) or isinstance(
                transform, TorchAffineTransform
            ):
                raise TypeError(
                    "black-box coefficients require non-Torch AffineTransform"
                )
            if not coefficients or coefficients.keys() - {"scale", "offset"}:
                raise ValueError("transform bounds must select scale and/or offset")
            for coefficient, bounds in coefficients.items():
                if any(
                    transform is existing and coefficient == attribute
                    for existing, attribute in self._affine_parameters.values()
                ):
                    raise ValueError(
                        "a shared affine coefficient can only be bounded once"
                    )
                variable = f"{name}.{coefficient}"
                self._add_bounds(variable, bounds)
                lower, upper = self._bounds[variable]
                if coefficient == "scale" and lower <= 0 <= upper:
                    raise ValueError("scale bounds must exclude zero")
                self._affine_parameters[variable] = (transform, coefficient)

        self._parameter_names = list(parameter_bounds or {})
        if self._parameter_names and not callable(parameter_setter):
            raise ValueError("parameter_bounds requires a callable parameter_setter")
        if parameter_setter is not None and not self._parameter_names:
            raise ValueError("parameter_setter requires parameter_bounds")
        self.parameter_setter = parameter_setter
        for name, bounds in (parameter_bounds or {}).items():
            self._add_bounds(name, bounds)
        if not self._bounds:
            raise ValueError("provide at least one bounded calibration parameter")
        self.vocs = VOCS(variables=self._bounds, objectives={"loss": "MINIMIZE"})

    def _add_bounds(self, name: str, bounds: Sequence[float]) -> None:
        if (
            not isinstance(name, str)
            or not name
            or name == "loss"
            or name.startswith(("loss/", "xopt_"))
        ):
            raise ValueError(
                "parameter names must be nonempty and not reserved outputs"
            )
        if name in self._bounds:
            raise ValueError(f"duplicate calibration parameter: {name!r}")
        if len(bounds) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            for value in bounds
        ):
            raise ValueError(f"bounds for {name!r} must be two finite real numbers")
        lower, upper = map(float, bounds)
        if lower >= upper:
            raise ValueError(f"bounds for {name!r} must be strictly increasing")
        self._bounds[name] = [lower, upper]

    def apply_parameters(self, candidate: Mapping[str, float]) -> None:
        """Apply a complete candidate without evaluating or setting scan inputs."""
        if candidate.keys() != self._bounds.keys():
            raise ValueError(
                "candidate must contain exactly the calibration parameters"
            )
        values = {}
        for name, (lower, upper) in self._bounds.items():
            value = candidate[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not lower <= value <= upper
            ):
                raise ValueError(f"candidate {name!r} must be finite and within bounds")
            values[name] = float(value)
        for name, (transform, coefficient) in self._affine_parameters.items():
            setattr(transform, coefficient, values[name])
        if self.parameter_setter is not None:
            self.parameter_setter(
                self.model, {name: values[name] for name in self._parameter_names}
            )

    def evaluate(self, candidate: Mapping[str, float]) -> dict[str, float]:
        """Return total loss and weighted per-target losses for one full scan."""
        self.apply_parameters(candidate)
        target_losses = {name: 0.0 for name in self.targets}
        for index in range(self.n_samples):
            self.model.set(
                {
                    name: value[index].item()
                    if value.ndim == 1
                    else value[index].copy()
                    for name, value in self.inputs.items()
                }
            )
            predictions = self.model.get(list(self.targets))
            for name, targets in self.targets.items():
                target = np.asarray(targets[index])
                prediction = np.asarray(predictions[name], dtype=float)
                if prediction.shape != target.shape:
                    raise ValueError(
                        f"prediction for {name!r} must match target shape {target.shape}"
                    )
                if not np.isfinite(prediction).all():
                    raise ValueError(f"prediction for {name!r} must be finite")
                loss = np.asarray(self.loss_fn(prediction, target.copy()))
                if loss.ndim != 0 or not np.isrealobj(loss) or not np.isfinite(loss):
                    raise ValueError("loss_fn must return a finite real scalar")
                target_losses[name] += float(loss) * self.loss_weights[name]
        total_loss = sum(target_losses.values())
        if not math.isfinite(total_loss):
            raise ValueError("loss must be finite")
        return {
            "loss": total_loss,
            **{f"loss/{name}": loss for name, loss in target_losses.items()},
        }

    def create_xopt(self, **generator_options: Any) -> Xopt:
        """Create sequential, strict Xopt with an expected-improvement generator.

        Options are forwarded to ExpectedImprovementGenerator (e.g.
        ``numerical_optimizer`` or ``gp_constructor``). Do not replace its VOCS.
        The returned object's evaluator retains this calibration and its model.
        """
        # Xopt's Bayesian package changes Torch's global default on first import.
        dtype = torch.get_default_dtype()
        try:
            from xopt.generators.bayesian import ExpectedImprovementGenerator
        finally:
            torch.set_default_dtype(dtype)
        generator = ExpectedImprovementGenerator(vocs=self.vocs, **generator_options)
        return Xopt(
            generator=generator,
            evaluator=Evaluator(
                function=self.evaluate, max_workers=1, vectorized=False
            ),
            strict=True,
        )


def calibrate_model(
    model: LUMEModel,
    inputs: Mapping[str, ArrayLike],
    targets: Mapping[str, ArrayLike],
    *,
    steps: int,
    n_initial: int = 8,
    transform_bounds: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    parameter_bounds: Mapping[str, Sequence[float]] | None = None,
    parameter_setter: Callable[[LUMEModel, Mapping[str, float]], None] | None = None,
    loss_fn: Callable[[NDArray, NDArray], float] = mean_squared_error,
    loss_weights: Mapping[str, float] | None = None,
    seed: int | None = None,
    generator_options: Mapping[str, Any] | None = None,
) -> Xopt:
    """Fit in place with ``n_initial`` random scans followed by ``steps`` BO scans.

    One Xopt evaluation is equivelent to evaluating LUMEModel once with each data
    point, so the simulation budget is ``(n_initial + steps) * n_samples`` set/get
    pairs, plus any work performed by the parameter callback.

    Return Xopt, with candidates, total ``loss``, weighted ``loss/<target>`` and
    timing/error metadata in ``data``. Reapply the lowest observed loss candidate
    without spending an extra scan. Call model.set with fresh inputs before
    predictions: the last scan inputs are not reapplied when restoring the best.
    No automatic simulator reset is performed between scan points or candidates.
    """
    validate_positive_integer(steps, "steps")
    validate_positive_integer(n_initial, "n_initial")
    calibration = BlackBoxCalibration(
        model,
        inputs,
        targets,
        transform_bounds=transform_bounds,
        parameter_bounds=parameter_bounds,
        parameter_setter=parameter_setter,
        loss_fn=loss_fn,
        loss_weights=loss_weights,
    )
    xopt = calibration.create_xopt(**dict(generator_options or {}))
    xopt.random_evaluate(n_initial, seed=seed)
    for _ in range(steps):
        xopt.step()
    if xopt.data is None or xopt.data.empty:
        raise RuntimeError("Xopt produced no calibration evaluations")
    best = xopt.data.loc[xopt.data["loss"].idxmin()]
    calibration.apply_parameters(
        {name: float(best[name]) for name in calibration.vocs.variable_names}
    )
    return xopt
