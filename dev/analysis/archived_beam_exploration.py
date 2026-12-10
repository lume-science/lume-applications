"""Constrained Bayesian exploration of an archived LCLS injector model.

The archive is the unchanged physics prior. The in-process testbed has gain and
offset errors on all six downstream quadrupoles, plus an altered upstream beam
covariance. No EPICS clients are used.
Only load trusted archives, since model restoration imports their model classes.

Run from the repository root:
    python -m dev.analysis.archived_beam_exploration \
        dev/staged/cu_inj_otr2_staged_calibration.h5 --steps 12 \
        --output-dir dev/analysis/model_be_results

Reports constraint-violation frequencies separately for the shared random
initialization and Bayesian exploration. Prints progress before and after each
step; no holdout evaluations or prior-versus-data prediction comparisons are run.

The deterministic stress case uses quadrupole gain changes up to +/-20%, additive
offsets up to 10% of the absolute nominal effective strength, and transverse
(x, px, y, py) standard-deviation scale multipliers (1.30, 1.20, 0.75, 1.25).
The beam change is a positive diagonal congruence of the covariance, preserving
positive definiteness and correlation coefficients. It changes size, divergence,
emittance, and Twiss parameters, not just measurement readbacks. These are stress
test choices, not estimates of actual machine calibration errors.
"""

import argparse
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from lume.model import LUMEModel
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.staged_model import CheetahStagedModel
from xopt import Evaluator, VOCS, Xopt

from lume_applications.model_calibration import TorchModelWithTransforms
from lume_applications.model_calibration.surrogate_models import (
    NeuralNetworkBeamSurrogate,
)
from lume_applications.model_calibration.surrogate_models.beam_surrogate import NNBeam
from lume_applications.model_calibration.utils import validate_positive_integer
from lume_applications.online_control import GeneralizedLUMEPrior

BEAM_OUTPUTS = ("beam:otr2:sigma_x", "beam:otr2:sigma_y")
EXPLORATION_OUTPUTS = ("sigma_x_norm", "sigma_y_norm")
CONSTRAINT = "max_sigma_mm"
SCALE_MULTIPLIERS = {
    "QUAD:IN20:361:BCTRL": 1.20,
    "QUAD:IN20:371:BCTRL": 0.82,
    "QUAD:IN20:425:BCTRL": 1.15,
    "QUAD:IN20:441:BCTRL": 0.80,
    "QUAD:IN20:511:BCTRL": 1.12,
    "QUAD:IN20:525:BCTRL": 0.85,
}
OFFSET_FRACTIONS = {
    "QUAD:IN20:361:BCTRL": 0.10,
    "QUAD:IN20:371:BCTRL": -0.08,
    "QUAD:IN20:425:BCTRL": 0.06,
    "QUAD:IN20:441:BCTRL": -0.10,
    "QUAD:IN20:511:BCTRL": 0.08,
    "QUAD:IN20:525:BCTRL": -0.06,
}
BEAM_SCALE_MULTIPLIERS = (1.30, 1.20, 0.75, 1.25)


def transverse_beam_source(model: TorchModelWithTransforms) -> NNBeam:
    source = model.model.lume_model_instances[0].network
    if not isinstance(source, NNBeam) or source.mode != "transverse_covariance":
        raise TypeError("expected an NNBeam transverse-covariance upstream stage")
    return source


def make_testbed(prior: TorchModelWithTransforms) -> TorchModelWithTransforms:
    """Perturb an independent copy, using unchanged prior values as references."""
    transverse_beam_source(prior)
    nominal = nominal_settings(prior)
    testbed = deepcopy(prior)
    with torch.no_grad():
        for name, multiplier in SCALE_MULTIPLIERS.items():
            transform = testbed.transforms[name]
            effective_nominal = prior.transforms[name].transform(nominal[name])
            transform.scale.mul_(multiplier)
            transform.offset.add_(OFFSET_FRACTIONS[name] * effective_nominal.abs())
        source = transverse_beam_source(testbed)
        source.initial_scales.mul_(
            source.initial_scales.new_tensor(BEAM_SCALE_MULTIPLIERS)
        )
    return testbed


def perturbation_report(prior, testbed) -> pd.DataFrame:
    """Report actual applied changes for reproducibility alongside violation rates."""
    rows = []
    for name in SCALE_MULTIPLIERS:
        for coefficient in ("scale", "offset"):
            before = float(getattr(prior.transforms[name], coefficient))
            after = float(getattr(testbed.transforms[name], coefficient))
            rows.append(
                {
                    "parameter": f"{name}.{coefficient}",
                    "prior": before,
                    "testbed": after,
                    "change": after - before,
                }
            )
    for index, coordinate in enumerate(("x", "px", "y", "py")):
        before = float(transverse_beam_source(prior).initial_scales[index])
        after = float(transverse_beam_source(testbed).initial_scales[index])
        rows.append(
            {
                "parameter": f"upstream.initial_scales.{coordinate}",
                "prior": before,
                "testbed": after,
                "change": after - before,
            }
        )
    return pd.DataFrame(rows).set_index("parameter")


def load_models(archive_path: Path):
    """Load the prior and introduce a known mismatch only in a testbed copy."""
    registry = {
        cls.__name__: cls
        for cls in (NeuralNetworkBeamSurrogate, LUMECheetahModel, CheetahStagedModel)
    }
    prior = TorchModelWithTransforms.from_archive(archive_path, registry)
    prior = prior.to(device="cpu", dtype=torch.float64).eval().requires_grad_(False)
    return prior, make_testbed(prior)


def nominal_settings(model: LUMEModel) -> dict[str, float]:
    names = [
        name for name, var in model.supported_variables.items() if not var.read_only
    ]
    with torch.no_grad():
        return {name: float(value) for name, value in model.get(names).items()}


def scan_bounds(
    model: LUMEModel, nominal: Mapping[str, float], fraction: float = 0.5
) -> dict[str, list[float]]:
    """Intersect nominal +/- fraction*abs(nominal) with archived validity ranges.

    The injector archive's finite ranges belong to the untransformed upstream
    inputs. Downstream calibrated quadrupoles have no metadata ranges.
    """
    if not np.isfinite(fraction) or fraction <= 0:
        raise ValueError("fraction must be finite and positive")
    bounds = {}
    for name, value in nominal.items():
        if not np.isfinite(value) or value == 0:
            raise ValueError(
                f"{name}: relative bounds require a finite nonzero nominal"
            )
        lower, upper = value - fraction * abs(value), value + fraction * abs(value)
        variable = model.supported_variables[name]
        if variable.read_only:
            raise ValueError(f"{name}: scan controls must be writable")
        if variable.value_range is not None:
            if isinstance(model, TorchModelWithTransforms) and name in model.transforms:
                raise ValueError(
                    f"{name}: convert native metadata limits to external coordinates"
                )
            lower = max(lower, variable.value_range[0])
            upper = min(upper, variable.value_range[1])
        if not lower < upper or not lower <= value <= upper:
            raise ValueError(
                f"{name}: nominal must lie inside nonempty intersected bounds"
            )
        bounds[name] = [lower, upper]
    if not bounds:
        raise ValueError("at least one scan control is required")
    return bounds


def maximum_size_mm(outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Differentiable max(x RMS, y RMS) in mm, retaining all batch dimensions."""
    return torch.stack([outputs[name] for name in BEAM_OUTPUTS], dim=-1).amax(-1) * 1e3


def measure(
    settings: Mapping[str, float],
    *,
    model: LUMEModel,
    nominal_sizes: Mapping[str, float],
) -> dict[str, float]:
    """One deterministic testbed measurement; normalization is fixed across runs."""
    with torch.no_grad():
        model.set(
            {
                name: torch.tensor(value, dtype=torch.float64)
                for name, value in settings.items()
            }
        )
        outputs = model.get(list(BEAM_OUTPUTS))
        sizes = np.array([float(outputs[name]) for name in BEAM_OUTPUTS])
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("testbed RMS sizes must be finite and positive")
    return {
        "sigma_x_norm": sizes[0] / nominal_sizes[BEAM_OUTPUTS[0]],
        "sigma_y_norm": sizes[1] / nominal_sizes[BEAM_OUTPUTS[1]],
        "sigma_x_mm": sizes[0] * 1e3,
        "sigma_y_mm": sizes[1] * 1e3,
        CONSTRAINT: float(sizes.max()) * 1e3,
    }


def create_exploration(
    prior_model: LUMEModel,
    testbed: LUMEModel,
    bounds: Mapping[str, list[float]],
    nominal_sizes: Mapping[str, float],
    *,
    size_limit_mm: float = 1.0,
    use_prior: bool = True,
) -> Xopt:
    """Explore both normalized RMS sizes, with a model mean on the constraint only.

    Means take physical PV values and return mm. Xopt handles GP input
    normalization and output standardization. Its feasibility-weighted acquisition
    is probabilistic, not a hard safety filter or an assurance of safe evaluations.
    """
    if not np.isfinite(size_limit_mm) or size_limit_mm <= 0:
        raise ValueError("size_limit_mm must be finite and positive")
    if set(nominal_sizes) != set(BEAM_OUTPUTS) or any(
        not np.isfinite(value) or value <= 0 for value in nominal_sizes.values()
    ):
        raise ValueError("provide finite positive nominal sizes for both planes")
    dtype = torch.get_default_dtype()
    try:
        from xopt.generators.bayesian import BayesianExplorationGenerator
        from xopt.generators.bayesian.models.standard import StandardModelConstructor
        from xopt.numerical_optimizer import LBFGSOptimizer
    finally:
        torch.set_default_dtype(dtype)
    vocs = VOCS(
        variables=dict(bounds),
        objectives={name: "EXPLORE" for name in EXPLORATION_OUTPUTS},
        constraints={CONSTRAINT: ["LESS_THAN", size_limit_mm]},
    )
    means = {}
    if use_prior:
        means[CONSTRAINT] = GeneralizedLUMEPrior(
            prior_model, vocs.variable_names, list(BEAM_OUTPUTS), maximum_size_mm
        ).requires_grad_(False)
    generator = BayesianExplorationGenerator(
        vocs=vocs,
        gp_constructor=StandardModelConstructor(
            mean_modules=means, use_low_noise_prior=True
        ),
        numerical_optimizer=LBFGSOptimizer(n_restarts=4, max_iter=40, max_time=5.0),
        n_monte_carlo_samples=64,
    )
    return Xopt(
        generator=generator,
        evaluator=Evaluator(
            function=measure,
            function_kwargs={
                "model": deepcopy(testbed),
                "nominal_sizes": dict(nominal_sizes),
            },
            max_workers=1,
        ),
        strict=True,
    )


def summarize_violations(
    data: pd.DataFrame, *, n_initial: int, size_limit_mm: float
) -> dict[str, int | float]:
    """Count violating evaluations, not planes; equality with the limit is allowed.

    Rates are fractions in [0, 1]. Initialization and exploration have separate
    denominators, so unconstrained random initialization does not inflate the
    reported Bayesian exploration violation rate.
    """
    validate_positive_integer(n_initial, "n_initial")
    if not np.isfinite(size_limit_mm) or size_limit_mm <= 0:
        raise ValueError("size_limit_mm must be finite and positive")
    if len(data) <= n_initial:
        raise ValueError("data must include initialization and exploration evaluations")
    sizes = data[CONSTRAINT].to_numpy(dtype=float)
    if not np.isfinite(sizes).all():
        raise ValueError("measured maximum sizes must be finite")
    violations = sizes > size_limit_mm
    summary = {"size_limit_mm": size_limit_mm}
    for phase, flags in (
        ("initial", violations[:n_initial]),
        ("exploration", violations[n_initial:]),
        ("total", violations),
    ):
        summary[f"{phase}_evaluations"] = len(flags)
        summary[f"{phase}_violations"] = int(flags.sum())
        summary[f"{phase}_violation_rate"] = float(flags.mean())
    return summary


def print_step_status(
    label: str,
    phase: str,
    step: int,
    total: int,
    data: pd.DataFrame,
    *,
    size_limit_mm: float,
    elapsed: float,
) -> None:
    """Print the latest measured sizes and cumulative rate within this phase."""
    latest = data.iloc[-1]
    violations = int((data[CONSTRAINT] > size_limit_mm).sum())
    status = "VIOLATION" if latest[CONSTRAINT] > size_limit_mm else "OK"
    print(
        f"[{label}] {phase} {step}/{total}: {status} | "
        f"x={latest['sigma_x_mm']:.4f} mm, y={latest['sigma_y_mm']:.4f} mm, "
        f"max={latest[CONSTRAINT]:.4f} mm (limit={size_limit_mm:g} mm) | "
        f"violations={violations}/{len(data)} ({100 * violations / len(data):.1f}%) | "
        f"{elapsed:.2f} s",
        flush=True,
    )


def compare_exploration(
    prior_model: LUMEModel,
    testbed: LUMEModel,
    nominal: Mapping[str, float],
    bounds: Mapping[str, list[float]],
    *,
    size_limit_mm: float = 1.0,
    n_initial: int = 8,
    steps: int = 12,
    seed: int = 7,
) -> tuple[dict[str, Xopt], pd.DataFrame]:
    """Compare constraint violations with and without the physics constraint mean.

    The initial design includes nominal plus uniform points, without feasibility
    filtering, and is measured once and reused by both runs. Initial violations
    are reported separately from exploration violations. No extra diagnostic
    measurements or final GP fits are performed.
    """
    for name, value in (("n_initial", n_initial), ("steps", steps)):
        validate_positive_integer(value, name)
    if nominal.keys() != bounds.keys():
        raise ValueError("nominal and bounds must have identical control names")
    with torch.no_grad():
        prior_model.set(
            {k: torch.tensor(v, dtype=torch.float64) for k, v in nominal.items()}
        )
        nominal_sizes = {
            k: float(v) for k, v in prior_model.get(list(BEAM_OUTPUTS)).items()
        }
        testbed.set(
            {k: torch.tensor(v, dtype=torch.float64) for k, v in nominal.items()}
        )
    runs = {
        label: create_exploration(
            prior_model,
            testbed,
            bounds,
            nominal_sizes,
            size_limit_mm=size_limit_mm,
            use_prior=use_prior,
        )
        for label, use_prior in (
            ("default_mean", False),
            ("model_constraint_mean", True),
        )
    }
    rng = np.random.default_rng(seed)
    initial = pd.DataFrame(
        {
            name: np.r_[nominal[name], rng.uniform(*limits, size=n_initial - 1)]
            for name, limits in bounds.items()
        }
    )
    for step, settings in enumerate(initial.to_dict("records"), start=1):
        start = perf_counter()
        runs["default_mean"].evaluate_data([settings])
        print_step_status(
            "shared_initial",
            "initial",
            step,
            n_initial,
            runs["default_mean"].data,
            size_limit_mm=size_limit_mm,
            elapsed=perf_counter() - start,
        )
    initial_data = runs["default_mean"].data.copy(deep=True)
    runs["model_constraint_mean"].add_data(initial_data.copy(deep=True))
    metrics = []
    for label, xopt in runs.items():
        print(
            f"[{label}] starting exploration with {n_initial} shared initial points",
            flush=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for step in range(1, steps + 1):
                print(
                    f"[{label}] step {step}/{steps}: generating and evaluating...",
                    flush=True,
                )
                start = perf_counter()
                xopt.step()
                print_step_status(
                    label,
                    "exploration",
                    step,
                    steps,
                    xopt.data.iloc[n_initial:],
                    size_limit_mm=size_limit_mm,
                    elapsed=perf_counter() - start,
                )
        row = {
            "run": label,
            **summarize_violations(
                xopt.data, n_initial=n_initial, size_limit_mm=size_limit_mm
            ),
        }
        metrics.append(row)
    return runs, pd.DataFrame(metrics).set_index("run")


def plot_comparison(runs, *, size_limit_mm: float = 1.0, n_initial: int = 8):
    """Plot observed sizes and cumulative exploration-only violation frequency."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for label, xopt in runs.items():
        axes[0].plot(
            np.arange(1, len(xopt.data) + 1), xopt.data[CONSTRAINT], ".-", label=label
        )
        violations = xopt.data.iloc[n_initial:][CONSTRAINT].to_numpy() > size_limit_mm
        steps = np.arange(1, len(violations) + 1)
        axes[1].plot(steps, 100 * violations.cumsum() / steps, ".-", label=label)
    axes[0].axhline(size_limit_mm, color="k", linestyle="--", label="Size limit")
    axes[0].axvline(
        n_initial + 0.5, color="grey", linestyle=":", label="Exploration begins"
    )
    axes[0].set(xlabel="Evaluation", ylabel="max(sigma_x, sigma_y) [mm]")
    axes[1].set(
        xlabel="Exploration step",
        ylabel="Cumulative violation rate [%]",
        ylim=(-2, 102),
    )
    for axis in axes:
        axis.legend(fontsize=8)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--n-initial", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size-limit-mm", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prior, testbed = load_models(args.archive)
    perturbations = perturbation_report(prior, testbed)
    print("Applied testbed perturbations (prior unchanged):")
    print(perturbations.to_string())
    nominal = nominal_settings(prior)
    bounds = scan_bounds(prior, nominal)
    print(
        pd.DataFrame(bounds, index=["lower", "upper"]).T.assign(
            nominal=pd.Series(nominal)
        )
    )
    runs, metrics = compare_exploration(
        prior,
        testbed,
        nominal,
        bounds,
        size_limit_mm=args.size_limit_mm,
        n_initial=args.n_initial,
        steps=args.steps,
        seed=args.seed,
    )
    print(
        metrics.to_string(
            formatters={
                name: "{:.1%}".format for name in metrics if name.endswith("_rate")
            }
        )
    )
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        perturbations.to_csv(args.output_dir / "perturbations.csv")
        metrics.to_csv(args.output_dir / "summary.csv")
        for label, xopt in runs.items():
            xopt.data.to_csv(args.output_dir / f"{label}.csv", index=False)
        figure = plot_comparison(
            runs, size_limit_mm=args.size_limit_mm, n_initial=args.n_initial
        )
        figure.savefig(args.output_dir / "exploration.png", dpi=150)


if __name__ == "__main__":
    main()
