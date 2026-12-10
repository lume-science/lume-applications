#!/usr/bin/env python
"""Analyze a saved staged SVI calibration without fitting or updating its guide.

Run with LCLS_LATTICE set, in the lume environment:
    python -m dev.analysis.analyze_staged_svi_calibration [checkpoint.pt]

Rebuilds the model with its original priors and directly replays the checkpoint's
posterior draws; the fitted guide is not needed for replay. Requires the
same builder, lattice, and dependencies as fitting. --data selects the matching
measurement YAML; the default is the original injector dataset. Training labels
come from the checkpoint, not a newly selected split.

Saves comparison CSV, magnet posterior CSV, held-out parity/loss plot (.png),
an all-sample agreement plot (_by_sample.png), and L0A-exit normalized emittance
and x-p_y covariance scans (_emittance_scans.png). Each upstream PV is scanned
over its saved bounds at 15 points, holding other controls at the checkpoint's
reference settings. The all-sample agreement plot sorts numeric
dataset indices, matching plot_model_prediction_agreement in the archived-model
analysis. Shaded bands are pointwise 5th-95th percentiles of noise-free posterior
model predictions; they do not include measurement noise or imply unique
identification of beam/magnet parameters. Missing measurements are masked, but
their predictions are retained. --output changes the output prefix; by default
it is the checkpoint stem. No checkpoint or external PVs are written.
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyro.distributions as dist
import torch
import yaml
from dev.analysis.cu_inj_beamsizes import compare_beam_sizes, summarize_comparison
from dev.staged.cu_inj_staged_calibration import build_staged_calibration_model
from matplotlib.figure import Figure
from pyro.nn import PyroSample

from lume_applications.model_calibration.svi import BayesianModel, predict_model_svi


EMITTANCE_OUTPUTS = (
    "normalized_emittance_x",
    "normalized_emittance_y",
    "cov_xpy",
)


class StagedAnalysisModel(BayesianModel):
    """Expose L0A-exit beam properties to the shared posterior replay utility."""

    def get(self, names: list[str]) -> dict[str, torch.Tensor]:
        if set(names).issubset(EMITTANCE_OUTPUTS):
            beam = self.model.model.lume_model_instances[0].cheetah_final_particles
            return {name: getattr(beam, name) for name in names}
        return super().get(names)


def build_analysis_model(
    reference_settings: dict[str, float],
    input_bounds: dict[str, tuple[float, float]],
    prior_scales: dict[str, float],
) -> StagedAnalysisModel:
    """Recreate the checkpoint's parameter_N sites in builder parameter order."""
    raw_model = build_staged_calibration_model(reference_settings, input_bounds)
    parameters = {
        name: value
        for name, value in raw_model.named_parameters()
        if value.requires_grad
    }
    if parameters.keys() != prior_scales.keys():
        raise ValueError("prior_scales must match the builder's trainable parameters")
    model = StagedAnalysisModel(
        raw_model,
        {f"parameter_{index}": path for index, path in enumerate(parameters)},
    )
    for name, path in model.parameter_paths.items():
        value = parameters[path].detach().clone()
        setattr(
            model,
            name,
            PyroSample(
                dist.Normal(value, value.new_tensor(prior_scales[path])).to_event(
                    value.ndim
                )
            ),
        )
    return model


def plot_emittance_vs_pv(
    model: StagedAnalysisModel,
    posterior_samples: dict[str, torch.Tensor],
    reference_settings: dict[str, float],
    input_bounds: dict[str, tuple[float, float]],
) -> Figure:
    """Plot draw-wise beam moments, not moments of a posterior-mean beam.

    Bands are pointwise 5th-95th percentiles without measurement noise. Replay
    leaves the model at the last draw/input, as in predict_model_svi.
    """
    variables = model.model.model.lume_model_instances[0].action_variables
    if not variables:
        raise ValueError("Emittance scans require upstream action variables")
    scans = {}
    for variable in variables:
        lower, upper = input_bounds[variable.name]
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError(
                f"{variable.name}: scan bounds must be finite and increasing"
            )
        scans[variable.name] = torch.linspace(lower, upper, 15, dtype=torch.float64)

    predictions = {}
    for name, scan in scans.items():
        inputs = {
            pv: torch.full((1, len(scan)), value, dtype=torch.float64)
            for pv, value in reference_settings.items()
        }
        inputs[name] = scan.unsqueeze(0)
        # Replay iterates over axis 0; axis 1 batches all scan points per draw.
        predictions[name] = predict_model_svi(
            model, inputs, EMITTANCE_OUTPUTS, posterior_samples
        )

    fig, axes = plt.subplots(
        (len(scans) + 1) // 2,
        2,
        figsize=(14, 5 * ((len(scans) + 1) // 2)),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle("L0A exit: staged SVI emittance scans (90% model intervals)")
    for axis, (name, scan) in zip(axes.flat, scans.items()):
        axis.set(
            title=name,
            xlabel="PV value",
            ylabel="Normalized emittance [um rad]",
        )
        axis.grid(alpha=0.3)
        covariance_axis = axis.twinx()
        covariance_axis.set_ylabel("cov(x, p_y) [m]")
        for output, target_axis, scale, color, label in (
            ("normalized_emittance_x", axis, 1e6, "C0", "Emittance x"),
            ("normalized_emittance_y", axis, 1e6, "C1", "Emittance y"),
            ("cov_xpy", covariance_axis, 1.0, "C2", "cov(x, p_y)"),
        ):
            draws = predictions[name][output].squeeze(1) * scale
            target_axis.plot(
                scan, draws.mean(0).numpy(), color=color, label=f"{label} mean"
            )
            target_axis.fill_between(
                scan,
                draws.quantile(0.05, dim=0).numpy(),
                draws.quantile(0.95, dim=0).numpy(),
                color=color,
                alpha=0.2,
                label=f"{label} 90% interval",
            )
        axis.legend(fontsize=8, loc="upper left")
        covariance_axis.legend(fontsize=8, loc="upper right")
    for axis in list(axes.flat)[len(scans) :]:
        axis.set_visible(False)
    return fig


def plot_model_prediction_agreement(comparison: pd.DataFrame) -> Figure:
    """Plot measured sizes and posterior bands in numeric dataset-index order."""
    ordered = comparison.copy()
    ordered.index = pd.to_numeric(ordered.index)
    ordered = ordered.sort_index()
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, constrained_layout=True
    )
    fig.suptitle("OTR2: staged SVI model prediction agreement")
    for axis, plane in zip(axes, ("x", "y"), strict=True):
        measured = ordered[f"measured_sigma_{plane}_mm"].where(
            ordered[f"valid_measurement_{plane}"]
        )
        axis.plot(ordered.index, measured, "k.", label="Measured", markersize=4)
        axis.plot(
            ordered.index,
            ordered[f"before_sigma_{plane}_mm"],
            label="Before calibration",
            linewidth=0.8,
            alpha=0.6,
        )
        axis.plot(
            ordered.index,
            ordered[f"predicted_sigma_{plane}_mm"],
            color="C1",
            label="Posterior mean",
            linewidth=0.8,
        )
        axis.fill_between(
            ordered.index,
            ordered[f"lower_sigma_{plane}_mm"],
            ordered[f"upper_sigma_{plane}_mm"],
            color="C1",
            alpha=0.25,
            label="90% model interval",
        )
        axis.set_ylabel(f"sigma_{plane} [mm]")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("Sample number (dataset index)")
    return fig


def plot_calibration_comparison(
    comparison: pd.DataFrame, losses: list[float]
) -> Figure:
    """Plot held-out posterior predictions and the saved training loss."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, plane in zip(axes[:2], ("x", "y"), strict=True):
        valid = comparison[f"valid_measurement_{plane}"] & ~comparison["training_row"]
        heldout = comparison.loc[valid]
        measured_sizes = heldout[f"measured_sigma_{plane}_mm"]
        axis.vlines(
            measured_sizes,
            heldout[f"lower_sigma_{plane}_mm"],
            heldout[f"upper_sigma_{plane}_mm"],
            alpha=0.2,
            label="90% model interval",
        )
        axis.scatter(
            measured_sizes,
            heldout[f"before_sigma_{plane}_mm"],
            s=8,
            alpha=0.4,
            label="Before",
        )
        axis.scatter(
            measured_sizes,
            heldout[f"predicted_sigma_{plane}_mm"],
            s=8,
            alpha=0.5,
            label="Posterior mean",
        )
        upper = max(
            measured_sizes.max(),
            heldout[f"upper_sigma_{plane}_mm"].max(),
            heldout[f"before_sigma_{plane}_mm"].max(),
        )
        axis.plot([0, upper], [0, upper], "k--")
        axis.set(
            xlabel=f"Measured sigma_{plane} [mm]",
            ylabel=f"Model sigma_{plane} [mm]",
            title=f"Held-out {plane}",
        )
        axis.legend()
    axes[2].plot(losses)
    axes[2].set(xlabel="SVI step", ylabel="Negative ELBO", yscale="symlog")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    dev_dir = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "checkpoint",
        type=Path,
        nargs="?",
        default=dev_dir / "staged_svi" / "cu_inj_otr2_staged_svi_calibration.pt",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=dev_dir / "data" / "cu_autonomous_injector-2026-11-11-115629.yaml",
    )
    parser.add_argument("--prediction-batch-size", type=int, default=32)
    parser.add_argument(
        "--output", type=Path, help="Output prefix; defaults to checkpoint stem."
    )
    args = parser.parse_args()
    if args.prediction_batch_size <= 0:
        parser.error("--prediction-batch-size must be positive")
    checkpoint = torch.load(args.checkpoint, weights_only=True)
    if checkpoint["stage_boundary"] != "l0a_exit":
        raise ValueError("The checkpoint must use the L0A-exit staged model.")
    with args.data.open() as stream:
        dataset = yaml.safe_load(stream)
    if dataset["environment"]["default_screen_name"] != "OTR2":
        raise ValueError("The measurement dataset must use OTR2.")
    data = pd.DataFrame(dataset["data"])
    training_labels = checkpoint["training_labels"]
    if not data.index.is_unique or not pd.Index(training_labels).isin(data.index).all():
        raise ValueError(
            "Dataset must have unique labels and contain the saved training rows."
        )
    model = build_analysis_model(
        checkpoint["reference_settings"],
        checkpoint["input_bounds"],
        checkpoint["prior_scales"],
    )
    before = compare_beam_sizes(data, model.model)
    samples = checkpoint["posterior_samples"]
    input_pvs = list(checkpoint["reference_settings"])
    comparison = before.copy()
    comparison["training_row"] = comparison.index.isin(training_labels)
    for plane in ("x", "y"):
        comparison[f"before_sigma_{plane}_mm"] = before[f"predicted_sigma_{plane}_mm"]
    for start in range(0, len(data), args.prediction_batch_size):
        chunk = data.iloc[start : start + args.prediction_batch_size]
        predictions = predict_model_svi(
            model,
            {
                pv: torch.tensor(
                    chunk[pv].to_numpy(dtype=float), dtype=torch.float64
                ).unsqueeze(0)
                for pv in input_pvs
            },
            ["beam:otr2:sigma_x", "beam:otr2:sigma_y"],
            samples,
        )
        for plane in ("x", "y"):
            draws = predictions[f"beam:otr2:sigma_{plane}"].squeeze(1) * 1e3
            comparison.loc[chunk.index, f"predicted_sigma_{plane}_mm"] = draws.mean(
                0
            ).numpy()
            for quantile, label in ((0.05, "lower"), (0.95, "upper")):
                comparison.loc[chunk.index, f"{label}_sigma_{plane}_mm"] = (
                    draws.quantile(quantile, dim=0).numpy()
                )
    for plane in ("x", "y"):
        comparison[f"residual_{plane}_mm"] = (
            comparison[f"predicted_sigma_{plane}_mm"]
            - comparison[f"measured_sigma_{plane}_mm"]
        ).where(comparison[f"valid_measurement_{plane}"])
    output = args.output if args.output is not None else args.checkpoint.with_suffix("")
    comparison.to_csv(output.with_suffix(".csv"))
    magnet_rows = []
    for name, path in model.parameter_paths.items():
        if path.startswith("transforms."):
            draws = samples[f"model.{name}"]
            magnet_rows.append(
                {
                    "parameter": path,
                    "mean": draws.mean().item(),
                    "std": draws.std(correction=0).item(),
                    "q05": draws.quantile(0.05).item(),
                    "q95": draws.quantile(0.95).item(),
                }
            )
    pd.DataFrame(magnet_rows).to_csv(
        output.with_name(f"{output.name}_magnet_posterior.csv"), index=False
    )
    for label, selection in (
        ("Training", comparison["training_row"]),
        ("Held out", ~comparison["training_row"]),
    ):
        print(f"\n{label} errors in mm:")
        print(
            pd.concat(
                {
                    "before": summarize_comparison(before.loc[selection]),
                    "posterior_mean_prediction": summarize_comparison(
                        comparison.loc[selection]
                    ),
                },
                names=["fit", "plane"],
            ).to_string()
        )
    plt.switch_backend("Agg")
    for fig, path in (
        (
            plot_calibration_comparison(comparison, checkpoint["loss_history"]),
            output.with_suffix(".png"),
        ),
        (
            plot_model_prediction_agreement(comparison),
            output.with_name(f"{output.name}_by_sample.png"),
        ),
        (
            plot_emittance_vs_pv(
                model,
                samples,
                checkpoint["reference_settings"],
                checkpoint["input_bounds"],
            ),
            output.with_name(f"{output.name}_emittance_scans.png"),
        ),
    ):
        fig.savefig(path, dpi=150)
        plt.close(fig)
    print(
        f"\nLoaded {args.checkpoint}; saved {output} "
        ".csv, .png, _magnet_posterior.csv, _by_sample.png and _emittance_scans.png",
        flush=True,
    )


if __name__ == "__main__":
    main()
