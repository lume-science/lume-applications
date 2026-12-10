#!/usr/bin/env python
"""Fit entrance-beam and affine magnet parameters to OTR2 sizes.

Run:
    conda run --no-capture-output -n lume python -m dev.beam.cu_inj_beam_calibration

Fit beta_x/y, alpha_x/y, geometric emittance_x/y, and one affine transform per
BCTRL input on 32 evenly spaced complete dataset rows. Each magnet receives
effective_PV = scale * dataset_PV + offset, initially scale=1 and offset=0.
Offsets have the PV's native units; scales are dimensionless. Keep the particle
ensemble, reference energy, longitudinal distribution, and lattice geometry fixed.
Compare all other valid measurements as held-out data. Uses the builder's PV
conversions, with no Bmad strength copying. Beam and magnet parameters can be
correlated: a good fit does not uniquely identify physical calibration errors.
Each optimizer step evaluates all training rows with one batched set/get call.
Reported data sizes are Gaussian-fit sigmas, while predictions are particle RMS.

Options: --steps (default 100), --training-rows (default 32).
Relative --data-file paths are resolved inside dev/data.
Save before/after predictions (.csv), a comparison/loss plot (.png), and the
beam/transform state with training labels/losses (.pt), beside this script.
Also save the fitted scale/offset table in *_magnet_transforms.csv.
Save x/y sizes versus numeric dataset sample index in *_by_sample.png.
Restore on a fresh calibration VA with:
    checkpoint = torch.load(path, weights_only=True)
    va = build_calibration_va()
    va.input_beam.load_state_dict(checkpoint["input_beam"])
    model = TorchModelWithTransforms(
        va, {pv: TorchAffineTransform() for pv in checkpoint["magnet_pvs"]}
    )
    model.transforms.load_state_dict(checkpoint["magnet_transforms"])
    model.set(settings)  # Always send untransformed dataset values to the wrapper.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.figure import Figure
from dev.injector.build_cheetah_inj_va import build_cheetah_inj_va
from cheetah import Screen, Segment
from dev.analysis.cu_inj_beamsizes import compare_beam_sizes, summarize_comparison
from lume_cheetah.actions import CheetahBeamPropertyVariable
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator

from lume_applications.model_calibration import (
    TorchAffineTransform,
    TorchModelWithTransforms,
    calibrate_model,
    get_trainable_parameters,
)


def build_calibration_va() -> LUMECheetahModel:
    """Replace the endpoint marker with a non-blocking screen and expose sigmas."""
    va = build_cheetah_inj_va()
    segment = va.simulator.segment
    endpoint = segment.elements[-1]
    if endpoint.name != "otr2":
        raise ValueError("The injector VA must end at OTR2.")
    screen = Screen(
        name=endpoint.name,
        metadata=endpoint.metadata,
        is_active=True,
        is_blocking=False,
        resolution=(8, 8),
        dtype=torch.float64,
    )
    va.simulator = CheetahSimulator(
        segment=Segment([*segment.elements[:-1], screen], name=segment.name),
        initial_beam_distribution=va.cheetah_initial_particles,
    )
    for plane in ("x", "y"):
        va.register_action_variable(
            CheetahBeamPropertyVariable(
                name=f"beam:otr2:sigma_{plane}",
                element_name="otr2",
                beam_property=f"sigma_{plane}",
            )
        )
    return va


def plot_beam_sizes_by_sample(comparison: pd.DataFrame) -> Figure:
    """Plot all measured and predicted sizes in numeric dataset-index order."""
    ordered = comparison.copy()
    ordered.index = pd.to_numeric(ordered.index)
    ordered = ordered.sort_index()
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, constrained_layout=True
    )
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
            label="After calibration",
            linewidth=0.8,
        )
        axis.set_ylabel(f"sigma_{plane} [mm]")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("Sample number (dataset index)")
    fig.suptitle("OTR2 beam sizes by sample")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--training-rows", type=int, default=32)
    parser.add_argument("--data-file", type=str, default="cu_autonomous_injector-2026-11-11-115629.yaml")
    args = parser.parse_args()
    if args.steps <= 0 or args.training_rows <= 0:
        parser.error("--steps and --training-rows must be positive.")
    output_dir = Path(__file__).resolve().parent
    data_dir = output_dir.parent / "data"

    base_name = Path(args.data_file).stem

    with (data_dir / args.data_file).open() as stream:
        dataset = yaml.safe_load(stream)
    data = pd.DataFrame(dataset["data"])
    va = build_calibration_va()
    input_pvs = [name for name in data if name.endswith(":BCTRL")]
    model = TorchModelWithTransforms(
        va, {pv: TorchAffineTransform() for pv in input_pvs}
    )
    source = va.input_beam
    if source is None:
        raise RuntimeError("The calibration VA must have a trainable input beam.")
    before = compare_beam_sizes(data, model)
    valid = before["valid_measurement_x"] & before["valid_measurement_y"]
    eligible = data.loc[valid]
    if len(eligible) <= args.training_rows:
        raise ValueError(
            "Choose fewer training rows than complete measurements for a holdout."
        )
    training = eligible.iloc[
        np.linspace(0, len(eligible) - 1, args.training_rows, dtype=int)
    ]
    print(
        f"Fitting {len(training)} of {len(eligible)} complete rows; "
        f"{len(data) - len(eligible)} rows have missing measurements.",
        flush=True,
    )
    inputs = {
        name: torch.tensor(training[name].to_numpy(), dtype=torch.float64)
        for name in input_pvs
    }
    targets = {
        f"beam:otr2:sigma_{plane}": torch.tensor(
            training[f"lcls_tools_beamsize_{plane}"].to_numpy() * 1e-3,
            dtype=torch.float64,
        )
        for plane in ("x", "y")
    }
    parameter_names = [
        f"{attribute}_{plane}"
        for plane in ("x", "y")
        for attribute in ("beta", "alpha", "emittance")
    ]
    parameters = pd.DataFrame(
        {"before": {name: getattr(source, name).item() for name in parameter_names}}
    )
    # Offset step sizes scale with each PV's scan range, not a common native unit.
    parameter_groups = [{"params": get_trainable_parameters(va), "lr": 0.03}]
    for pv, values in inputs.items():
        span = (values.max() - values.min()).item()
        if span <= 0:
            raise ValueError(
                f"Cannot fit both scale and offset for constant input {pv}."
            )
        transform = model.transforms[pv]
        parameter_groups.extend(
            [
                {"params": [transform.scale], "lr": 1e-3},
                {"params": [transform.offset], "lr": 1e-3 * span},
            ]
        )
    optimizer = torch.optim.Adam(parameter_groups)
    history = calibrate_model(
        model,
        inputs,
        targets,
        optimizer,
        steps=args.steps,
        loss_fn=lambda prediction, target: torch.nn.functional.mse_loss(
            prediction * 1e3, target * 1e3
        ),
    )
    after = compare_beam_sizes(data, model)
    parameters["after"] = [getattr(source, name).item() for name in parameter_names]
    print("\nEntrance beam parameters (beta in m; geometric emittance in m):")
    print(parameters.to_string())
    magnet_parameters = pd.DataFrame.from_dict(
        {pv: model.transforms[pv].get_transform_params() for pv in input_pvs},
        orient="index",
    )
    magnet_parameters.index.name = "pv"
    print("\nMagnet transforms: effective_PV = scale * dataset_PV + offset")
    print(magnet_parameters.to_string())
    is_training = after.index.isin(training.index)
    for label, selection in (("Training", is_training), ("Held out", ~is_training)):
        print(f"\n{label} errors in mm:")
        print(
            pd.concat(
                {
                    "before": summarize_comparison(before.loc[selection]),
                    "after": summarize_comparison(after.loc[selection]),
                },
                names=["fit", "plane"],
            ).to_string()
        )

    output = output_dir / f"{base_name}_beam_calibration"
    result = after.copy()
    result["training_row"] = is_training
    for plane in ("x", "y"):
        result[f"before_sigma_{plane}_mm"] = before[f"predicted_sigma_{plane}_mm"]
    with torch.no_grad():
        for pv in input_pvs:
            result[f"effective_{pv}"] = (
                model.transforms[pv](
                    torch.tensor(data[pv].to_numpy(), dtype=torch.float64)
                )
                .cpu()
                .numpy()
            )
    result.to_csv(output.with_suffix(".csv"))
    magnet_parameters.to_csv(output.with_name(f"{output.name}_magnet_transforms.csv"))
    torch.save(
        {
            "input_beam": source.state_dict(),
            "magnet_pvs": input_pvs,
            "magnet_transforms": model.transforms.state_dict(),
            "training_labels": training.index.tolist(),
            "loss_history": history,
        },
        output.with_suffix(".pt"),
    )
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, plane in zip(axes[:2], ("x", "y"), strict=True):
        valid = after[f"valid_measurement_{plane}"] & ~is_training
        measured = after.loc[valid, f"measured_sigma_{plane}_mm"]
        initial = before.loc[valid, f"predicted_sigma_{plane}_mm"]
        fitted = after.loc[valid, f"predicted_sigma_{plane}_mm"]
        axis.scatter(measured, initial, s=12, alpha=0.5, label="Before")
        axis.scatter(measured, fitted, s=12, alpha=0.5, label="Fitted")
        upper = max(measured.max(), initial.max(), fitted.max())
        axis.plot([0, upper], [0, upper], "k--")
        axis.set(
            xlabel=f"Measured sigma_{plane} [mm]",
            ylabel=f"Cheetah sigma_{plane} [mm]",
            title=f"Held-out {plane} sizes",
            aspect="equal",
        )
        axis.legend()
    axes[2].semilogy(history)
    axes[2].set(
        xlabel="Optimizer step",
        ylabel="Summed training loss [mm^2]",
        title="Joint input-beam and magnet fit",
    )
    fig.savefig(output.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    sample_plot = plot_beam_sizes_by_sample(result)
    sample_plot_path = output.with_name(f"{output.name}_by_sample.png")
    sample_plot.savefig(sample_plot_path, dpi=150, bbox_inches="tight")
    plt.close(sample_plot)
    print(f"\nSaved {output}.csv, .png, .pt, and {output.name}_magnet_transforms.csv")
    print(f"Saved {sample_plot_path}")


if __name__ == "__main__":
    main()
