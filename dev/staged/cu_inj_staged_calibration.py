#!/usr/bin/env python
"""Fit an L0A-exit neural beam surrogate and downstream magnet calibrations.

Run with LCLS_LATTICE set:
    conda run --no-capture-output -n lume python -m dev.staged.cu_inj_staged_calibration

SOL1, CQ01 and SQ01 condition an NN predicting a coupled transverse covariance at
the EXIT of L0A. A second Cheetah stage tracks strictly after L0A to OTR2.
Initialize beta_x/beta_y to 1 m, alpha_x/alpha_y to zero, and normalized
emittances to 1e-6 m rad, without reference beam optics. Fix RMS bunch length
to 1 mm, relative RMS momentum spread to 10e-3, and longitudinal correlation
and all centroids to zero. Use the lattice's L0A-exit reference energy.
Use NNBeam in transverse_covariance mode with a 4x4 triangular factor and
learned multipliers of the initial diagonal scales; charge and position remain fixed.
Learn the NN and affine scales/offsets for the six downstream quadrupoles
using the existing batched gradient-descent workflow.

This surrogate allows transverse cross-plane correlations.
Screen-size fits alone do not uniquely identify beam or magnet
parameters. Measured Gaussian-fit sigmas are compared with particle RMS sizes.
No external PVs are written. The original entrance-beam calibration is unchanged.

Options: --steps (100), --training-rows (32). Save distinctly named CSV, PNG
and checkpoint files beside this script, including sizes versus sample number
and held-out measured-versus-predicted x/y sizes before and after calibration.
Relative --data-file paths are resolved inside dev/data.
Automatic Lightning checkpoints are disabled: each epoch is one optimizer step,
and the fitted network and transforms are saved explicitly at the end.
Restore with:
    checkpoint = torch.load(path, weights_only=True)
    model = build_staged_calibration_model(
        checkpoint["reference_settings"], checkpoint["input_bounds"]
    )
    model.model.lume_model_instances[0].network.load_state_dict(checkpoint["network"])
    model.transforms.load_state_dict(checkpoint["magnet_transforms"])
    model.set(settings)  # Original, untransformed PV values.

For older checkpoints using the removed network wrapper, rename the
``network.network.`` key prefix to ``network.`` in checkpoint["network"] before loading.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from dev.injector.build_cheetah_inj_va import build_cheetah_inj_va
from cheetah import Screen, Segment
from dev.beam.cu_inj_beam_calibration import plot_beam_sizes_by_sample
from dev.analysis.cu_inj_beamsizes import compare_beam_sizes, summarize_comparison
from lume_cheetah.actions import CheetahBeamPropertyVariable
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator
from lume_cheetah.staged_model import CheetahStagedModel
from lume_torch.variables import TorchScalarVariable
from matplotlib.figure import Figure

from lume_applications.model_calibration import (
    TorchAffineTransform,
    TorchModelWithTransforms,
    calibrate_model,
    get_trainable_parameters,
)
from lume_applications.model_calibration.surrogate_models.beam_surrogate import (
    NeuralNetworkBeamSurrogate,
    NNBeam,
)

UPSTREAM_PVS = (
    "SOLN:IN20:121:BCTRL",
    "QUAD:IN20:121:BCTRL",
    "QUAD:IN20:122:BCTRL",
)


def build_staged_calibration_model(
    reference_settings: dict[str, float],
    input_bounds: dict[str, tuple[float, float]],
) -> TorchModelWithTransforms:
    """Create an NN through L0A followed by the matched downstream Cheetah VA."""
    va = build_cheetah_inj_va()
    with torch.no_grad():
        va.set(reference_settings)
        elements = list(va.simulator.segment.elements)
        boundaries = [i for i, element in enumerate(elements) if element.name == "l0a"]
        if len(boundaries) != 1 or elements[-1].name != "otr2":
            raise ValueError(
                "The matched injector must contain one L0A and end at OTR2."
            )
        boundary = boundaries[0]
        entrance = va.cheetah_initial_particles
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            parameter_network = torch.nn.Sequential(
                torch.nn.Linear(len(UPSTREAM_PVS), 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 16),
                torch.nn.ReLU(),
                torch.nn.Linear(16, 14),
            ).double()
            torch.nn.init.zeros_(parameter_network[-1].weight)
            torch.nn.init.zeros_(parameter_network[-1].bias)
            energy = va.simulator.energies[elements[boundary + 1].name].item()
            initial_scale = 1e-4
            beam_module = NNBeam(
                network=parameter_network,
                mode="transverse_covariance",
                initial_scales=[initial_scale] * 4,
                sigma_tau=1e-5,
                sigma_p=1e-5,
                energy=energy,
            )
            upstream = NeuralNetworkBeamSurrogate(
                action_variables=[
                    TorchScalarVariable(
                        name=pv,
                        value_range=input_bounds[pv],
                        default_value=reference_settings[pv],
                    )
                    for pv in UPSTREAM_PVS
                ],
                network=beam_module,
                num_particles=entrance.num_particles,
                total_charge=entrance.total_charge,
                s=entrance.s
                + sum(element.length for element in elements[: boundary + 1]),
                species=entrance.species.name,
                dtype=torch.float64,
            )
            initial_beam = upstream.cheetah_final_particles

    downstream_pvs = [pv for pv in reference_settings if pv not in UPSTREAM_PVS]
    downstream_names = {element.name for element in elements[boundary + 1 :]}
    actions = [va.supported_variables[pv] for pv in downstream_pvs]
    if len(actions) != 6 or any(
        action.element_name.lower() not in downstream_names for action in actions
    ):
        raise ValueError("Expected the six downstream quadrupole BCTRL inputs.")
    endpoint = elements[-1]
    screen = Screen(
        name="otr2",
        metadata=endpoint.metadata,
        is_active=True,
        is_blocking=False,
        resolution=(8, 8),
        dtype=torch.float64,
    )
    downstream = LUMECheetahModel(
        CheetahSimulator(
            segment=Segment([*elements[boundary + 1 : -1], screen], name="after_l0a"),
            initial_beam_distribution=initial_beam,
        ),
        actions,
    )
    for plane in ("x", "y"):
        downstream.register_action_variable(
            CheetahBeamPropertyVariable(
                name=f"beam:otr2:sigma_{plane}",
                element_name="otr2",
                beam_property=f"sigma_{plane}",
            )
        )
    staged = CheetahStagedModel([upstream, downstream])
    return TorchModelWithTransforms(
        staged,
        {pv: TorchAffineTransform(dtype=torch.float64) for pv in downstream_pvs},
    )


def plot_calibration_comparison(
    comparison: pd.DataFrame, loss_history: list[float]
) -> Figure:
    """Plot held-out measured versus predicted sizes and the training loss."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, plane in zip(axes[:2], ("x", "y"), strict=True):
        valid = comparison[f"valid_measurement_{plane}"] & ~comparison["training_row"]
        measured = comparison.loc[valid, f"measured_sigma_{plane}_mm"]
        initial = comparison.loc[valid, f"before_sigma_{plane}_mm"]
        fitted = comparison.loc[valid, f"predicted_sigma_{plane}_mm"]
        axis.scatter(measured, initial, s=12, alpha=0.5, label="Before calibration")
        axis.scatter(measured, fitted, s=12, alpha=0.5, label="After calibration")
        upper = max(measured.max(), initial.max(), fitted.max())
        axis.plot([0, upper], [0, upper], "k--", label="Equal sizes")
        axis.set(
            xlabel=f"Measured sigma_{plane} [mm]",
            ylabel=f"Predicted sigma_{plane} [mm]",
            title=f"Held-out {plane} sizes",
            aspect="equal",
        )
        axis.legend()
    axes[2].semilogy(loss_history)
    axes[2].set(
        xlabel="Optimizer step",
        ylabel="Summed training loss",
        title="Neural beam surrogate + magnet fit",
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--training-rows", type=int, default=32)
    parser.add_argument("--data-file", type=str, default="cu_autonomous_injector-2026-11-11-115629.yaml")
    args = parser.parse_args()

    base_name = Path(args.data_file).stem

    if args.steps <= 0 or args.training_rows <= 0:
        parser.error("--steps and --training-rows must be positive.")
    output_dir = Path(__file__).resolve().parent
    data_dir = output_dir.parent / "data"
    with (data_dir / args.data_file).open() as stream:
        dataset = yaml.safe_load(stream)
    data = pd.DataFrame(dataset["data"])
    input_pvs = [name for name in data if name.endswith(":BCTRL")]
    measured = data[["lcls_tools_beamsize_x", "lcls_tools_beamsize_y"]].astype(float)
    eligible = data.loc[(np.isfinite(measured) & (measured >= 0)).all(axis=1)]
    if len(eligible) <= args.training_rows:
        raise ValueError(
            "Choose fewer training rows than complete measurements for a holdout."
        )

    # add 1e-6 to handle quad bctrl=0
    for name in input_pvs:
        eligible[name] += 1e-6
    
    training = eligible.iloc[
        np.linspace(0, len(eligible) - 1, args.training_rows, dtype=int)
    ]
    reference_settings = training.iloc[0][input_pvs].astype(float).to_dict()
    input_bounds = {
        pv: tuple(dataset["generator"]["vocs"]["variables"][pv]["domain"])
        for pv in UPSTREAM_PVS
    }
    model = build_staged_calibration_model(reference_settings, input_bounds)
    upstream = model.model.lume_model_instances[0]
    before = compare_beam_sizes(data, model)
    print(
        f"Fitting {len(training)} of {len(eligible)} complete rows; "
        f"{len(data) - len(eligible)} rows have missing measurements.\n"
        f"L0A exit: E={upstream.network.energy.item():.6f} eV, "
        f"s={upstream.s.item():.9f} m.",
        flush=True,
    )
    inputs = {
        pv: torch.tensor(training[pv].to_numpy(dtype=float), dtype=torch.float64)
        for pv in input_pvs
    }
    targets = {
        f"beam:otr2:sigma_{plane}": torch.tensor(
            training[f"lcls_tools_beamsize_{plane}"].to_numpy() * 1e-3,
            dtype=torch.float64,
        )
        for plane in ("x", "y")
    }
    groups = [{"params": get_trainable_parameters(upstream), "lr": 3e-3}]
    for pv, transform in model.transforms.items():
        span = (inputs[pv].max() - inputs[pv].min()).item()
        if span <= 0:
            raise ValueError(
                f"Cannot fit both scale and offset for constant input {pv}."
            )
        groups.extend(
            [
                {"params": [transform.scale], "lr": 1e-3},
                {"params": [transform.offset], "lr": 1e-3 * span},
            ]
        )
    history = calibrate_model(
        model,
        inputs,
        targets,
        torch.optim.Adam(groups),
        steps=args.steps,
        enable_checkpointing=False,
        loss_fn=lambda prediction, target: torch.nn.functional.l1_loss(
            prediction * 1e3, target * 1e3
        ),
    )

    after = compare_beam_sizes(data, model)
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
    transforms = pd.DataFrame.from_dict(
        {
            pv: transform.get_transform_params()
            for pv, transform in model.transforms.items()
        },
        orient="index",
    )
    transforms.index.name = "pv"
    print("\nDownstream transforms: effective_PV = scale * dataset_PV + offset")
    print(transforms.to_string())
    result = after.copy()
    result["training_row"] = is_training
    for plane in ("x", "y"):
        result[f"before_sigma_{plane}_mm"] = before[f"predicted_sigma_{plane}_mm"]
    with torch.no_grad():
        for pv, transform in model.transforms.items():
            result[f"effective_{pv}"] = (
                transform(torch.tensor(data[pv].to_numpy(), dtype=torch.float64))
                .cpu()
                .numpy()
            )
    output = output_dir / f"{base_name}_staged_calibration"
    result.to_csv(output.with_suffix(".csv"))
    transforms.to_csv(output.with_name(f"{output.name}_magnet_transforms.csv"))

    # archive model and transforms
    model_archive_path = output.with_suffix(".h5")
    model.to_archive(model_archive_path)

    torch.save(
        {
            "reference_settings": reference_settings,
            "input_bounds": input_bounds,
            "network": upstream.network.state_dict(),
            "magnet_transforms": model.transforms.state_dict(),
            "training_labels": training.index.tolist(),
            "loss_history": history,
            "stage_boundary": "l0a_exit",
        },
        output.with_suffix(".pt"),
    )
    plt.switch_backend("Agg")
    sample_plot = plot_beam_sizes_by_sample(result)
    sample_plot.suptitle("OTR2: L0A-exit neural surrogate + downstream Cheetah")
    sample_plot.savefig(output.with_name(f"{output.name}_by_sample.png"), dpi=150)
    plt.close(sample_plot)
    fig = plot_calibration_comparison(result, history)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved {output}.csv, .png, .pt, _by_sample.png and _magnet_transforms.csv")


if __name__ == "__main__":
    main()
