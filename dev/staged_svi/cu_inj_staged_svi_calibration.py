#!/usr/bin/env python
"""Bayesian NN beam and magnet calibration using the unchanged staged builder.

Run with LCLS_LATTICE set, in the lume environment:
    python -m dev.staged_svi.cu_inj_staged_svi_calibration --steps 1000

Uses the same evenly spaced complete training rows as the gradient-descent
analysis. All trainable NN and affine-transform parameters are Bayesian.
Independent Normal priors are centered on the builder's initial parameters.
Default prior standard deviations: NN 0.1, magnet scale 0.1, magnet offset
0.1 times that PV's training span. Gaussian observation noise defaults to
0.05 mm per plane. These are explicit modeling assumptions, not measured
uncertainties; screen sizes do not uniquely identify beam and magnet parameters.
The Gaussian likelihood differs from the original analysis's L1 objective.

Saves only a checkpoint under a distinct cu_inj_otr2_staged_svi_calibration
prefix. Run the separate analysis without retraining:
    python -m dev.analysis.analyze_staged_svi_calibration

That script loads the checkpoint and saves comparisons, magnet summaries,
and prediction plots with 90% noise-free model uncertainty bands.
Reconstruct with the same builder/lattice/dependencies and original priors:
    checkpoint = torch.load(path, weights_only=True)
    model = build_svi_calibration_model(
        checkpoint["reference_settings"], checkpoint["input_bounds"],
        checkpoint["prior_scales"],
    )
    model.load_posterior(checkpoint["guide_state"])
    model.bind_parameters()  # One posterior draw shared by subsequent set/get.
    model.set(settings)
    predictions = model.get(["beam:otr2:sigma_x", "beam:otr2:sigma_y"])

Pass this loaded model to infer_model_svi with NEW observations to use the
fitted distribution as a future prior. Do not count the old data twice.
Alternatively replay checkpoint["posterior_samples"] with predict_model_svi.
Only an in-process simulation is used; no external PVs are written.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyro.distributions as dist
import torch
import yaml
from dev.staged.cu_inj_staged_calibration import UPSTREAM_PVS, build_staged_calibration_model
from pyro.optim import Adam

from lume_applications.model_calibration.svi import (
    BayesianModel,
    infer_model_svi,
)


def build_svi_calibration_model(
    reference_settings: dict[str, float],
    input_bounds: dict[str, tuple[float, float]],
    prior_scales: dict[str, float],
) -> BayesianModel:
    """Rebuild the deterministic model and its original parameter-wise priors."""
    model = build_staged_calibration_model(reference_settings, input_bounds)
    names = {name for name, value in model.named_parameters() if value.requires_grad}
    if names != prior_scales.keys():
        raise ValueError("prior_scales must match the builder's trainable parameters")
    return BayesianModel.from_parameters(
        model,
        lambda name, value: dist.Normal(value, value.new_tensor(prior_scales[name])),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--training-rows", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--noise-mm", type=float, default=0.05)
    parser.add_argument("--network-prior-scale", type=float, default=0.1)
    parser.add_argument("--magnet-scale-prior", type=float, default=0.1)
    parser.add_argument("--magnet-offset-fraction", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--init-scale", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("cu_inj_otr2_staged_svi_calibration"),
        help="Output prefix (parent directory must exist).",
    )
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name not in ("seed", "output") and (not np.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    torch.manual_seed(args.seed)
    data_dir = Path(__file__).resolve().parents[1] / "data"
    with (data_dir / "cu_autonomous_injector-2026-11-11-115629.yaml").open() as stream:
        dataset = yaml.safe_load(stream)
    if dataset["environment"]["default_screen_name"] != "OTR2":
        raise ValueError("The measurement dataset must use OTR2.")
    data = pd.DataFrame(dataset["data"])
    input_pvs = [name for name in data if name.endswith(":BCTRL")]
    measured = data[["lcls_tools_beamsize_x", "lcls_tools_beamsize_y"]].astype(float)
    eligible = data.loc[(np.isfinite(measured) & (measured >= 0)).all(axis=1)]
    if len(eligible) <= args.training_rows:
        raise ValueError("Choose fewer training rows than complete measurements.")
    training = eligible.iloc[
        np.linspace(0, len(eligible) - 1, args.training_rows, dtype=int)
    ]
    reference_settings = training.iloc[0][input_pvs].astype(float).to_dict()
    input_bounds = {
        pv: tuple(dataset["generator"]["vocs"]["variables"][pv]["domain"])
        for pv in UPSTREAM_PVS
    }
    raw_model = build_staged_calibration_model(reference_settings, input_bounds)
    inputs = {
        pv: torch.tensor(training[pv].to_numpy(dtype=float), dtype=torch.float64)
        for pv in input_pvs
    }
    targets = {
        f"beam:otr2:sigma_{plane}": torch.tensor(
            training[f"lcls_tools_beamsize_{plane}"].to_numpy(dtype=float) * 1e-3,
            dtype=torch.float64,
        )
        for plane in ("x", "y")
    }
    spans = {}
    for pv in raw_model.transforms:
        span = (inputs[pv].max() - inputs[pv].min()).item()
        if span <= 0:
            raise ValueError(f"Cannot fit scale and offset for constant input {pv}.")
        spans[pv] = span
    prior_scales = {}
    for name, value in raw_model.named_parameters():
        if not value.requires_grad:
            continue
        scale = args.network_prior_scale
        if name.startswith("transforms."):
            pv, _, attribute = name.removeprefix("transforms.").rpartition(".")
            scale = (
                args.magnet_scale_prior
                if attribute == "scale"
                else args.magnet_offset_fraction * spans[pv]
            )
        prior_scales[name] = scale
    model = BayesianModel.from_parameters(
        raw_model,
        lambda name, value: dist.Normal(value, value.new_tensor(prior_scales[name])),
    )
    print(
        f"Fitting {len(training)} rows, {len(model.parameter_paths)} parameter tensors "
        f"({sum(p.numel() for p in raw_model.parameters() if p.requires_grad)} scalars); "
        f"noise={args.noise_mm:g} mm, steps={args.steps}.",
        flush=True,
    )
    result = infer_model_svi(
        model,
        inputs,
        targets,
        {name: args.noise_mm * 1e-3 for name in targets},
        steps=args.steps,
        num_samples=args.num_samples,
        optimizer=Adam({"lr": args.lr}),
        init_scale=args.init_scale,
        batched=True,
    )
    output = args.output
    torch.save(
        {
            "reference_settings": reference_settings,
            "input_bounds": input_bounds,
            "prior_scales": prior_scales,
            "guide_state": result.guide_state,
            "posterior_samples": result.posterior_samples,
            "training_labels": training.index.tolist(),
            "loss_history": result.losses,
            "noise_mm": args.noise_mm,
            "seed": args.seed,
            "lr": args.lr,
            "init_scale": args.init_scale,
            "stage_boundary": "l0a_exit",
        },
        output.with_suffix(".pt"),
    )
    print(f"\nSaved {output.with_suffix('.pt')}", flush=True)


if __name__ == "__main__":
    main()
