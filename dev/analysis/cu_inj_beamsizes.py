#!/usr/bin/env python
"""Compare measured and predicted OTR2 beam sizes for every dataset row.

Run from the repository root:
    conda run --no-capture-output -n lume python -m dev.analysis.cu_inj_beamsizes

The saved lcls_tools beam sizes are Gaussian-fit sigmas in mm. Cheetah reports
centered, survival-weighted particle RMS sizes in meters, converted here to mm.
Use the builder's fixed default entrance beam and PV conversions without fitting
to measurements or copying strengths from Bmad. Agreement with the measured beam
is therefore not assumed. This only writes to an in-process Cheetah VA.

Save cu_inj_otr2_beamsizes.csv and .png beside this script. Preserve dataframe
order and index labels (which are not chronological). Predict every row; report
missing/invalid measurements and exclude them from metrics separately per plane.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from dev.injector.build_cheetah_inj_va import build_cheetah_inj_va
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.staged_model import CheetahStagedModel

from lume_applications.model_calibration import TorchModelWithTransforms


def compare_beam_sizes(
    data: pd.DataFrame,
    va: LUMECheetahModel | CheetahStagedModel | TorchModelWithTransforms,
) -> pd.DataFrame:
    """Apply each row's BCTRL values and return OTR2 sizes and residuals in mm."""
    beam_model = va.model if isinstance(va, TorchModelWithTransforms) else va
    endpoint_model = beam_model
    while isinstance(endpoint_model, CheetahStagedModel):
        endpoint_model = endpoint_model.lume_model_instances[-1]
    if not isinstance(endpoint_model, LUMECheetahModel):
        raise TypeError("Beam-size comparisons require a final LUMECheetahModel stage.")
    if endpoint_model.simulator.segment.elements[-1].name.lower() != "otr2":
        raise ValueError("The VA must end at OTR2 to use its final particle beam.")
    input_pvs = [name for name in data.columns if name.endswith(":BCTRL")]
    if data.empty or not input_pvs:
        raise ValueError("The dataset must contain rows and BCTRL input columns.")
    inputs = data[input_pvs].astype(float)
    invalid_inputs = ~np.isfinite(inputs.to_numpy()).all(axis=1)
    if invalid_inputs.any():
        raise ValueError(
            f"Non-finite PV inputs at dataset labels {data.index[invalid_inputs].tolist()}"
        )
    if "xopt_error" in data and data["xopt_error"].any():
        raise ValueError("The dataset contains rows flagged with xopt_error.")

    result = inputs.copy()
    result.index.name = "index_label"
    result.insert(0, "row_position", np.arange(len(data)))
    for plane in ("x", "y"):
        measured = data[f"lcls_tools_beamsize_{plane}"].astype(float)
        valid = np.isfinite(measured) & (measured >= 0)
        result[f"measured_sigma_{plane}_mm"] = measured
        result[f"valid_measurement_{plane}"] = valid
        if not valid.all():
            warnings.warn(
                f"{plane}: excluding {(~valid).sum()} missing/invalid measurements "
                "from comparisons; retaining their predictions.",
                stacklevel=2,
            )

    predictions = []
    with torch.no_grad():
        for label, settings in inputs.iterrows():
            va.set(settings.to_dict())
            beam = beam_model.cheetah_final_particles
            sizes = [beam.sigma_x.item() * 1e3, beam.sigma_y.item() * 1e3]
            if not np.isfinite(sizes).all() or np.any(np.asarray(sizes) < 0):
                raise ValueError(
                    f"Invalid predicted beam sizes at dataset label {label}"
                )
            predictions.append(sizes)
    for column, plane in enumerate(("x", "y")):
        result[f"predicted_sigma_{plane}_mm"] = np.asarray(predictions)[:, column]
        result[f"residual_{plane}_mm"] = (
            result[f"predicted_sigma_{plane}_mm"] - result[f"measured_sigma_{plane}_mm"]
        ).where(result[f"valid_measurement_{plane}"])
    return result


def summarize_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    """Compute per-plane prediction-minus-measurement errors on valid pairs."""
    rows = []
    for plane in ("x", "y"):
        residual = comparison.loc[
            comparison[f"valid_measurement_{plane}"], f"residual_{plane}_mm"
        ]
        if residual.empty:
            raise ValueError(f"No valid {plane} measurements to compare.")
        rows.append(
            {
                "plane": plane,
                "n_compared": len(residual),
                "n_excluded": len(comparison) - len(residual),
                "bias_mm": residual.mean(),
                "mae_mm": residual.abs().mean(),
                "rmse_mm": np.sqrt(np.mean(residual.to_numpy() ** 2)),
            }
        )
    return pd.DataFrame(rows).set_index("plane")


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    data_dir = output_dir.parent / "data"
    data_path = data_dir / "cu_autonomous_injector-2026-11-11-115629.yaml"
    with data_path.open() as stream:
        dataset = yaml.safe_load(stream)
    if dataset["environment"]["default_screen_name"] != "OTR2":
        raise ValueError("The measurement dataset must use the OTR2 screen.")
    data = pd.DataFrame(dataset["data"])
    va = build_cheetah_inj_va()
    comparison = compare_beam_sizes(data, va)
    summary = summarize_comparison(comparison)
    print(f"Predicted OTR2 beam sizes for {len(comparison)} dataset rows.")
    print("Default entrance beam; no fitting or Bmad strength corrections.")
    print("\nPrediction minus measurement:")
    print(summary.to_string())

    output_path = output_dir / "cu_inj_otr2_beamsizes"
    comparison.to_csv(output_path.with_suffix(".csv"))
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for (row_axis, parity_axis), plane in zip(axes, ("x", "y"), strict=True):
        valid = comparison[f"valid_measurement_{plane}"]
        measured = comparison[f"measured_sigma_{plane}_mm"].where(valid)
        predicted = comparison[f"predicted_sigma_{plane}_mm"]
        row_axis.plot(
            comparison["row_position"], measured, ".", label="Measured Gaussian sigma"
        )
        row_axis.plot(
            comparison["row_position"], predicted, ".", label="Cheetah RMS", alpha=0.6
        )
        row_axis.set(xlabel="Dataframe row position", ylabel=f"sigma_{plane} [mm]")
        row_axis.legend()
        parity_axis.scatter(measured[valid], predicted[valid], s=12, alpha=0.6)
        upper = max(measured[valid].max(), predicted[valid].max())
        parity_axis.plot([0, upper], [0, upper], "k--", label="Equal sizes")
        parity_axis.set(
            xlabel=f"Measured sigma_{plane} [mm]",
            ylabel=f"Cheetah sigma_{plane} [mm]",
            title=(
                f"{plane}: n={summary.loc[plane, 'n_compared']}, "
                f"RMSE={summary.loc[plane, 'rmse_mm']:.4g} mm"
            ),
            aspect="equal",
        )
        parity_axis.legend()
    fig.suptitle("OTR2 beam sizes: default Cheetah entrance beam (not fitted)")
    fig.savefig(output_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {output_path.with_suffix('.csv')}")
    print(f"Saved {output_path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
