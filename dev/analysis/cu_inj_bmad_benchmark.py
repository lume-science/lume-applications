#!/usr/bin/env python
"""Compare Bmad and Cheetah projected injector optics.

Run from the repository root with:
    conda run --no-capture-output -n lume python -m dev.analysis.cu_inj_bmad_benchmark

Both models use the same initial covariance and matched normalized strengths.
Bmad propagates first-order optics; Cheetah tracks particles, so small nonlinear
differences may remain. The SOL1 slices include YC00, XC00, SQ01, and CQ01.
The same PV inputs are written to both LUME VAs. Builder-local SQ/CQ and split-SOL1
actions are registered after VA construction, with momentum-based rigidity.
Other magnet strengths still receive the benchmark's normalized-strength
correction after PV writes; SQ/CQ coefficients are not copied from Bmad.

Edit row_positions below to select df.iloc positions (not dataframe index labels).
The script prints agreement results and saves plots beside this script as
cu_inj_design_twiss.png and cu_inj_measured_twiss.png, without opening plot windows.
Each subplot lists its input PV names and values to six significant figures.
It reports out-of-tolerance rows without raising, matching the current notebook.
The design lattice is loaded from dev/injector/cu_inj_benchmarked.json.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from dev.injector.build_cheetah_inj_va import build_cheetah_inj_va
from slac_model.models.cu import get_cu_hxr_bmad_va


from dev.analysis.utils import (
    bmad_twiss_trace_space,
    cheetah_twiss_trace_space,
    match_cheetah_magnets_to_bmad,
)

plt.switch_backend("Agg")

output_dir = Path(__file__).resolve().parent
data_dir = output_dir.parent / "data"
with (data_dir / "cu_autonomous_injector-2026-11-11-115629.yaml").open() as stream:
    info = yaml.safe_load(stream)["data"]
df = pd.DataFrame(info)

# Transform measured beam sizes from mm to meters
df["lcls_tools_beamsize_x"] = df["lcls_tools_beamsize_x"] * 1e-3
df["lcls_tools_beamsize_y"] = df["lcls_tools_beamsize_y"] * 1e-3


bmad_va = get_cu_hxr_bmad_va(start_element="CATHODE", end_element="OTR2")
cheetah_va = build_cheetah_inj_va()

tao = bmad_va.tao
segment = cheetah_va.simulator.segment
initial_beam = cheetah_va.simulator.initial_beam_distribution


tao.cmd("set ele FIXER_L0A is_on = F")
for bmad_name, cheetah_name in (
    ("beta_a", "beta_x"),
    ("alpha_a", "alpha_x"),
    ("beta_b", "beta_y"),
    ("alpha_b", "alpha_y"),
):
    tao.cmd(
        f"set ele beginning {bmad_name} = {getattr(initial_beam, cheetah_name).item()}"
    )
tao.cmd("set global lattice_calc_on = F")
try:
    for coordinate in ("x", "px", "y", "py", "z", "pz"):
        tao.cmd(f"set particle_start {coordinate} = 0")
finally:
    tao.cmd("set global lattice_calc_on = T")
print(f"Loaded design lattice from {output_dir.parent / 'injector' / 'cu_inj_benchmarked.json'}")


pvs = [
    "SOLN:IN20:121:BDES",
    "QUAD:IN20:121:BDES",
    "QUAD:IN20:122:BDES",
    "QUAD:IN20:371:BDES",
    "QUAD:IN20:361:BDES",
    "QUAD:IN20:425:BDES",
    "QUAD:IN20:441:BDES",
    "QUAD:IN20:511:BDES",
    "QUAD:IN20:525:BDES",
]
design_pv_settings = bmad_va.get(pvs)
cheetah_va.set(design_pv_settings)
design_strength_corrections = pd.DataFrame(match_cheetah_magnets_to_bmad(tao, segment))
cheetah_va.set({})
print("\nDesign strength corrections:")
print(design_strength_corrections.to_string(index=False))


def collect_projected_twiss():
    bmad = pd.DataFrame(bmad_twiss_trace_space(tao, initial_beam))
    beams = segment.beam_along_segment_generator(initial_beam)
    cheetah = pd.DataFrame([cheetah_twiss_trace_space(beam) for beam in beams])
    cheetah["name"] = ["BEGINNING"] + [
        element.name.upper() for element in segment.elements
    ]
    return bmad, cheetah


bmad_design_twiss, cheetah_design_twiss = collect_projected_twiss()


def format_pv_values(values: dict[str, float]) -> str:
    entries = [f"{pv}={value:.6g}" for pv, value in values.items()]
    return "\n".join(
        "  |  ".join(entries[index : index + 2]) for index in range(0, len(entries), 2)
    )


fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)

ax[0].plot(
    bmad_design_twiss["s"], bmad_design_twiss["beta_x"], label="Bmad projected beta_x"
)
ax[0].plot(
    bmad_design_twiss["s"], bmad_design_twiss["beta_y"], label="Bmad projected beta_y"
)
ax[0].plot(
    cheetah_design_twiss["s"],
    cheetah_design_twiss["beta_x"],
    "-+",
    label="cheetah x.beta",
)
ax[0].plot(
    cheetah_design_twiss["s"],
    cheetah_design_twiss["beta_y"],
    "-+",
    label="cheetah y.beta",
)

ax[0].set_ylabel("beta")
ax[0].legend()

ax[1].plot(
    bmad_design_twiss["s"], bmad_design_twiss["alpha_x"], label="Bmad projected alpha_x"
)
ax[1].plot(
    bmad_design_twiss["s"], bmad_design_twiss["alpha_y"], label="Bmad projected alpha_y"
)
ax[1].plot(
    cheetah_design_twiss["s"],
    cheetah_design_twiss["alpha_x"],
    "-+",
    label="cheetah x.alpha",
)
ax[1].plot(
    cheetah_design_twiss["s"],
    cheetah_design_twiss["alpha_y"],
    "-+",
    label="cheetah y.alpha",
)

ax[1].set_xlabel("s [m]")
ax[1].set_ylabel("alpha")
ax[1].legend()
for axis in ax:
    axis.set_title(
        f"Design input PVs\n{format_pv_values(design_pv_settings)}", fontsize=9
    )

design_plot_path = output_dir / "cu_inj_design_twiss.png"
fig.savefig(design_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved design Twiss plot to {design_plot_path}")

row_positions = np.linspace(0, len(df) - 1, min(10, len(df)), dtype=int).tolist()
# For a custom selection, use e.g. row_positions = [0, 10, 100].
checkpoints = [
    "SOL1#1",
    "YC00",
    "XC00",
    "SQ01",
    "CQ01",
    "SOL1#2",
    "YAG01",
    "YAG02",
    "YAG03",
    "OTRH1",
    "OTRH2",
    "OTR2",
]
beta_rtol, beta_atol = 1e-5, 1e-6  # beta absolute tolerance in meters
alpha_rtol, alpha_atol = 1e-5, 2e-5
s_atol = 1e-6  # meters

if not row_positions or any(
    not isinstance(position, (int, np.integer)) or not 0 <= position < len(df)
    for position in row_positions
):
    raise ValueError("row_positions must contain valid, nonnegative df.iloc positions.")
if len(set(row_positions)) != len(row_positions):
    raise ValueError("row_positions must not contain duplicates.")

input_pvs = [key for key in df.columns if "BCTRL" in key]
if not np.isfinite(df.iloc[row_positions][input_pvs].to_numpy(dtype=float)).all():
    raise ValueError("Selected rows contain non-finite magnet inputs.")

twiss_by_position = {}
input_settings_by_position = {}
strength_corrections_by_position = {}
checkpoint_comparisons = {}
summary_rows = []
for position in row_positions:
    input_data = {key: float(df.iloc[position][key]) for key in input_pvs}
    input_settings_by_position[position] = input_data
    bmad_va.set(input_data)
    cheetah_va.set(input_data)
    strength_corrections_by_position[position] = pd.DataFrame(
        match_cheetah_magnets_to_bmad(tao, segment)
    )
    cheetah_va.set({})
    bmad_twiss, cheetah_twiss = collect_projected_twiss()
    twiss_by_position[position] = (bmad_twiss, cheetah_twiss)
    bmad_checkpoints = bmad_twiss.set_index("name").loc[checkpoints]
    cheetah_checkpoints = cheetah_twiss.set_index("name").loc[checkpoints]
    comparison = pd.DataFrame(index=checkpoints)
    comparison["delta_s_m"] = cheetah_checkpoints["s"] - bmad_checkpoints["s"]
    comparison["s_pass"] = np.isfinite(comparison["delta_s_m"]) & (
        comparison["delta_s_m"].abs() <= s_atol
    )
    for quantity in ("beta_x", "beta_y", "alpha_x", "alpha_y"):
        reference = bmad_checkpoints[quantity]
        actual = cheetah_checkpoints[quantity]
        rtol, atol = (
            (beta_rtol, beta_atol)
            if quantity.startswith("beta")
            else (alpha_rtol, alpha_atol)
        )
        error = (actual - reference).abs()
        comparison[f"bmad_{quantity}"] = reference
        comparison[f"cheetah_{quantity}"] = actual
        comparison[f"{quantity}_abs_error"] = error
        comparison[f"{quantity}_tolerance_ratio"] = error / (
            atol + rtol * reference.abs()
        )
        comparison[f"{quantity}_pass"] = (
            np.isfinite(actual)
            & np.isfinite(reference)
            & np.isclose(actual, reference, rtol=rtol, atol=atol)
        )
    checkpoint_comparisons[position] = comparison
    summary_rows.append(
        {
            "row_position": position,
            "index_label": df.index[position],
            "max_delta_s_m": comparison["delta_s_m"].abs().max(),
            "max_beta_abs_error_m": comparison[["beta_x_abs_error", "beta_y_abs_error"]]
            .to_numpy()
            .max(),
            "max_alpha_abs_error": comparison[
                ["alpha_x_abs_error", "alpha_y_abs_error"]
            ]
            .to_numpy()
            .max(),
            "max_tolerance_ratio": comparison.filter(like="_tolerance_ratio")
            .to_numpy()
            .max(),
            "agreement": bool(comparison.filter(like="_pass").to_numpy().all()),
        }
    )

agreement_summary = pd.DataFrame(summary_rows).set_index("row_position")
comparison = pd.concat(checkpoint_comparisons, names=["row_position", "element"])
print("\nAgreement across selected dataframe positions:")
print(agreement_summary.to_string())
failed_positions = agreement_summary.index[~agreement_summary["agreement"]].tolist()
if failed_positions:
    print(f"\nRows outside the configured tolerances: {failed_positions}")


fig, axes = plt.subplots(
    len(row_positions),
    2,
    figsize=(14, 4 * len(row_positions)),
    sharex=True,
    squeeze=False,
    constrained_layout=True,
)
for axes_row, position in zip(axes, row_positions, strict=True):
    bmad_plot, cheetah_plot = twiss_by_position[position]
    pv_values = format_pv_values(input_settings_by_position[position])
    for ax, plane in zip(axes_row, ("x", "y"), strict=True):
        quantity = f"beta_{plane}"
        ax.plot(bmad_plot["s"], bmad_plot[quantity], label="Bmad projected")
        ax.plot(
            cheetah_plot["s"], cheetah_plot[quantity], "-+", label="Cheetah projected"
        )
        ax.set_title(
            f"iloc[{position}], index={df.index[position]} | Input PVs\n{pv_values}",
            fontsize=8,
        )
        ax.set_ylabel(f"{quantity} [m]")
        ax.legend()
for ax in axes[-1]:
    ax.set_xlabel("s [m]")
measured_plot_path = output_dir / "cu_inj_measured_twiss.png"
fig.savefig(measured_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved measured-input Twiss plots to {measured_plot_path}")
