#!/usr/bin/env python
"""
Analysis script for archived calibration models.

This script compares model states before and after calibration by:
1. Loading the archived model from HDF5
2. Extracting model parameters and state
3. Comparing against baseline measurements
4. Generating comparison plots and statistics

Usage:
    python -m dev.analysis.analyze_archived_calibration <archive_path> [--reference <reference_pt>]

Where:
    <archive_path>: Path to the .h5 archived model
    --reference <reference_pt>: Optional path to reference .pt checkpoint for comparison
"""

import argparse
from pathlib import Path
from typing import Optional

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure


from dev.analysis.cu_inj_beamsizes import compare_beam_sizes, summarize_comparison


from lume_applications.model_calibration import TorchModelWithTransforms
from lume_applications.model_calibration.surrogate_models import NeuralNetworkBeamSurrogate
from lume_cheetah.model import LUMECheetahModel



def inspect_archive(archive_path: Path) -> dict:
    """
    Inspect the contents of an archived model HDF5 file.

    Parameters
    ----------
    archive_path : Path
        Path to the .h5 archived model file

    Returns
    -------
    dict
        Information about the archive contents
    """
    info = {
        "path": str(archive_path),
        "exists": archive_path.exists(),
        "size_mb": archive_path.stat().st_size / (1024 * 1024) if archive_path.exists() else 0,
        "datasets": [],
        "groups": [],
    }

    if not archive_path.exists():
        return info

    try:
        with h5py.File(archive_path, "r") as archive:
            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    info["datasets"].append({
                        "name": name,
                        "shape": obj.shape,
                        "dtype": str(obj.dtype),
                        "size_mb": obj.nbytes / (1024 * 1024)
                    })
                elif isinstance(obj, h5py.Group):
                    info["groups"].append(name)

            archive.visititems(visitor)
    except Exception as e:
        info["error"] = str(e)

    return info


def load_archived_model(archive_path: Path) -> Optional[TorchModelWithTransforms]:
    """
    Load a model from an HDF5 archive.

    Parameters
    ----------
    archive_path : Path
        Path to the .h5 archived model file

    Returns
    -------
    TorchModelWithTransforms or None
        The loaded model, or None if loading failed
    """

    # Create model registry for loading staged models
    from lume_cheetah.staged_model import CheetahStagedModel
    
    model_registry = {
        "NeuralNetworkBeamSurrogate": NeuralNetworkBeamSurrogate,
        "LUMECheetahModel": LUMECheetahModel,
        "CheetahStagedModel": CheetahStagedModel,
    }
    
    # Load the archived model and transforms
    model = TorchModelWithTransforms.from_archive(archive_path, model_registry)
    return model




def extract_model_parameters(model: TorchModelWithTransforms) -> dict:
    """
    Extract learnable parameters from a model.

    Parameters
    ----------
    model : TorchModelWithTransforms
        The model to extract parameters from

    Returns
    -------
    dict
        Dictionary of extracted parameters and their shapes
    """
    params = {}

    # Extract underlying model parameters
    if hasattr(model, "model"):
        base_model = model.model
        if hasattr(base_model, "lume_model_instances"):
            # For staged models
            for i, instance in enumerate(base_model.lume_model_instances):
                if hasattr(instance, "network"):
                    network = instance.network
                    if hasattr(network, "parameters"):
                        for name, param in network.named_parameters():
                            key = f"stage{i}_network_{name}"
                            params[key] = {
                                "shape": tuple(param.shape),
                                "dtype": str(param.dtype),
                                "device": str(param.device),
                                "requires_grad": param.requires_grad,
                                "norm": param.norm().item(),
                                "mean": param.mean().item(),
                                "std": param.std().item(),
                            }

    # Extract transform parameters
    if hasattr(model, "transforms"):
        for pv_name, transform in model.transforms.items():
            if hasattr(transform, "scale"):
                scale = transform.scale
                offset = transform.offset
                params[f"transform_{pv_name}_scale"] = {
                    "value": float(scale),
                    "type": "scale",
                }
                params[f"transform_{pv_name}_offset"] = {
                    "value": float(offset),
                    "type": "offset",
                }

    return params


def compare_archived_models(
    archive1: Path, archive2: Path
) -> Optional[pd.DataFrame]:
    """
    Compare parameters between two archived models.

    Parameters
    ----------
    archive1 : Path
        Path to first .h5 archived model
    archive2 : Path
        Path to second .h5 archived model

    Returns
    -------
    DataFrame or None
        Comparison table, or None if comparison failed
    """
    if not HAS_LUME_UTILS:
        print("Warning: LUME utilities not available; cannot compare models")
        return None

    model1 = load_archived_model(archive1)
    model2 = load_archived_model(archive2)

    if model1 is None or model2 is None:
        return None

    params1 = extract_model_parameters(model1)
    params2 = extract_model_parameters(model2)

    comparison_data = []
    for key in sorted(set(params1.keys()) | set(params2.keys())):
        p1 = params1.get(key, {})
        p2 = params2.get(key, {})

        # For scalar parameters (transforms)
        if "value" in p1 and "value" in p2:
            comparison_data.append({
                "parameter": key,
                "value_before": p1["value"],
                "value_after": p2["value"],
                "change": p2["value"] - p1["value"],
                "percent_change": 100 * (p2["value"] - p1["value"]) / (abs(p1["value"]) + 1e-10),
            })

    if comparison_data:
        return pd.DataFrame(comparison_data)
    return None


def plot_model_prediction_agreement(
    model: TorchModelWithTransforms, archive_path: str, title: str = "Model Prediction Agreement"
) -> Figure:
    """
    Create plots comparing model predictions with experimental data.

    Similar to plot_beam_sizes_by_sample, shows measured vs predicted
    beam sizes for all samples in the calibration dataset.

    Parameters
    ----------
    model : TorchModelWithTransforms
        The model to evaluate
    archive_path : str
        Path to the archive file (used to find corresponding CSV)
    title : str
        Title for the plot

    Returns
    -------
    Figure
        The matplotlib figure
    """
    if not hasattr(model, "model") or model.model is None:
        return None

    archive_path_obj = Path(archive_path)
    csv_path = archive_path_obj.with_suffix('.csv')
    
    if not csv_path.exists():
        fig = plt.figure(figsize=(14, 10), constrained_layout=True)
        fig.suptitle(title, fontsize=14, fontweight="bold")
        ax = fig.add_subplot(111)
        msg = "Experimental data not found at " + str(csv_path) + "\nShowing measured vs predicted beam sizes"
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=11)
        ax.axis("off")
        return fig
    
    try:
        comparison = pd.read_csv(csv_path, index_col='index_label')
    except Exception as e:
        fig = plt.figure(figsize=(14, 10), constrained_layout=True)
        fig.suptitle(title, fontsize=14, fontweight="bold")
        ax = fig.add_subplot(111)
        msg = "Failed to load data: " + str(e)
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=11)
        ax.axis("off")
        return fig

    ordered = comparison.copy()
    ordered.index = pd.to_numeric(ordered.index)
    ordered = ordered.sort_index()
    
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, constrained_layout=True
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    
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
            label="After calibration (model)",
            linewidth=0.8,
        )
        axis.set_ylabel(f"sigma_{plane} [mm]")
        axis.grid(alpha=0.2)
        axis.legend()
    
    axes[-1].set_xlabel("Sample number (dataset index)")
    
    return fig





def plot_emittance_vs_pv(
    model: TorchModelWithTransforms, title: str = "Beam Emittance vs Injector PVs"
) -> Figure:
    """
    Create 1D plots of beam emittance as a function of injector PVs.

    Scans each input PV while holding others at their center point, and
    computes the resulting beam emittance from generated particles.

    Parameters
    ----------
    model : TorchModelWithTransforms
        The model to evaluate
    title : str
        Title for the plot

    Returns
    -------
    Figure
        The matplotlib figure
    """
    if not hasattr(model, "model") or model.model is None:
        return None

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    base_model = model.model

    if not (hasattr(base_model, "lume_model_instances") and len(base_model.lume_model_instances) > 0):
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Emittance analysis requires a staged model",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.axis("off")
        return fig

    beam_surrogate = base_model.lume_model_instances[0]
    
    action_vars = getattr(beam_surrogate, "action_variables", None)
    if action_vars is None:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Model structure not suitable for analysis",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.axis("off")
        return fig

    n_inputs = len(action_vars)

    gs = fig.add_gridspec(2, 2)
    
    with torch.no_grad():
        # Get center point values (from action variable defaults)
        center_values = {}
        for var in action_vars:
            buffer_name = beam_surrogate._input_buffers[var.name]
            center_values[var.name] = getattr(beam_surrogate, buffer_name).item()
        
        for plot_idx in range(min(4, n_inputs)):
            ax = fig.add_subplot(gs[plot_idx // 2, plot_idx % 2])
            
            input_var = action_vars[plot_idx]
            input_name = input_var.name
            
            # Get bounds for this variable
            if hasattr(input_var, 'value_range') and input_var.value_range is not None:
                lower, upper = input_var.value_range
            else:
                lower, upper = -1.0, 1.0
            
            scan_values = np.linspace(lower, upper, 15)
            emittance_x_list = []
            emittance_y_list = []
            xpy = []

            for scan_val in scan_values:
                pv_dict = center_values.copy()
                pv_dict[input_name] = scan_val
                
                beam_surrogate.set(pv_dict)
                particles = beam_surrogate.cheetah_final_particles

                # get the normalized emittance in microns
                emit_x = particles.normalized_emittance_x.item() * 1e6
                emit_y = particles.normalized_emittance_y.item() * 1e6
                xpy.append(particles.cov_xpy.item())

                emittance_x_list.append(emit_x)
                emittance_y_list.append(emit_y)

            
            if emittance_x_list:
                ax.plot(scan_values[:len(emittance_x_list)], emittance_x_list, "o-", label="emittance_x", linewidth=2, markersize=5)
                ax.plot(scan_values[:len(emittance_y_list)], emittance_y_list, "s-", label="emittance_y", linewidth=2, markersize=5)
                
                ax.set_xlabel("PV Value")
                ax.set_ylabel("Emittance (µm·rad)")
                ax.set_title(f"Emittance vs {input_name}")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=9)

                axb = ax.twinx()
                axb.plot(scan_values[:len(xpy)], xpy, "^-C2", label="xpy", linewidth=2, markersize=5)
                axb.set_ylabel("Cross Correlation")
                axb.legend(fontsize=9, loc="upper left")
            else:
                ax.text(0.5, 0.5, "No data",
                        ha="center", va="center", fontsize=10)
                ax.axis("off")
    
    return fig




def plot_model_summary(model: TorchModelWithTransforms, title: str = "Model Summary") -> Figure:
    """
    Create a summary plot of model parameters.

    Parameters
    ----------
    model : TorchModelWithTransforms
        The model to plot
    title : str
        Title for the plot

    Returns
    -------
    Figure
        The matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    params = extract_model_parameters(model)

    # Plot 1: Parameter norms
    ax = axes[0, 0]
    norms = [
        (k, v.get("norm", np.nan))
        for k, v in params.items()
        if "norm" in v
    ]
    if norms:
        names, values = zip(*norms)
        ax.barh(range(len(names)), values, color="steelblue")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n[-20:] for n in names], fontsize=8)
        ax.set_xlabel("Parameter Norm")
        ax.set_title("Network Parameter Norms")
        ax.set_xscale("log")

    # Plot 2: Transform coefficients
    ax = axes[0, 1]
    transforms = {
        k: v
        for k, v in params.items()
        if "transform_" in k and "scale" in k
    }
    if transforms:
        names = [k.replace("transform_", "").replace("_scale", "") for k in transforms.keys()]
        values = [transforms[f"transform_{n}_scale"]["value"] for n in names]
        ax.barh(range(len(names)), values, color="coral")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Scale Factor")
        ax.set_title("Downstream Magnet Transform Scales")
        ax.axvline(1.0, color="k", linestyle="--", alpha=0.5)

    # Plot 3: Transform offsets
    ax = axes[1, 0]
    if transforms:
        names = [k.replace("transform_", "").replace("_scale", "") for k in transforms.keys()]
        values = [params.get(f"transform_{n}_offset", {}).get("value", 0.0) for n in names]
        ax.barh(range(len(names)), values, color="lightcoral")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Offset Value")
        ax.set_title("Downstream Magnet Transform Offsets")
        ax.axvline(0.0, color="k", linestyle="--", alpha=0.5)

    # Plot 4: Parameter statistics
    ax = axes[1, 1]
    ax.axis("off")
    stats_text = f"""
    Total Parameters: {len(params)}
    Network Params: {sum(1 for p in params.values() if "norm" in p)}
    Transform Params: {sum(1 for p in params.values() if "value" in p)}

    Model Type: TorchModelWithTransforms
    """
    ax.text(0.1, 0.5, stats_text, fontsize=11, family="monospace",
            verticalalignment="center", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    return fig


def calculate_error_metrics(csv_path: Path) -> Optional[dict]:
    """
    Calculate MAE and fractional MAE from prediction residuals in CSV.

    Parameters
    ----------
    csv_path : Path
        Path to the CSV file with predictions and measurements

    Returns
    -------
    dict or None
        Dictionary with error metrics for each plane, or None if calculation fails
    """
    if not csv_path.exists():
        return None
    
    try:
        df = pd.read_csv(csv_path, index_col='index_label')
    except Exception:
        return None
    
    metrics = {}
    for plane in ('x', 'y'):
        residual_col = f'residual_{plane}_mm'
        measured_col = f'measured_sigma_{plane}_mm'
        valid_col = f'valid_measurement_{plane}'
        
        # Filter to valid measurements
        if valid_col not in df.columns or residual_col not in df.columns:
            continue
        
        valid_mask = df[valid_col] == True
        residuals = df.loc[valid_mask, residual_col]
        
        if len(residuals) > 0:
            mae = residuals.abs().median()
            # Fractional MAE: MAE / mean(measured)
            measured_values = df.loc[valid_mask, measured_col]
            mean_measured = measured_values.mean()
            frac_mae = (mae / mean_measured * 100) if mean_measured != 0 else 0.0
            
            metrics[plane] = {
                'n_valid': len(residuals),
                'mae_mm': mae,
                'frac_mae_percent': frac_mae,
                'mean_measured_mm': mean_measured,
            }
    
    return metrics if metrics else None


def generate_analysis_report(
    archive_path: Path,
    reference_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> None:
    """
    Generate a comprehensive analysis report for an archived model.

    Parameters
    ----------
    archive_path : Path
        Path to the .h5 archived model
    reference_path : Path, optional
        Path to reference .pt checkpoint for comparison
    output_dir : Path, optional
        Directory to save output files. Defaults to same directory as archive.
    """
    if output_dir is None:
        output_dir = archive_path.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = archive_path.stem
    report_path = output_dir / f"{base_name}_analysis.txt"

    print(f"\n{'='*80}")
    print("ARCHIVED CALIBRATION MODEL ANALYSIS REPORT")
    print(f"{'='*80}\n")

    # Inspect archive
    print("1. ARCHIVE INSPECTION")
    print("-" * 80)
    info = inspect_archive(archive_path)
    print(f"Path: {info['path']}")
    print(f"Exists: {info['exists']}")
    print(f"Size: {info['size_mb']:.2f} MB")
    print(f"Datasets: {len(info['datasets'])}")
    print(f"Groups: {len(info['groups'])}")
    if info["datasets"]:
        for dataset in info["datasets"]:
            print(f"  - {dataset['name']}: {dataset['shape']} ({dataset['size_mb']:.2f} MB)")

    # Load model
    print("\n2. MODEL LOADING")
    print("-" * 80)
    model = load_archived_model(archive_path)
    if model is not None:
        print(f"✓ Successfully loaded model: {type(model).__name__}")
        print(f"  Device: {next((p.device for p in model.parameters()), 'N/A')}")
        print(f"  Dtype: {next((p.dtype for p in model.parameters()), 'N/A')}")
    else:
        print("✗ Failed to load model")
        return

    # Extract parameters
    print("\n3. MODEL PARAMETERS")
    print("-" * 80)
    params = extract_model_parameters(model)
    print(f"Total parameters extracted: {len(params)}")
    print("\nTransform Parameters:")
    for key in sorted(params.keys()):
        if "transform_" in key:
            print(f"  {key}: {params[key].get('value', 'N/A')}")

    # Save summary plot
    print("\n4. GENERATING PLOTS")
    print("-" * 80)
    fig = plot_model_summary(model, title=f"Archived Model: {base_name}")
    plot_path = output_dir / f"{base_name}_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved model summary plot: {plot_path}")

    # Plot prediction agreement
    fig = plot_model_prediction_agreement(
        model, archive_path, title=f"Model Prediction Agreement: {base_name}"
    )
    if fig is not None:
        plot_path = output_dir / f"{base_name}_prediction_agreement.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved prediction agreement plot: {plot_path}")

    # Plot emittance vs PV scans
    fig = plot_emittance_vs_pv(model, title=f"Emittance Scans: {base_name}")
    if fig is not None:
        plot_path = output_dir / f"{base_name}_emittance_scans.png"
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved emittance scans plot: {plot_path}")

    # Compare with reference if provided
    if reference_path is not None and reference_path.exists():
        print("\n5. COMPARISON WITH REFERENCE")
        print("-" * 80)
        # Create temporary archive from reference pt file
        # (This requires the reference to be loadable independently)
        print("Note: Reference comparison requires additional setup")

    # Write text report
    print("\n6. SAVING REPORT")
    print("-" * 80)
    
    # Calculate error metrics
    csv_path = output_dir / f"{base_name}.csv"
    error_metrics = calculate_error_metrics(csv_path)
    
    with report_path.open("w") as f:
        f.write("ARCHIVED CALIBRATION MODEL ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("ARCHIVE INFORMATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Path: {info['path']}\n")
        f.write(f"Size: {info['size_mb']:.2f} MB\n")
        f.write(f"Datasets: {len(info['datasets'])}\n\n")

        f.write("MODEL PARAMETERS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total Parameters: {len(params)}\n\n")

        f.write("Transform Parameters:\n")
        for key in sorted(params.keys()):
            if "transform_" in key:
                f.write(f"  {key}: {params[key].get('value', 'N/A')}\n")

        # Write error metrics if available
        if error_metrics:
            f.write("\n")
            f.write("MODEL PREDICTION ERROR METRICS\n")
            f.write("-" * 80 + "\n")
            for plane in ('x', 'y'):
                if plane in error_metrics:
                    metrics = error_metrics[plane]
                    f.write(f"Plane {plane.upper()}:\n")
                    f.write(f"  Valid measurements: {metrics['n_valid']}\n")
                    f.write(f"  Mean absolute error (MAE): {metrics['mae_mm']:.6f} mm\n")
                    f.write(f"  Fractional MAE: {metrics['frac_mae_percent']:.2f}%\n")
                    f.write(f"  Mean measured value: {metrics['mean_measured_mm']:.6f} mm\n")
                    f.write("\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"✓ Saved analysis report: {report_path}")
    print(f"\n{'='*80}\nANALYSIS COMPLETE\n{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze archived calibration models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("archive", type=Path, help="Path to archived model (.h5)")
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference checkpoint (.pt) for comparison",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for analysis results (default: same as archive)",
    )

    args = parser.parse_args()

    if not args.archive.exists():
        print(f"Error: Archive file not found: {args.archive}")
        return 1

    try:
        generate_analysis_report(args.archive, args.reference, args.output)
        return 0
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
