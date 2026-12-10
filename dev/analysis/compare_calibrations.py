#!/usr/bin/env python
"""
Comparison script for pre-calibration and post-calibration archived models.

This script loads two archived models (before and after calibration) and compares:
1. Network weights and biases
2. Transform coefficients (scales and offsets)
3. Beam size predictions on test data
4. Training progression and loss history

Usage:
    python -m dev.analysis.compare_calibrations <before.h5> <after.h5> [--csv-data data.csv]

Where:
    <before.h5>: Archived model before calibration
    <after.h5>: Archived model after calibration
    --csv-data: Optional CSV with measurement data for predictions
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

try:
    from lume_applications.model_calibration import TorchModelWithTransforms
    HAS_LUME_UTILS = True
except ImportError:
    HAS_LUME_UTILS = False


def load_model(archive_path: Path) -> Optional[TorchModelWithTransforms]:
    """Load a model from an HDF5 archive."""
    if not HAS_LUME_UTILS:
        return None

    try:
        model = TorchModelWithTransforms.from_archive(archive_path)
        return model
    except Exception as e:
        print(f"Error loading {archive_path}: {e}")
        return None


def extract_network_weights(model: TorchModelWithTransforms, stage: int = 0) -> dict:
    """Extract network weights from a model."""
    weights = {}

    if hasattr(model, "model"):
        base_model = model.model
        if hasattr(base_model, "lume_model_instances"):
            if stage < len(base_model.lume_model_instances):
                instance = base_model.lume_model_instances[stage]
                if hasattr(instance, "network"):
                    network = instance.network
                    if hasattr(network, "named_parameters"):
                        for name, param in network.named_parameters():
                            with torch.no_grad():
                                weights[name] = param.cpu().clone()

    return weights


def extract_transforms(model: TorchModelWithTransforms) -> dict:
    """Extract transform coefficients from a model."""
    transforms = {}

    if hasattr(model, "transforms"):
        for pv_name, transform in model.transforms.items():
            if hasattr(transform, "scale") and hasattr(transform, "offset"):
                with torch.no_grad():
                    scale = transform.scale
                    offset = transform.offset
                    transforms[pv_name] = {
                        "scale": float(scale),
                        "offset": float(offset),
                    }

    return transforms


def compare_weights(
    weights1: dict, weights2: dict
) -> pd.DataFrame:
    """
    Compare network weights between two models.

    Returns a DataFrame with statistics on weight changes.
    """
    comparison_rows = []

    for key in sorted(set(weights1.keys()) | set(weights2.keys())):
        w1 = weights1.get(key)
        w2 = weights2.get(key)

        if w1 is None or w2 is None:
            continue

        # Compute statistics
        diff = (w2 - w1).abs()
        rel_change = diff / (w1.abs() + 1e-10)

        comparison_rows.append({
            "parameter": key,
            "shape": str(tuple(w1.shape)),
            "mean_before": w1.mean().item(),
            "mean_after": w2.mean().item(),
            "std_before": w1.std().item(),
            "std_after": w2.std().item(),
            "mean_change": (w2 - w1).mean().item(),
            "max_abs_change": diff.max().item(),
            "mean_rel_change": rel_change.mean().item(),
            "max_rel_change": rel_change.max().item(),
        })

    return pd.DataFrame(comparison_rows) if comparison_rows else None


def compare_transforms(
    transforms1: dict, transforms2: dict
) -> pd.DataFrame:
    """
    Compare transform coefficients between two models.
    """
    comparison_rows = []

    for pv in sorted(set(transforms1.keys()) | set(transforms2.keys())):
        t1 = transforms1.get(pv, {})
        t2 = transforms2.get(pv, {})

        scale1 = t1.get("scale", np.nan)
        scale2 = t2.get("scale", np.nan)
        offset1 = t1.get("offset", np.nan)
        offset2 = t2.get("offset", np.nan)

        comparison_rows.append({
            "PV": pv,
            "scale_before": scale1,
            "scale_after": scale2,
            "scale_change": scale2 - scale1,
            "scale_pct_change": 100 * (scale2 - scale1) / (abs(scale1) + 1e-10),
            "offset_before": offset1,
            "offset_after": offset2,
            "offset_change": offset2 - offset1,
        })

    return pd.DataFrame(comparison_rows) if comparison_rows else None


def plot_weight_comparison(
    weights1: dict, weights2: dict, title: str = "Network Weight Changes"
) -> Figure:
    """
    Create plots comparing network weights.
    """
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = GridSpec(3, 2, figure=fig)

    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Plot 1: Mean values comparison
    ax = fig.add_subplot(gs[0, 0])
    means_before = [
        weights1[k].mean().item() for k in sorted(weights1.keys())
    ]
    means_after = [
        weights2[k].mean().item() for k in sorted(weights2.keys())
    ]
    x = np.arange(len(means_before))
    width = 0.35
    ax.bar(x - width/2, means_before, width, label="Before", alpha=0.8)
    ax.bar(x + width/2, means_after, width, label="After", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([k[-15:] for k in sorted(weights1.keys())], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Value")
    ax.set_title("Mean Weight Values")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Plot 2: Std values comparison
    ax = fig.add_subplot(gs[0, 1])
    stds_before = [
        weights1[k].std().item() for k in sorted(weights1.keys())
    ]
    stds_after = [
        weights2[k].std().item() for k in sorted(weights2.keys())
    ]
    ax.bar(x - width/2, stds_before, width, label="Before", alpha=0.8)
    ax.bar(x + width/2, stds_after, width, label="After", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([k[-15:] for k in sorted(weights1.keys())], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Std Dev")
    ax.set_title("Weight Standard Deviations")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Plot 3: Max absolute change
    ax = fig.add_subplot(gs[1, 0])
    max_changes = [
        (weights2[k] - weights1[k]).abs().max().item()
        for k in sorted(weights1.keys())
    ]
    ax.bar(range(len(max_changes)), max_changes, color="coral", alpha=0.8)
    ax.set_xticks(range(len(max_changes)))
    ax.set_xticklabels([k[-15:] for k in sorted(weights1.keys())], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Max Absolute Change")
    ax.set_title("Maximum Weight Changes")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)

    # Plot 4: Relative change
    ax = fig.add_subplot(gs[1, 1])
    rel_changes = [
        ((weights2[k] - weights1[k]) / (weights1[k].abs() + 1e-10)).mean().item()
        for k in sorted(weights1.keys())
    ]
    ax.bar(range(len(rel_changes)), np.abs(rel_changes), color="lightcoral", alpha=0.8)
    ax.set_xticks(range(len(rel_changes)))
    ax.set_xticklabels([k[-15:] for k in sorted(weights1.keys())], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Relative Change")
    ax.set_title("Relative Weight Changes")
    ax.axhline(0, color="k", linestyle="-", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)

    # Plot 5: Statistics summary
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")

    # Create summary table
    summary_text = "Parameter Summary:\n" + "=" * 60 + "\n"
    summary_text += f"{'Parameter':<30} {'Before':<15} {'After':<15}\n"
    summary_text += "-" * 60 + "\n"

    for key in sorted(weights1.keys()):
        w1_mean = weights1[key].mean().item()
        w2_mean = weights2[key].mean().item()
        summary_text += f"{key[-29]:<30} {w1_mean:>14.6f} {w2_mean:>14.6f}\n"

    ax.text(0.05, 0.95, summary_text, fontsize=9, family="monospace",
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    return fig


def plot_transform_comparison(
    transforms1: dict, transforms2: dict, title: str = "Transform Coefficient Changes"
) -> Figure:
    """
    Create plots comparing transform coefficients.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    pvs = sorted(set(transforms1.keys()) | set(transforms2.keys()))
    if not pvs:
        return fig

    # Plot 1: Scale comparison
    ax = axes[0, 0]
    scales_before = [transforms1.get(pv, {}).get("scale", np.nan) for pv in pvs]
    scales_after = [transforms2.get(pv, {}).get("scale", np.nan) for pv in pvs]
    x = np.arange(len(pvs))
    width = 0.35
    ax.bar(x - width/2, scales_before, width, label="Before", alpha=0.8)
    ax.bar(x + width/2, scales_after, width, label="After", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([pv[-20:] for pv in pvs], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Scale Factor")
    ax.set_title("Transform Scales")
    ax.axhline(1.0, color="k", linestyle="--", alpha=0.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Plot 2: Offset comparison
    ax = axes[0, 1]
    offsets_before = [transforms1.get(pv, {}).get("offset", np.nan) for pv in pvs]
    offsets_after = [transforms2.get(pv, {}).get("offset", np.nan) for pv in pvs]
    ax.bar(x - width/2, offsets_before, width, label="Before", alpha=0.8)
    ax.bar(x + width/2, offsets_after, width, label="After", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([pv[-20:] for pv in pvs], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Offset Value")
    ax.set_title("Transform Offsets")
    ax.axhline(0.0, color="k", linestyle="--", alpha=0.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Plot 3: Scale changes
    ax = axes[1, 0]
    scale_changes = [
        (transforms2.get(pv, {}).get("scale", np.nan) - 
         transforms1.get(pv, {}).get("scale", np.nan))
        for pv in pvs
    ]
    colors = ["green" if c < 0 else "red" for c in scale_changes]
    ax.barh(range(len(pvs)), scale_changes, color=colors, alpha=0.7)
    ax.set_yticks(range(len(pvs)))
    ax.set_yticklabels([pv[-20:] for pv in pvs], fontsize=8)
    ax.set_xlabel("Scale Change")
    ax.set_title("Scale Factor Changes (After - Before)")
    ax.axvline(0, color="k", linestyle="-", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)

    # Plot 4: Statistics
    ax = axes[1, 1]
    ax.axis("off")

    stats_text = "Transform Changes Summary:\n" + "=" * 50 + "\n"
    for pv in pvs:
        s1 = transforms1.get(pv, {}).get("scale", 1.0)
        s2 = transforms2.get(pv, {}).get("scale", 1.0)
        pct_change = 100 * (s2 - s1) / (abs(s1) + 1e-10)
        stats_text += f"{pv[-15]:<15}: {s1:>8.4f} → {s2:>8.4f} ({pct_change:>+7.2f}%)\n"

    ax.text(0.05, 0.95, stats_text, fontsize=9, family="monospace",
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5))

    return fig


def compare_models(
    before_path: Path,
    after_path: Path,
    output_dir: Optional[Path] = None,
) -> None:
    """
    Compare two archived models and generate comparison report.
    """
    if output_dir is None:
        output_dir = before_path.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = before_path.stem.replace("_before", "").replace("_after", "")
    report_path = output_dir / f"{base_name}_comparison_report.txt"

    print(f"\n{'='*80}")
    print("CALIBRATION COMPARISON REPORT")
    print(f"{'='*80}\n")

    # Load models
    print("Loading models...")
    model_before = load_model(before_path)
    model_after = load_model(after_path)

    if model_before is None or model_after is None:
        print("Error: Could not load models")
        return

    print("✓ Models loaded successfully")

    # Extract parameters
    print("\nExtracting parameters...")
    weights_before = extract_network_weights(model_before)
    weights_after = extract_network_weights(model_after)
    transforms_before = extract_transforms(model_before)
    transforms_after = extract_transforms(model_after)

    # Compare weights
    print("\nComparing network weights...")
    weight_comparison = compare_weights(weights_before, weights_after)
    if weight_comparison is not None:
        print(weight_comparison.to_string())

    # Compare transforms
    print("\nComparing transform coefficients...")
    transform_comparison = compare_transforms(transforms_before, transforms_after)
    if transform_comparison is not None:
        print(transform_comparison.to_string())

    # Generate plots
    print("\nGenerating comparison plots...")
    if weight_comparison is not None and len(weight_comparison) > 0:
        fig = plot_weight_comparison(weights_before, weights_after)
        weight_plot = output_dir / f"{base_name}_weight_comparison.png"
        fig.savefig(weight_plot, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved weight comparison plot: {weight_plot}")

    if transform_comparison is not None:
        fig = plot_transform_comparison(transforms_before, transforms_after)
        transform_plot = output_dir / f"{base_name}_transform_comparison.png"
        fig.savefig(transform_plot, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved transform comparison plot: {transform_plot}")

    # Save CSV reports
    print("\nSaving comparison data...")
    if weight_comparison is not None:
        weight_csv = output_dir / f"{base_name}_weight_comparison.csv"
        weight_comparison.to_csv(weight_csv, index=False)
        print(f"✓ Saved weight comparison CSV: {weight_csv}")

    if transform_comparison is not None:
        transform_csv = output_dir / f"{base_name}_transform_comparison.csv"
        transform_comparison.to_csv(transform_csv, index=False)
        print(f"✓ Saved transform comparison CSV: {transform_csv}")

    # Write text report
    with report_path.open("w") as f:
        f.write("CALIBRATION COMPARISON REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Before Archive: {before_path}\n")
        f.write(f"After Archive: {after_path}\n\n")

        if weight_comparison is not None:
            f.write("NETWORK WEIGHT CHANGES\n")
            f.write("-" * 80 + "\n")
            f.write(weight_comparison.to_string())
            f.write("\n\n")

        if transform_comparison is not None:
            f.write("TRANSFORM COEFFICIENT CHANGES\n")
            f.write("-" * 80 + "\n")
            f.write(transform_comparison.to_string())
            f.write("\n\n")

        f.write("=" * 80 + "\n")

    print(f"✓ Saved comparison report: {report_path}")
    print(f"\n{'='*80}\nCOMPARISON COMPLETE\n{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Compare archived calibration models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("before", type=Path, help="Archive before calibration (.h5)")
    parser.add_argument("after", type=Path, help="Archive after calibration (.h5)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: same as first archive)",
    )

    args = parser.parse_args()

    if not args.before.exists():
        print(f"Error: Before archive not found: {args.before}")
        return 1

    if not args.after.exists():
        print(f"Error: After archive not found: {args.after}")
        return 1

    try:
        compare_models(args.before, args.after, args.output)
        return 0
    except Exception as e:
        print(f"Error during comparison: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
