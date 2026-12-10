#!/usr/bin/env python
"""
Test script for archive implementation in calibration models.

This script tests:
1. TorchModelWithTransforms to_archive/from_archive
2. NeuralNetworkBeamSurrogate to_archive/from_archive  
3. Archive/restore cycle integrity
"""

import tempfile
from pathlib import Path

import h5py
import torch
from lume.variables import Variable
from lume_torch.variables import TorchScalarVariable
from lume_cheetah.actions import CheetahWritableScalarVariable

from lume_applications.model_calibration import (
    TorchAffineTransform,
    TorchModelWithTransforms,
)
from lume_applications.model_calibration.surrogate_models.beam_surrogate import (
    NeuralNetworkBeamSurrogate,
    NNBeam,
)
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator

from cheetah.accelerator import Segment, Quadrupole, Drift
from cheetah.particles import ParticleBeam


def test_torch_model_with_transforms_archive():
    """Test TorchModelWithTransforms archive/restore cycle."""
    print("\n" + "="*80)
    print("TEST 1: TorchModelWithTransforms Archive/Restore")
    print("="*80)

    # Create a simple LUMECheetahModel
    segment = Segment([
        Quadrupole(name="Q1", length=torch.tensor(0.5), k1=torch.tensor(1.0)),
        Drift(name="D1", length=torch.tensor(1.0)),
    ])

    particle_beam = ParticleBeam.from_twiss(
        beta_x=torch.tensor(1.0),
        beta_y=torch.tensor(1.0),
        num_particles=100,
        energy=torch.tensor(1e6),
    )

    simulator = CheetahSimulator(
        segment=segment,
        initial_beam_distribution=particle_beam
    )

    # Create a proper action variable
    variables = [
        CheetahWritableScalarVariable(
            name="Q1_k",
            element_name="Q1",
            element_attribute="k1",
        )
    ]

    model = LUMECheetahModel(simulator, action_variables=variables)

    # Wrap with transforms
    transforms = {
        "Q1_k": TorchAffineTransform(scale=0.5, offset=0.1, dtype=torch.float64)
    }

    wrapped_model = TorchModelWithTransforms(model, transforms)

    # Modify the wrapped model state
    wrapped_model.set({"Q1_k": torch.tensor(1.5)})
    expected_value = wrapped_model.get_value("Q1_k")

    print(f"Original wrapped model Q1_k (external coords): {expected_value}")

    # Archive the model
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / "wrapped_model.h5"
        
        print(f"Archiving to: {archive_path}")
        wrapped_model.to_archive(archive_path)
        
        assert archive_path.exists(), "Archive file not created"
        archive_size = archive_path.stat().st_size
        print(f"Archive created: {archive_size} bytes")

        # Restore the model
        print("Restoring model from archive...")
        restored_model = TorchModelWithTransforms.from_archive(archive_path)

        # Verify restored state
        restored_value = restored_model.get_value("Q1_k")
        print(f"Restored wrapped model Q1_k (external coords): {restored_value}")

        assert torch.allclose(expected_value, restored_value), \
            f"Values don't match: {expected_value} vs {restored_value}"

        print("✓ TEST 1 PASSED: TorchModelWithTransforms archive/restore works correctly")


def test_neural_network_beam_surrogate_archive():
    """Test NeuralNetworkBeamSurrogate archive/restore cycle."""
    print("\n" + "="*80)
    print("TEST 2: NeuralNetworkBeamSurrogate Archive/Restore")
    print("="*80)

    # Create input variables
    variables = [
        TorchScalarVariable(
            name="input_1",
            value_range=(-1.0, 1.0),
            default_value=0.0,
        ),
        TorchScalarVariable(
            name="input_2",
            value_range=(-1.0, 1.0),
            default_value=0.0,
        ),
    ]

    # Create a simple neural network
    network = NNBeam(
        network=torch.nn.Sequential(
            torch.nn.Linear(2, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, 14),
        ).double(),
        mode="transverse_covariance",
        initial_scales=[1e-4] * 4,
        sigma_tau=1e-5,
        sigma_p=1e-5,
        energy=1e6,
    )

    # Create the surrogate
    beam = ParticleBeam.from_twiss(
        beta_x=torch.tensor(1.0, dtype=torch.float64),
        beta_y=torch.tensor(1.0, dtype=torch.float64),
        num_particles=100,
        energy=torch.tensor(1e6, dtype=torch.float64),
    )

    surrogate = NeuralNetworkBeamSurrogate(
        action_variables=variables,
        network=network,
        num_particles=beam.num_particles,
        total_charge=beam.total_charge,
        s=beam.s,
        species="electron",
        dtype=torch.float64,
    )

    # Get initial output
    surrogate.set({"input_1": torch.tensor(-0.5), "input_2": torch.tensor(0.5)})
    expected_particles = surrogate.cheetah_final_particles

    print(f"Original surrogate output particles shape: {expected_particles.particles.shape}")

    # Archive the surrogate
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / "surrogate.h5"

        print(f"Archiving to: {archive_path}")
        surrogate.to_archive(archive_path)

        assert archive_path.exists(), "Archive file not created"
        archive_size = archive_path.stat().st_size
        print(f"Archive created: {archive_size} bytes")

        # Restore the surrogate
        print("Restoring surrogate from archive...")
        restored_surrogate = NeuralNetworkBeamSurrogate.from_archive(archive_path)

        # Verify restored state
        restored_particles = restored_surrogate.cheetah_final_particles

        print(f"Restored surrogate output particles shape: {restored_particles.particles.shape}")

        torch.testing.assert_close(
            expected_particles.particles,
            restored_particles.particles,
            rtol=1e-5,
            atol=1e-10,
        )

        print("✓ TEST 2 PASSED: NeuralNetworkBeamSurrogate archive/restore works correctly")


def test_archive_to_hdf5_group():
    """Test archiving to an HDF5 group instead of a file."""
    print("\n" + "="*80)
    print("TEST 3: Archive to HDF5 Group")
    print("="*80)

    # Create a simple LUMECheetahModel
    segment = Segment([
        Quadrupole(name="Q1", length=torch.tensor(0.5), k1=torch.tensor(1.0)),
    ])

    particle_beam = ParticleBeam.from_twiss(
        beta_x=torch.tensor(1.0),
        beta_y=torch.tensor(1.0),
        num_particles=100,
        energy=torch.tensor(1e6),
    )

    simulator = CheetahSimulator(
        segment=segment,
        initial_beam_distribution=particle_beam
    )

    variables = [
        CheetahWritableScalarVariable(
            name="Q1_k",
            element_name="Q1",
            element_attribute="k1",
        )
    ]

    model = LUMECheetahModel(simulator, action_variables=variables)
    transforms = {"Q1_k": TorchAffineTransform(scale=0.5, offset=0.1)}
    wrapped_model = TorchModelWithTransforms(model, transforms)

    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / "archive.h5"

        # Archive to HDF5 group
        print(f"Creating HDF5 file: {archive_path}")
        with h5py.File(archive_path, "w") as f:
            group = f.create_group("model_state")
            print("Archiving to group 'model_state'...")
            wrapped_model.to_archive(group)
            print(f"Group contains datasets: {list(group.keys())}")

        # Restore from group
        print("Restoring from group...")
        with h5py.File(archive_path, "r") as f:
            restored_model = TorchModelWithTransforms.from_archive(f["model_state"])

        print("✓ TEST 3 PASSED: Archiving to HDF5 group works correctly")


def main():
    print("\n" + "="*80)
    print("ARCHIVE IMPLEMENTATION TEST SUITE")
    print("="*80)

    try:
        test_torch_model_with_transforms_archive()
        test_neural_network_beam_surrogate_archive()
        test_archive_to_hdf5_group()

        print("\n" + "="*80)
        print("ALL TESTS PASSED ✓")
        print("="*80 + "\n")
        return 0

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
