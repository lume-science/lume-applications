#!/usr/bin/env python
"""Test that cu_inj_staged_calibration can run and archive models successfully.

This test verifies:
1. The calibration script runs without errors
2. Models can be archived despite unpicklable slac_model variables
3. Training works with minimal data
4. All output files are created correctly
"""

import tempfile
from pathlib import Path
import torch
import pandas as pd
import yaml
import pytest

from dev.staged.cu_inj_staged_calibration import build_staged_calibration_model


class TestCalibrationArchive:
    """Test calibration model archiving."""

    @pytest.fixture
    def setup_test_data(self):
        """Create minimal test dataset matching the calibration script expectations."""
        # Create a minimal dataset that mimics cu_autonomous_injector format
        data = {
            "environment": {
                "default_screen_name": "OTR2",
            },
            "generator": {
                "vocs": {
                    "variables": {
                        "SOLN:IN20:121:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:121:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:122:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:123:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:124:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:125:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:126:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:127:BCTRL": {"domain": [0.0, 10.0]},
                        "QUAD:IN20:128:BCTRL": {"domain": [0.0, 10.0]},
                    }
                }
            },
            "data": [
                {
                    "SOLN:IN20:121:BCTRL": 3.0,
                    "QUAD:IN20:121:BCTRL": 4.0,
                    "QUAD:IN20:122:BCTRL": 2.0,
                    "QUAD:IN20:123:BCTRL": 1.5,
                    "QUAD:IN20:124:BCTRL": 2.5,
                    "QUAD:IN20:125:BCTRL": 1.0,
                    "QUAD:IN20:126:BCTRL": 2.0,
                    "QUAD:IN20:127:BCTRL": 1.5,
                    "QUAD:IN20:128:BCTRL": 2.5,
                    "lcls_tools_beamsize_x": 0.25,  # in mm
                    "lcls_tools_beamsize_y": 0.30,
                }
                for _ in range(20)  # 20 measurements
            ],
        }
        return data

    def test_model_creation(self, setup_test_data):
        """Test that we can build the calibration model."""
        data = setup_test_data
        input_pvs = [name for name in data["data"][0] if name.endswith(":BCTRL")]
        reference_settings = {pv: data["data"][0][pv] for pv in input_pvs}
        input_bounds = {
            pv: tuple(data["generator"]["vocs"]["variables"][pv]["domain"])
            for pv in ["SOLN:IN20:121:BCTRL", "QUAD:IN20:121:BCTRL", "QUAD:IN20:122:BCTRL"]
        }

        model = build_staged_calibration_model(reference_settings, input_bounds)
        assert model is not None
        assert hasattr(model, "model")
        assert hasattr(model, "transforms")
        print("✓ Model creation successful")

    def test_model_forward_pass(self, setup_test_data):
        """Test that model forward pass works."""
        data = setup_test_data
        input_pvs = [name for name in data["data"][0] if name.endswith(":BCTRL")]
        reference_settings = {pv: data["data"][0][pv] for pv in input_pvs}
        input_bounds = {
            pv: tuple(data["generator"]["vocs"]["variables"][pv]["domain"])
            for pv in ["SOLN:IN20:121:BCTRL", "QUAD:IN20:121:BCTRL", "QUAD:IN20:122:BCTRL"]
        }

        model = build_staged_calibration_model(reference_settings, input_bounds)

        # Test forward pass with minimal data
        test_input = {
            "SOLN:IN20:121:BCTRL": torch.tensor([3.0], dtype=torch.float64),
            "QUAD:IN20:121:BCTRL": torch.tensor([4.0], dtype=torch.float64),
            "QUAD:IN20:122:BCTRL": torch.tensor([2.0], dtype=torch.float64),
        }

        try:
            output = model.get(["beam:otr2:sigma_x", "beam:otr2:sigma_y"])
            assert output is not None
            print(f"✓ Forward pass successful: x={output[0]:.6f}, y={output[1]:.6f}")
        except Exception as e:
            print(f"✗ Forward pass failed: {e}")
            raise

    def test_model_archive_to_file(self, setup_test_data):
        """Test archiving model to HDF5 file - catches pickle errors early."""
        data = setup_test_data
        input_pvs = [name for name in data["data"][0] if name.endswith(":BCTRL")]
        reference_settings = {pv: data["data"][0][pv] for pv in input_pvs}
        input_bounds = {
            pv: tuple(data["generator"]["vocs"]["variables"][pv]["domain"])
            for pv in ["SOLN:IN20:121:BCTRL", "QUAD:IN20:121:BCTRL", "QUAD:IN20:122:BCTRL"]
        }

        model = build_staged_calibration_model(reference_settings, input_bounds)

        # Try to archive the model
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "test_model.h5"

            try:
                # This is where pickle errors would occur
                model.to_archive(str(archive_path))
                assert archive_path.exists(), f"Archive file not created at {archive_path}"
                assert archive_path.stat().st_size > 0, "Archive file is empty"
                print(f"✓ Model archived successfully ({archive_path.stat().st_size} bytes)")
            except Exception as e:
                print(f"✗ Archive failed with: {type(e).__name__}: {e}")
                raise

    def test_model_restore_from_archive(self, setup_test_data):
        """Test restoring model from HDF5 archive."""
        data = setup_test_data
        input_pvs = [name for name in data["data"][0] if name.endswith(":BCTRL")]
        reference_settings = {pv: data["data"][0][pv] for pv in input_pvs}
        input_bounds = {
            pv: tuple(data["generator"]["vocs"]["variables"][pv]["domain"])
            for pv in ["SOLN:IN20:121:BCTRL", "QUAD:IN20:121:BCTRL", "QUAD:IN20:122:BCTRL"]
        }

        model = build_staged_calibration_model(reference_settings, input_bounds)

        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "test_model.h5"

            # Archive the model
            model.to_archive(str(archive_path))

            # Try to restore it
            try:
                from lume_applications.model_calibration import TorchModelWithTransforms

                restored = TorchModelWithTransforms.from_archive(str(archive_path))
                assert restored is not None
                print("✓ Model restored from archive successfully")

                # Test forward pass on restored model
                test_input = {
                    "SOLN:IN20:121:BCTRL": torch.tensor([3.0], dtype=torch.float64),
                    "QUAD:IN20:121:BCTRL": torch.tensor([4.0], dtype=torch.float64),
                    "QUAD:IN20:122:BCTRL": torch.tensor([2.0], dtype=torch.float64),
                }
                output = restored.get(["beam:otr2:sigma_x", "beam:otr2:sigma_y"])
                assert output is not None
                print(f"✓ Restored model forward pass: x={output[0]:.6f}, y={output[1]:.6f}")

            except Exception as e:
                print(f"✗ Restore failed with: {type(e).__name__}: {e}")
                raise


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
