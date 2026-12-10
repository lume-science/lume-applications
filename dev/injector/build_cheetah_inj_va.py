"""Build the injector VA from the matched JSON with local CQ/SQ/SOL1 controls."""

from math import cos, pi, sin
from pathlib import Path

import torch
from cheetah import Multipole, Segment
from lume.actions import WritableActionMixin
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator
from lume_torch.variables import TorchScalarVariable
from slac_model.models.cu import get_cu_hxr_cheetah_va
from slac_model.pv_conversion.utils import get_magnetic_rigidity


def magnetic_rigidity(simulator: CheetahSimulator, element_name: str) -> torch.Tensor:
    """Return electron-beam rigidity in kG-m using entrance momentum, not energy."""
    energy = simulator.energies[element_name]
    mass = simulator.beam_distribution.species.mass_eV
    momentum = torch.sqrt(energy.square() - mass**2)
    return get_magnetic_rigidity(momentum)


class ThinQuadrupolePV(TorchScalarVariable, WritableActionMixin):
    """Integrated gradient PV for a pure zero-length CQ/SQ quadrupole."""

    element_name: str
    pv_tilt: float
    unit: str = "kG"

    def _element(self, simulator: CheetahSimulator) -> Multipole:
        element = getattr(simulator.segment, self.element_name)
        if not isinstance(element, Multipole) or torch.any(element.length != 0):
            raise ValueError(f"{self.element_name} must be a zero-length Multipole")
        if (
            element.max_order != 1
            or element.polynom_a.shape[-1] != 2
            or element.polynom_b.shape[-1] != 2
            or torch.any(element.polynom_a[..., 0] != 0)
            or torch.any(element.polynom_b[..., 0] != 0)
        ):
            raise ValueError(
                f"{self.element_name} must contain only quadrupole coefficients"
            )
        return element

    def _get(self, simulator: CheetahSimulator) -> torch.Tensor:
        element = self._element(simulator)
        strength = element.polynom_b[..., 1] * cos(
            2 * self.pv_tilt
        ) - element.polynom_a[..., 1] * sin(2 * self.pv_tilt)
        return strength * magnetic_rigidity(simulator, self.element_name)

    def _set(self, simulator: CheetahSimulator, value: float | torch.Tensor) -> None:
        element = self._element(simulator)
        strength = torch.as_tensor(
            value, dtype=element.polynom_b.dtype, device=element.polynom_b.device
        ) / magnetic_rigidity(simulator, self.element_name)
        # Rebuild from this PV alone, without retaining previous writes' graphs.
        zero = torch.zeros_like(strength)
        element.polynom_b = torch.stack(
            (zero, strength * cos(2 * self.pv_tilt)), dim=-1
        )
        # Bmad's positive T1 rotates a normal quadrupole into negative skew.
        element.polynom_a = torch.stack(
            (zero, -strength * sin(2 * self.pv_tilt)), dim=-1
        )


class SplitSolenoidPV(TorchScalarVariable, WritableActionMixin):
    """One solenoid field PV driving both SOL1 tracking slices."""

    element_names: tuple[str, str] = ("sol1#1", "sol1#2")
    unit: str = "kG"

    def _get(self, simulator: CheetahSimulator) -> torch.Tensor:
        fields = [
            2 * getattr(simulator.segment, name).k * magnetic_rigidity(simulator, name)
            for name in self.element_names
        ]
        if not torch.allclose(fields[0], fields[1], rtol=1e-12, atol=1e-14):
            raise ValueError("SOL1 slices have different fields")
        return fields[0]

    def _set(self, simulator: CheetahSimulator, value: float | torch.Tensor) -> None:
        for name in self.element_names:
            element = getattr(simulator.segment, name)
            field = torch.as_tensor(
                value, dtype=element.k.dtype, device=element.k.device
            )
            element.k = field / (2 * magnetic_rigidity(simulator, name))


def build_cheetah_inj_va() -> LUMECheetahModel:
    """Load the matched lattice with a reproducible float64 entrance beam.

    Reuse the SLAC factory's beam and standard actions, then replace the simulator
    and register split-SOL1 and thin CQ/SQ actions after VA construction. The JSON
    stores rotated multipole coefficients, so SQ's PV orientation is independent
    of its (zero) element tilt. No Bmad model is needed.

    Standard magnet actions still use SLAC's energy-based rigidity; the calibration
    script corrects their normalized strengths for the optics comparison.
    """
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cheetah_va = get_cu_hxr_cheetah_va(
                start_element="CATHODE", end_element="OTR2"
            )
        segment = Segment.from_lattice_json(
            Path(__file__).with_name("cu_inj_benchmarked.json"),
            sanitize_names=False,
            dtype=torch.float64,
        )
        cheetah_va.simulator = CheetahSimulator(
            segment=segment,
            initial_beam_distribution=cheetah_va.simulator.initial_beam_distribution,
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    sol1 = getattr(segment, "sol1#1")

    for suffix in ("BCTRL", "BDES", "BCON", "BACT"):
        cheetah_va.register_action_variable(
            SplitSolenoidPV(
                name=f"{sol1.metadata['alias']}:{suffix}", read_only=suffix == "BACT"
            )
        )
        for name, pv_tilt in (("cq01", 0.0), ("sq01", pi / 4)):
            element = getattr(segment, name)
            cheetah_va.register_action_variable(
                ThinQuadrupolePV(
                    name=f"{element.metadata['alias']}:{suffix}",
                    element_name=name,
                    pv_tilt=pv_tilt,
                    read_only=suffix == "BACT",
                )
            )
    cheetah_va.set({})

    return cheetah_va
