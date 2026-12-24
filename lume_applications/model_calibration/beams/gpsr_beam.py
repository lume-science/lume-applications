"""LUME beam source for GPSR particle generators."""

from typing import Any

import torch
from cheetah.particles import ParticleBeam
from lume.model import LUMEModel
from lume.variables import Variable
from lume_cheetah.staged_model import CheetahFinalParticlesMixIn


class GPSRBeamModel(LUMEModel, torch.nn.Module, CheetahFinalParticlesMixIn):
    """Expose a GPSR beam generator as the source of a Cheetah staged model.

    The generator is registered directly, so its parameters are available to
    PyTorch optimizers and staged-model device, dtype and train/eval operations.
    It must return a ParticleBeam, as GPSR's NNParticleBeamGenerator does.
    Each access generates a new beam; sampling and reproducibility are
    controlled by the generator.

    This source has no LUME variables. Beamline controls and diagnostics belong
    to downstream stages. ``reset`` does not reset learned generator parameters.
    """

    def __init__(self, generator: torch.nn.Module):
        torch.nn.Module.__init__(self)
        if not isinstance(generator, torch.nn.Module):
            raise TypeError("generator must be a torch.nn.Module")
        self.generator = generator

    @property
    def cheetah_final_particles(self) -> ParticleBeam:
        beam = self.generator()
        if not isinstance(beam, ParticleBeam):
            raise TypeError("generator must return a ParticleBeam")
        return beam

    @property
    def supported_variables(self) -> dict[str, Variable]:
        return {}

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {}

    def _set(self, values: dict[str, Any]) -> None:
        pass

    def reset(self) -> None:
        """Leave the learned generator and its sampling state unchanged."""
