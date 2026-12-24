from copy import deepcopy

import pytest
import torch
from cheetah.accelerator import Drift, Quadrupole, Screen, Segment
from cheetah.particles import ParticleBeam
from lume_cheetah.actions import (
    CheetahReadOnlyNDVariable,
    CheetahWritableScalarVariable,
)
from lume_cheetah.model import LUMECheetahModel
from lume_cheetah.simulator import CheetahSimulator
from lume_cheetah.staged_model import CheetahStagedModel

from lume_applications.model_calibration import (
    calibrate_model,
    get_trainable_parameters,
)
from lume_applications.model_calibration.beams import GPSRBeamModel
from lume_applications.model_calibration.surrogate_models.gpsr_beam import (
    GPSRBeamModel as LegacyGPSRBeamModel,
)

gpsr_beams = pytest.importorskip("gpsr.beams")
NNParticleBeamGenerator = gpsr_beams.NNParticleBeamGenerator
NNTransform = gpsr_beams.NNTransform


def make_generator():
    with torch.random.fork_rng():
        torch.manual_seed(12)
        transformer = NNTransform(0, 12, output_scale=2e-4)
        generator = NNParticleBeamGenerator(512, 100e6, transformer=transformer)
    generator.particle_charges.fill_(1e-12 / 512)
    return generator


def make_pipeline(generator):
    source = GPSRBeamModel(generator)
    segment = Segment(
        [
            Quadrupole(name="Q", length=torch.tensor(0.2), k1=torch.tensor(0.0)),
            Drift(name="D", length=torch.tensor(0.5)),
            Screen(
                name="S",
                resolution=(32, 32),
                pixel_size=torch.tensor([1e-4, 1e-4]),
                method="cloud-in-cell",
                is_active=True,
            ),
        ]
    )
    initial = ParticleBeam.from_twiss(
        num_particles=16,
        beta_x=torch.tensor(1.0),
        beta_y=torch.tensor(1.0),
        emittance_x=torch.tensor(1e-7),
        emittance_y=torch.tensor(1e-7),
        energy=torch.tensor(100e6),
        total_charge=torch.tensor(1e-12),
    )
    downstream = LUMECheetahModel(
        CheetahSimulator(segment=segment, initial_beam_distribution=initial),
        [
            CheetahWritableScalarVariable(
                name="q", element_name="Q", element_attribute="k1"
            ),
            CheetahReadOnlyNDVariable(
                name="image",
                element_name="S",
                element_attribute="reading",
                shape=(32, 32),
            ),
        ],
    )
    return CheetahStagedModel([source, downstream]), source


def test_gpsr_generator_fits_staged_scan():
    generator = make_generator()
    target_generator = deepcopy(generator)
    with torch.no_grad():
        target_generator.transformer.stack[-1].bias[0].add_(1.0)
    target, _ = make_pipeline(target_generator)
    model, _ = make_pipeline(generator)
    inputs = {"q": torch.tensor([[-1.0], [0.0], [1.0]])}
    target.set(inputs)
    targets = {"image": target.get(["image"])["image"].detach()}
    scale = targets["image"].max()
    assert scale > 0
    before = generator.transformer.stack[-1].bias.detach().clone()
    params = get_trainable_parameters(model)
    assert {id(p) for p in params} == {id(p) for p in generator.parameters()}

    history = calibrate_model(
        model,
        inputs,
        targets,
        torch.optim.Adam(params, lr=0.03),
        steps=8,
        loss_fn=lambda predicted, expected: ((predicted - expected) / scale)
        .square()
        .mean(),
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    assert len(history) == 9
    assert history[-1] < history[0]
    assert not torch.equal(generator.transformer.stack[-1].bias.detach(), before)


def test_generator_module_state_and_fresh_graph():
    assert LegacyGPSRBeamModel is GPSRBeamModel
    generator = make_generator()
    source = GPSRBeamModel(generator)
    source.eval().to(dtype=torch.float64)
    assert not generator.training
    assert generator.base_particles.dtype == torch.float64
    assert "generator.transformer.stack.0.weight" in source.state_dict()
    before = {name: value.clone() for name, value in generator.state_dict().items()}
    source.reset()
    for name, value in generator.state_dict().items():
        torch.testing.assert_close(value, before[name])
    assert source.supported_variables == {}
    source.set({})
    assert source.get([]) == {}
    with pytest.raises(ValueError, match="not supported"):
        source.set({"unknown": 1})
    for _ in range(2):
        source.zero_grad()
        source.cheetah_final_particles.x.sum().backward()
        assert torch.isfinite(generator.transformer.stack[0].weight.grad).all()


def test_rejects_invalid_generator_result():
    with pytest.raises(TypeError, match="torch.nn.Module"):
        GPSRBeamModel(object())

    class BadGenerator(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self):
            return self.value

    beam = GPSRBeamModel(make_generator()).cheetah_final_particles
    for result in (torch.zeros(1), (beam, torch.tensor(0.0))):
        source = GPSRBeamModel(BadGenerator(result))
        with pytest.raises(TypeError, match="return a ParticleBeam"):
            source.cheetah_final_particles
