import torch
from cheetah import Quadrupole, Solenoid
from cheetah.utils import unbiased_weighted_covariance_matrix
from cheetah.utils.bmadx import cheetah_to_bmad_coords


def cheetah_to_trace_space_coordinates(particle_beam):
    """Convert Cheetah particles to (x, x', y, y', tau, delta_p/p0)."""
    trace_space = torch.clone(particle_beam.particles[..., :6])
    p0c = particle_beam.p0c
    momenta = particle_beam.momenta

    # pz = √(p² - px² - py²)
    pz = torch.sqrt((momenta / p0c) ** 2 - particle_beam.px**2 - particle_beam.py**2)

    trace_space[..., 1] = particle_beam.px / pz  # x' = px / pz
    trace_space[..., 3] = particle_beam.py / pz  # y' = py / pz
    trace_space[..., 5] = (momenta - p0c) / p0c  # Δp/p

    return trace_space


def cheetah_twiss_trace_space(particle_beam):
    """Return dispersion-corrected projected Twiss, not Bmad normal-mode Twiss."""
    trace_coords = cheetah_to_trace_space_coordinates(particle_beam)
    cov = unbiased_weighted_covariance_matrix(
        trace_coords, weights=particle_beam.survival_probabilities
    )
    return _projected_twiss(cov, particle_beam.s)


def _projected_twiss(cov, s):
    """Extract projected trace-space optics from a six-dimensional covariance."""
    if not torch.isfinite(cov).all():
        raise ValueError("Cannot compute Twiss from a non-finite covariance.")
    var_deltap = cov[..., 5, 5]
    if torch.any(var_deltap < 0):
        raise ValueError("Momentum variance must be nonnegative.")
    has_spread = var_deltap > 0
    denominator = torch.where(has_spread, var_deltap, torch.ones_like(var_deltap))
    dispersion = torch.where(
        has_spread[..., None],
        cov[..., :4, 5] / denominator[..., None],
        torch.zeros_like(cov[..., :4, 5]),
    )
    transverse = cov[..., :4, :4] - (dispersion[..., :, None] * cov[..., None, 5, :4])
    result = {"s": torch.as_tensor(s).mean().item()}
    for plane, offset in (("x", 0), ("y", 2)):
        block = transverse[..., offset : offset + 2, offset : offset + 2]
        determinant = torch.linalg.det(block)
        if torch.any(determinant <= 0):
            raise ValueError(f"Projected {plane} emittance must be positive.")
        emittance = determinant.sqrt()
        result.update(
            {
                f"beta_{plane}": (block[..., 0, 0] / emittance).mean().item(),
                f"alpha_{plane}": (-block[..., 0, 1] / emittance).mean().item(),
                f"emit_{plane}": emittance.mean().item(),
                f"D{plane}": dispersion[..., offset].mean().item(),
                f"D{plane}p": dispersion[..., offset + 1].mean().item(),
            }
        )
    return result


def bmad_twiss_trace_space(tao, initial_beam):
    """Propagate the supplied Cheetah beam covariance through Bmad's linear maps.

    Returns projected, dispersion-corrected Twiss at each tracking element exit,
    including the entrance. The input must be an unbatched beam at BEGINNING,
    with matching reference energy. Tao's reference orbit must be zero; at that
    orbit its transverse normalized momenta equal trace-space slopes to first
    order. Unlike a.beta/b.beta this retains x-y coupling in the covariance.

    This is first-order optics, not nonlinear particle tracking. It does not use
    the normal-mode Twiss imposed by a fixer to construct the input covariance.
    """
    if initial_beam.particles.ndim != 2:
        raise ValueError("Bmad covariance propagation requires an unbatched beam.")
    entrance = tao.ele_gen_attribs("0")
    energy = initial_beam.energy.detach().cpu().double()
    if not torch.isclose(energy, energy.new_tensor(entrance["E_TOT"]), rtol=1e-10):
        raise ValueError("Bmad and Cheetah entrance reference energies differ.")
    coordinates, _ = cheetah_to_bmad_coords(
        initial_beam.particles.detach().cpu().double(),
        energy,
        torch.as_tensor(
            initial_beam.species.mass_eV, dtype=torch.float64, device="cpu"
        ),
    )
    covariance = unbiased_weighted_covariance_matrix(
        coordinates,
        weights=initial_beam.survival_probabilities.detach().cpu().double(),
    )
    indices = tao.lat_list("*", "ele.ix_ele")
    names = tao.lat_list("*", "ele.name")
    positions = tao.lat_list("*", "ele.s")
    rows = []
    for index, name, position in zip(indices, names, positions, strict=True):
        matrix = torch.as_tensor(
            tao.matrix("0", str(int(index)))["mat6"], dtype=torch.float64
        )
        row = _projected_twiss(matrix @ covariance @ matrix.T, position)
        row["name"] = name
        rows.append(row)
    return {key: [row[key] for row in rows] for key in rows[0]}


def match_cheetah_magnets_to_bmad(tao, segment):
    """Match normalized strengths after PV writes for an optics comparison.

    This deliberately bypasses PV-to-rigidity conversion differences, without
    modifying either backend's converters. Returns the before/after strengths
    so the notebook can show which corrections were made.
    """
    corrections = []
    for element in segment.elements:
        if isinstance(element, Solenoid):
            attribute, bmad_attribute, scale = "k", "KS", 0.5
        elif isinstance(element, Quadrupole):
            attribute, bmad_attribute, scale = "k1", "K1", 1.0
        else:
            continue
        before = getattr(element, attribute)
        value = tao.ele_gen_attribs(element.name)[bmad_attribute] * scale
        setattr(element, attribute, before.new_tensor(value))
        corrections.append(
            {
                "name": element.name,
                "attribute": attribute,
                "before": before.item(),
                "matched": value,
            }
        )
    return corrections
