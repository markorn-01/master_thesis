"""Frozen final application and per-source discrete budget controls."""

import hashlib
import json
from pathlib import Path

import numpy as np
import jax.numpy as jnp

from astronomix import finalize_config, get_helper_data
from astronomix._modules._stellar_wind.stellar_wind_options import (
    WindConfig,
    WindParams,
    EI,
)
from experiments.turbulence.run_hydro_pilot import build_problem as turbulence_problem
from experiments.wind_bubble.four_bubble_setup import SOURCES


BASELINE = Path("outputs/phase6_frozen_baseline_2026_12_02/baseline.json")
HOST_REDUCTIONS = Path("experiments/turbulence/HOST_REDUCTIONS.json")


def centered_mass(density, dx):
    """Sum deviations from unit density before restoring the box's base mass.

    On the CPU, the flat float32 reduction can lose >1e-5 even for a nearly
    uniform, mass-conserving field. This changes only the diagnostic sum, not
    the density array, injection or acceptance tolerance. Stored-state checks
    additionally compare this scalar with a host float64 sum.
    """
    volume = dx**3
    return (
        jnp.asarray(density.size * volume, dtype=density.dtype)
        + jnp.sum(density - 1.0) * volume
    )


def check_baseline():
    """Keep the frozen lineage, with explicitly versioned performance changes.

    The historical manifest is never rewritten. Every other frozen source and
    evidence hash must still match; the authorized performance changes must
    match both their historical and optimized fingerprints.
    """
    report = json.loads(BASELINE.read_text())
    if report["status"] != "frozen_tested_baseline":
        raise ValueError("Require frozen tested Phase-6 baseline.")

    reductions = json.loads(HOST_REDUCTIONS.read_text())
    replacements = reductions["sources"]
    allowed = {
        "experiments/astrolink/expanded_event_tracking.py",
        "experiments/turbulence/batched_support.py",
        "experiments/turbulence/periodic_group_power.py",
        "astronomix/_physics_modules/_shock_finder/_shock_zones.py",
    }
    if (
        reductions["baseline_commit"] != report["commit"]
        or set(replacements) != allowed
    ):
        raise ValueError("Unexpected host-reduction version scope.")

    for name, hashes in replacements.items():
        if hashes["previous_sha256"] != report["source_sha256"][name]:
            raise ValueError(
                "Host reduction does not descend from frozen source: " + name
            )

    for kind in ("source_sha256", "evidence_sha256"):
        for name, expected in report[kind].items():
            if kind == "source_sha256" and name in replacements:
                expected = replacements[name]["optimized_sha256"]
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError("Frozen baseline changed: " + name)
    return report["commit"]


def discrete_budget(
    centers, dx, radius, mass_parameter, velocity, strengths, *, reference=None
):
    positions = np.asarray(SOURCES)
    masks = np.stack(
        [np.linalg.norm(centers - p, axis=-1) <= radius - dx / 2 for p in positions]
    )
    counts = masks.reshape(4, -1).sum(axis=1)
    if np.any(counts == 0) or np.any(masks.sum(axis=0) > 1):
        raise ValueError("Require nonempty, disjoint source masks.")

    factors = counts * dx**3 / (4 * np.pi * radius**3 / 3)
    if reference is not None:
        if (
            reference.get("catalog_schema") != 6
            or not np.array_equal(reference["source_positions"], positions)
            or not np.array_equal(reference["source_strengths"], strengths)
            or reference["injection_radius"] != radius
            or reference["wind_terminal_velocity"] != velocity
        ):
            raise ValueError(
                "Reference source geometry, strengths, radius or velocity differs."
            )
        parameters = (
            np.asarray(reference["discrete_mass_rates"])
            / np.asarray(strengths)
            / factors
        )
        if not np.allclose(parameters, parameters[0], rtol=1e-14, atol=0):
            raise ValueError(
                "One shared mass parameter cannot match all four source budgets."
            )
        mass_parameter = float(parameters[0])

    mass = mass_parameter * factors * np.asarray(strengths)
    if reference is not None:
        np.testing.assert_allclose(
            mass, reference["discrete_mass_rates"], rtol=1e-14, atol=0
        )
    return dict(
        injection_cell_counts=counts.astype(int).tolist(),
        actual_wind_mass_parameter=mass_parameter,
        discrete_mass_rates=mass.tolist(),
        prescribed_discrete_mechanical_powers=(0.5 * velocity**2 * mass).tolist(),
        budget_matched=reference is not None,
        mechanical_power_scope=(
            "Prescribed EI coefficients before state-dependent pressure conversion; "
            "not measured net gas-energy input."
        ),
    )


def build_problem(args):
    check_baseline()
    if args.num_cells not in (16, 32, 64, 128, 256):
        raise ValueError("Four-source setup requires N=16/32/64/128/256.")
    state, base, params, registry = turbulence_problem(args)
    starts = np.asarray(args.source_start_times, dtype=state.dtype).astype(float)
    strengths = np.asarray(args.source_strengths, dtype=state.dtype).astype(float)
    values = np.asarray([args.wind_radius, args.wind_mass_rate, args.wind_velocity])
    if (
        not args.periodic_analysis
        or not args.track_shocks
        or args.audit_verification
        or args.trace_evolution
        or args.hydro_driving_barrier
        or not np.isfinite(values).all()
        or np.any(values <= 0)
        or starts.shape != (4,)
        or strengths.shape != (4,)
        or not np.isfinite(starts).all()
        or not np.isfinite(strengths).all()
        or np.any(starts <= 0)
        or np.any(starts >= float(np.asarray(args.t_end, dtype=state.dtype)))
        or np.any(strengths <= 0)
    ):
        raise ValueError(
            "Require explicit positive four-source starts/strengths and "
            "periodic compact tracked hydro."
        )

    dx = float(base.grid_spacing)
    cells = round(args.wind_radius / dx)
    if cells < 1 or not np.isclose(cells * dx, args.wind_radius, rtol=0, atol=1e-12):
        raise ValueError("Radius must be an integer number of cells.")
    positions = np.asarray(SOURCES)
    if np.any(np.minimum(positions, 1 - positions) <= args.wind_radius):
        raise ValueError("Injection spheres must lie inside the physical box.")

    centers = np.asarray(get_helper_data(base).geometric_centers)
    reference = (
        json.loads(args.match_source_budget.read_text())
        if args.match_source_budget
        else None
    )
    budget = discrete_budget(
        centers,
        dx,
        args.wind_radius,
        args.wind_mass_rate,
        args.wind_velocity,
        strengths,
        reference=reference,
    )
    if reference is not None and not np.array_equal(
        reference["source_start_times"], starts
    ):
        raise ValueError("Budget reference source starts differ.")

    base = finalize_config(
        base._replace(
            wind_config=WindConfig(
                stellar_wind=True,
                num_injection_cells=cells,
                wind_injection_scheme=EI,
                source_positions=SOURCES,
                source_strengths=tuple(strengths),
                source_start_times=tuple(starts),
            )
        ),
        state.shape,
    )

    params = params._replace(
        wind_params=WindParams(
            wind_mass_loss_rate=budget["actual_wind_mass_parameter"],
            wind_final_velocity=args.wind_velocity,
        )
    )
    return state, base, params, registry, centers, budget


def source_history(times, starts, mass_rates, powers, initial_mass):
    starts = np.asarray(starts)
    mass_rates = np.asarray(mass_rates)
    powers = np.asarray(powers)

    rows = []
    for time in times:
        duration = np.maximum(0.0, float(time) - starts)
        row = dict(
            time=float(time),
            active_sources=int((float(time) >= starts).sum()),
            expected_mass=float(initial_mass + np.dot(mass_rates, duration)),
            prescribed_accumulated_mechanical_input=float(np.dot(powers, duration)),
        )
        for i in range(4):
            row.update(
                {
                    f"source_{i + 1}_active": bool(time >= starts[i]),
                    f"source_{i + 1}_active_duration": float(duration[i]),
                }
            )
        rows.append(row)
    return rows
