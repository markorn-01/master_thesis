"""Run a reproducible 3D Sedov resolution-convergence study.

Each resolution runs in a separate Python process so JAX allocations and
compiled executables are released before the next, larger grid begins.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from astronomix import (  # noqa: E402
    CARTESIAN,
    SimulationConfig,
    SimulationParams,
    construct_primitive_state,
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix._physics_modules._shock_finder.pfrommer_shock_finder import (  # noqa: E402
    find_shocks_pfrommer,
)
from astronomix._physics_modules._shock_finder._shock_zones import (  # noqa: E402
    get_adaptive_post_pre_shock_values,
    get_extrapolated_post_pre_shock_values,
    get_plateau_aware_post_pre_shock_values,
    get_post_pre_sample_relative_changes,
    get_profile_aware_post_pre_shock_values,
    get_ramp_exit_aware_post_pre_shock_values,
)
from astronomix._physics_modules._shock_finder._shock_mach import (  # noqa: E402
    _calculate_extrapolated_mach_at_surface,
    _calculate_mach_at_surface,
    _calculate_plateau_mach_at_surface,
    _calculate_ramp_exit_mach_at_surface,
)
from astronomix.option_classes.simulation_config import HLLC, MINMOD  # noqa: E402


BOX_SIZE = 1.0
EXPLOSION_CENTER = np.array([0.5, 0.5, 0.5])
GAMMA = 5.0 / 3.0
EXPLOSION_ENERGY = 1.0
AMBIENT_DENSITY = 1.0
AMBIENT_PRESSURE = 1.0e-4
INJECTION_RADIUS = 0.05
T_END = 0.05
MACH_MIN = 1.3
SEDOV_XI = 1.15167


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolutions",
        nargs="+",
        type=int,
        default=[32, 64, 128],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sedov_convergence"),
    )
    parser.add_argument("--worker-resolution", type=int, default=None)
    parser.add_argument(
        "--diagnostic-outside-offset",
        type=float,
        default=0.25,
        help=(
            "Diagnostic distance beyond the shock-zone exit, in cells; "
            "the production finder remains unchanged."
        ),
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Build the summary from existing per-resolution metrics.",
    )
    return parser.parse_args()


def analytic_radius() -> float:
    return SEDOV_XI * (
        EXPLOSION_ENERGY * T_END**2 / AMBIENT_DENSITY
    ) ** 0.2


def save_mach_surface_comparison(
    surface_points: np.ndarray,
    current_mach: np.ndarray,
    profile_mach: np.ndarray,
    plateau_mach: np.ndarray,
    ramp_exit_mach: np.ndarray,
    extrapolated_mach: np.ndarray,
    resolution: int,
    output_path: Path,
) -> None:
    """Save matched 3D surface views for all Mach estimators."""
    current_valid = np.isfinite(current_mach) & (current_mach > 0.0)
    profile_valid = np.isfinite(profile_mach) & (profile_mach > 0.0)
    plateau_valid = np.isfinite(plateau_mach) & (plateau_mach > 0.0)
    ramp_exit_valid = np.isfinite(ramp_exit_mach) & (ramp_exit_mach > 0.0)
    extrapolated_valid = (
        np.isfinite(extrapolated_mach) & (extrapolated_mach > 0.0)
    )
    if not np.any(current_valid) or not np.any(profile_valid):
        raise RuntimeError(
            "Current and profile-aware estimators need valid surface samples."
        )

    combined = np.concatenate(
        [
            mach[valid]
            for mach, valid in (
                (current_mach, current_valid),
                (profile_mach, profile_valid),
                (plateau_mach, plateau_valid),
                (ramp_exit_mach, ramp_exit_valid),
                (extrapolated_mach, extrapolated_valid),
            )
            if np.any(valid)
        ]
    )
    color_min = float(np.min(combined))
    color_max = float(np.max(combined))
    marker_size = max(0.5, min(8.0, 12000.0 / len(surface_points)))

    figure = plt.figure(figsize=(30, 5), constrained_layout=True)
    panels = (
        (current_mach, current_valid, "Current estimator"),
        (profile_mach, profile_valid, "Profile-aware estimator"),
        (plateau_mach, plateau_valid, "Plateau-aware estimator"),
        (ramp_exit_mach, ramp_exit_valid, "Ramp-exit-aware estimator"),
        (
            extrapolated_mach,
            extrapolated_valid,
            "Shock-front-extrapolated estimator",
        ),
    )
    scatter = None
    for panel_index, (mach, valid, title) in enumerate(panels, start=1):
        axis = figure.add_subplot(1, 5, panel_index, projection="3d")
        if not np.any(valid):
            axis.text2D(
                0.5,
                0.5,
                "no valid samples",
                transform=axis.transAxes,
                ha="center",
                va="center",
            )
            axis.set(
                title=title,
                xlabel="x",
                ylabel="y",
                zlabel="z",
                xlim=(0.0, BOX_SIZE),
                ylim=(0.0, BOX_SIZE),
                zlim=(0.0, BOX_SIZE),
            )
            continue
        points = surface_points[valid]
        scatter = axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=mach[valid],
            cmap="viridis",
            vmin=color_min,
            vmax=color_max,
            s=marker_size,
            alpha=0.9,
            linewidths=0.0,
        )
        axis.set(
            title=(
                f"{title}\n"
                f"median={np.median(mach[valid]):.2f}, "
                f"CV={np.std(mach[valid]) / np.mean(mach[valid]):.3f}"
            ),
            xlabel="x",
            ylabel="y",
            zlabel="z",
            xlim=(0.0, BOX_SIZE),
            ylim=(0.0, BOX_SIZE),
            zlim=(0.0, BOX_SIZE),
        )
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=25.0, azim=35.0)

    if scatter is not None:
        figure.colorbar(
            scatter,
            ax=figure.axes,
            label="Mach number",
            shrink=0.72,
            pad=0.04,
        )
    figure.suptitle(
        f"{resolution}³ Sedov shock-surface Mach comparison"
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run_one_resolution(
    resolution: int,
    output_dir: Path,
    diagnostic_outside_offset: float,
) -> dict:
    grid_spacing = BOX_SIZE / resolution
    if INJECTION_RADIUS < 1.5 * grid_spacing:
        raise ValueError(
            f"Injection radius spans fewer than 1.5 cells at {resolution}^3."
        )

    config = SimulationConfig(
        geometry=CARTESIAN,
        dimensionality=3,
        riemann_solver=HLLC,
        limiter=MINMOD,
        box_size=BOX_SIZE,
        num_cells=resolution,
        mhd=False,
    )
    params = SimulationParams(gamma=GAMMA, t_end=T_END)
    helper_data = get_helper_data(config)
    registered_variables = get_registered_variables(config)

    centers = helper_data.geometric_centers
    displacement = centers - jnp.asarray(EXPLOSION_CENTER)
    radii = jnp.sqrt(jnp.sum(displacement**2, axis=-1))
    injection_mask = radii < INJECTION_RADIUS
    injection_volume = jnp.sum(injection_mask) * grid_spacing**3
    pressure_excess = (
        EXPLOSION_ENERGY * (GAMMA - 1.0) / injection_volume
    )

    shape = (resolution,) * 3
    density = jnp.full(shape, AMBIENT_DENSITY)
    pressure = jnp.full(shape, AMBIENT_PRESSURE)
    pressure += jnp.where(injection_mask, pressure_excess, 0.0)
    zero_velocity = jnp.zeros(shape)
    initial_state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=zero_velocity,
        velocity_y=zero_velocity,
        velocity_z=zero_velocity,
        gas_pressure=pressure,
    )
    config = finalize_config(config, initial_state.shape)

    start_time = time.perf_counter()
    final_state = time_integration(
        initial_state,
        config,
        params,
        registered_variables,
    )
    if not bool(jnp.all(jnp.isfinite(final_state))):
        raise RuntimeError(f"The {resolution}^3 run produced non-finite values.")

    result = find_shocks_pfrommer(
        final_state,
        config,
        registered_variables,
        helper_data,
        mach_min=MACH_MIN,
    )
    profile_mach_field = _calculate_mach_at_surface(
        final_state,
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
        profile_aware=True,
    )
    plateau_mach_field = _calculate_plateau_mach_at_surface(
        final_state,
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
    )
    ramp_exit_mach_field = _calculate_ramp_exit_mach_at_surface(
        final_state,
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
    )
    extrapolated_mach_field = _calculate_extrapolated_mach_at_surface(
        final_state,
        result.shock_surface_cells,
        result.shock_zones,
        result.shock_direction,
        result.shock_surface_offsets,
        config,
        registered_variables,
    )
    elapsed_seconds = time.perf_counter() - start_time

    surface = np.asarray(result.shock_surface_cells, dtype=bool)

    # Convert subcell offsets to physical distances before measuring the radius.
    centers_np = np.asarray(centers)
    shock_direction = np.moveaxis(
        np.asarray(result.shock_direction), 0, -1
    )
    surface_offsets = np.asarray(result.shock_surface_offsets)
    refined_centers = centers_np + (
        grid_spacing * surface_offsets[..., np.newaxis] * shock_direction
    )
    refined_displacement = refined_centers - EXPLOSION_CENTER
    refined_radii = np.linalg.norm(refined_displacement, axis=-1)
    surface_radii = refined_radii[surface]
    if surface_radii.size == 0:
        raise RuntimeError(f"No shock surface was detected at {resolution}^3.")

    surface_mach = np.asarray(result.mach_numbers)[surface]
    valid_surface_mach = surface_mach[
        np.isfinite(surface_mach) & (surface_mach > 0.0)
    ]
    if valid_surface_mach.size == 0:
        raise RuntimeError(
            f"No valid surface Mach numbers were measured at {resolution}^3."
        )
    profile_surface_mach = np.asarray(profile_mach_field)[surface]
    valid_profile_surface_mach = profile_surface_mach[
        np.isfinite(profile_surface_mach) & (profile_surface_mach > 0.0)
    ]
    if valid_profile_surface_mach.size == 0:
        raise RuntimeError(
            "No valid profile-aware surface Mach numbers were measured at "
            f"{resolution}^3."
        )
    plateau_surface_mach = np.asarray(plateau_mach_field)[surface]
    valid_plateau_surface_mach = plateau_surface_mach[
        np.isfinite(plateau_surface_mach) & (plateau_surface_mach > 0.0)
    ]
    ramp_exit_surface_mach = np.asarray(ramp_exit_mach_field)[surface]
    valid_ramp_exit_surface_mach = ramp_exit_surface_mach[
        np.isfinite(ramp_exit_surface_mach) & (ramp_exit_surface_mach > 0.0)
    ]
    extrapolated_surface_mach = np.asarray(extrapolated_mach_field)[surface]
    valid_extrapolated_surface_mach = extrapolated_surface_mach[
        np.isfinite(extrapolated_surface_mach)
        & (extrapolated_surface_mach > 0.0)
    ]
    resolution_dir = output_dir / f"n{resolution:03d}"
    resolution_dir.mkdir(parents=True, exist_ok=True)
    surface_points = refined_centers[surface]
    save_mach_surface_comparison(
        surface_points,
        surface_mach,
        profile_surface_mach,
        plateau_surface_mach,
        ramp_exit_surface_mach,
        extrapolated_surface_mach,
        resolution,
        resolution_dir / "mach_surface_comparison.png",
    )

    # Sample the pressure jump separately for the diagnostic Mach estimate.
    pressure = final_state[registered_variables.pressure_index]
    density = final_state[registered_variables.density_index]
    temperature = pressure / density
    (
        diagnostic_pressure_post,
        diagnostic_pressure_pre,
        _,
        _,
        diagnostic_valid,
        diagnostic_post_distance,
        diagnostic_pre_distance,
    ) = get_adaptive_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        temperature,
        max_steps=8,
        outside_offset=diagnostic_outside_offset,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )

    diagnostic_mask = surface & np.asarray(diagnostic_valid, dtype=bool)
    diagnostic_pressure_ratio = (
        np.asarray(diagnostic_pressure_post)[diagnostic_mask]
        / np.asarray(diagnostic_pressure_pre)[diagnostic_mask]
    )
    diagnostic_mach = np.sqrt(
        (
            diagnostic_pressure_ratio * (GAMMA + 1.0)
            + (GAMMA - 1.0)
        )
        / (2.0 * GAMMA)
    )
    diagnostic_post_distance_values = np.asarray(
        diagnostic_post_distance
    )[diagnostic_mask]
    diagnostic_pre_distance_values = np.asarray(
        diagnostic_pre_distance
    )[diagnostic_mask]
    (
        _,
        _,
        _,
        _,
        profile_samples_valid,
        profile_post_distance,
        profile_pre_distance,
    ) = get_profile_aware_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        temperature,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    profile_sample_mask = surface & np.asarray(
        profile_samples_valid, dtype=bool
    )
    profile_post_distance_values = np.asarray(profile_post_distance)[
        profile_sample_mask
    ]
    profile_pre_distance_values = np.asarray(profile_pre_distance)[
        profile_sample_mask
    ]
    (
        profile_post_pressure_change,
        profile_pre_pressure_change,
        profile_post_density_change,
        profile_pre_density_change,
        profile_flatness_valid,
    ) = get_post_pre_sample_relative_changes(
        result.shock_direction,
        pressure,
        density,
        profile_post_distance,
        profile_pre_distance,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    profile_flatness_mask = (
        profile_sample_mask
        & np.asarray(profile_flatness_valid, dtype=bool)
    )
    profile_flat_mask = (
        profile_flatness_mask
        & (np.asarray(profile_post_pressure_change) <= 0.01)
        & (np.asarray(profile_pre_pressure_change) <= 0.01)
        & (np.asarray(profile_post_density_change) <= 0.01)
        & (np.asarray(profile_pre_density_change) <= 0.01)
    )

    def profile_flatness_values(field):
        return np.asarray(field)[profile_flatness_mask]
    (
        _,
        _,
        _,
        _,
        plateau_samples_valid,
        plateau_post_distance,
        plateau_pre_distance,
        plateau_post_pressure_change,
        plateau_pre_pressure_change,
        plateau_post_density_change,
        plateau_pre_density_change,
    ) = get_plateau_aware_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        density,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    plateau_sample_mask = surface & np.asarray(
        plateau_samples_valid, dtype=bool
    )

    def plateau_values(field):
        return np.asarray(field)[plateau_sample_mask]

    (
        _,
        _,
        _,
        _,
        ramp_exit_samples_valid,
        ramp_exit_post_distance,
        ramp_exit_pre_distance,
        ramp_exit_post_pressure_change,
        ramp_exit_pre_pressure_change,
        ramp_exit_post_density_change,
        ramp_exit_pre_density_change,
    ) = get_ramp_exit_aware_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        density,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    ramp_exit_sample_mask = surface & np.asarray(
        ramp_exit_samples_valid, dtype=bool
    )

    def ramp_exit_values(field):
        return np.asarray(field)[ramp_exit_sample_mask]

    (
        _,
        _,
        _,
        _,
        extrapolated_samples_valid,
        extrapolated_post_distance,
        extrapolated_pre_distance,
        extrapolated_post_pressure_change,
        extrapolated_pre_pressure_change,
        extrapolated_post_density_change,
        extrapolated_pre_density_change,
    ) = get_extrapolated_post_pre_shock_values(
        result.shock_direction,
        result.shock_zones,
        pressure,
        density,
        max_steps=8,
        center_offsets=(
            result.shock_direction
            * result.shock_surface_offsets[jnp.newaxis, ...]
        ),
    )
    extrapolated_sample_mask = surface & np.asarray(
        extrapolated_samples_valid, dtype=bool
    )

    def extrapolated_values(field):
        return np.asarray(field)[extrapolated_sample_mask]

    def finite_distribution_statistics(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return {
                "median": np.nan,
                "p16": np.nan,
                "p84": np.nan,
                "coefficient_of_variation": np.nan,
            }
        return {
            "median": float(np.median(values)),
            "p16": float(np.percentile(values, 16.0)),
            "p84": float(np.percentile(values, 84.0)),
            "coefficient_of_variation": float(
                np.std(values) / np.mean(values)
            ),
        }

    def finite_median(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else np.nan

    plateau_mach_statistics = finite_distribution_statistics(
        valid_plateau_surface_mach
    )
    ramp_exit_mach_statistics = finite_distribution_statistics(
        valid_ramp_exit_surface_mach
    )
    extrapolated_mach_statistics = finite_distribution_statistics(
        valid_extrapolated_surface_mach
    )

    radius_p16, radius_median, radius_p84 = np.percentile(
        surface_radii, [16.0, 50.0, 84.0]
    )
    displacement_np = centers_np - EXPLOSION_CENTER
    radial_norm = np.linalg.norm(displacement_np, axis=-1, keepdims=True)
    radial_unit = displacement_np / np.maximum(radial_norm, 1.0e-30)
    radial_alignment = np.sum(
        shock_direction[surface] * radial_unit[surface], axis=-1
    )
    expected_radius = analytic_radius()
    ambient_sound_speed = np.sqrt(
        GAMMA * AMBIENT_PRESSURE / AMBIENT_DENSITY
    )
    analytic_mach = (2.0 / 5.0) * expected_radius / (
        T_END * ambient_sound_speed
    )

    metrics = {
        "resolution": resolution,
        "grid_spacing": grid_spacing,
        "injection_cells": int(np.asarray(injection_mask).sum()),
        "deposited_energy": float(
            pressure_excess * injection_volume / (GAMMA - 1.0)
        ),
        "surface_cell_count": int(surface.sum()),
        "radius_median": float(radius_median),
        "radius_p16": float(radius_p16),
        "radius_p84": float(radius_p84),
        "normalized_radial_spread": float(
            (radius_p84 - radius_p16) / radius_median
        ),
        "analytic_radius": expected_radius,
        "relative_radius_error": float(
            (radius_median - expected_radius) / expected_radius
        ),
        "median_radial_alignment": float(np.median(radial_alignment)),
        "valid_mach_fraction": float(
            valid_surface_mach.size / surface_mach.size
        ),
        "mach_median": float(np.median(valid_surface_mach)),
        "mach_p16": float(np.percentile(valid_surface_mach, 16.0)),
        "mach_p84": float(np.percentile(valid_surface_mach, 84.0)),
        "mach_coefficient_of_variation": float(
            np.std(valid_surface_mach) / np.mean(valid_surface_mach)
        ),
        "profile_valid_mach_fraction": float(
            valid_profile_surface_mach.size / surface_mach.size
        ),
        "profile_mach_median": float(
            np.median(valid_profile_surface_mach)
        ),
        "profile_mach_p16": float(
            np.percentile(valid_profile_surface_mach, 16.0)
        ),
        "profile_mach_p84": float(
            np.percentile(valid_profile_surface_mach, 84.0)
        ),
        "profile_mach_coefficient_of_variation": float(
            np.std(valid_profile_surface_mach)
            / np.mean(valid_profile_surface_mach)
        ),
        "profile_post_distance_cells_median": float(
            np.median(profile_post_distance_values)
        ),
        "profile_pre_distance_cells_median": float(
            np.median(profile_pre_distance_values)
        ),
        "profile_flat_sampling_fraction": float(
            np.count_nonzero(profile_flat_mask) / surface_mach.size
        ),
        "profile_post_pressure_change_median": float(
            np.median(profile_flatness_values(profile_post_pressure_change))
        ),
        "profile_pre_pressure_change_median": float(
            np.median(profile_flatness_values(profile_pre_pressure_change))
        ),
        "profile_post_density_change_median": float(
            np.median(profile_flatness_values(profile_post_density_change))
        ),
        "profile_pre_density_change_median": float(
            np.median(profile_flatness_values(profile_pre_density_change))
        ),
        "plateau_valid_mach_fraction": float(
            valid_plateau_surface_mach.size / surface_mach.size
        ),
        "plateau_mach_median": plateau_mach_statistics["median"],
        "plateau_mach_p16": plateau_mach_statistics["p16"],
        "plateau_mach_p84": plateau_mach_statistics["p84"],
        "plateau_mach_coefficient_of_variation": (
            plateau_mach_statistics["coefficient_of_variation"]
        ),
        "plateau_post_distance_cells_median": float(
            finite_median(plateau_values(plateau_post_distance))
        ),
        "plateau_pre_distance_cells_median": float(
            finite_median(plateau_values(plateau_pre_distance))
        ),
        "plateau_post_pressure_change_median": float(
            finite_median(plateau_values(plateau_post_pressure_change))
        ),
        "plateau_pre_pressure_change_median": float(
            finite_median(plateau_values(plateau_pre_pressure_change))
        ),
        "plateau_post_density_change_median": float(
            finite_median(plateau_values(plateau_post_density_change))
        ),
        "plateau_pre_density_change_median": float(
            finite_median(plateau_values(plateau_pre_density_change))
        ),
        "ramp_exit_valid_mach_fraction": float(
            valid_ramp_exit_surface_mach.size / surface_mach.size
        ),
        "ramp_exit_mach_median": ramp_exit_mach_statistics["median"],
        "ramp_exit_mach_p16": ramp_exit_mach_statistics["p16"],
        "ramp_exit_mach_p84": ramp_exit_mach_statistics["p84"],
        "ramp_exit_mach_coefficient_of_variation": (
            ramp_exit_mach_statistics["coefficient_of_variation"]
        ),
        "ramp_exit_post_distance_cells_median": float(
            finite_median(ramp_exit_values(ramp_exit_post_distance))
        ),
        "ramp_exit_pre_distance_cells_median": float(
            finite_median(ramp_exit_values(ramp_exit_pre_distance))
        ),
        "ramp_exit_post_pressure_change_median": float(
            finite_median(ramp_exit_values(ramp_exit_post_pressure_change))
        ),
        "ramp_exit_pre_pressure_change_median": float(
            finite_median(ramp_exit_values(ramp_exit_pre_pressure_change))
        ),
        "ramp_exit_post_density_change_median": float(
            finite_median(ramp_exit_values(ramp_exit_post_density_change))
        ),
        "ramp_exit_pre_density_change_median": float(
            finite_median(ramp_exit_values(ramp_exit_pre_density_change))
        ),
        "extrapolated_valid_mach_fraction": float(
            valid_extrapolated_surface_mach.size / surface_mach.size
        ),
        "extrapolated_mach_median": extrapolated_mach_statistics["median"],
        "extrapolated_mach_p16": extrapolated_mach_statistics["p16"],
        "extrapolated_mach_p84": extrapolated_mach_statistics["p84"],
        "extrapolated_mach_coefficient_of_variation": (
            extrapolated_mach_statistics["coefficient_of_variation"]
        ),
        "extrapolated_post_distance_cells_median": float(
            finite_median(
                extrapolated_values(extrapolated_post_distance)
            )
        ),
        "extrapolated_pre_distance_cells_median": float(
            finite_median(extrapolated_values(extrapolated_pre_distance))
        ),
        "extrapolated_post_pressure_change_median": float(
            finite_median(
                extrapolated_values(extrapolated_post_pressure_change)
            )
        ),
        "extrapolated_pre_pressure_change_median": float(
            finite_median(
                extrapolated_values(extrapolated_pre_pressure_change)
            )
        ),
        "extrapolated_post_density_change_median": float(
            finite_median(
                extrapolated_values(extrapolated_post_density_change)
            )
        ),
        "extrapolated_pre_density_change_median": float(
            finite_median(
                extrapolated_values(extrapolated_pre_density_change)
            )
        ),
        "analytic_kinematic_mach": float(analytic_mach),
        "diagnostic_outside_offset": float(diagnostic_outside_offset),
        "diagnostic_valid_mach_fraction": float(
            diagnostic_mach.size / surface_mach.size
        ),
        "diagnostic_mach_median": float(np.median(diagnostic_mach)),
        "diagnostic_mach_p16": float(
            np.percentile(diagnostic_mach, 16.0)
        ),
        "diagnostic_mach_p84": float(
            np.percentile(diagnostic_mach, 84.0)
        ),
        "diagnostic_mach_coefficient_of_variation": float(
            np.std(diagnostic_mach) / np.mean(diagnostic_mach)
        ),
        "diagnostic_post_distance_cells_median": float(
            np.median(diagnostic_post_distance_values)
        ),
        "diagnostic_pre_distance_cells_median": float(
            np.median(diagnostic_pre_distance_values)
        ),
        "elapsed_seconds": elapsed_seconds,
    }

    metrics_path = resolution_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def run_worker(
    resolution: int,
    output_dir: Path,
    diagnostic_outside_offset: float,
) -> None:
    run_one_resolution(
        resolution,
        output_dir,
        diagnostic_outside_offset,
    )


def run_parent(
    resolutions: list[int],
    output_dir: Path,
    diagnostic_outside_offset: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT)
    if existing_pythonpath:
        environment["PYTHONPATH"] += os.pathsep + existing_pythonpath

    for resolution in resolutions:
        print(f"\n=== Running {resolution}^3 Sedov case ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-resolution",
                str(resolution),
                "--output-dir",
                str(output_dir),
                "--diagnostic-outside-offset",
                str(diagnostic_outside_offset),
            ],
            check=True,
            cwd=REPOSITORY_ROOT,
            env=environment,
        )

    metrics = [
        json.loads(
            (output_dir / f"n{resolution:03d}" / "metrics.json").read_text()
        )
        for resolution in resolutions
    ]
    write_summary(metrics, output_dir)


def write_summary(metrics: list[dict], output_dir: Path) -> None:
    metrics = sorted(metrics, key=lambda row: row["resolution"])
    csv_path = output_dir / "sedov_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    resolution = np.array([row["resolution"] for row in metrics])
    spacing = np.array([row["grid_spacing"] for row in metrics])
    error = np.abs([row["relative_radius_error"] for row in metrics])
    spread = np.array([row["normalized_radial_spread"] for row in metrics])
    alignment = np.array([row["median_radial_alignment"] for row in metrics])
    mach_median = np.array([row["mach_median"] for row in metrics])
    profile_mach_median = np.array(
        [row["profile_mach_median"] for row in metrics]
    )
    plateau_mach_median = np.array(
        [row["plateau_mach_median"] for row in metrics]
    )
    ramp_exit_mach_median = np.array(
        [row["ramp_exit_mach_median"] for row in metrics]
    )
    extrapolated_mach_median = np.array(
        [row["extrapolated_mach_median"] for row in metrics]
    )
    analytic_mach = np.array(
        [row["analytic_kinematic_mach"] for row in metrics]
    )

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    axes = axes.ravel()
    axes[0].loglog(spacing, error, "o-")
    axes[0].invert_xaxis()
    axes[0].set(
        xlabel=r"grid spacing $\Delta x$",
        ylabel="absolute relative radius error",
        title="Radius convergence",
    )
    axes[1].plot(resolution, spread, "o-")
    axes[1].set(
        xlabel="cells per axis",
        ylabel=r"$(R_{84}-R_{16})/R_{50}$",
        title="Normalized radial spread",
    )
    axes[2].plot(resolution, alignment, "o-")
    axes[2].set(
        xlabel="cells per axis",
        ylabel="median radial alignment",
        title="Direction alignment",
        ylim=(min(0.95, alignment.min() - 0.005), 1.0),
    )
    axes[3].plot(resolution, mach_median, "o-", label="current estimator")
    axes[3].plot(
        resolution,
        profile_mach_median,
        "s-",
        label="profile-aware estimator",
    )
    axes[3].plot(
        resolution,
        plateau_mach_median,
        "^-",
        label="plateau-aware estimator",
    )
    axes[3].plot(
        resolution,
        ramp_exit_mach_median,
        "D-",
        label="ramp-exit-aware estimator",
    )
    axes[3].plot(
        resolution,
        extrapolated_mach_median,
        "X-",
        label="shock-front-extrapolated estimator",
    )
    axes[3].plot(
        resolution,
        analytic_mach,
        "k--",
        label="analytic kinematic reference",
    )
    axes[3].set(
        xlabel="cells per axis",
        ylabel="median Mach number",
        title="Mach recovery",
    )
    axes[3].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle("3D Sedov shock-finder resolution convergence")
    figure_path = output_dir / "sedov_convergence.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    print(f"\nSaved summary: {csv_path.resolve()}")
    print(f"Saved plot   : {figure_path.resolve()}")


def main() -> None:
    args = parse_args()
    if args.worker_resolution is not None:
        run_worker(
            args.worker_resolution,
            args.output_dir,
            args.diagnostic_outside_offset,
        )
    elif args.aggregate_only:
        metrics = [
            json.loads(
                (
                    args.output_dir
                    / f"n{resolution:03d}"
                    / "metrics.json"
                ).read_text()
            )
            for resolution in args.resolutions
        ]
        write_summary(metrics, args.output_dir)
    else:
        run_parent(
            args.resolutions,
            args.output_dir,
            args.diagnostic_outside_offset,
        )


if __name__ == "__main__":
    main()
