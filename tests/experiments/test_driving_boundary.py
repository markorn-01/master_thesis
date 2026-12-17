"""Physical kick controls and honest compact-output verification scope."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax.numpy as jnp
import numpy as np

from astronomix import finalize_config, time_integration
from astronomix._modules._turbulence_driving import (
    TurbulenceDrivingConfig,
    init_turbulence_driving,
    advance_turbulence_driving,
    apply_turbulence_driving,
)
from experiments.turbulence.run_hydro_pilot import argument_parser, build_problem
from experiments.turbulence.verification import compact_verification


class DrivingBoundaryTests(unittest.TestCase):
    def test_boundary_preserves_the_independent_one_step_kick_reference(self):
        args = argument_parser().parse_args(
            ["--num-cells", "8", "--t-end", ".01", "--hydro-driving-barrier"]
        )
        state, config, params, rv = build_problem(args)

        self.assertTrue(config.turbulence_driving_barrier)
        config = config._replace(
            return_snapshots=False, fixed_timestep=True, num_timesteps=1
        )
        driving = advance_turbulence_driving(
            init_turbulence_driving(config.turbulence_driving_config, state.dtype),
            jnp.asarray(0.01),
            config.turbulence_driving_config,
            params.turbulence_driving_params,
        )
        expected = apply_turbulence_driving(state, driving, 0.01, config, params, rv)
        final = time_integration(state, config, params, rv)

        np.testing.assert_allclose(final, expected, rtol=2e-6, atol=2e-7)
        np.testing.assert_array_equal(
            final[[rv.density_index, rv.pressure_index], ...],
            state[[rv.density_index, rv.pressure_index], ...],
        )

    def test_boundary_is_opt_in_and_requires_driving(self):
        args = argument_parser().parse_args(["--num-cells", "8"])
        state, config, _, _ = build_problem(args)

        self.assertFalse(config.turbulence_driving_barrier)
        with self.assertRaisesRegex(ValueError, "requires turbulence driving"):
            finalize_config(
                config._replace(
                    turbulence_driving_barrier=True,
                    turbulence_driving_config=TurbulenceDrivingConfig(),
                ),
                state.shape,
            )

    def write_products(self, root, *, bad_event=False):
        (root / "metadata.json").write_text(
            json.dumps(dict(requested_times=[0.0, 0.05, 0.1]))
        )
        for side in ("online", "offline_reference"):
            folder = root / side
            folder.mkdir()
            for i, time in enumerate((0.0, 0.05, 0.1)):
                for prefix in ("surfaces", "histograms", "slice"):
                    value = (
                        2.01
                        if bad_event
                        and side == "online"
                        and prefix == "surfaces"
                        and i == 1
                        else 2.0
                    )
                    np.savez(
                        folder / f"{prefix}_{i:04d}.npz",
                        time=np.asarray(time),
                        value=np.asarray(value),
                    )
            for name in ("history.csv", "flow_history.csv"):
                with (folder / name).open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["time", "value"])
                    w.writeheader()
                    for t in (0.0, 0.05, 0.1):
                        w.writerow(dict(time=t, value=2.0))

    def test_matching_final_states_cannot_hide_an_earlier_product_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_products(root, bad_event=True)
            state = np.ones((5, 4, 4, 4), np.float32)
            summary = compact_verification(root, state, state)
            self.assertFalse(summary["passed"])
            self.assertFalse(summary["surface_catalogs_match"])
            self.assertTrue(summary["final_gas_state_exact"])
            self.assertFalse(summary["intermediate_full_state_comparison_completed"])
            report = json.loads((root / "verification_detailed.json").read_text())
            self.assertEqual(report["saved_products"]["summary"]["failed_fields"], 1)

    def test_final_state_error_outside_saved_slice_is_reported(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_products(root)
            state = np.ones((5, 4, 4, 4), np.float32)
            other = state.copy()
            other[4, 0, 0, 0] += 0.001
            summary = compact_verification(root, state, other)
            self.assertFalse(summary["passed"])
            self.assertTrue(summary["saved_products_match"])
            self.assertFalse(summary["final_gas_state_matches"])
            report = json.loads((root / "verification_detailed.json").read_text())
            self.assertFalse(report["final_states"]["fields"]["pressure"]["passed"])


if __name__ == "__main__":
    unittest.main()
