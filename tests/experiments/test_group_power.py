"""Independent planar integrals, multiple sheets and branch accounting."""

import unittest

import numpy as np

from experiments.wind_bubble.group_power import (
    patch_weights,
    group_measurements,
    GroupEnergyAccumulator,
)


def plane(n=8, x=3, flux=2.0, time=0.0):
    ij = np.indices((n, n)).reshape(2, -1).T
    indices = np.column_stack((np.full(n * n, x), ij)).astype(int)
    count = len(indices)
    return dict(
        positions=(indices + 0.5) / n,
        grid_indices=indices,
        normals=np.tile([1.0, 0, 0], (count, 1)),
        grid_spacing=1 / n,
        time=time,
        thermalization_flux=np.full(count, flux),
        thermalization_flux_valid=np.ones(count, bool),
        sampling_valid=np.ones(count, bool),
        sample_positions_valid=np.ones(count, bool),
        upstream_inside_any_source=np.zeros(count, bool),
        downstream_inside_any_source=np.zeros(count, bool),
    )


def node(event, group, segment, inherited=False):
    return dict(
        node_id=f"e{event:04d}:g{group}",
        event=event,
        group=group,
        segment_id=segment,
        inherited=inherited,
    )


def delta(event, time, nodes, events=()):
    return dict(event=event, time=time, nodes=nodes, tracking_events=list(events))


def edge(kind, parents, children, status="shared"):
    return dict(kind=kind, parents=parents, children=children, status=status)


class GroupPowerTests(unittest.TestCase):
    def test_real_planar_finder_power_matches_exact_shock_heating(self):
        # Full detector -> sampled thermalization flux -> sparse catalog ->
        # group reduction, checked against the independent internal-energy jump.
        from experiments.shock.run_planar_shock_benchmark import (
            build_planar_shock_state,
        )
        from experiments.wind_bubble.run_online_bubble import diagnostic_payload
        from experiments.wind_bubble.run_two_bubbles import make_catalog

        n = 24
        state, config, registry, helper, exact, _ = build_planar_shock_state(
            n, 3.0, 3.0
        )
        fields = diagnostic_payload(
            state, config, registry, helper, sampling_quality=True
        )
        c, _ = make_catalog(
            0.0,
            fields,
            np.asarray(helper.geometric_centers),
            1 / n,
            sources=((0.05, 0.05, 0.05),),
        )

        # Exclude four boundary cells on each transverse edge of the plane.
        indices = c["grid_indices"]
        keep = ((indices[:, 1:] >= 4) & (indices[:, 1:] < n - 4)).all(axis=1)
        count = len(c["positions"])
        c = {
            k: (
                v[keep]
                if isinstance(v, np.ndarray)
                and v.shape
                and v.shape[0] == count
                and k not in ("grid_shape", "source_positions")
                else v
            )
            for k, v in c.items()
        }

        row = group_measurements(c, np.zeros(keep.sum(), int), [node(0, 0, 0)])[0]

        # Subtract the pressure from adiabatic compression to isolate shock heating.
        compression = exact["downstream_density"] / exact["upstream_density"]
        gamma = 5 / 3
        flux = (
            (
                exact["downstream_pressure"]
                - exact["upstream_pressure"] * compression**gamma
            )
            / (gamma - 1)
            * abs(exact["downstream_velocity"])
        )
        expected_area = ((n - 8) / n) ** 2

        self.assertAlmostEqual(row["area"], expected_area)
        np.testing.assert_allclose(
            row["measured_power"], flux * expected_area, rtol=2e-4
        )
        self.assertTrue(row["integration_eligible"])

    def test_exact_axis_plane_area_and_constant_power(self):
        for n in (4, 8, 16):
            c = plane(n)
            row = group_measurements(c, np.zeros(n * n, int), [node(0, 0, 0)])[0]
            self.assertAlmostEqual(row["area"], 1.0)
            self.assertAlmostEqual(row["measured_power"], 2.0)
            self.assertTrue(row["integration_eligible"])

    def test_oblique_projected_area_has_analytic_orientation_factor(self):
        c = plane()
        normal = np.array([2.0, 1.0, 1.0]) / np.sqrt(6)
        c["normals"][:] = normal
        area = patch_weights(c["grid_indices"], c["normals"], 1 / 8).sum()
        self.assertAlmostEqual(area, 1 / normal[0])

        # Reordering samples cannot change a uniform-flux integral.
        ids = np.arange(64)[::-1]
        self.assertAlmostEqual(
            np.nansum(patch_weights(c["grid_indices"][ids], c["normals"][ids], 1 / 8)),
            area,
        )

    def test_two_separated_same_oriented_sheets_in_one_group_both_count(self):
        a, b = plane(x=1), plane(x=5)
        indices = np.vstack((a["grid_indices"], b["grid_indices"]))
        normals = np.vstack((a["normals"], b["normals"]))
        self.assertAlmostEqual(np.nansum(patch_weights(indices, normals, 1 / 8)), 2.0)

        # Two consecutive samples in one projected column represent one patch.
        indices[64:, 0] = 2
        self.assertAlmostEqual(np.nansum(patch_weights(indices, normals, 1 / 8)), 1.0)

        # Opposite normals preserve opposing surfaces even when adjacent.
        normals[64:] *= -1
        self.assertAlmostEqual(np.nansum(patch_weights(indices, normals, 1 / 8)), 2.0)

    def test_partition_accounts_for_retained_and_ungrouped_samples_once(self):
        c = plane()
        labels = np.repeat([0, 1, -1, 2], 16)
        rows = group_measurements(c, labels, [node(0, g, g) for g in (0, 1, 2)])
        self.assertEqual(sum(r["surface_samples"] for r in rows), 64)
        self.assertAlmostEqual(sum(r["measured_power"] for r in rows), 2.0)
        self.assertEqual(len(rows), 4)

    def test_invalid_or_source_contaminated_samples_reduce_coverage(self):
        c = plane()
        c["upstream_inside_any_source"][0] = True
        c["thermalization_flux"][1] = np.nan
        c["sample_positions_valid"][2] = False
        row = group_measurements(c, np.zeros(64, int), [node(0, 0, 0)])[0]
        self.assertAlmostEqual(row["measured_power"], 2.0 * 61 / 64)
        self.assertAlmostEqual(row["power_coverage_fraction"], 61 / 64)
        self.assertFalse(row["integration_eligible"])
        c["thermalization_flux_valid"][:] = False
        row = group_measurements(c, np.zeros(64, int), [node(0, 0, 0)])[0]
        self.assertIsNone(row["measured_power"])

    def test_zero_flux_is_zero_only_when_explicitly_valid(self):
        c = plane(flux=0.0)
        row = group_measurements(c, np.zeros(64, int), [node(0, 0, 0)])[0]
        self.assertEqual(row["measured_power"], 0.0)
        self.assertTrue(row["integration_eligible"])

        empty = {
            k: v[:0] if isinstance(v, np.ndarray) else v for k, v in plane().items()
        }
        self.assertEqual(group_measurements(empty, np.empty(0, int), []), [])

    def test_resolved_spherical_shell_area_and_power_converge(self):
        errors = []
        for n in (32, 64, 128):
            dx = 1 / n
            x = (np.arange(n) + 0.5) * dx - 0.5
            p = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
            radius = np.linalg.norm(p, axis=-1)
            mask = np.abs(radius - 0.25) <= 0.6 * dx
            area = np.nansum(
                patch_weights(np.argwhere(mask), p[mask] / radius[mask, None], dx)
            )
            errors.append(abs(area / (4 * np.pi * 0.25**2) - 1))

        self.assertLess(errors[0], 0.11)
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[-1], 0.02)

    def test_trapezoid_uses_actual_time_and_does_not_bridge_invalid_interval(self):
        acc = GroupEnergyAccumulator()
        previous = None
        rows = []
        for event, (time, flux) in enumerate(
            ((0.0, 2.0), (0.1, 4.0), (0.3, 6.0), (0.4, 8.0), (0.6, 10.0))
        ):
            n = node(event, 0, 0, event > 0)
            edges = (
                []
                if previous is None
                else [edge("continuation", [previous], [n["node_id"]])]
            )
            c = plane(time=time, flux=flux)
            if event == 2:
                c["thermalization_flux_valid"][:] = False
            rows.append(
                acc.push(c, np.zeros(64, int), delta(event, time, [n], edges))[0]
            )
            previous = n["node_id"]

        self.assertAlmostEqual(rows[1]["cumulative_measured_energy"], 0.3)
        self.assertFalse(rows[2]["interval_valid"])
        self.assertFalse(rows[3]["interval_valid"])
        self.assertAlmostEqual(rows[-1]["cumulative_measured_energy"], 0.3 + 1.8)
        self.assertAlmostEqual(rows[-1]["covered_duration"], 0.3)

    def test_combination_resets_child_and_records_parents_without_transfer(self):
        acc = GroupEnergyAccumulator()
        labels = np.repeat([0, 1], 32)
        a = [node(0, 0, 0), node(0, 1, 1)]
        acc.push(plane(time=0), labels, delta(0, 0, a))
        b = [node(1, 0, 0, True), node(1, 1, 1, True)]
        acc.push(
            plane(time=0.1),
            labels,
            delta(
                1,
                0.1,
                b,
                [
                    edge("continuation", [x["node_id"]], [y["node_id"]])
                    for x, y in zip(a, b)
                ],
            ),
        )

        child = node(2, 0, 2)
        row = acc.push(
            plane(time=0.2),
            np.zeros(64, int),
            delta(
                2,
                0.2,
                [child],
                [edge("combination", [n["node_id"] for n in b], [child["node_id"]])],
            ),
        )[0]

        self.assertEqual(row["cumulative_measured_energy"], 0.0)
        np.testing.assert_allclose(row["accepted_parent_energies"], [0.1, 0.1])
        self.assertFalse(row["interval_valid"])

        end = node(3, 0, 2, True)
        row = acc.push(
            plane(time=0.3),
            np.zeros(64, int),
            delta(
                3,
                0.3,
                [end],
                [edge("continuation", [child["node_id"]], [end["node_id"]])],
            ),
        )[0]

        self.assertAlmostEqual(row["cumulative_measured_energy"], 0.2)

    def test_distance_specific_relationship_never_carries_energy(self):
        acc = GroupEnergyAccumulator()
        a, b = node(0, 0, 0), node(1, 0, 1)
        acc.push(plane(), np.zeros(64, int), delta(0, 0, [a]))
        row = acc.push(
            plane(time=0.1),
            np.zeros(64, int),
            delta(
                1,
                0.1,
                [b],
                [
                    edge(
                        "continuation",
                        [a["node_id"]],
                        [b["node_id"]],
                        "distance_specific",
                    )
                ],
            ),
        )[0]

        self.assertFalse(row["interval_valid"])
        self.assertEqual(row["cumulative_measured_energy"], 0.0)

    def test_separation_starts_children_without_duplicating_parent_energy(self):
        acc = GroupEnergyAccumulator()
        a, b = node(0, 0, 0), node(1, 0, 0, True)
        acc.push(plane(), np.zeros(64, int), delta(0, 0, [a]))
        acc.push(
            plane(time=0.1),
            np.zeros(64, int),
            delta(1, 0.1, [b], [edge("continuation", [a["node_id"]], [b["node_id"]])]),
        )

        children = [node(2, 0, 1), node(2, 1, 2)]
        rows = acc.push(
            plane(time=0.2),
            np.repeat([0, 1], 32),
            delta(
                2,
                0.2,
                children,
                [edge("separation", [b["node_id"]], [n["node_id"] for n in children])],
            ),
        )

        self.assertTrue(
            all(
                r["cumulative_measured_energy"] == 0.0 and not r["interval_valid"]
                for r in rows
            )
        )
        self.assertTrue(all(r["accepted_parent_energies"] == [0.2] for r in rows))


if __name__ == "__main__":
    unittest.main()
