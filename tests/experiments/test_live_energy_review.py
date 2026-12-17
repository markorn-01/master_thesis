"""Copied live-energy evidence must retain policy, provenance and fingerprints."""

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from experiments.turbulence.periodic_group_energy import POLICY as ENERGY_POLICY
from experiments.turbulence.periodic_group_power import POLICY as POWER_POLICY
from experiments.turbulence.review_live_energy import (
    validate_metadata,
    check_fingerprints,
)


class LiveEnergyReviewTests(unittest.TestCase):
    def metadata(self, live=True):
        return dict(
            status="complete",
            events=61,
            group_observations=101,
            catalog_input="current_in_memory_catalog"
            if live
            else "saved_catalog_verification_replay",
            input_catalogs_read_from_disk=not live,
            retained_geometry_bytes=0,
            power_policy=copy.deepcopy(POWER_POLICY),
            energy_policy=copy.deepcopy(ENERGY_POLICY),
        )

    def tracking(self):
        return dict(
            status="complete",
            events=61,
            group_observations=101,
            energy_integration_enabled=True,
        )

    def test_live_and_explicit_replay_are_distinguished_and_incomplete_runs_rejected(
        self,
    ):
        validate_metadata(self.metadata(), self.tracking(), 61, live=True)
        validate_metadata(self.metadata(False), self.tracking(), 61, live=False)
        for key, value in (
            ("status", "failed"),
            ("events", 60),
            ("group_observations", 100),
            ("input_catalogs_read_from_disk", True),
            ("retained_geometry_bytes", 64),
            ("catalog_input", "saved_catalog_verification_replay"),
        ):
            bad = self.metadata()
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_metadata(bad, self.tracking(), 61, live=True)

    def test_changed_area_or_energy_policy_cannot_pass_as_the_accepted_method(self):
        for policy, key in (
            ("power_policy", "area_method"),
            ("energy_policy", "branch_rule"),
        ):
            bad = self.metadata()
            bad[policy][key] = "changed"
            with self.assertRaises(ValueError):
                validate_metadata(bad, self.tracking(), 61, live=True)
        bad = self.tracking()
        bad["energy_integration_enabled"] = False
        with self.assertRaises(ValueError):
            validate_metadata(self.metadata(), bad, 61, live=True)

    def test_fingerprint_check_is_read_only_and_rejects_modified_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary) / "record.json"
            p.write_text('{"passed": true}\n')
            content = p.read_bytes()
            mapping = {str(p): hashlib.sha256(content).hexdigest()}
            self.assertEqual(check_fingerprints(mapping), mapping)
            self.assertEqual(p.read_bytes(), content)
            p.write_text('{"passed": false}\n')
            with self.assertRaises(ValueError):
                check_fingerprints(mapping)


if __name__ == "__main__":
    unittest.main()
