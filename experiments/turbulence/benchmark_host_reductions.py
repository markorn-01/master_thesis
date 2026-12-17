"""Compare host reductions on saved catalogs, without rerunning hydrodynamics.

The reference functions come from an explicit Git revision. Catalog reads,
product comparisons and source loading are outside timings. Each mode gets
one excluded warmup and the same measured replays. Temporary products are
removed after checking; only the timing and verification report is retained.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time
import types
from unittest.mock import patch

import numpy as np

from experiments.turbulence import batched_support, periodic_group_power
from experiments.turbulence.four_wind_integration import FourWindEnergyProducts
from experiments.turbulence.group_periodic import sorted_edges
from experiments.turbulence.review_periodic_power import (
    load_catalog,
    compare_measurements,
)
from experiments.turbulence.tracking_products import load_delta
from experiments.turbulence.wind_energy_products import load_energy_event


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_REVISION = "5f9d1f74529f1256304d7f6f2039a91b1839a1ee"
SOURCES = (
    "experiments/turbulence/batched_support.py",
    "experiments/turbulence/periodic_group_power.py",
)


def reference_functions(revision):
    modules = []
    fingerprints = {}
    for name in SOURCES:
        source = subprocess.check_output(
            ["git", "show", f"{revision}:{name}"], cwd=ROOT
        )
        module = types.ModuleType("host_reduction_reference")
        exec(compile(source, name, "exec"), module.__dict__)
        modules.append(module)
        fingerprints[name] = hashlib.sha256(source).hexdigest()
    return (
        modules[0].batched_periodic_support,
        modules[1].periodic_patches,
    ), fingerprints


def replay(run, output, events, replacements):
    """Time writer construction, receive and close; exclude catalog reads."""
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(batched_support, "batched_periodic_support", replacements[0])
        )
        stack.enter_context(
            patch.object(periodic_group_power, "periodic_patches", replacements[1])
        )
        start = time.perf_counter()
        writer = FourWindEnergyProducts(
            output,
            catalog_input="saved_catalog_verification_replay",
            support_backend="batched",
        )
        elapsed = time.perf_counter() - start
        try:
            for event in range(events):
                catalog = load_catalog(run / "online" / f"surfaces_{event:04d}.npz")
                start = time.perf_counter()
                writer.receive(catalog)
                elapsed += time.perf_counter() - start
            start = time.perf_counter()
            writer.close()
            elapsed += time.perf_counter() - start
        except BaseException:
            writer.close(success=False)
            raise
    return elapsed


def compare_replays(left, right, events):
    """All event records, partitions and energy records must be identical."""
    groups = 0
    for event in range(events):
        a, b = load_delta(left, event), load_delta(right, event)
        if a != b:
            raise AssertionError(f"Host optimization changed tracking event {event}.")
        groups += len(a["nodes"])
        with (
            np.load(left / f"partition_{event:04d}.npz") as aa,
            np.load(right / f"partition_{event:04d}.npz") as bb,
        ):
            if set(aa.files) != set(bb.files):
                raise AssertionError("Partition schema changed.")
            for key in aa.files:
                av, bv = aa[key], bb[key]
                if key == "edges":
                    av, bv = sorted_edges(av), sorted_edges(bv)
                np.testing.assert_array_equal(av, bv)
        compare_measurements(
            load_energy_event(left / "energy", event),
            load_energy_event(right / "energy", event),
            exact=True,
        )
    return groups


def run(args):
    metadata = json.loads((args.run / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("Require a completed four-wind application.")

    events = len(metadata["actual_times"])
    reference, reference_sha = reference_functions(args.reference_revision)
    optimized = (
        batched_support.batched_periodic_support,
        periodic_group_power.periodic_patches,
    )
    current_sha = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)

    durations = {"reference": [], "optimized": []}
    groups = None
    with tempfile.TemporaryDirectory(prefix="four-wind-reduction-check-") as scratch:
        scratch = Path(scratch)
        for mode, functions in (("reference", reference), ("optimized", optimized)):
            print(f"{mode}: excluded warmup ({events} saved events)", flush=True)
            replay(args.run, scratch / f"warmup_{mode}", events, functions)
        compare_replays(
            scratch / "warmup_reference", scratch / "warmup_optimized", events
        )
        for trial in range(args.repeats):
            # Alternate execution order to reduce a fixed-order timing bias.
            modes = (
                ("reference", "optimized")
                if trial % 2 == 0
                else ("optimized", "reference")
            )
            for mode in modes:
                functions = reference if mode == "reference" else optimized
                duration = replay(
                    args.run, scratch / f"{mode}_{trial}", events, functions
                )
                durations[mode].append(duration)
                print(f"{mode}, trial {trial + 1}: {duration:.3f} s", flush=True)
            groups = compare_replays(
                scratch / f"reference_{trial}", scratch / f"optimized_{trial}", events
            )
    if current_sha != {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES
    }:
        raise AssertionError("Reduction sources changed during replay.")

    medians = {mode: statistics.median(values) for mode, values in durations.items()}
    report = dict(
        passed=True,
        hostname=platform.node(),
        python=platform.python_version(),
        run=str(args.run),
        events=events,
        group_observations=groups,
        repeats=args.repeats,
        reference_revision=args.reference_revision,
        reference_source_sha256=reference_sha,
        optimized_source_sha256=current_sha,
        measured_seconds=durations,
        median_seconds=medians,
        speedup=medians["reference"] / medians["optimized"],
        exact_partitions_tracking_records_and_energy=True,
        warmup_products_also_compared=True,
        grouping_association_and_quality_rules_changed=False,
        scope="Local host writer replay only: construction, tracking, power/energy, "
        "writes and close. "
        "Catalog reads and comparisons excluded; no hydro/device transfers, GPU "
        "speedup or 256-cubed performance claim.",
    )
    (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference-revision", default=REFERENCE_REVISION)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Require at least one measured repetition.")
    run(args)
