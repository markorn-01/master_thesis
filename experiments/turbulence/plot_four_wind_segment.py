"""Plot a selected geometric segment from a completed four-wind history."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color
from experiments.turbulence.plot_four_wind_snapshots import EVENTS
from experiments.turbulence.review_periodic_energy import energy_links


def load_segment(products, segment):
    energy = products / "tracking" / "energy"
    metadata = json.loads((energy / "metadata.json").read_text())
    if metadata["status"] != "complete" or metadata["events"] != max(EVENTS) + 1:
        raise ValueError("Require a complete 73-event energy history.")

    with np.load(products / "surfaces_0072.npz") as catalog:
        shape = catalog["grid_shape"]
        starts = catalog["source_start_times"]
    with (energy / "history.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    if sum(bool(row["segment_id"]) for row in raw) != metadata["group_observations"]:
        raise ValueError("Energy CSV row count disagrees with writer metadata.")

    rows = []
    for row in raw:
        if row["segment_id"] != str(segment):
            continue
        record = dict(
            segment_id=segment, event=int(row["event"]), time=float(row["time"])
        )
        for key in (
            "measured_power",
            "cumulative_usable_surface_energy",
            "cumulative_measured_energy",
            "power_coverage_fraction",
            "usable_surface_time_fraction",
            "strict_time_fraction",
        ):
            record[key] = float(row[key]) if row[key] else None
        for key in (
            "fully_usable",
            "usable_surface_interval_valid",
            "interval_valid",
            "usable_surface_measurement_available",
            "integration_eligible",
        ):
            if row[key] not in ("True", "False"):
                raise ValueError(f"Invalid Boolean value for {key}.")
            record[key] = row[key] == "True"
        rows.append(record)
    if not rows or any(
        a["event"] >= b["event"] or a["time"] >= b["time"]
        for a, b in zip(rows, rows[1:])
    ):
        raise ValueError(
            "Require a nonempty, ordered segment with one observation per event."
        )
    return rows, shape, starts


def render(products, segment, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows, shape, starts = load_segment(products, segment)
    color = segment_color(segment)
    times = [r["time"] for r in rows]

    fig, axes = plt.subplots(
        4, 1, figsize=(7.4, 8.6), sharex=True, layout="constrained"
    )

    def values(key, scale=1):
        return [np.nan if r[key] is None else scale * r[key] for r in rows]

    for full in (True, False):
        points = [
            r
            for r in rows
            if r["measured_power"] is not None and r["fully_usable"] == full
        ]
        axes[0].scatter(
            [r["time"] for r in points],
            [r["measured_power"] for r in points],
            s=16,
            edgecolors=[color],
            facecolors=[color] if full else "none",
            label="Fully usable" if full else "Partial surface",
        )
    axes[0].set_ylabel("Measured power\n(code units)")
    axes[0].legend(loc="upper left", ncol=2, fontsize=8)

    for strict, style, marker, energy, available, coverage in (
        (
            False,
            "-",
            "o",
            "cumulative_usable_surface_energy",
            "usable_surface_measurement_available",
            "usable_surface_time_fraction",
        ),
        (
            True,
            "--",
            "x",
            "cumulative_measured_energy",
            "integration_eligible",
            "strict_time_fraction",
        ),
    ):
        for x, y in energy_links(rows, strict=strict):
            axes[1].plot(x, y, style, color=color, lw=1.5)
        points = [r for r in rows if r[available] and r[energy] is not None]
        axes[1].plot(
            [r["time"] for r in points],
            [r[energy] for r in points],
            marker,
            color=color,
            ms=3,
            linestyle="none",
        )
        axes[3].plot(times, values(coverage, 100), style, color=color, lw=1.5)
    axes[1].set_ylabel("Accumulated energy\n(code units)")
    axes[1].legend(
        handles=[
            Line2D([], [], color=color, marker="o", label="Usable surface"),
            Line2D([], [], color=color, marker="x", ls="--", label="Strict"),
        ],
        loc="upper left",
        fontsize=8,
    )
    axes[2].plot(times, values("power_coverage_fraction", 100), ".", color=color)
    axes[2].set(ylabel="Usable area (%)", ylim=(-3, 103))
    axes[3].set(
        ylabel="Included time (%)",
        ylim=(-3, 103),
        xlabel="Simulation time (code units)",
    )

    for ax in axes:
        for start in starts:
            ax.axvline(start, ls=":", c="#966020", lw=0.8, alpha=0.65)
        ax.grid(axis="y", alpha=0.2)
    axes[3].set_xlim(
        min(times[0], float(min(starts))), max(times[-1], float(max(starts))) + 0.005
    )

    resolution = " × ".join(map(str, shape))
    pilot = " pilot" if np.min(shape) < 256 else ""
    fig.suptitle(
        f"T{segment:02d} | {resolution}{pilot}\n"
        "Measured power, accumulated measured dissipated energy, and coverage\n"
        "Dotted vertical lines mark wind activation times",
        fontsize=11,
    )

    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300)
    plt.close(fig)
    print(
        f"T{segment:02d}: {len(rows)} observations, {times[0]:.5f} to {times[-1]:.5f}"
    )
    print(
        "Included intervals: "
        f"{sum(r['usable_surface_interval_valid'] for r in rows)} usable, "
        f"{sum(r['interval_valid'] for r in rows)} strict"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--segment", type=int, required=True)
    args = parser.parse_args()
    render(args.products, args.segment, args.output)


if __name__ == "__main__":
    main()
