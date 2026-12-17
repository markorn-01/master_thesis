"""Plot the accepted final-configuration benchmark without rerunning it."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def plot(report_path, output):
    report = json.loads(Path(report_path).read_text())
    if report["status"] != "complete" or not report["verification"]["passed"]:
        raise ValueError("Require a complete accepted benchmark.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = report["results"]
    modes = ("diagnostics", "tracked")
    times = [[t["total_workflow_seconds"] for t in results[m]["trials"]] for m in modes]
    medians = [statistics.median(v) for v in times]
    errors = [
        [v - min(t) for v, t in zip(medians, times)],
        [max(t) - v for v, t in zip(medians, times)],
    ]

    primary = [
        statistics.median(t["primary_output_bytes"] for t in results[m]["trials"]) / 1e6
        for m in modes
    ]
    extra = [
        statistics.median(t["tracking_output_bytes"] for t in results[m]["trials"])
        / 1e6
        for m in modes
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    x = (0, 1)
    labels = ("Diagnostics", "Tracking + energy")

    axes[0].bar(x, medians, color=["#7b8794", "#087f8c"], yerr=errors, capsize=4)
    maximum = max(max(t) for t in times)
    for i, v in enumerate(medians):
        axes[0].text(i, v + errors[1][i] + maximum * 0.02, f"{v:.2f}", ha="center")
    axes[0].set(
        ylabel="Median workflow time (s)",
        title="Execution after compilation",
        ylim=(0, maximum * 1.18),
    )

    totals = [a + b for a, b in zip(primary, extra)]
    maximum = max(totals)
    axes[1].bar(x, primary, color="#7b8794", label="Primary products")
    axes[1].bar(x, extra, bottom=primary, color="#087f8c", label="Tracking and energy")
    for i, v in enumerate(totals):
        axes[1].text(i, v + maximum * 0.02, f"{v:.2f}", ha="center")
    axes[1].set(
        ylabel="Output per trial (decimal MB)",
        title="Compact disk output",
        ylim=(0, maximum * 1.15),
    )
    axes[1].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2)

    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    backend = results["diagnostics"]["backend"]
    n = results["diagnostics"]["settings"]["num_cells"]
    repeats = len(times[0])
    fig.suptitle(
        f"Four staggered winds in turbulence | {n}³ | {backend.upper()} only",
        fontsize=14,
    )
    fig.text(
        0.07,
        0.025,
        f"{repeats} measured repetitions after one excluded warmup per fresh worker; "
        "bars: medians, whiskers: min–max.\n"
        "Compilation and verification excluded. Both modes write histories, "
        "histograms, sparse catalogs and source-level slices.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.88))
    output = Path(output)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return dict(
        benchmark_sha256=hashlib.sha256(Path(report_path).read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot(args.benchmark, args.output), indent=2))
