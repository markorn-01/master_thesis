"""Render three saved four-wind events with matched surface views."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.turbulence.animate_segment_history import segment_color


EVENTS = {39: 0.24375, 56: 0.35, 72: 0.45}


def load_frame(products, event, *, source_planes=False):
    suffix = f"{event:04d}"
    with np.load(products / f"surfaces_{suffix}.npz") as catalog:
        time = float(catalog["time"])
        positions = catalog["positions"]
        shape = catalog["grid_shape"]
        box = catalog["periodic_box_size"]
    with np.load(products / "tracking" / f"partition_{suffix}.npz") as partition:
        labels = partition["labels"]
        partition_time = float(partition["time"])
    with gzip.open(products / "tracking" / f"event_{suffix}.json.gz", "rt") as stream:
        tracking = json.load(stream)
    with np.load(products / f"source_planes_{suffix}.npz") as planes:
        plane = np.flatnonzero(
            (planes["plane_axes"] == "xy")
            & np.isclose(planes["requested_coordinates"], 0.375)
        ).item()
        density_field = np.flatnonzero(planes["field_names"] == "density").item()
        density = planes["fields"][plane, density_field]
        slice_z = float(planes["actual_coordinates"][plane])
        plane_time = float(planes["time"])
        if source_planes:
            upper_plane = np.flatnonzero(
                (planes["plane_axes"] == "xy")
                & np.isclose(planes["requested_coordinates"], 0.625)
            ).item()
            density = np.stack((density, planes["fields"][upper_plane, density_field]))
            slice_z = np.array([slice_z, planes["actual_coordinates"][upper_plane]])

    if (
        not np.isclose(time, EVENTS[event], rtol=0, atol=1e-6)
        or time != partition_time
        or time != plane_time
        or time != tracking["time"]
        or tracking["event"] != event
        or positions.shape != (len(labels), 3)
        or density.shape[-2:] != tuple(shape[:2])
        or not np.isfinite(positions).all()
        or not np.isfinite(density).all()
        or np.any(density <= 0)
    ):
        raise ValueError(f"Inconsistent saved products for event {event}.")

    segments = {node["group"]: node["segment_id"] for node in tracking["nodes"]}
    groups, inverse = np.unique(labels, return_inverse=True)
    if set(groups[groups >= 0]) != segments.keys():
        raise ValueError(
            f"Partition labels and tracking nodes disagree at event {event}."
        )
    palette = np.asarray([segment_color(segments.get(group, -1)) for group in groups])
    return (
        time,
        positions,
        palette[inverse],
        labels,
        segments,
        shape,
        box,
        density,
        slice_z,
    )


def render_final_slices(products, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    event = max(EVENTS)
    time, positions, colors, _, _, shape, box, density, heights = load_frame(
        products, event, source_planes=True
    )
    with np.load(products / f"surfaces_{event:04d}.npz") as catalog:
        sources = catalog["source_positions"]
        active = catalog["source_active"]

    norm = LogNorm(density.min(), density.max())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    dz = box[2] / shape[2]
    for ax, values, height in zip(axes, density, heights):
        image = ax.imshow(
            values.T,
            origin="lower",
            extent=(0, box[0], 0, box[1]),
            cmap="Greys",
            norm=norm,
            interpolation="nearest",
        )
        z_distance = np.abs(
            (positions[:, 2] - height + box[2] / 2) % box[2] - box[2] / 2
        )
        nearby = z_distance <= dz / 2
        ax.scatter(*positions[nearby, :2].T, c=colors[nearby], s=3, linewidths=0)
        for index, (x, y, z) in enumerate(sources):
            if abs(z - height) <= dz:
                ax.scatter(
                    x,
                    y,
                    marker="*",
                    s=90,
                    c="gold" if active[index] else "white",
                    edgecolors="black",
                    linewidths=0.7,
                )
                ax.annotate(
                    f"S{index + 1}",
                    (x, y),
                    xytext=(5, 5),
                    textcoords="offset points",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1),
                )
        ax.set(xlabel="$x$", ylabel="$y$", title=f"$z={height:.5f}$", aspect="equal")
        ax.set_xticks(np.linspace(0, box[0], 3))
        ax.set_yticks(np.linspace(0, box[1], 3))

    fig.suptitle(f"{shape[0]}³ four-wind run at $t={time:.2f}$")
    fig.colorbar(image, ax=axes, shrink=0.85, label="Gas density (code units)")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300)
    plt.close(fig)


def render(products, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    frames = [load_frame(products, event) for event in EVENTS]
    shape, box = frames[0][5:7]
    if any(
        not np.array_equal(frame[5], shape)
        or not np.array_equal(frame[6], box)
        or frame[8] != frames[0][8]
        for frame in frames
    ):
        raise ValueError(
            "Require matching grid, box, and density slice for all three events."
        )

    lower, upper = np.percentile(
        np.concatenate([frame[7].ravel() for frame in frames]), [1, 99]
    )
    fig = plt.figure(figsize=(10.6, 10.2), layout="constrained")
    grid = fig.add_gridspec(3, 3)
    density_axes = []

    for row, (time, positions, colors, labels, segments, _, _, density, z) in enumerate(
        frames
    ):
        ax = fig.add_subplot(grid[row, 0])
        density_axes.append(ax)
        image = ax.imshow(
            density.T,
            origin="lower",
            extent=(0, box[0], 0, box[1]),
            cmap="viridis",
            norm=LogNorm(lower, upper, clip=True),
        )
        ax.set(xlabel="$x$", ylabel="$y$", title=f"$t={time:.5f}$", aspect="equal")
        for column, color in [(1, "#294b63"), (2, colors)]:
            surface = fig.add_subplot(
                grid[row, column], projection="3d", proj_type="ortho"
            )
            marker_size = 0.25 if len(positions) > 100_000 else 0.8
            surface.scatter(
                *positions.T,
                c=color,
                s=marker_size,
                alpha=0.72,
                linewidths=0,
                depthshade=False,
            )
            surface.set(
                xlim=(0, box[0]),
                ylim=(0, box[1]),
                zlim=(0, box[2]),
                xlabel="$x$",
                ylabel="$y$",
                zlabel="$z$",
            )
            surface.set_box_aspect(box.copy())
            surface.view_init(elev=24, azim=35)
            surface.set_xticks(box[0] * np.array([0.25, 0.75]))
            surface.set_yticks(box[1] * np.array([0.25, 0.75]))
            surface.set_zticks(np.linspace(0, box[2], 2))
            surface.tick_params(pad=0, labelsize=8)
            group_word = "group" if len(segments) == 1 else "groups"
            caption = (
                f"{len(positions):,} samples"
                if column == 1
                else f"{len(segments):,} {group_word} · {(labels < 0).sum():,} gray samples"
            )
            surface.set_title(caption, fontsize=10)

    fig.colorbar(
        image,
        ax=density_axes,
        orientation="horizontal",
        shrink=0.85,
        label="Density (code units)",
        extend="both",
    )

    resolution = " × ".join(map(str, shape))
    pilot = " pilot" if np.min(shape) < 256 else ""
    z = frames[0][8]
    fig.suptitle(
        f"{resolution}{pilot} | Density at $z={z:.4f}$, detected samples, "
        "and observed groups\n"
        "Group colors follow geometric segment IDs · Gray indicates unretained samples",
        fontsize=13,
    )

    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "products", type=Path, help="Directory holding catalogs, slices, and tracking/"
    )
    parser.add_argument("output", type=Path, help="New PNG output file")
    parser.add_argument(
        "--final-slices",
        action="store_true",
        help="Render the two final xy source planes with shock overlays",
    )
    args = parser.parse_args()
    if args.final_slices:
        render_final_slices(args.products, args.output)
    else:
        render(args.products, args.output)


if __name__ == "__main__":
    main()
