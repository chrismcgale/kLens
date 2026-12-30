"""Draw all README figures from the output of the programs.

Usage: python3 tools/figures.py [steer mri diagram steps fft scans]

The animations run build/klens_run on the GPU. The charts read docs/results/*.csv,
which tools/measure.py writes.
"""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import style
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.signal.windows import taylor
from scipy.special import j1

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
RESULTS = ROOT / "docs" / "results"


def klens_sum(k: np.ndarray, mu: np.ndarray, x: np.ndarray) -> np.ndarray:
    """F(x_n) = sum_m mu_m exp(+j 2 pi k_m . x_n), computed by the GPU kernel."""
    samples = np.column_stack([k, mu.real, mu.imag]).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        files = [str(Path(tmp) / name) for name in ("samples", "points", "result")]
        samples.tofile(files[0])
        x.astype(np.float32).tofile(files[1])
        subprocess.run([str(ROOT / "build" / "klens_run"), "gpu", *files], check=True)
        out = np.fromfile(files[2], dtype=np.float32).reshape(-1, 2)
    return out[:, 0] + 1j * out[:, 1]


# ------------------------------------------------------------------ beam pattern


def steer() -> None:
    side = 16
    offset = 0.5 * (np.arange(side) - 0.5 * (side - 1))  # element position [wavelengths]
    px, py = (a.ravel() for a in np.meshgrid(offset, offset, indexing="ij"))
    k = np.column_stack([-px, -py, np.zeros(side**2)])
    tapers = {
        "no taper": np.ones(side**2),
        "Taylor taper": np.outer(*[taylor(side, nbar=4, sll=30)] * 2).ravel(),
    }
    axis = np.linspace(-1, 1, 241)
    u, v = np.meshgrid(axis, axis)
    inside = u**2 + v**2 <= 1
    grid = np.column_stack(
        [u[inside], v[inside], np.sqrt(np.clip(1 - u[inside] ** 2 - v[inside] ** 2, 0, None))]
    )
    cut_u = np.linspace(-1, 1, 801)

    frames = []
    count = 100
    for t in np.arange(count) / count:
        us, vs = 0.55 * np.cos(2 * np.pi * t), 0.45 * np.sin(2 * np.pi * t)
        phase = np.exp(2j * np.pi * (px * us + py * vs))
        cut = np.column_stack(
            [cut_u, np.full(cut_u.size, vs), np.sqrt(np.clip(1 - cut_u**2 - vs**2, 0, None))]
        )
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(8.4, 3.6), dpi=100, gridspec_kw={"width_ratios": [1, 1.25]}
        )
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.83, wspace=0.42)

        w = tapers["Taylor taper"]
        level = np.abs(klens_sum(k, w * phase, grid)) / w.sum()
        image = np.full(u.shape, np.nan)
        image[inside] = 20 * np.log10(level + 1e-6)
        shown = left.imshow(
            image, origin="lower", extent=(-1, 1, -1, 1), cmap="Blues", vmin=-50, vmax=0
        )
        left.set_xlabel("u")
        left.set_ylabel("v")
        left.set_title("(a) Taylor taper")
        fig.colorbar(shown, ax=left, label="level [dB]", fraction=0.046, pad=0.03)

        for (name, weight), colour in zip(
            tapers.items(), [style.VERMILION, style.BLUE], strict=True
        ):
            gain = np.abs(klens_sum(k, weight * phase, cut)) / weight.sum()
            gain = np.where(cut_u**2 + vs**2 <= 1, 20 * np.log10(gain + 1e-6), np.nan)
            right.plot(cut_u, gain, color=colour, label=name)
        right.axvline(us, color="black", linestyle="--", linewidth=0.7, label="steering direction")
        right.set_xlim(-1, 1)
        right.set_ylim(-50, 0)
        right.set_xlabel("u")
        right.set_ylabel("level [dB]")
        right.set_title(f"(b) cut at v = {vs:+.2f}")
        fig.legend(loc="upper right", ncol=3, fontsize=9)
        frames.append(style.frame(fig))
        plt.close(fig)
    style.save_animation(frames, 80, IMAGES / "steer.webp")


# ------------------------------------------------------------------ MRI

# Ellipses of a test object in a field of view of 1 x 1: centre, half axes, angle, intensity.
ELLIPSES = [
    (0.00, 0.00, 0.40, 0.33, 0.0, 1.0),
    (0.00, 0.00, 0.36, 0.29, 0.0, -0.6),
    (-0.13, 0.07, 0.07, 0.12, 0.5, 0.5),
    (0.13, 0.07, 0.07, 0.12, -0.5, -0.3),
    (0.00, -0.15, 0.13, 0.05, 0.0, 0.4),
    (-0.05, -0.23, 0.012, 0.012, 0.0, 0.8),
    (0.00, -0.23, 0.012, 0.012, 0.0, 0.8),
    (0.05, -0.23, 0.012, 0.012, 0.0, 0.8),
]


def object_image(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    image = np.zeros_like(x)
    for cx, cy, a, b, angle, value in ELLIPSES:
        c, s = np.cos(angle), np.sin(angle)
        xr, yr = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy)
        image += value * ((xr / a) ** 2 + (yr / b) ** 2 <= 1)
    return image


def object_spectrum(kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """The exact Fourier transform of the ellipses, so the data do not come from the kernel."""
    total = np.zeros(kx.shape, complex)
    for cx, cy, a, b, angle, value in ELLIPSES:
        c, s = np.cos(angle), np.sin(angle)
        q = np.hypot(a * (c * kx + s * ky), b * (-s * kx + c * ky))
        safe = np.where(q > 0, q, 1)
        disc = np.where(q > 0, j1(2 * np.pi * safe) / safe, np.pi)
        total += value * a * b * disc * np.exp(-2j * np.pi * (kx * cx + ky * cy))
    return total


def mri() -> None:
    side, readout = 128, 256
    axis = (np.arange(side) - side / 2) / side
    x, y = np.meshgrid(axis, axis)
    truth = object_image(x, y)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    radius = (np.arange(readout) - readout / 2 + 0.5) * side / readout  # [cycles]

    counts = np.unique(np.round(np.geomspace(4, 256, 36)).astype(int))
    golden = np.pi * (np.sqrt(5) - 1) / 2
    angle = golden * np.arange(counts[-1])
    total = np.zeros(x.size, complex)
    done, errors, images = 0, [], []
    for n in counts:  # F^H d is a sum over samples, so each step adds only the new spokes
        kx = np.outer(np.cos(angle[done:n]), radius).ravel()
        ky = np.outer(np.sin(angle[done:n]), radius).ravel()
        # Density weight |k|: radial spokes crowd the centre of k-space.
        d = object_spectrum(kx, ky) * np.abs(np.tile(radius, n - done))
        total += klens_sum(np.column_stack([kx, ky, np.zeros(kx.size)]), d, points)
        done = n
        image = total.real.reshape(side, side).copy()  # .real is a view
        image *= np.sum(image * truth) / np.sum(image**2)  # one least-squares scale
        images.append(image)
        errors.append(np.linalg.norm(image - truth) / np.linalg.norm(truth))

    frames = []
    for index, n in enumerate(counts):
        fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9), dpi=100)
        fig.subplots_adjust(left=0.01, right=0.98, bottom=0.17, top=0.88, wspace=0.12)
        for ax, data, label in [
            (axes[0], truth, "(a) test object"),
            (axes[2], images[index], r"(c) $F^Hd$ with $|k|$ weight"),
        ]:
            ax.imshow(data, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_title(label)
        lines = np.exp(1j * angle[:n]) * side / 2
        for z in lines:
            axes[1].plot([-z.real, z.real], [-z.imag, z.imag], color=style.BLUE, linewidth=0.3)
        axes[1].set_xlim(-66, 66)
        axes[1].set_ylim(-66, 66)
        axes[1].set_aspect("equal")
        axes[1].set_title(f"(b) k-space: {n} spokes")
        for ax in axes[:3]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[3].loglog(counts, errors, color=style.GREY, linewidth=0.6)
        axes[3].loglog(counts[: index + 1], errors[: index + 1], color=style.BLUE, linewidth=1.4)
        axes[3].plot(n, errors[index], "o", color=style.BLUE, markersize=4)
        axes[3].set_title(f"(d) error {errors[index]:.2f}")
        axes[3].set_xlabel("spokes")
        axes[3].yaxis.tick_right()
        axes[3].spines[["right"]].set_visible(True)
        axes[3].spines[["left"]].set_visible(False)
        low, high = min(errors), max(errors)
        ticks = [t for t in (0.2, 0.3, 0.5, 0.7, 1.0) if 0.9 * low <= t <= 1.1 * high]
        axes[3].set_yticks(ticks, [str(t) for t in ticks])
        axes[3].yaxis.set_minor_formatter(plt.NullFormatter())
        axes[3].set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
        frames.append(style.frame(fig))
        plt.close(fig)
    durations = [200] * len(frames)
    durations[-1] = 2000
    style.save_animation(frames, durations, IMAGES / "mri.webp")
    print(f"MRI error: {errors[0]:.3f} at {counts[0]} spokes, {errors[-1]:.3f} at {counts[-1]}")


# ------------------------------------------------------------------ diagram


def diagram() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fill="white"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec="black", lw=0.8
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.6)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "lw": 0.8})

    box(0, 22, 36, 13, "MRI scan\n$k_m$: scan position\n$\\mu_m = \\phi_m^* d_m$\n$x_n$: voxel")
    box(
        0,
        1,
        36,
        16,
        "Antenna array\n$k_m = -p_m/\\lambda$\n$\\mu_m$ = taper $\\times$ sample\n"
        "$x_n$: look direction",
    )
    box(
        44,
        11,
        30,
        14,
        "one GPU kernel\n$F(x_n)=\\sum_m \\mu_m e^{\\,j2\\pi k_m\\cdot x_n}$\n"
        "one thread per $n$",
        fill="#eeeeee",
    )
    box(82, 22, 18, 10, "image\n$F^H d$")
    box(82, 4, 18, 10, "beam\noutput")
    arrow((36, 28), (44, 21))
    arrow((36, 9), (44, 15))
    arrow((74, 21), (82, 27))
    arrow((74, 15), (82, 9))
    style.save_svg(fig, IMAGES / "diagram.svg")


# ------------------------------------------------------------------ charts


def scans() -> None:
    """Needs build/bench_recon, and the problem files of tools/mri_problem.py in KLENS_CACHE."""
    panels = [
        ("brain", "(a) brain, 96 radial readouts, 12 coils", 1),
        ("cardiac", "(b) heart, 420 radial readouts, 26 coils", 1),
        ("spiral", "(c) phantom, 160 spirals, 16 coils", 0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.3))
    for ax, (name, label, turns) in zip(axes, panels, strict=True):
        n = np.fromfile(Path(os.environ["KLENS_CACHE"]) / f"{name}.problem", np.int64, 3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "image"
            command = [ROOT / "build" / "bench_recon", f"@{name}", "klens", "1e-4", "1.25"]
            env = os.environ | {"KLENS_IMAGE": str(out)}
            subprocess.run([*command, "0", "1", "1", "10"], env=env, check=True)
            image = np.abs(np.fromfile(out, np.complex64).reshape(n[1], n[2]))
        image = np.rot90(image, turns)
        ax.imshow(image, cmap="gray", vmax=np.quantile(image, 0.998), interpolation="nearest")
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(IMAGES / "scans.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def rows(name: str) -> list[dict]:
    with open(RESULTS / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def steps() -> None:
    data = rows("kernel_steps")
    names = {
        "cpu": f"CPU, {data[0]['threads']} threads",
        "gpu_step1": "GPU 1: plain loop",
        "gpu_step2": "GPU 2: sums in registers",
        "gpu_step3": "GPU 3: sincospif",
        "gpu_step4": "GPU 4: hardware sine, cosine",
    }
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, row in enumerate(data):
        terms = int(row["points"]) * int(row["samples"]) * 1e-6  # G terms times ms
        rate = terms / float(row["kernel_ms"])
        slow, fast = terms / float(row["kernel_max_ms"]), terms / float(row["kernel_min_ms"])
        colour = style.ORANGE if row["backend"] == "cpu" else style.BLUE
        ax.barh(i, rate, color=colour, height=0.65)
        ax.plot([slow, fast], [i, i], color="black", linewidth=0.8, marker="|", markersize=6)
        ax.text(max(rate, fast) + 3, i, f"{rate:.0f}" if rate >= 10 else f"{rate:.1f}", va="center")
    ax.set_yticks(range(len(data)), [names[r["backend"]] for r in data])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlabel("throughput [$10^9$ terms/s]")
    style.save_svg(fig, IMAGES / "kernel_steps.svg")


def fft() -> None:
    data = rows("fft")
    total_points = max(int(r["points"]) for r in data)
    few = min(int(r["points"]) for r in data)
    series = [
        ("direct", total_points, f"direct sum, {total_points} directions", style.BLUE, "-"),
        ("direct", few, f"direct sum, {few} directions", style.BLUE, "--"),
        ("fft", total_points, f"FFT, {total_points} directions", style.VERMILION, "-"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for method, points, label, colour, line in series:
        chosen = [r for r in data if r["method"] == method and int(r["points"]) == points]
        elements = [int(r["elements"]) for r in chosen]
        median, low, high = (
            np.array([float(r[c]) for r in chosen])
            for c in ("kernel_ms", "kernel_min_ms", "kernel_max_ms")
        )
        ax.errorbar(
            elements,
            median,
            yerr=[median - low, high - median],
            color=colour,
            linestyle=line,
            marker="o",
            markersize=3,
            capsize=2,
            label=label,
        )
    ax.set_xscale("log", base=4)
    ax.set_yscale("log")
    ax.set_xticks(elements, [str(e) for e in elements])
    ax.set_xlabel("array elements")
    ax.set_ylabel("time [ms]")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    style.save_svg(fig, IMAGES / "fft.svg")


if __name__ == "__main__":
    style.apply()
    IMAGES.mkdir(parents=True, exist_ok=True)
    figures = {"steer": steer, "mri": mri, "diagram": diagram, "steps": steps, "fft": fft}
    # `scans` needs the downloaded scans, so it runs only by name.
    for name in sys.argv[1:] or figures:
        (figures | {"scans": scans})[name]()
