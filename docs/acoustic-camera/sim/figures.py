"""Draw the figures of the study from docs/acoustic-camera/results/.

Usage: python3 figures.py [--backend gpu|cpu|numpy]
"""

import argparse
import csv
import json
from pathlib import Path

import array_sim as sim
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
SHOWN = {  # layout -> (colour, label)
    "square grid": ("#D55E00", "square grid"),
    "single ring": ("#E69F00", "single ring"),
    "sunflower": ("#009E73", "sunflower"),
    "log spiral": ("#CC79A7", "log spiral"),
    "multi-arm spiral": ("#0072B2", "multi-arm spiral"),
}
HEAT = LinearSegmentedColormap.from_list("blue", ["white", "#08306b"])
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 0.9,
    }
)


def save(fig, name):
    fig.savefig(BASE / "figures" / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "numpy"])
    backend = parser.parse_args().backend
    positions = json.loads((BASE / "results" / "positions.json").read_text())
    with (BASE / "results" / "layouts.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["mics"] == "64" and r["diameter_m"] == "0.3"]

    names = list(dict.fromkeys(r["layout"] for r in rows))
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names, strict=False):
        pos = np.array(positions[f"64_0.3_{name}"]) * 1000
        ax.plot(*pos.T, "o", ms=2.2, color=SHOWN.get(name, ("black",))[0])
        ax.add_patch(plt.Circle((0, 0), sim.KEEP_OUT * 1000, fill=False, ls="--", lw=0.7))
        ax.set_aspect("equal")
        ax.set_title(name, loc="left", fontsize=9)
    axes.flat[-1].axis("off")
    fig.supxlabel("x [mm]", fontsize=9)
    fig.supylabel("y [mm]", fontsize=9)
    save(fig, "layouts.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name, (colour, label) in SHOWN.items():
        sel = [r for r in rows if r["layout"] == name]
        f = np.array([float(r["freq_hz"]) for r in sel]) / 1000
        axes[0].loglog(f, [float(r["width_deg"]) for r in sel], color=colour, label=label)
        axes[1].semilogx(f, [float(r["sidelobe_db"]) for r in sel], color=colour)
    for ax, ylabel in zip(axes, ("-3 dB beam width [deg]", "highest side lobe [dB]"), strict=True):
        ax.set_xlabel("frequency [kHz]")
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 2, 4, 8, 12, 20], ["1", "2", "4", "8", "12", "20"])
        ax.minorticks_off()
    axes[0].set_yticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"])
    fig.legend(loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "metrics.png")

    freqs = [4000, 8000, 16000]
    shown = ["square grid", "single ring", "multi-arm spiral"]
    fig, axes = plt.subplots(3, 3, figsize=(6.2, 6.2), sharex=True, sharey=True)
    r, phi, _ = sim.polar_grid()
    phi_c = np.append(phi, 2 * np.pi)
    x, y = r[:, None] * np.cos(phi_c), r[:, None] * np.sin(phi_c)
    for row, name in zip(axes, shown, strict=True):
        power = sim.psf(np.array(positions[f"64_0.3_{name}"]), freqs, backend)
        for ax, p, f in zip(row, power, freqs, strict=True):
            level = 10 * np.log10(p + 1e-12)
            mesh = ax.pcolormesh(
                x,
                y,
                np.concatenate([level, level[:, :1]], axis=1),
                cmap=HEAT,
                vmin=-25,
                vmax=0,
                shading="gouraud",
                rasterized=True,
            )
            ax.set_aspect("equal")
            ax.set_title(f"{name}, {f // 1000} kHz", loc="left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\Delta u$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\Delta v$")
    fig.colorbar(mesh, ax=axes, label="beam power [dB]", shrink=0.7)
    save(fig, "psf.png")


if __name__ == "__main__":
    main()
