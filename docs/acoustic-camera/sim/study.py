"""Run the layout study and write docs/acoustic-camera/results/.

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 study.py [--backend gpu|cpu|numpy]

The spiral search runs in NumPy on 4 processes. The tables use the phasorSum kernel.

All random draws are seeded. The multi-arm spiral is chosen by a search over arm count,
spiral angle and radial rule, on the worst side lobe level over the design band.
"""

import argparse
import csv
import itertools
import json
import multiprocessing
from pathlib import Path

import array_sim as sim
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
FREQS = [1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 20000]
DESIGN = [f for f in FREQS if 2000 <= f <= 12000]  # band that the search optimises
PROCESSES = 4
MICS = [32, 48, 64]
DIAMETERS = [0.2, 0.3, 0.4]


def evaluate(pos, freqs, backend, **grid):
    return [sim.metrics(p) for p in sim.psf(pos, freqs, backend, **grid)]


def worst_level(rows, freqs, band=DESIGN):
    levels = [lvl for f, (_, lvl) in zip(freqs, rows, strict=True) if f in band]
    return float(np.nanmax(levels))


def score_spiral(job):
    m, d, arms, angle, power = job
    pos = sim.multi_spiral(m, d, arms, angle, power)
    if sim.min_pitch(pos) < sim.MIN_PITCH:
        return (np.inf, arms, angle, power)
    rows = evaluate(pos, DESIGN, "numpy", n_r=128, n_phi=120)
    return (worst_level(rows, DESIGN), arms, angle, power)


def search_spiral(m, d, pool):
    """Grid search on a coarse PSF grid. Returns (arms, angle, power)."""
    arms_list = [a for a in (5, 7, 8, 9, 11, 13) if a <= m // 3]
    jobs = itertools.product([m], [d], arms_list, range(0, 81, 5), (0.5, 0.75, 1.0))
    return min(pool.map(score_spiral, jobs))[1:]


def layouts(m, d, pool):
    arms, angle, power = search_spiral(m, d, pool)
    return {
        "square grid": sim.grid(m, d),
        "cross": sim.cross(m, d),
        "single ring": sim.ring(m, d),
        "three rings": sim.rings(m, d),
        "sunflower": sim.sunflower(m, d),
        "log spiral": sim.log_spiral(m, d),
        "multi-arm spiral": sim.multi_spiral(m, d, arms, angle, power),
    }, {"arms": arms, "angle_deg": angle, "power": power}


def tolerance(pos, backend, freqs=(2000, 6000, 12000), trials=100):
    """Side lobe level and peak loss with random gain, phase and position errors.

    The source is at the edge of the field of view, u0 = (sin FOV, 0), because a position
    error has no effect on broadside. The steering uses the nominal positions.
    """
    rng = np.random.default_rng(1)
    u0 = np.array([np.sin(np.radians(sim.FOV_HALF_DEG)), 0.0])
    _, _, xy = sim.polar_grid(128, 120)
    k = np.column_stack([-pos, np.zeros(len(pos))])
    cases = [
        ("none", 0.0, 0.0, 0.0),
        ("1 dB, 3 deg, 0.2 mm", 1.0, 3.0, 2e-4),
        ("3 dB, 10 deg, 0.5 mm", 3.0, 10.0, 5e-4),
    ]
    rows = []
    for (label, gain_db, phase_deg, pos_err), f in itertools.product(cases, freqs):
        x = np.column_stack([xy.reshape(-1, 2) * f / sim.C, np.zeros(128 * 120)])
        levels, peaks = [], []
        for _ in range(1 if label == "none" else trials):
            gain = 10 ** (rng.uniform(-gain_db, gain_db, len(pos)) / 20)
            phase = np.radians(rng.uniform(-phase_deg, phase_deg, len(pos)))
            shift = rng.uniform(-pos_err, pos_err, pos.shape)
            mu = gain * np.exp(1j * (phase + 2 * np.pi * f / sim.C * (shift @ u0)))
            total = sim.phasor_sum(k, mu, x, backend)
            power = (np.abs(total) / gain.sum()).reshape(128, 120) ** 2
            peaks.append(10 * np.log10(power[0, 0]))
            levels.append(sim.metrics(power / power[0, 0])[1])
        rows.append(
            [
                label,
                f,
                round(float(np.percentile(levels, 95)), 2),
                round(float(np.percentile(peaks, 5)), 3),
            ]
        )
    return rows


def near_field(pos, freqs=(4000, 8000, 12000), distances=(0.5, 1.0, 2.0, 4.0)):
    """Peak loss [dB] if a source on the axis is beamformed with plane-wave delays."""
    rows = []
    for dist, f in itertools.product(distances, freqs):
        r = np.sqrt(dist**2 + np.sum(pos**2, axis=1))
        total = np.mean(np.exp(-2j * np.pi * f / sim.C * r))
        rows.append([dist, f, round(float(20 * np.log10(abs(total))), 2)])
    return rows


def usb_array(backend):
    """The bought array of stage 2: 4 x 4 microphones at 42 mm (miniDSP UMA-16 manual)."""
    pos = sim.grid(16, 0.042 * 3 * np.sqrt(2))
    return [[f, round(w, 2), round(lvl, 2)]
            for f, (w, lvl) in zip(FREQS, evaluate(pos, FREQS, backend), strict=True)]


def write_csv(name, header, rows):
    with (RESULTS / name).open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "numpy"])
    backend = parser.parse_args().backend
    RESULTS.mkdir(exist_ok=True)

    table, chosen, positions = [], {}, {}
    with multiprocessing.Pool(PROCESSES) as pool:
        searched = {(m, d): layouts(m, d, pool) for m, d in itertools.product(MICS, DIAMETERS)}
    for (m, d), (found, params) in searched.items():
        chosen[f"{m}_{d}"] = params
        for name, pos in found.items():
            positions[f"{m}_{d}_{name}"] = pos.round(6).tolist()
            for f, (width, level) in zip(FREQS, evaluate(pos, FREQS, backend), strict=True):
                table.append(
                    [
                        m,
                        d,
                        name,
                        f,
                        round(width, 2),
                        round(level, 2),
                        round(sim.min_pitch(pos) * 1000, 1),
                    ]
                )
        print(m, d, params, flush=True)
    write_csv(
        "layouts.csv",
        ["mics", "diameter_m", "layout", "freq_hz", "width_deg", "sidelobe_db", "min_pitch_mm"],
        table,
    )
    (RESULTS / "positions.json").write_text(json.dumps(positions) + "\n")
    (RESULTS / "spiral_search.json").write_text(json.dumps(chosen, indent=1) + "\n")

    rec = np.array(positions["64_0.3_multi-arm spiral"])
    write_csv(
        "tolerance.csv",
        ["errors_uniform_half_range", "freq_hz", "sidelobe_db_p95", "peak_db_p5"],
        tolerance(rec, backend),
    )
    write_csv("near_field.csv", ["distance_m", "freq_hz", "peak_loss_db"], near_field(rec))
    write_csv("usb_array_16.csv", ["freq_hz", "width_deg", "sidelobe_db"], usb_array(backend))
    np.savetxt(
        RESULTS / "recommended_layout_mm.csv",
        rec * 1000,
        fmt="%.3f",
        delimiter=",",
        header="x_mm,y_mm",
        comments="",
    )


if __name__ == "__main__":
    main()
