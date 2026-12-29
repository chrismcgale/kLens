"""Point spread function (PSF) of planar microphone layouts.

Model: narrowband, far field, identical isotropic microphones in the plane z = 0, no board
diffraction. The beam power for a source at u0, steered to u, depends only on du = u - u0:

    P(du) = |(1/M) sum_m exp(-j 2 pi (f / c) p_m . du)|^2

This is the phasorSum sum with k_m = -p_m [m] and x_n = du_n f / c [1/m], so one kernel call
holds all frequencies of one layout. du is sampled on a polar grid of radius 1 + sin(FOV),
which covers each source and each look direction within the field of view.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "build" / "phasorsum_run"

C = 343.0  # speed of sound at 20 degC [m/s]
FOV_HALF_DEG = 35.0  # assumed half angle of the camera
DU_MAX = 1.0 + np.sin(np.radians(FOV_HALF_DEG))
N_R, N_PHI = 320, 360
GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
KEEP_OUT = 0.025  # radius that the camera needs [m]
MIN_PITCH = 0.008  # smallest distance between microphones [m]


def polar_grid(n_r: int = N_R, n_phi: int = N_PHI, du_max: float = DU_MAX):
    r = np.linspace(0.0, du_max, n_r)
    phi = np.arange(n_phi) * 2.0 * np.pi / n_phi
    xy = r[:, None, None] * np.stack([np.cos(phi), np.sin(phi)], axis=-1)[None, :, :]
    return r, phi, xy  # xy: (n_r, n_phi, 2)


def phasor_sum(k: np.ndarray, mu: np.ndarray, x: np.ndarray, backend: str) -> np.ndarray:
    """F(x_n) = sum_m mu_m exp(j 2 pi k_m . x_n). k: (M, 3), mu: (M,), x: (N, 3)."""
    if backend == "numpy":
        out = np.empty(len(x), np.complex128)
        for start in range(0, len(x), 100_000):
            part = x[start : start + 100_000]
            out[start : start + 100_000] = np.exp(2j * np.pi * (part @ k.T)) @ mu
        return out
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / name for name in ("samples.f32", "points.f32", "result.f32")]
        np.column_stack([k, mu.real, mu.imag]).astype(np.float32).tofile(files[0])
        x.astype(np.float32).tofile(files[1])
        subprocess.run([str(BINARY), backend, *map(str, files)], check=True)
        raw = np.fromfile(files[2], np.float32).reshape(-1, 2)
    return raw[:, 0] + 1j * raw[:, 1]


def psf(pos: np.ndarray, freqs, backend: str, n_r: int = N_R, n_phi: int = N_PHI) -> np.ndarray:
    """Power, shape (len(freqs), n_r, n_phi), 1 at du = 0. pos: (M, 2) in metres."""
    _, _, xy = polar_grid(n_r, n_phi)
    flat = xy.reshape(-1, 2)
    x = np.concatenate([np.column_stack([flat * f / C, np.zeros(len(flat))]) for f in freqs])
    k = np.column_stack([-pos, np.zeros(len(pos))])
    total = phasor_sum(k, np.ones(len(pos), np.complex128), x, backend)
    return (np.abs(total) / len(pos)).reshape(len(freqs), n_r, n_phi) ** 2


def metrics(power: np.ndarray, du_max: float = DU_MAX):
    """(-3 dB beam width at broadside [deg], highest level outside the main lobe [dB]).

    The main lobe of each azimuth ends at the first local minimum below -3 dB. Grating lobes
    count as side lobes. The level is nan if the main lobe fills the whole disk.
    """
    n_r = power.shape[0]
    r = np.linspace(0.0, du_max, n_r)
    below = power < 0.5
    half = np.where(below.any(axis=0), r[np.argmax(below, axis=0)], np.inf)
    rising = (np.diff(power, axis=0) > 0) & below[:-1]
    end = np.where(rising.any(axis=0), np.argmax(rising, axis=0), n_r)
    outside = np.arange(n_r)[:, None] > end[None, :]
    width = np.mean(2.0 * np.degrees(np.arcsin(np.minimum(half, 1.0))))
    level = 10.0 * np.log10(power[outside].max() + 1e-12) if outside.any() else np.nan
    return float(width), float(level)


# Layouts. Each returns (M, 2) positions in metres inside a circle of diameter d.


def grid(m: int, d: float) -> np.ndarray:
    nx = int(np.ceil(np.sqrt(m)))
    ny = int(np.ceil(m / nx))
    pitch = d / np.hypot(nx - 1, ny - 1)
    x, y = np.meshgrid(
        (np.arange(nx) - (nx - 1) / 2) * pitch, (np.arange(ny) - (ny - 1) / 2) * pitch
    )
    return np.column_stack([x.ravel(), y.ravel()])[:m]


def cross(m: int, d: float) -> np.ndarray:
    half = m // 4
    r = np.linspace(KEEP_OUT, d / 2, half)
    z = np.zeros(half)
    return np.concatenate([np.column_stack(a) for a in ((r, z), (-r, z), (z, r), (z, -r))])


def polar(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def ring(m: int, d: float) -> np.ndarray:
    return polar(np.full(m, d / 2), np.arange(m) * 2 * np.pi / m)


def rings(m: int, d: float) -> np.ndarray:
    counts = np.round(m * np.array([1, 2, 3]) / 6).astype(int)
    counts[-1] = m - counts[:-1].sum()
    parts = []
    for i, (n, radius) in enumerate(zip(counts, (d / 6, d / 3, d / 2), strict=True)):
        parts.append(polar(np.full(n, radius), np.arange(n) * 2 * np.pi / n + 0.4 * i))
    return np.concatenate(parts)


def sunflower(m: int, d: float) -> np.ndarray:
    i = np.arange(m)
    r = np.sqrt(KEEP_OUT**2 + ((d / 2) ** 2 - KEEP_OUT**2) * i / (m - 1))
    return polar(r, i * GOLDEN_ANGLE)


def log_spiral(m: int, d: float, turns: float = 3.0) -> np.ndarray:
    s = np.linspace(0, 1, m)
    return polar(KEEP_OUT * (d / 2 / KEEP_OUT) ** s, 2 * np.pi * turns * s)


def multi_spiral(m: int, d: float, arms: int, angle_deg: float, power: float = 0.5) -> np.ndarray:
    """Multi-arm logarithmic spiral. `angle_deg` is the angle between the radius and the arm.

    Radii go from KEEP_OUT to d/2 as s^power; power = 0.5 gives equal area per microphone
    (the Underbrink rule). Arms have the same count of microphones, or one more.
    """
    parts = []
    for a in range(arms):
        n = m // arms + (a < m % arms)
        s = (np.arange(n) + 0.5) / n
        s = (s - s[0]) / (s[-1] - s[0])
        r = (KEEP_OUT ** (1 / power) * (1 - s) + (d / 2) ** (1 / power) * s) ** power
        t = np.log(r / KEEP_OUT) * np.tan(np.radians(angle_deg)) + 2 * np.pi * a / arms
        parts.append(polar(r, t))
    return np.concatenate(parts)


def min_pitch(pos: np.ndarray) -> float:
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return float(dist[np.triu_indices(len(pos), 1)].min())
