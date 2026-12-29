"""Checks of the simulation. Run: python3 -m pytest docs/acoustic-camera/sim"""

import array_sim as sim
import numpy as np
import pytest


def test_two_microphones_give_the_closed_form():
    d, f = 0.1, 4000.0
    pos = np.array([[-d / 2, 0.0], [d / 2, 0.0]])
    power = sim.psf(pos, [f], "numpy")[0]
    _, _, xy = sim.polar_grid()
    exact = np.cos(np.pi * f / sim.C * d * xy[..., 0]) ** 2
    assert power == pytest.approx(exact, abs=1e-9)


@pytest.mark.skipif(not sim.BINARY.exists(), reason="phasorsum_run is not built")
def test_kernel_agrees_with_numpy():
    pos = sim.multi_spiral(64, 0.3, 7, 25, 1.0)
    freqs = [2000, 12000, 20000]
    backend = "gpu"
    assert np.abs(sim.psf(pos, freqs, backend) - sim.psf(pos, freqs, "numpy")).max() < 1e-4


def test_layouts_fit_the_diameter_and_have_the_count():
    for make in (sim.grid, sim.cross, sim.ring, sim.rings, sim.sunflower, sim.log_spiral):
        for m in (32, 48, 64):
            pos = make(m, 0.3)
            assert pos.shape == (m, 2)
            assert np.linalg.norm(pos, axis=1).max() <= 0.15 + 1e-9
