"""Times gpuNUFFT (through mri-nufft) on the BART files that bench_recon writes.

usage: gpunufft.py <directory with traj and sens> <oversampling> <kernel width>
One coil, arrays on the card. Prints the median of 5 runs and the error against FINUFFT at 1e-9.
"""

import sys
import time

import cupy as cp
import finufft
import numpy as np
from mrinufft import get_operator

folder, osf, width = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])


def load(name):
    with open(f"{folder}/{name}.hdr") as f:
        dims = [int(v) for v in f.read().split("\n")[1].split()]
    return dims, np.memmap(f"{folder}/{name}.cfl", np.complex64, "r")


dims, _ = load("sens")
shape = tuple(dims[:3])
_, raw = load("traj")
k = (raw.reshape(-1, 3).real / np.array(shape, np.float32)).astype(np.float32)

start = time.perf_counter()
# mri-nufft sets the kernel width of gpuNUFFT to -log10(eps).
op = get_operator("gpunufft")(k, shape, n_coils=1, osf=osf, eps=10.0**-width, use_gpu_direct=True)
print(f"set-up {time.perf_counter() - start:.2f} s")

rng = np.random.default_rng(0)
axes = np.meshgrid(*[np.linspace(-1, 1, n, dtype=np.float32) for n in shape], indexing="ij")
inside = sum(a**2 for a in axes) < 0.6
image = cp.asarray((inside * (1 + 0.3j * axes[0])).astype(np.complex64))


def timed(f, *args):
    times = []
    for _ in range(6):
        t = time.perf_counter()
        out = f(*args)
        cp.cuda.Device().synchronize()
        times.append(1e3 * (time.perf_counter() - t))
    return np.median(times[1:]), cp.asarray(out).ravel()


t2, d = timed(op.op, image)
t1, y = timed(op.adj_op, d)
used = cp.cuda.Device().mem_info
del op
points = [2 * np.pi * k[:, a].astype(np.float64) for a in range(3)]
host = image.get().astype(np.complex128)
exact = cp.asarray(finufft.nufft3d2(*points, host, isign=-1, eps=1e-9, nthreads=4))


def error(a, b):  # up to one scale factor, because the libraries normalise differently
    a = a * (cp.vdot(a, b) / cp.vdot(a, a))
    return float(cp.linalg.norm(a - b) / cp.linalg.norm(b))


print(f"osf {osf} width {width}: type 2 {t2:.1f} ms, type 1 {t1:.1f} ms, "
      f"type 2 error {error(d, exact):.1e}, memory in use {(used[1] - used[0]) / 2**20:.0f} MiB")
