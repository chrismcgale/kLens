"""Writes measured MRI samples as a problem file for bench_recon.

usage: python -I tools/mri_problem.py npy <ksp> <coord> <dcf> <n0> <n1> <n2> <out.problem>
       python -I tools/mri_problem.py ismrmrd <file> <n1> <n2> <k per cycle per voxel> <out.problem>
       python -I tools/mri_problem.py cgsense <file> <n> <out.problem>
       python -I tools/mri_problem.py delics <raw_mrf.npy> <traj_grp48_inacc1.mat> <out.problem>

npy: ksp is coils x spokes x samples, coord is spokes x samples x 3 in cycles per field of view with
axis 0 first, and dcf is spokes x samples.
cgsense: the 2D files of the ISMRM CG-SENSE challenge (zenodo.org/records/3975887), with rawdata as
1 x samples x readouts x coils and trajectory as 3 x samples x readouts in cycles per field of view.
delics: a healthy volunteer of the DeliCS data (zenodo.org/records/7697373, trajectory in 7734431).
The contrast changes during this scan, and the image is an average over it. An SVD reduces the 48
coils to 12.
ismrmrd: one 2D slice with the trajectory in the file, first contrast only. The density
compensation of both 2D formats is the iteration of Pipe and Menon (1999).

The coil maps come from the centre of k-space: a smooth image of each coil, divided by the root of
the sum of squares over the coils. The test image x is the density-compensated adjoint.
"""

import sys

import finufft
import numpy as np

CENTRE = 12  # cycles per field of view: the band of the coil maps


def radians(k):
    return [2 * np.pi * a.astype(np.float32) for a in k]


def adjoint(k, strengths, shape, tolerance=1e-4):
    flat = [a for a, n in zip(k, shape, strict=True) if n > 1]
    size = tuple(n for n in shape if n > 1)
    transform = finufft.nufft3d1 if len(size) == 3 else finufft.nufft2d1
    strengths = np.ascontiguousarray(strengths, np.complex64)
    return transform(*radians(flat), strengths, size, eps=tolerance, isign=1).reshape(shape)


def pipe_menon(k, shape, iterations=30):
    flat = radians([a for a, n in zip(k, shape, strict=True) if n > 1])
    wide = tuple(2 * n for n in shape if n > 1)
    w = np.ones(k[0].size, np.complex64)
    for _ in range(iterations):
        image = finufft.nufft2d1(*flat, w, wide, eps=1e-4, isign=1)
        # The triangle keeps the lags below n, so that the density is smooth.
        for axis, n in enumerate(wide):
            taper = 1 - np.abs(np.arange(n) - n // 2) / (n / 2)
            image *= np.expand_dims(taper.astype(np.float32), 1 - axis)
        w = w / np.maximum(np.abs(finufft.nufft2d2(*flat, image, eps=1e-4, isign=-1)), 1e-12)
        w = w.astype(np.complex64)
    return np.abs(w)


def write_problem(out, shape, k, weights, samples):
    inside = np.all([np.abs(a) <= 0.5 for a in k], axis=0)
    print("largest |k| in cycles per voxel", max(np.abs(a).max() for a in k))
    print("samples kept", inside.sum(), "of", inside.size, "coils", len(samples))
    k = [np.ascontiguousarray(a[inside], np.float32) for a in k]
    weights = pipe_menon(k, shape) if weights is None else weights[inside].astype(np.float32)
    weights /= weights.max()
    samples = [s[inside].astype(np.complex64) for s in samples]
    scale = 1 / np.sqrt(np.mean([np.vdot(s, s).real / s.size for s in samples]))
    samples = [s * np.float32(scale) for s in samples]

    radius = np.sqrt(sum((a * n) ** 2 for a, n in zip(k, shape, strict=True)))
    low = np.flatnonzero(radius < CENTRE)
    window = np.cos(np.pi / 2 * radius[low] / CENTRE) ** 2 * weights[low]
    maps = np.stack([adjoint([a[low] for a in k], s[low] * window, shape) for s in samples])
    rss = np.sqrt((np.abs(maps) ** 2).sum(0))
    maps /= rss + 1e-3 * rss.max()
    x = np.zeros(shape, np.complex64)
    for s, m in zip(samples, maps, strict=True):
        x += np.conj(m) * adjoint(k, s * weights, shape)
    x /= np.abs(x).max()
    with open(out, "wb") as f:
        np.array([*shape, len(samples), k[0].size], np.int64).tofile(f)
        for a in (*k, weights, maps.astype(np.complex64), x, *samples):
            a.tofile(f)


def from_npy(ksp, coord, dcf, n0, n1, n2, out):
    ksp, coord, dcf = (np.load(p, mmap_mode="r", allow_pickle=False) for p in (ksp, coord, dcf))
    print("ksp", ksp.shape, ksp.dtype, "coord", coord.shape, "dcf", dcf.shape)
    shape = (int(n0), int(n1), int(n2))
    coord = np.asarray(coord).reshape(-1, 3)
    print("coord range", coord.min(0), coord.max(0))
    k = [coord[:, a] / shape[a] for a in range(3)]
    write_problem(out, shape, k, np.array(dcf).reshape(-1), [c.reshape(-1) for c in ksp])


def from_cgsense(path, n, out):
    import h5py

    with h5py.File(path, "r") as f:
        data, k = f["rawdata"][0], f["trajectory"][:]
    print("rawdata", data.shape, "trajectory", k.shape)
    k = [a.T.reshape(-1) / int(n) for a in k]  # one readout after the other
    samples = [data[..., c].T.reshape(-1) for c in range(data.shape[-1])]
    write_problem(out, (1, int(n), int(n)), [np.zeros_like(k[0]), k[1], k[0]], None, samples)


def from_delics(raw, trajectory, out, coils=12, skip=10):
    """raw: samples x 48 coils x spirals. The spirals are 48 repeats of 500 excitations."""
    import scipy.io

    raw = np.load(raw, mmap_mode="r", allow_pickle=False)
    mat = scipy.io.loadmat(trajectory, variable_names=["k_3d", "DCF"])
    k, weights = mat["k_3d"][skip:], mat["DCF"][skip:]  # the published code also skips 10 samples
    count = k.shape[0]
    part = np.concatenate([raw[skip + i][:, ::16] for i in range(0, count, 40)], axis=1)
    _, vectors = np.linalg.eigh(part @ part.conj().T)
    compress = vectors[:, ::-1][:, :coils].conj().T.astype(np.complex64)
    samples = np.empty((coils, count, raw.shape[2]), np.complex64)
    for i in range(count):
        samples[:, i] = compress @ raw[skip + i]
    k = [k[:, axis].reshape(-1) for axis in range(3)]
    write_problem(out, (256, 256, 256), k, weights.reshape(-1), list(samples.reshape(coils, -1)))


def from_ismrmrd(path, n1, n2, unit, out):
    import h5py

    with h5py.File(path, "r") as f:
        rows = f["dataset"]["data"][:]
    head = rows["head"]
    use = (head["trajectory_dimensions"] >= 2) & (head["idx"]["contrast"] == 0)
    # Flag bits 19 to 28 mark noise, navigator and calibration readouts.
    use &= (head["flags"].astype(np.uint64) >> np.uint64(18)) & np.uint64(1023) == 0
    k, samples = [], []
    for row in rows[use]:
        h = row["head"]
        count = int(h["number_of_samples"])
        k.append(row["traj"].reshape(count, int(h["trajectory_dimensions"]))[:, :2])
        data = row["data"].reshape(int(h["active_channels"]), count, 2)
        samples.append(data[..., 0] + 1j * data[..., 1])
    print("readouts", len(k), "of", len(rows))
    k = np.concatenate(k) / float(unit)
    write_problem(
        out,
        (1, int(n1), int(n2)),
        [np.zeros(len(k)), k[:, 1], k[:, 0]],
        None,
        list(np.concatenate(samples, axis=1)),
    )


if __name__ == "__main__":
    formats = {
        "npy": from_npy,
        "cgsense": from_cgsense,
        "delics": from_delics,
        "ismrmrd": from_ismrmrd,
    }
    formats[sys.argv[1]](*sys.argv[2:])
