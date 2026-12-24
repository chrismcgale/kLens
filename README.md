# One GPU kernel for MRI reconstruction and radar beamforming

Both problems evaluate the same sum at many independent points:

    F(x_n) = sum over m of mu_m exp(+j 2 pi k_m . x_n)

| | MRI (F^H d in *Programming Massively Parallel Processors*) | Beamforming |
|---|---|---|
| k_m | scan position, cycles/m | -p_m / lambda, antenna position in wavelengths |
| x_n | voxel position, m | unit vector towards look direction n |
| mu_m | conj(phi_m) d_m | taper times received sample |

The minus sign follows from two choices: the look direction points from the array to
the source, and signals vary as exp(+j w t). An antenna nearer the source then leads
in phase by 2 pi p . u0 / lambda, and the beamformer must remove that lead.

`src/kernel.cu` holds four versions of the kernel. Each changes one thing, so its
effect can be timed.

    cmake -B build && cmake --build build -j
    ctest --test-dir build --output-on-failure
    build/bench_fhd 64 2048

The CPU baseline is single precision, runs on every core and vectorises sine and
cosine. The tests compare each version with a double-precision sum, then check
that a simulated 16 x 16 array points at its source with the expected gain and
first null.

This is a direct sum, costing N x M terms. On a regular grid an FFT costs far less. The
direct sum suits samples or antennas that do not lie on one.
