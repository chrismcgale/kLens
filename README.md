# kLens

**Image reconstruction on the GPU, written in CUDA and C++.** One CUDA kernel makes images from two
kinds of wave data: MRI scan samples and the signals of an antenna array. On an RTX 5070 Laptop GPU
it computes 5.4 x 10^8 complex terms in 2.3 ms. A CPU version gives the reference result.

![The beam pattern of a 16 x 16 array while the steering direction moves](docs/images/steer.webp)

*Beam pattern of a simulated 16 x 16 array with half-wavelength spacing, from the GPU kernel. (a)
Level over the direction cosines u and v. (b) Cut at the v of the steering direction, without a
taper and with a 30 dB Taylor taper. The model is narrowband and far field, with isotropic
elements and no coupling. The animation speed has no physical meaning.*

## MRI and beamforming terms

Both uses need the same sum of complex exponentials:

    F(x_n) = sum over m of mu_m exp(+j 2 pi k_m . x_n)

![Block diagram: the MRI inputs and the array inputs go into the same kernel](docs/images/diagram.svg)

| | MRI (F^H d) | Beamforming |
|---|---|---|
| k_m | scan position [cycles/m] | -p_m / lambda, element position in wavelengths |
| x_n | voxel position [m] | unit vector towards the look direction n |
| mu_m | conj(phi_m) d_m | taper times received sample |

The minus sign follows from two conventions. The look direction points from the array to the
source, and signals vary as exp(+j w t). An element nearer the source then leads in phase by
2 pi p . u0 / lambda, and the beamformer must remove that lead.

## Sources

The MRI problem and the GPU method come from the F^H d case study in *Programming Massively
Parallel Processors* by Kirk and Hwu. The same work appears in Stone et al., "Accelerating advanced
MRI reconstructions on GPUs", *J. Parallel Distrib. Comput.*, 2008. The direct-sum beamformer is
also a standard method. No algorithm here is new. This repository contains:

- One kernel for both uses, with tests of the sign convention.
- Four versions of the kernel, each measured.
- A measured comparison with an FFT, for the case in which both apply.

## MRI example

![F^H d of a test object improves as radial spokes are added](docs/images/mri.webp)

*(a) Test object made of ellipses. (b) Radial k-space spokes at golden angles, 256 samples each.
(c) F^H d of the samples, weighted by |k|. (d) Relative RMS error against the number of spokes: 0.83
at 4 spokes, 0.14 at 256.*

The data are simulated and have no noise. They come from the exact Fourier transform of the
ellipses, not from the kernel. One scale factor per image is fitted to the object. A weighted
F^H d is not an iterative reconstruction, and it does not correct for field inhomogeneity.

## Kernel timing

![Throughput of the CPU baseline and the four GPU kernel versions](docs/images/kernel_steps.svg)

*262,144 points and 2,048 samples (5.4 x 10^8 terms), single precision. Median of 30 runs, and the
line shows the slowest and the fastest run. The GPU times do not include the copies.*

RTX 5070 Laptop GPU and Core Ultra 9 285H. The machine had other work at the same time, and the
CPU baseline used only 4 of its threads. A quiet machine or more threads can change the ratio. The
raw values are in [docs/results](docs/results).

| Version | Change from the version before | Kernel [ms] |
|---|---|---|
| CPU | vectorised loop, 4 threads | 88.6 |
| GPU 1 | the plain loop, with sums in GPU memory | 7.5 |
| GPU 2 | point and sums in registers | 5.4 |
| GPU 3 | phase in cycles, one `sincospif` call | 3.8 |
| GPU 4 | phase reduced to one cycle, then hardware sine and cosine | 2.3 |

The copies and allocations add about 0.6 ms to each GPU time.

## Comparison with an FFT

For a planar array on a regular grid, a 2D FFT with zero padding gives the same pattern on a regular
grid of directions. A test compares the two. The chart shows the time of each as the array grows,
with a 256 x 256 FFT.

![Time of the direct sum and of cuFFT against the number of array elements](docs/images/fft.svg)

*Kernel or transform time only, median of 30 runs with the slowest and fastest, under the
conditions above. The FFT plan is made before the timing.*

- For all 65,536 directions, use the FFT. At 16,384 elements it took 0.009 ms and the direct sum
  took 5.7 ms. Below 64 elements both take about 0.01 ms, which is mostly launch overhead.
- For 64 chosen directions, the direct sum was faster up to 64 elements. With the copies included,
  it was faster up to 1,024 elements, because the FFT copies the whole grid.
- If the elements or the directions are not on a grid, the 2D FFT does not apply. For large
  problems of that type, a non-uniform FFT such as FINUFFT or cuFINUFFT costs much less than a
  direct sum. This project does not measure one.

## Build and run

You need CMake 3.25, a C++20 compiler with OpenMP and Catch2 3. The GPU kernels need the CUDA
toolkit and an NVIDIA GPU. Without a CUDA compiler, CMake builds the CPU version only.

    cmake -B build && cmake --build build -j
    ctest --test-dir build --output-on-failure
    build/bench_sum 64 2048
    build/klens_run gpu samples.f32 points.f32 result.f32

[apps/klens_run.cpp](apps/klens_run.cpp) gives the file format. To measure again and draw
the figures, use Python 3.11 with the packages in `pyproject.toml`:

    python3 tools/measure.py
    python3 tools/figures.py

## Planned hardware

I plan two devices that use this kernel or its sum. Nothing is built yet.

### Tabletop MRI

A small MRI of my own design that images fruit, with the reconstruction on the GPU. The first step is
the reconstruction of public raw MRI data, with a comparison against established libraries. The
hardware design has not started.

### Acoustic camera

A camera that shows where a sound comes from. I will first write the software with a bought
16-microphone array, then design a 64-microphone board that an FPGA reads.

![Seven layouts of 64 microphones in a 0.3 m circle](docs/acoustic-camera/figures/layouts.png)

*Simulation only: the microphone layouts that I compared.*

![Point spread function of three layouts at three frequencies](docs/acoustic-camera/figures/psf.png)

*Simulation only: the image of one point source for three layouts.*

The best layout so far is a spiral with 7 arms and 64 microphones, 0.3 m across. In the simulation
its beam is about 19 degrees wide at 4 kHz and 7 degrees at 12 kHz, and the side lobes are -12.4 dB
or lower. The [design study](docs/acoustic-camera/README.md) gives the method and the limits.

## Tests and limits

The tests compare the CPU baseline and each GPU version with a double-precision sum, to 10^-4 of
the largest value. They also check the peak and first null of a beam, and agreement with cuFFT.

- The values are single precision. A phase of 10^4 cycles has an error of about 10^-3 cycles.
- NaN and infinity are not checked.
- The GPU interface copies all data on each call. It does not keep data on the card between calls.
- The code splits large problems into launches of at most 2^30 terms. It is tested on one GPU only.

## Licence

Copyright 2026 Chris McGale.

kLens is available under the [Apache License, Version 2.0](LICENSE).
