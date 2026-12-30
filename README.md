# kLens

**Fast MRI reconstruction on the GPU, written in CUDA and C++.** kLens makes a 3D image from 40 million
samples of a real head scan in 7.9 s on a laptop GPU. The fastest other library that I measured needs
19.1 s for the same image quality. A second CUDA kernel in kLens makes images from the signals of an
antenna array.

![Reconstructions of a brain slice, a heart slice and a phantom](docs/images/scans.png)

*Measured 2D scans, reconstructed by kLens with 10 steps of the conjugate gradient (CG) method. The coil
maps come from the centre of k-space. (a) and (b): ISMRM Reproducible Research Study Group,
[CG-SENSE challenge data](https://zenodo.org/records/3975887). (c): Schuenke and Kolbitsch,
[2D multi-echo TSE spiral data](https://zenodo.org/records/18749100), first echo. Both sets are
CC BY 4.0. I made the images from the raw data.*

## Iterative MRI reconstruction

An iterative reconstruction applies the operator F^H W F many times, with one map for each receive coil.
This operator is a convolution, so an FFT on a grid of twice the size in each axis computes it. In 3D,
7/8 of that grid is zero at the start, and 7/8 of the result is discarded.

kLens never stores that grid. It replaces each FFT of length 2N with two FFTs of length N, and it
does one axis at a time. One CUDA kernel does the last forward FFT, the product with the convolution
kernel and the first inverse FFT in shared memory.

| Method | One F^H W F [ms] | 30 CG steps [s] | Peak memory [MiB] |
|---|---|---|---|
| kLens | 155 | 7.9 | 4234 |
| VkFFT convolution | 408 | 19.1 | 4582 |
| cuFFT convolution | 737 | 24.1 | 4582 |
| cuFINUFFT, type 2 then type 1 | 1625 | 50.7 | 4264 |

*Head scan with a 3D spiral: 40.3 million samples, 48 coils compressed to 12, 256^3 voxels. RTX 5070
Laptop GPU with 8 GB, single precision. The CG time includes the set-up and starts with the samples in
host memory. Each value is the mean of two runs. Each method has its fastest setting that I found with
an image difference of about 0.3 % from a more accurate cuFINUFFT reconstruction.*

On this scan, kLens needed 2.4 times less time for the full reconstruction and about 2.5 times less for
one F^H W F. If an image difference of about 1 % is permitted, VkFFT needs 16.2 s. VkFFT needed a
[one-line correction](bench/recon/vkfft-3d-convolution.patch) for this convolution. The contrast of the
scan changes with time, and the image is the average.

kLens is not faster for all problems:

- For the small 2D scans in the figure, the full reconstruction took 0.07 to 0.14 s, against 0.04 to
  0.07 s for the fastest baseline. The set-up of kLens is longer.
- cuFINUFFT is faster for a single type 1 transform of many samples.

The head data are from the DeliCS project, Zenodo [7697373](https://zenodo.org/records/7697373) and
[7734431](https://zenodo.org/records/7734431) (BSD 1-Clause). This repository contains no scan data and
no image of the head scan.

### Reconstruction during a scan

kLens can also make images while a scan runs. It keeps a sliding window of samples as two running
sums. New samples are added, and the oldest samples are subtracted. Ten CG steps then start from the
last image.

| Case | Coils | kLens [ms] | Fastest baseline [ms] | Memory, kLens and baseline [MiB] |
|---|---|---|---|---|
| Measured radial phantom, 256 x 256 | 4 | 1.2 | 1.9 (cuFFT convolution) | 46 and 62 |
| Simulated 64^3 | 1 | 3.2 | 4.4 (cuFINUFFT) | 118 and 56 |
| Simulated 128 x 128 x 64 | 1 | 17.1 | 21.6 (cuFINUFFT) | 434 and 122 |
| Simulated 128^3 | 4 | 95 | 121 (cuFINUFFT) | 1180 and 354 |

*Median time from new samples in host memory to the image in host memory, over 300 images (60 for
128^3), on the RTX 5070 Laptop GPU. Each method has its fastest setting with an image error of 10^-2 or
less. The phantom data are from Kolbitsch, [Zenodo 13207352](https://zenodo.org/records/13207352).*

kLens was 1.3 to 1.6 times faster. My target was 2 times, so kLens missed it in each case. In the 3D
cases it also needs 2 to 4 times more memory. The samples came from a file or a simulation, not from a
scanner in operation.

## Direct sum for MRI and beamforming

Both uses need the same sum of complex exponentials:

    F(x_n) = sum over m of mu_m exp(+j 2 pi k_m . x_n)

![Block diagram: the MRI inputs and the array inputs go into the same kernel](docs/images/diagram.svg)

| | MRI (F^H d) | Beamforming |
|---|---|---|
| k_m | scan position [cycles/m] | -p_m / lambda, element position in wavelengths |
| x_n | voxel position [m] | unit vector towards the look direction n |
| mu_m | conj(phi_m) d_m | taper times received sample |

The minus sign has a cause: an element nearer the source leads in phase, and the beamformer must remove
that lead.

![The beam pattern of a 16 x 16 array while the steering direction moves](docs/images/steer.webp)

*Beam pattern of a simulated 16 x 16 array with half-wavelength spacing, from the GPU kernel. (a)
Level over the direction cosines u and v. (b) Cut at the v of the steering direction, without a
taper and with a 30 dB Taylor taper. The model is narrowband and far field, with isotropic
elements and no coupling. The animation speed has no physical meaning.*

![F^H d of a test object improves as radial spokes are added](docs/images/mri.webp)

*(a) Test object made of ellipses. (b) Radial k-space spokes at golden angles, 256 samples each.
(c) F^H d of the samples, weighted by |k|. (d) Relative RMS error against the number of spokes: 0.83
at 4 spokes, 0.14 at 256.*

The MRI data in this example are simulated and have no noise. They come from the exact Fourier
transform of the ellipses, not from the kernel.

### Kernel timing

![Throughput of the CPU baseline and the four GPU kernel versions](docs/images/kernel_steps.svg)

*262,144 points and 2,048 samples (5.4 x 10^8 terms), single precision. Median of 30 runs, and the
line shows the slowest and the fastest run. The GPU times do not include the copies.*

The CPU baseline took 88.6 ms and the last GPU version 2.3 ms. The copies and allocations add about
0.6 ms. The CPU is a Core Ultra 9 285H, and the baseline used only 4 of its threads. The machine had
other work at the same time. A quiet machine or more threads can change the ratio. The raw values are in
[docs/results](docs/results).

### Comparison with an FFT

For a planar array on a regular grid, a 2D FFT with zero padding gives the same pattern.

![Time of the direct sum and of cuFFT against the number of array elements](docs/images/fft.svg)

*Kernel or transform time only, 256 x 256 FFT, median of 30 runs with the slowest and fastest, under
the conditions above. The FFT plan is made before the timing.*

- For all 65,536 directions, use the FFT. At 16,384 elements it took 0.009 ms and the direct sum
  took 5.7 ms.
- For 64 chosen directions, the direct sum was faster up to 64 elements. With the copies included,
  it was faster up to 1,024 elements.

## Sources

The direct sum and its GPU method come from the F^H d case study in *Programming Massively Parallel
Processors* by Kirk and Hwu, and from Stone et al., "Accelerating advanced MRI reconstructions on
GPUs", *J. Parallel Distrib. Comput.*, 2008.

The iterative reconstruction uses the Toeplitz form of the MRI operator (Fessler et al., 2005) and
implicit zero padding (Bowman and Roberts, 2011). BART splits the padded FFT in a similar way to save
memory (Blumenthal, Holme and Uecker, ISMRM 2023). VkFFT also skips zeros and joins the FFT with the
convolution. The non-uniform FFT uses the spreading function of FINUFFT (Barnett, Magland and af
Klinteberg, 2019). My work is the CUDA implementation that joins these parts, and the measurements.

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

The MRI comparison also needs FINUFFT with CUDA, and VkFFT with the correction above. Set
`KLENS_FINUFFT_PREFIX` and `KLENS_VKFFT` in CMake. [tools/mri_problem.py](tools/mri_problem.py)
converts the public scans, and `tools/measure_recon.py` and `tools/measure_stream.py` measure.

## Planned hardware

I plan two devices that use kLens. Nothing is built yet.

### Tabletop MRI

A small MRI of my own design that images fruit, with the reconstruction on the GPU. There is a design
study, but the cost of the magnet can stop this device. The reconstruction runs on public scan data.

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

The tests compare the direct sum with a double-precision sum, to 10^-4 of the largest value. They
compare the non-uniform FFT and F^H W F with direct sums in double precision. One test runs a long
simulated scan and checks that the running sums do not drift.

- The values are single precision. A phase of 10^4 cycles has an error of about 10^-3 cycles.
- NaN and infinity are not checked.
- The reconstruction does not correct for field inhomogeneity.
- The direct-sum interface copies all data on each call.
- The code is tested on one GPU only.

## Licence

Copyright 2026 Chris McGale.

kLens is available under the [Apache License, Version 2.0](LICENSE).
