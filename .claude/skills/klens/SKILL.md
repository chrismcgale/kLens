---
name: klens
description: Runbook for kLens (CUDA direct sum for MRI F^H d and array beamforming, non-uniform FFT, iterative MRI reconstruction). Use to build, test, benchmark, redraw figures or debug this repo.
---

# kLens runbook

## Run
    cmake -B build && cmake --build build -j4
    ctest --test-dir build --output-on-failure        (20 tests with CUDA, 8 without)
    cmake -B build-cpu -DKLENS_CUDA=OFF          (CPU only)
    python3 tools/measure.py [--threads N] [--note TEXT]   (writes docs/results/)
    python3 tools/figures.py [steer mri diagram steps fft]

Comparison with other libraries (optional programs bench_recon and bench_stream):

    cmake -B build -DKLENS_FINUFFT_PREFIX=<FINUFFT with CUDA> -DKLENS_VKFFT=<patched VkFFT source>
    python -I tools/mri_problem.py <format> ... <name>.problem      (public scans, see its header)
    KLENS_CACHE=<dir> python3 tools/measure_recon.py [--measured NAME ... --out F.csv [--flat]]
    KLENS_CACHE=<dir> python3 tools/measure_stream.py

The README repeats numbers from docs/results. If you measure again, update the README table and text.

## Debug and common errors
- `CUDA_ARCHITECTURES is empty`: `enable_language(CUDA)` must come before the first target.
- All GPU tests fail: no usable GPU. Build with `-DKLENS_CUDA=OFF`.
- MRI frames all look the same: `total.real` is a view; copy it before you scale it.

## Architecture
`src/klens.h` gives the sum and the sign convention. `cpu.cpp` is the timed baseline,
`cpu_reference.cpp` is the test oracle and `kernel.cu` holds the four GPU versions. `bench/fft.h` is
the cuFFT path, used by `bench_fft` and by one test. `apps/klens_run.cpp` is the file interface
that the figure scripts use.

`src/nufft.cu` has the type 1 and type 2 transforms. `spread.cuh` is the shared spreading function.
`normal_op.cu` applies F^H W F as a convolution without the padded grid: two FFTs of length N for each
FFT of length 2N, one axis at a time. `cg.cu` has the two CG solvers. `realtime.cu` keeps two running
sums over a sliding window of samples: the right-hand side and the point spread function.

## Gotchas
- A float running sum stops at 2^24. Sums run in chunks of `kSampleChunk`. Step 1 must set the
  total aside, because it sums in GPU memory.
- One launch has at most 2^30 terms, because the GPU also drives the display.
- `realtime.cu` must keep its running sums in double precision. In single precision the error grew
  from 1e-3 to 8e-3 after 38,400 batches. A test checks this.
- `NormalOp` allocates the work grid after the set-up transform. If it does so before, the peak memory
  of a large scan increases by more than 1 GiB.
- Measure only on a free GPU. `tools/quiet.py` waits for it and repeats a disturbed run.
- VkFFT needs `bench/recon/vkfft-3d-convolution.patch`. Its setting 7 gives a wrong result.
- Human scans stay outside the repository. Publish numbers only, unless the source permits images.
  Ask the owner before you use a scan without a stated consent. Record the licence of each scan.
- Only `cpu.cpp` has `-ffast-math` and `-march=native`. The binary is not portable.

## Changelog and decisions
- 2026-12-29: non-uniform FFT, F^H W F operator, CG and sliding-window reconstruction added, with
  measurements against cuFINUFFT, cuFFT and VkFFT. The 2x target for the sliding window was missed.
- 2026-12-29: project, namespace, header, programs and CMake option renamed to kLens / `klens`.
- C++20, Catch2, launch chunks, five faults corrected with tests.
- Licence: Apache 2.0 (`LICENSE`).
