---
name: klens
description: Runbook for kLens (CUDA direct sum for MRI F^H d and array beamforming). Use to build, test, benchmark, redraw figures or debug this repo.
---

# kLens runbook

## Run
    cmake -B build && cmake --build build -j4
    ctest --test-dir build --output-on-failure        (10 tests with CUDA, 8 without)
    cmake -B build-cpu -DKLENS_CUDA=OFF          (CPU only)
    python3 tools/measure.py [--threads N] [--note TEXT]   (writes docs/results/)
    python3 tools/figures.py [steer mri diagram steps fft]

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

## Gotchas
- A float running sum stops at 2^24. Sums run in chunks of `kSampleChunk`. Step 1 must set the
  total aside, because it sums in GPU memory.
- One launch has at most 2^30 terms, because the GPU also drives the display.
- Only `cpu.cpp` has `-ffast-math` and `-march=native`. The binary is not portable.

## Changelog and decisions
- 2026-12-29: project, namespace, header, programs and CMake option renamed to kLens / `klens`.
- C++20, Catch2, launch chunks, five faults corrected with tests.
- Licence: Apache 2.0 (`LICENSE`).
- No Claude attribution in commits.
