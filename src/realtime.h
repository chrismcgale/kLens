#pragma once
// Reconstruction while the scan runs: a sliding window of readouts, and one image after each batch.
#include "nufft.h"

namespace klens {

class RealTime {
public:
    struct Settings {
        Shape n;                  // image; n[0] = 1 for one slice
        int coils = 1;
        int batch = 0;            // samples in one batch, for each coil
        int window = 0;           // batches that make one image
        int iterations = 10;      // CG steps for one image, from the last image
        float lambda = 0;         // Tikhonov term
        double tolerance = 1e-3;  // of the transforms, 1e-4 or more
    };
    // Host memory, in the units of nufft.h. `samples` has coils x batch values.
    struct Batch {
        const float *k0, *k1, *k2, *weights;
        const cufftComplex* samples;
    };

    // `maps`: coils x voxels values in host memory, or null for one coil with S = 1.
    RealTime(const Settings& s, const cufftComplex* maps);
    ~RealTime();
    // The new batch goes into the window, and the oldest one leaves it if the window is full.
    void add(const Batch& batch);
    // Writes the image of the present window to host memory.
    void reconstruct(cufftComplex* image);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace klens
