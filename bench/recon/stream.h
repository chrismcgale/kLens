#pragma once
// The methods that bench_stream compares. They all use WarmStartCg.
#include "realtime.h"

struct Stream {
    virtual ~Stream() = default;
    virtual void add(const klens::RealTime::Batch& batch) = 0;
    virtual void reconstruct(cufftComplex* image) = 0;
};

struct StreamOptions {  // of cuFINUFFT
    double upsampling = 1.25;
    int spread_method = 0;
};

using StreamSettings = klens::RealTime::Settings;
std::unique_ptr<Stream> make_klens_stream(const StreamSettings& s, const cufftComplex* maps);
// cuFINUFFT types 2 and 1 in each CG step. The plans stay, and each frame sets the new points.
std::unique_ptr<Stream> make_pair_stream(const StreamSettings& s, const cufftComplex* maps,
                                         StreamOptions o);
// cuFINUFFT makes the right-hand side and the kernel of the window. A padded cuFFT applies it.
std::unique_ptr<Stream> make_padded_stream(const StreamSettings& s, const cufftComplex* maps,
                                           StreamOptions o);
