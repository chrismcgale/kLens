#pragma once
// The methods that bench_recon compares. All compute y = sum_c conj(S_c) A^H W A (S_c x).
#include "nufft.h"
#include <memory>
#include <string>

struct Problem {  // everything in host memory
    klens::Shape n;
    int coils;
    std::vector<float> k0, k1, k2;     // cycles per voxel
    std::vector<float> weights;        // one for each sample
    std::vector<cufftComplex> maps, x;  // maps: coils x voxels
    std::vector<cufftComplex> samples;  // coils x samples, for a full reconstruction
};

struct Settings {
    double tolerance = 1e-3;
    double upsampling = 1.25;
    int spread_method = 0;  // cuFINUFFT gpu_method for type 1
    int batch = 1;          // coils in one transform of a baseline
    // VkFFT: the axes on which it skips zeros, as bits. 7 is the fastest, but VkFFT 1.3.4 then gives
    // a wrong result (the middle axis). 5 is the fastest correct value.
    int zero_pad_axes = 5;
};

class Method {
public:
    virtual ~Method() = default;
    virtual void apply(const cufftComplex* x, const cufftComplex* maps, cufftComplex* y) = 0;
};

// b = sum_c conj(S_c) A^H W d_c, with the type 1 transform of the method.
void adjoint_klens(const Problem& p, const Settings& s, const cufftComplex* maps, cufftComplex* b);
void adjoint_cufinufft(const Problem& p, const Settings& s, const cufftComplex* maps,
                       cufftComplex* b);
// Fills p.samples with W^0 d_c = A S_c x, to about 1e-5.
void simulate_samples(Problem& p);

struct TypePair {
    virtual ~TypePair() = default;
    virtual void type1(const cufftComplex* samples, cufftComplex* image) = 0;
    virtual void type2(const cufftComplex* image, cufftComplex* samples) = 0;
};
std::unique_ptr<TypePair> make_cufinufft_types(const Problem& p, const Settings& s);

std::unique_ptr<Method> make_klens(const Problem& p, const Settings& s);
std::unique_ptr<Method> make_cufinufft_pair(const Problem& p, const Settings& s);
std::unique_ptr<Method> make_padded_cufft(const Problem& p, const Settings& s);
std::unique_ptr<Method> make_padded_vkfft(const Problem& p, const Settings& s);

// Shared by the padded methods.
struct Padded {
    klens::Shape n, l;  // image, and the padded grid
};
Padded padded_shape(klens::Shape n);
// The point spread function on the padded grid, with lag 0 at index 0, made with cuFINUFFT.
void point_spread(const Problem& p, const Settings& s, Padded g, cufftComplex* grid);
void to_grid(const cufftComplex* x, const cufftComplex* maps, Padded g, int coils,
             cufftComplex* grid);
void from_grid(const cufftComplex* grid, const cufftComplex* maps, Padded g, int coils,
               cufftComplex* y);
