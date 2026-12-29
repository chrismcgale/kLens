// Usage: phasorsum_run cpu|gpu samples.f32 points.f32 result.f32
//
// The files hold raw 32-bit floats in the byte order of this machine.
//   samples: M rows of kx ky kz mu_re mu_im
//   points:  N rows of x y z
//   result:  N rows of re im
#include "phasor_sum.h"
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

std::vector<float> read_rows(const std::string& path, std::size_t columns) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes % (columns * sizeof(float)) != 0)
        throw std::runtime_error(path + ": not a whole number of rows");
    std::vector<float> v(bytes / sizeof(float));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(v.data()), std::streamsize(bytes)))
        throw std::runtime_error(path + ": cannot read");
    return v;
}

}  // namespace

int main(int argc, char** argv) try {
    using namespace phasor_sum;
    if (argc != 5) {
        std::fprintf(stderr, "usage: phasorsum_run cpu|gpu samples.f32 points.f32 result.f32\n");
        return 2;
    }
    const std::string which = argv[1];
    const auto sv = read_rows(argv[2], 5), pv = read_rows(argv[3], 3);
    Samples s;
    for (std::size_t i = 0; i < sv.size(); i += 5) {
        s.kx.push_back(sv[i]);
        s.ky.push_back(sv[i + 1]);
        s.kz.push_back(sv[i + 2]);
        s.mu_re.push_back(sv[i + 3]);
        s.mu_im.push_back(sv[i + 4]);
    }
    Points p;
    for (std::size_t i = 0; i < pv.size(); i += 3) {
        p.x.push_back(pv[i]);
        p.y.push_back(pv[i + 1]);
        p.z.push_back(pv[i + 2]);
    }
    Result r;
    if (which == "cpu") r = sum_cpu(s, p);
#ifdef PHASOR_SUM_HAVE_CUDA
    else if (which == "gpu") r = sum_gpu(s, p);
#endif
    else throw std::runtime_error("'" + which + "' is not available in this build");

    std::ofstream out(argv[4], std::ios::binary);
    for (std::size_t n = 0; n < p.size(); ++n) {
        out.write(reinterpret_cast<const char*>(&r.re[n]), sizeof(float));
        out.write(reinterpret_cast<const char*>(&r.im[n]), sizeof(float));
    }
    out.close();
    if (!out) throw std::runtime_error(std::string(argv[4]) + ": cannot write");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
