// FPGA LD on the dataset of quickLD's own test (quickLD/test_run): the
// COVID-19 VCF, the same retained loci (quickLD's site filters), and the same
// report (pairs with r² >= 0.6 as POS2 POS1 ID2 ID1 freq[2] freq[1] LD), so
// the FPGA output can be compared with qLD-compute -blis / -gpu on the same
// input.  Counts and r² are also checked against the CPU reference.
//
//   test_fpga_covid <kernel.xclbin> [vcf] [report] [timed-runs] [kernel-name] [device-index]
//
// The whole dataset is used, never a prefix: LD_MAX_K and LD_MAX_LOCI in
// hls/ld_config.hpp must cover it (their defaults do; the program prints the
// values needed otherwise).  Built with -DLD_NATIVE_KERNEL, it calls hls/ld_top.cpp
// directly instead of OpenCL (C simulation of the same test; the first
// argument is then ignored).
#include "ld.hpp"
#include "vcf_loader.hpp"
#include "../hls/ld_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LD_NATIVE_KERNEL
extern "C" void ld_top(const uint64_t *, uint32_t *, int, int);
#else
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#endif

namespace {

constexpr double kR2Limit = 0.6;  // r2_lim in quickLD/test_run

using clock_type = std::chrono::steady_clock;
double ms_since(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

#ifdef LD_NATIVE_KERNEL
class kernel_runner {
public:
    kernel_runner(const std::string &, const std::string &, unsigned,
                  const std::vector<uint64_t> &input, std::size_t outputs)
        : input_(input), counts_(outputs) {}
    void run(int loci, int samples) { ld_top(input_.data(), counts_.data(), loci, samples); }
    const std::vector<uint32_t> &read() { return counts_; }

private:
    const std::vector<uint64_t> &input_;
    std::vector<uint32_t> counts_;
};
#else
void check(cl_int status, const char *what) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(what) + ": OpenCL error " + std::to_string(status));
}

// Same platform, device and buffer handling as test_fpga_inline.cpp.
class kernel_runner {
public:
    kernel_runner(const std::string &xclbin, const std::string &kernel_name, unsigned device_index,
                  const std::vector<uint64_t> &input, std::size_t outputs)
        : counts_(outputs) {
        cl_uint n = 0;
        check(clGetPlatformIDs(0, nullptr, &n), "clGetPlatformIDs");
        std::vector<cl_platform_id> platforms(n);
        check(clGetPlatformIDs(n, platforms.data(), nullptr), "clGetPlatformIDs");
        std::vector<cl_device_id> devices;
        for (auto platform : platforms) {
            char name[256] = {};
            check(clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(name), name, nullptr),
                  "clGetPlatformInfo");
            if (std::string(name) != "Xilinx") continue;
            cl_uint count = 0;
            if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ACCELERATOR, 0, nullptr, &count) == CL_SUCCESS) {
                devices.resize(count);
                check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ACCELERATOR, count, devices.data(), nullptr),
                      "clGetDeviceIDs");
                break;
            }
        }
        if (device_index >= devices.size()) throw std::runtime_error("Xilinx accelerator device not found");
        const auto device = devices[device_index];

        std::ifstream file(xclbin, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open xclbin: " + xclbin);
        std::vector<unsigned char> binary((std::istreambuf_iterator<char>(file)), {});
        if (binary.empty()) throw std::runtime_error("empty xclbin");

        cl_int status = 0, binary_status = 0;
        context_ = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        check(status, "clCreateContext");
        queue_ = clCreateCommandQueue(context_, device, CL_QUEUE_PROFILING_ENABLE, &status);
        check(status, "clCreateCommandQueue");
        const unsigned char *data = binary.data();
        const size_t size = binary.size();
        program_ = clCreateProgramWithBinary(context_, 1, &device, &size, &data, &binary_status, &status);
        check(status, "clCreateProgramWithBinary");
        check(binary_status, "xclbin");
        check(clBuildProgram(program_, 1, &device, nullptr, nullptr, nullptr), "clBuildProgram");
        kernel_ = clCreateKernel(program_, kernel_name.c_str(), &status);
        check(status, "clCreateKernel");
        in_ = clCreateBuffer(context_, CL_MEM_READ_ONLY, input.size() * sizeof(uint64_t), nullptr, &status);
        check(status, "clCreateBuffer (input)");
        out_ = clCreateBuffer(context_, CL_MEM_WRITE_ONLY, counts_.size() * sizeof(uint32_t), nullptr, &status);
        check(status, "clCreateBuffer (counts; large outputs need enough CMA memory on the board)");
        check(clSetKernelArg(kernel_, 0, sizeof(in_), &in_), "clSetKernelArg");
        check(clSetKernelArg(kernel_, 1, sizeof(out_), &out_), "clSetKernelArg");
        check(clEnqueueWriteBuffer(queue_, in_, CL_TRUE, 0, input.size() * sizeof(uint64_t),
                                   input.data(), 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }

    ~kernel_runner() {
        clReleaseMemObject(out_); clReleaseMemObject(in_); clReleaseKernel(kernel_);
        clReleaseProgram(program_); clReleaseCommandQueue(queue_); clReleaseContext(context_);
    }
    kernel_runner(const kernel_runner &) = delete;
    kernel_runner &operator=(const kernel_runner &) = delete;

    void run(int loci, int samples) {
        check(clSetKernelArg(kernel_, 2, sizeof(loci), &loci), "clSetKernelArg");
        check(clSetKernelArg(kernel_, 3, sizeof(samples), &samples), "clSetKernelArg");
        check(clEnqueueTask(queue_, kernel_, 0, nullptr, nullptr), "clEnqueueTask");
        check(clFinish(queue_), "clFinish");
    }

    const std::vector<uint32_t> &read() {
        check(clEnqueueReadBuffer(queue_, out_, CL_TRUE, 0, counts_.size() * sizeof(uint32_t),
                                  counts_.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer");
        return counts_;
    }

private:
    std::vector<uint32_t> counts_;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem in_ = nullptr, out_ = nullptr;
};
#endif

} // namespace

int main(int argc, char **argv) {
    if (argc < 2 || argc > 7) {
        std::cerr << "Usage: test_fpga_covid <kernel.xclbin> [vcf] [report] [timed-runs] "
                     "[kernel-name] [device-index]\n";
        return 2;
    }
    try {
        const std::string xclbin = argv[1];
        const std::string vcf = argc > 2 ? argv[2] : "quickLD/test_dataset/vcf/test_covid.vcf.gz";
        const std::string report_path = argc > 3 ? argv[3] : "fpga_covid_report.txt";
        const int timed_runs = argc > 4 ? std::atoi(argv[4]) : 1;
        const std::string kernel_name = argc > 5 ? argv[5] : "ld_top";
        const unsigned device_index = argc > 6 ? static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10)) : 0;
        if (timed_runs < 1) throw std::runtime_error("timed-runs must be at least 1");

        // Every record and every sample; quickLD's site filters.
        constexpr auto all = std::numeric_limits<std::size_t>::max();
        const auto input = load_haploid_vcf(vcf, all, all, true);
        const int loci = static_cast<int>(input.loci);
        const int samples = static_cast<int>(input.samples);
        std::cout << "Loaded " << loci << " loci x " << samples << " haplotypes from " << vcf
                  << " (quickLD site filters)\n" << std::flush;
        if (loci > ld_cfg::MAX_LOCI || samples > ld_cfg::MAX_K) {
            const int k_needed = (samples + 63) / 64 * 64;
            throw std::runtime_error(
                "dataset exceeds the compiled kernel limits (LD_MAX_LOCI=" + std::to_string(ld_cfg::MAX_LOCI) +
                ", LD_MAX_K=" + std::to_string(ld_cfg::MAX_K) + "); set LD_MAX_LOCI >= " +
                std::to_string(loci) + " and LD_MAX_K >= " + std::to_string(k_needed) +
                " in hls/ld_config.hpp, then rebuild the HLS kernel and this host");
        }

        // Fixed-stride kernel input, exactly as test_fpga.cpp packs it.
        const std::size_t stride = packed_stride(input.samples);
        std::vector<uint64_t> packed(input.loci * ld_cfg::WORDS, 0);
        for (std::size_t locus = 0; locus < input.loci; ++locus)
            for (std::size_t word = 0; word < stride; ++word)
                packed[locus * ld_cfg::WORDS + word] = input.packed[locus * stride + word];

        kernel_runner kernel(xclbin, kernel_name, device_index, packed, input.loci * input.loci);
        double total_ms = 0, fastest = std::numeric_limits<double>::infinity(), slowest = 0;
        for (int run = 0; run < timed_runs; ++run) {
            const auto start = clock_type::now();
            kernel.run(loci, samples);
            const double ms = ms_since(start);
            total_ms += ms; fastest = std::min(fastest, ms); slowest = std::max(slowest, ms);
            std::cout << "run " << run + 1 << "/" << timed_runs << ": " << std::fixed
                      << std::setprecision(3) << ms << " ms\n" << std::flush;
        }
        const auto &counts = kernel.read();

        // CPU reference: every count and every r² must match.
        const auto ref_start = clock_type::now();
        const auto expected = gemm(input.packed, input.packed, input.loci, input.loci, input.samples);
        const double ref_ms = ms_since(ref_start);
        long long failures = 0;
        for (int i = 0; i < loci; ++i)
            for (int j = 0; j < loci; ++j) {
                const std::size_t at = std::size_t(i) * loci + j;
                if (counts[at] != expected[at]) {
                    if (failures < 20)
                        std::cerr << "MISMATCH (" << i << ',' << j << ") ref=" << expected[at]
                                  << " fpga=" << counts[at] << '\n';
                    ++failures;
                    continue;
                }
                const double r0 = r_squared(expected[at], expected[std::size_t(i) * loci + i],
                                            expected[std::size_t(j) * loci + j], samples);
                const double r1 = r_squared(counts[at], counts[std::size_t(i) * loci + i],
                                            counts[std::size_t(j) * loci + j], samples);
                if (!((std::isnan(r0) && std::isnan(r1)) || std::abs(r0 - r1) < 1e-12)) ++failures;
            }

        // quickLD's report: every pair i < j with r² >= 0.6, in its column order.
        std::ofstream report(report_path);
        if (!report) throw std::runtime_error("cannot write " + report_path);
        report << "POS2\tPOS1\tID2\tID1\tfreq[2]\tfreq[1]\tLD\n" << std::fixed << std::setprecision(9);
        long long reported = 0;
        for (int i = 0; i < loci; ++i) {
            const uint64_t ci = counts[std::size_t(i) * loci + i];
            for (int j = i + 1; j < loci; ++j) {
                const uint64_t cj = counts[std::size_t(j) * loci + j];
                const double r2 = r_squared(counts[std::size_t(i) * loci + j], ci, cj, samples);
                if (std::isnan(r2) || r2 < kR2Limit) continue;
                report << input.positions[i] << '\t' << input.positions[j] << '\t'
                       << input.ids[i] << '\t' << input.ids[j] << '\t'
                       << double(ci) / samples << '\t' << double(cj) / samples << '\t' << r2 << '\n';
                ++reported;
            }
        }

        const long long tiles = static_cast<long long>((loci + ld_cfg::MR - 1) / ld_cfg::MR) *
                                ((loci + ld_cfg::NR - 1) / ld_cfg::NR);
        std::cout << (failures ? "FAIL" : "PASS") << " mode=popcount dataset=" << vcf
#ifdef LD_NATIVE_KERNEL
                  << " device=native"
#else
                  << " device=OpenCL"
#endif
                  << " MR=" << ld_cfg::MR << " NR=" << ld_cfg::NR << " MAX_K=" << ld_cfg::MAX_K
                  << " POP_WIDTH=" << ld_cfg::POP_WIDTH << " loci=" << loci << " haplotypes=" << samples
                  << " tiles=" << tiles << std::fixed << std::setprecision(3)
                  << " runtime_ms_per_run=" << total_ms / timed_runs
                  << " runtime_ms_min=" << fastest << " runtime_ms_max=" << slowest
                  << " runs=" << timed_runs << " cpu_reference_ms=" << ref_ms
                  << " mismatches=" << failures << " pairs_r2_ge_0.6=" << reported
                  << " report=" << report_path << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
