#include "ld.hpp"
#include "vcf_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "gemm_cpu.h"
}
#undef max
#undef min

namespace {

struct quickld_gemm_workspace {
    quickld_gemm_workspace(unsigned int loci,
                           unsigned int words,
                           const inputDataType_x64 *row_major)
        : loci(loci),
          words(words),
          row_major(row_major),
          column_major(static_cast<std::size_t>(loci) * words),
          a_pack(static_cast<std::size_t>(BLOCK_MC) * BLOCK_KC),
          b_pack(static_cast<std::size_t>(BLOCK_NC) * BLOCK_KC) {
        for (unsigned int locus = 0; locus < loci; ++locus)
            for (unsigned int word = 0; word < words; ++word)
                column_major[static_cast<std::size_t>(word) * loci + locus] =
                    row_major[static_cast<std::size_t>(locus) * words + word];
    }

    void run(inputDataType_x64 *counts) {
        std::fill(counts, counts + static_cast<std::size_t>(loci) * loci, 0);
        gemm(loci, loci, words, 1, column_major.data(), loci,
             const_cast<inputDataType_x64 *>(row_major), words, counts, loci,
             a_pack.data(), b_pack.data());
    }

    unsigned int loci;
    unsigned int words;
    const inputDataType_x64 *row_major;
    std::vector<inputDataType_x64> column_major;
    std::vector<inputDataType_x64> a_pack;
    std::vector<inputDataType_x64> b_pack;
};

void time_quickld_gemm(quickld_gemm_workspace &workspace,
                       inputDataType_x64 *counts) {
    constexpr int trials = 10;
    constexpr int runs_per_trial = 1000;
    std::chrono::nanoseconds total_elapsed{0};

    for (int trial = 1; trial <= trials; ++trial) {
        const auto start = std::chrono::steady_clock::now();
        for (int run = 0; run < runs_per_trial; ++run)
            workspace.run(counts);
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start);
        total_elapsed += elapsed;
        std::cerr << "timing trial=" << trial << " runs=" << runs_per_trial
                  << " mean_ns_per_run=" << elapsed.count() / runs_per_trial << '\n';
    }

    const auto total_runs = trials * runs_per_trial;
    std::cerr << "timing total_runs=" << total_runs
              << " mean_ns_per_run=" << total_elapsed.count() / total_runs << '\n';
}

void print_usage(const char *program) {
    std::cerr << "Usage:\n"
              << "  " << program << " --inline [loci] [haplotypes] [seed]\n"
              << "  " << program << " --vcf <haploid-vcf-or-vcf.gz>\n";
}

std::size_t parse_size(const std::string &text, const char *name, bool allow_zero = false) {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() || (!allow_zero && value == 0) ||
        value > std::numeric_limits<unsigned int>::max())
        throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
    return static_cast<std::size_t>(value);
}

void print_probabilities(const vcf_matrix &input, const std::vector<uint64_t> &counts) {
    std::vector<std::size_t> allele_one_counts(input.loci, 0);
    const std::size_t words = packed_stride(input.samples);
    for (std::size_t locus = 0; locus < input.loci; ++locus)
        for (std::size_t word = 0; word < words; ++word)
            allele_one_counts[locus] += static_cast<std::size_t>(
                __builtin_popcountll(input.packed[locus * words + word]));

    std::cout << "ID1\tID2\tp(1)\tp(2)\tp(1 AND 2)\n"
              << std::fixed << std::setprecision(9);
    for (std::size_t first = 0; first < input.loci; ++first) {
        for (std::size_t second = first + 1; second < input.loci; ++second) {
            std::cout << input.ids[first] << '\t' << input.ids[second] << '\t'
                      << static_cast<double>(allele_one_counts[first]) / input.samples << '\t'
                      << static_cast<double>(allele_one_counts[second]) / input.samples << '\t'
                      << static_cast<double>(counts[first * input.loci + second]) /
                             input.samples
                      << '\n';
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            print_usage(argv[0]);
            return 2;
        }

        vcf_matrix input;
        if (std::string(argv[1]) == "--inline") {
            if (argc > 5) {
                print_usage(argv[0]);
                return 2;
            }
            const std::size_t loci = argc > 2 ? parse_size(argv[2], "loci") : 10;
            const std::size_t samples = argc > 3 ? parse_size(argv[3], "haplotypes") : 65;
            const std::uint32_t seed = argc > 4
                ? static_cast<std::uint32_t>(parse_size(argv[4], "seed", true))
                : 17;
            input.loci = loci;
            input.samples = samples;
            input.packed = make_input(loci, samples, seed);
            for (std::size_t locus = 0; locus < loci; ++locus)
                input.ids.push_back("locus" + std::to_string(locus));
        } else if (std::string(argv[1]) == "--vcf") {
            if (argc != 3) {
                print_usage(argv[0]);
                return 2;
            }
            constexpr auto max_dimension = std::numeric_limits<unsigned int>::max();
            input = load_haploid_vcf(argv[2], max_dimension, max_dimension);
            std::cout << input.header;
        } else {
            print_usage(argv[0]);
            return 2;
        }

        if (!input.loci || !input.samples ||
            input.loci > std::numeric_limits<unsigned int>::max() ||
            packed_stride(input.samples) > std::numeric_limits<unsigned int>::max())
            throw std::runtime_error("matrix dimensions exceed QuickLD gemm_cpu limits");
        if (input.loci > std::numeric_limits<std::size_t>::max() / input.loci)
            throw std::runtime_error("locus count is too large for the output matrix");

        const std::size_t words = packed_stride(input.samples);
        printf("\nsamples: %d\nloci: %d\nwords: %d\n", input.samples, input.loci,words);
            
        const auto expected = gemm(input.packed, input.packed, input.loci, input.loci,
                                   input.samples);
        std::vector<uint64_t> counts(input.loci * input.loci, 0);
        quickld_gemm_workspace workspace(static_cast<unsigned int>(input.loci),
                                         static_cast<unsigned int>(words),
                                         input.packed.data());
        workspace.run(counts.data());
        if (counts != expected)
            throw std::runtime_error("QuickLD gemm_cpu output did not match the input matrix");

        time_quickld_gemm(workspace, counts.data());

        std::cerr << "PASS loci=" << input.loci << " haplotypes=" << input.samples
                  << " source=" << (std::string(argv[1]) == "--vcf" ? argv[2] : "inline")
                  << '\n';
        // print_probabilities(input, counts);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "quickLD gemm_cpu: " << error.what() << '\n';
        return 1;
    }
}
