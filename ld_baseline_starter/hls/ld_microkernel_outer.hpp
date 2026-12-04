#pragma once
#include <cstdint>
#include "ld_config.hpp"

// Outer-product variant of ld_microkernel.hpp (same interface), selected with
// LD_UKERNEL_OUTER=1.  k is the outer loop; every iteration updates the whole
// MR x NR tile using MR*NR parallel popcount units.
// Fixed-stride packed panels A[MR][WORDS], B[NR][WORDS]; C[MR][NR].
static inline uint32_t ld_chunk_popcount(uint64_t x) {
    #pragma HLS INLINE
    uint32_t count = 0;
    for (int bit = 0; bit < LD_POP_WIDTH; ++bit) {
        #pragma HLS UNROLL
        count += static_cast<uint32_t>((x >> bit) & 1ULL);
    }
    return count;
}

template<int MR, int NR, int WORDS, int POP_WIDTH>
void ld_microkernel(const uint64_t a[MR][WORDS], const uint64_t b[NR][WORDS],
                    uint32_t c[MR][NR], int m, int n, int samples) {
    uint64_t local_a[MR][WORDS];
    uint64_t local_b[NR][WORDS];
    uint32_t acc[MR][NR];
    #pragma HLS ARRAY_PARTITION variable=local_a complete dim=1
    #pragma HLS ARRAY_PARTITION variable=local_b complete dim=1
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=0
    for (int i = 0; i < MR; ++i)
        for (int w = 0; w < WORDS; ++w)
            local_a[i][w] = a[i][w];
    for (int j = 0; j < NR; ++j)
        for (int w = 0; w < WORDS; ++w)
            local_b[j][w] = b[j][w];

    for (int i = 0; i < MR; ++i) {
        #pragma HLS UNROLL
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            acc[i][j] = 0;
        }
    }

    for (int k = 0; k < samples; k += POP_WIDTH) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT min=1 max=(LD_MAX_K+LD_POP_WIDTH-1)/LD_POP_WIDTH
        const int w = k / 64;
        const int shift = k % 64;
        const int remaining = samples - k;
        // Drops bits past the last haplotype in the final chunk.
        const uint64_t mask = remaining < POP_WIDTH
            ? (uint64_t(1) << remaining) - 1ULL : ~uint64_t(0);
        for (int i = 0; i < MR; ++i) {
            #pragma HLS UNROLL
            for (int j = 0; j < NR; ++j) {
                #pragma HLS UNROLL
                const uint64_t x =
                    ((local_a[i][w] & local_b[j][w]) >> shift) & mask;
                acc[i][j] += ld_chunk_popcount(x);
            }
        }
    }

    // Entries outside the active m x n region of an edge tile are zero.
    for (int i = 0; i < MR; ++i) {
        #pragma HLS UNROLL
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            c[i][j] = (i < m && j < n) ? acc[i][j] : 0;
        }
    }
}
