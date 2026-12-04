#pragma once

// Bit-serial LD microkernel.
//
// BS_MR x BS_NR tile of PEs, each PE processes up to BS_CHAINS bits each cycle.
//
// this is a systolic array!

#include <cstdint>
#include "ld_config.hpp"

#if defined(__SYNTHESIS__) || __has_include(<ap_int.h>)
#include <ap_int.h>
#define LD_BS_HAVE_AP_INT 1
#endif

namespace ld_bs {

constexpr int ceil_log2(int x) {
    return x <= 1 ? 0 : 1 + ceil_log2((x + 1) / 2);
}

// Max slices (cycles of useful input) per tile
constexpr int MAX_SLICES = (ld_cfg::MAX_K + ld_cfg::BS_CHAINS - 1) / ld_cfg::BS_CHAINS;

// Per-chain counter width needed to count up to that many 1-bit increments
constexpr int CHAIN_CNT_BITS = ceil_log2(MAX_SLICES + 1) < 1 ? 1 : ceil_log2(MAX_SLICES + 1);

// Claude did all of this
#ifdef LD_BS_HAVE_AP_INT
typedef ap_uint<ld_cfg::BS_CHAINS> bits_t;      // one bit per chain
typedef ap_uint<CHAIN_CNT_BITS> chain_cnt_t;    // per-chain counter
static inline bool bit_of(const bits_t &v, int c) { return v[c]; }
static inline bits_t low_bits(uint64_t w) { return bits_t(w); }  // truncates
#else
typedef uint64_t bits_t;
typedef uint32_t chain_cnt_t;
static inline bool bit_of(bits_t v, int c) { return (v >> c) & 1ULL; }
static inline bits_t low_bits(uint64_t w) {
    return ld_cfg::BS_CHAINS == 64 ? w : (w & ((1ULL << ld_cfg::BS_CHAINS) - 1ULL));
}
#endif

template<int MR, int NR, int WORDS, int CHAINS>
void ld_bitserial_tile(const uint64_t a[MR][WORDS], const uint64_t b[NR][WORDS],
                       uint32_t c[MR][NR], int samples) {
    #pragma HLS INLINE off
    static_assert(64 % CHAINS == 0, "BS_CHAINS must divide 64");
    constexpr int SLICES_PER_WORD = 64 / CHAINS;

    // Mask for the last (possibly partial) slice since it's cheaper than a whole word
    const int tail = samples % CHAINS;
    const bits_t last_mask = tail ? low_bits((uint64_t(1) << tail) - 1ULL)
                                  : low_bits(~uint64_t(0));

    // Parallel-In, Serial-Out shift regs
    uint64_t piso_a[MR], piso_b[NR];
    #pragma HLS ARRAY_PARTITION variable=piso_a complete
    #pragma HLS ARRAY_PARTITION variable=piso_b complete

    // PE skews
    bits_t skew_a[MR][MR > 1 ? MR - 1 : 1];
    bits_t skew_b[NR][NR > 1 ? NR - 1 : 1];
    #pragma HLS ARRAY_PARTITION variable=skew_a complete dim=0
    #pragma HLS ARRAY_PARTITION variable=skew_b complete dim=0

    // PE states
    bits_t a_reg[MR][NR], b_reg[MR][NR];
    chain_cnt_t acc[MR][NR][CHAINS];
    #pragma HLS ARRAY_PARTITION variable=a_reg complete dim=0
    #pragma HLS ARRAY_PARTITION variable=b_reg complete dim=0
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=0

    for (int i = 0; i < MR; ++i) {
        #pragma HLS UNROLL
        piso_a[i] = 0;
        for (int d = 0; d < (MR > 1 ? MR - 1 : 1); ++d) {
            skew_a[i][d] = 0;
        }
    }

    for (int j = 0; j < NR; ++j) {
        #pragma HLS UNROLL
        piso_b[j] = 0;
        for (int d = 0; d < (NR > 1 ? NR - 1 : 1); ++d) {
            skew_b[j][d] = 0;
        }
    }

    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            a_reg[i][j] = 0;
            b_reg[i][j] = 0;
            for (int ch = 0; ch < CHAINS; ++ch) {
                acc[i][j][ch] = 0;
            }
        }

    // Needed by the LOOP_TRIPCOUNT and ap_uint
    // https://docs.amd.com/r/en-US/ug1399-vitis-hls/Loop_tripcount
    constexpr int MAX_CYCLES = (ld_cfg::MAX_K + CHAINS - 1) / CHAINS + MR + NR - 2;
    (void)MAX_CYCLES;

    // Use as few bits as possible for the loop counter
#ifdef LD_BS_HAVE_AP_INT
    typedef ap_uint<ceil_log2(MAX_CYCLES + 1)> cyc_t;
#else
    typedef int cyc_t;
#endif
    const cyc_t slices = (samples + CHAINS - 1) / CHAINS;
    const cyc_t last_slice = slices - 1;
    const cyc_t cycles = slices + (MR + NR - 2);

    for (cyc_t t = 0; t < cycles; ++t) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_CYCLES

        // Is there some more inputs that we need?
        const bool active = t < slices;

        // Does the new inputs require a load? (falls outside of the existing word)
        const bool load = active && (t % SLICES_PER_WORD) == 0;

        bits_t src_a[MR], src_b[NR];
        #pragma HLS ARRAY_PARTITION variable=src_a complete
        #pragma HLS ARRAY_PARTITION variable=src_b complete

        // Load new inputs if necessary and put them into shift regs
        // Claude wrote this... idk why the low_bits is necessary here
        const int w = t / SLICES_PER_WORD;
        for (int i = 0; i < MR; ++i) {
            #pragma HLS UNROLL
            const uint64_t word = load ? a[i][w] : piso_a[i];
            src_a[i] = active ? low_bits(word) : bits_t(0);
            if (t == last_slice) src_a[i] &= last_mask;
            piso_a[i] = (CHAINS == 64) ? 0 : (word >> (CHAINS % 64));
        }
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            const uint64_t word = load ? b[j][w] : piso_b[j];
            src_b[j] = active ? low_bits(word) : bits_t(0);
            piso_b[j] = (CHAINS == 64) ? 0 : (word >> (CHAINS % 64));
        }

        // Skew rows and cols so that row/col i has its input start streaming in i cycles late
        bits_t feed_a[MR], feed_b[NR];
        #pragma HLS ARRAY_PARTITION variable=feed_a complete
        #pragma HLS ARRAY_PARTITION variable=feed_b complete
        for (int i = 0; i < MR; ++i) {
            #pragma HLS UNROLL
            feed_a[i] = (i == 0) ? src_a[i] : skew_a[i][i - 1];
            for (int d = MR - 2; d > 0; --d) {
                if (d < i) {
                    skew_a[i][d] = skew_a[i][d - 1];
                }
            }
            if (i > 0) {
                skew_a[i][0] = src_a[i];
            }
        }
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            feed_b[j] = (j == 0) ? src_b[j] : skew_b[j][j - 1];
            for (int d = NR - 2; d > 0; --d) {
                if (d < j) {
                    skew_b[j][d] = skew_b[j][d - 1];
                }
            }
            if (j > 0) {
                skew_b[j][0] = src_b[j];
            }
        }

        // Real business happens here: bitwise AND and increment
        for (int i = MR - 1; i >= 0; --i) {
            #pragma HLS UNROLL
            for (int j = NR - 1; j >= 0; --j) {
                #pragma HLS UNROLL
                const bits_t a_in = (j == 0) ? feed_a[i] : a_reg[i][j - 1];
                const bits_t b_in = (i == 0) ? feed_b[j] : b_reg[i - 1][j];
                const bits_t hit = a_in & b_in;
                for (int ch = 0; ch < CHAINS; ++ch) {
                    #pragma HLS UNROLL
                    acc[i][j][ch] += chain_cnt_t(bit_of(hit, ch));
                }
                a_reg[i][j] = a_in;
                b_reg[i][j] = b_in;
            }
        }
    }

    // Drain
    //
    // Also need to reduce the chains' sums if there are multiple chains
    for (int i = 0; i < MR; ++i) {
        #pragma HLS UNROLL
        for (int j = 0; j < NR; ++j) {
            #pragma HLS UNROLL
            uint32_t sum = 0;
            for (int ch = 0; ch < CHAINS; ++ch) {
                #pragma HLS UNROLL
                sum += uint32_t(acc[i][j][ch]);
            }
            c[i][j] = sum;
        }
    }
}

} // namespace ld_bs
