#include "ld_bitserial.hpp"

extern "C" void ld_bs_top(const uint64_t *haplotypes, uint32_t *counts,
                          int loci, int samples) {
    #pragma HLS INTERFACE m_axi port=haplotypes offset=slave bundle=gmem0 depth=ld_cfg::HAP_DEPTH
    #pragma HLS INTERFACE m_axi port=counts offset=slave bundle=gmem1 depth=ld_cfg::COUNT_DEPTH
    #pragma HLS INTERFACE s_axilite port=haplotypes bundle=control
    #pragma HLS INTERFACE s_axilite port=counts bundle=control
    #pragma HLS INTERFACE s_axilite port=loci bundle=control
    #pragma HLS INTERFACE s_axilite port=samples bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control

    constexpr int MR = ld_cfg::BS_MR, NR = ld_cfg::BS_NR, WORDS = ld_cfg::WORDS;

    if (loci < 1 || loci > ld_cfg::MAX_LOCI ||
        samples < 1 || samples > ld_cfg::MAX_K) return;

    uint64_t a[MR][WORDS];
    uint64_t b[NR][WORDS];
    uint32_t c[MR][NR];
    #pragma HLS ARRAY_PARTITION variable=a complete dim=1
    #pragma HLS ARRAY_PARTITION variable=b complete dim=1
    #pragma HLS ARRAY_PARTITION variable=c complete dim=0

    for (int i0 = 0; i0 < ld_cfg::MAX_LOCI; i0 += MR) {
        if (i0 >= loci) break;
        const int m = (loci - i0 < MR) ? loci - i0 : MR;

        for (int i = 0; i < MR; ++i) {
            for (int w = 0; w < WORDS; ++w) {
                #pragma HLS PIPELINE II=1
                a[i][w] = (i < m) ? haplotypes[(i0 + i) * WORDS + w] : 0;
            }
        }

        for (int j0 = 0; j0 < ld_cfg::MAX_LOCI; j0 += NR) {
            if (j0 >= loci) break;
            const int n = (loci - j0 < NR) ? loci - j0 : NR;
            for (int j = 0; j < NR; ++j) {
                for (int w = 0; w < WORDS; ++w) {
                    #pragma HLS PIPELINE II=1
                    b[j][w] = (j < n) ? haplotypes[(j0 + j) * WORDS + w] : 0;
                }
            }

            ld_bs::ld_bitserial_tile<MR, NR, WORDS, ld_cfg::BS_CHAINS>(a, b, c, samples);

            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    #pragma HLS PIPELINE II=1
                    counts[(i0 + i) * loci + j0 + j] = c[i][j];
                }
            }
        }
    }
}
