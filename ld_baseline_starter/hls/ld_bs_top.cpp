#include "ld_bitserial.hpp"

// Bit-serial LD kernel, organized as a 2-process DATAFLOW pipeline:
//
//   compute_strips --[ strip blocks, ping-pong ]--> write_strips
//   (gmem0 read)                                    (gmem1 write)
//
// compute_strips
//   * reads all haplotypes once into hap[BLK][NR][WORDS] (BRAM, dims 2,3
//     partitioned: one B block = NR*WORDS banks, read in one cycle)
//   * for each MR-row strip i0: sweeps every NR-row B block through the
//     MR x NR systolic tile and stores the MR x NR results into a strip block
// write_strips
//   * for each strip block: writes its m rows to DRAM, one burst of `loci`
//     32-bit counts per row
//
// The strip channel is an hls::stream_of_blocks of depth 2, so the writer
// drains strip s while compute fills strip s+1; the run time is about
// max(compute, writeback) per strip instead of their sum.
//
// A strip block is cword_t[MR][BLK]: entry [i][jb] packs the NR counts of
// tile row i (32 bits each), so a tile result is MR wide-word writes and the
// block needs no array partitioning.

#if defined(__SYNTHESIS__) || __has_include(<hls_streamofblocks.h>)
#include <hls_streamofblocks.h>
#else
// Minimal stand-in so the kernel builds with plain g++ (no Vitis headers).
// Unbounded, like Vitis csim: processes run one after the other.
#include <deque>
namespace hls {
template <typename T, int DEPTH = 2> struct stream_of_blocks {
    std::deque<T *> q;
    ~stream_of_blocks() { for (T *b : q) delete[] b; }
};
template <typename T> class write_lock {
    stream_of_blocks<T> &s_; T *b_;
  public:
    explicit write_lock(stream_of_blocks<T> &s) : s_(s), b_(new T[1]) {}
    ~write_lock() { s_.q.push_back(b_); }
    operator T &() { return *b_; }
};
template <typename T> class read_lock {
    T *b_;
  public:
    explicit read_lock(stream_of_blocks<T> &s) : b_(s.q.front()) { s.q.pop_front(); }
    ~read_lock() { delete[] b_; }
    operator T &() { return *b_; }
};
} // namespace hls
#endif

namespace {

constexpr int MR = ld_cfg::BS_MR, NR = ld_cfg::BS_NR, WORDS = ld_cfg::WORDS;
constexpr int MAX_LOCI = ld_cfg::MAX_LOCI;
constexpr int BLK = (MAX_LOCI + NR - 1) / NR;      // NR-row blocks
constexpr int STRIPS = (MAX_LOCI + MR - 1) / MR;   // MR-row strips

// NR packed 32-bit counts
#ifdef LD_BS_HAVE_AP_INT
typedef ap_uint<32 * NR> cword_t;
static inline void cw_set(cword_t &w, int j, uint32_t v) { w.range(32 * j + 31, 32 * j) = v; }
static inline uint32_t cw_get(const cword_t &w, int j) { return w.range(32 * j + 31, 32 * j).to_uint(); }
#else
struct cword_t { uint32_t v[NR]; };
static inline void cw_set(cword_t &w, int j, uint32_t v) { w.v[j] = v; }
static inline uint32_t cw_get(const cword_t &w, int j) { return w.v[j]; }
#endif

typedef cword_t strip_t[MR][BLK];

void compute_strips(const uint64_t *haplotypes, int loci, int samples,
                    hls::stream_of_blocks<strip_t> &strips) {
    static uint64_t hap[BLK][NR][WORDS];
    #pragma HLS ARRAY_PARTITION variable=hap complete dim=2
    #pragma HLS ARRAY_PARTITION variable=hap complete dim=3

    uint64_t a[MR][WORDS];
    uint64_t b[NR][WORDS];
    uint32_t c[MR][NR];
    #pragma HLS ARRAY_PARTITION variable=a complete dim=0
    #pragma HLS ARRAY_PARTITION variable=b complete dim=0
    #pragma HLS ARRAY_PARTITION variable=c complete dim=0

    // All haplotypes, one contiguous burst. Rows past `loci` in the last
    // block stay stale; they only feed outputs that are never written back.
    for (int k = 0; k < loci * WORDS; ++k) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT min=1 max=ld_cfg::HAP_DEPTH
        const int l = k / WORDS, w = k % WORDS;
        hap[l / NR][l % NR][w] = haplotypes[k];
    }

    for (int s = 0; s < STRIPS; ++s) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=STRIPS
        const int i0 = s * MR;
        if (i0 >= loci) break;
        const int m = (loci - i0 < MR) ? loci - i0 : MR;

        // A rows for this strip (zero past `loci`)
        if constexpr (MR == NR) {
            // Strip s is exactly hap block s: one parallel read, no bank mux.
            for (int i = 0; i < MR; ++i) {
                #pragma HLS UNROLL
                for (int w = 0; w < WORDS; ++w) {
                    #pragma HLS UNROLL
                    a[i][w] = (i < m) ? hap[s][i][w] : 0;
                }
            }
        } else {
            for (int k = 0; k < MR * WORDS; ++k) {
                #pragma HLS PIPELINE II=1
                const int i = k / WORDS, w = k % WORDS, l = i0 + i;
                a[i][w] = (i < m) ? hap[l / NR][l % NR][w] : 0;
            }
        }

        hls::write_lock<strip_t> blk(strips);
        for (int jb = 0; jb < BLK; ++jb) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=BLK
            if (jb * NR >= loci) break;
            for (int j = 0; j < NR; ++j) {
                #pragma HLS UNROLL
                for (int w = 0; w < WORDS; ++w) {
                    #pragma HLS UNROLL
                    b[j][w] = hap[jb][j][w];
                }
            }

            ld_bs::ld_bitserial_tile<MR, NR, WORDS, ld_cfg::BS_CHAINS>(a, b, c, samples);

            for (int i = 0; i < MR; ++i) {
                #pragma HLS PIPELINE II=1
                cword_t word;
                for (int j = 0; j < NR; ++j) {
                    #pragma HLS UNROLL
                    cw_set(word, j, c[i][j]);
                }
                blk[i][jb] = word;
            }
        }
    }
}

void write_strips(uint32_t *counts, int loci,
                  hls::stream_of_blocks<strip_t> &strips) {
    int out_row = 0;   // (i0 + i) * loci as a running sum
    for (int s = 0; s < STRIPS; ++s) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=STRIPS
        const int i0 = s * MR;
        if (i0 >= loci) break;
        const int m = (loci - i0 < MR) ? loci - i0 : MR;

        hls::read_lock<strip_t> blk(strips);
        for (int i = 0; i < m; ++i) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=MR
            for (int col = 0; col < loci; ++col) {
                #pragma HLS PIPELINE II=1
                #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_LOCI
                // One burst per output row; flattening would put the row/col
                // counter update and an m*loci multiply on the critical path.
                #pragma HLS LOOP_FLATTEN off
                counts[out_row + col] = cw_get(blk[i][col / NR], col % NR);
            }
            out_row += loci;
        }
    }
}

void ld_bs_dataflow(const uint64_t *haplotypes, uint32_t *counts,
                    int loci, int samples) {
    #pragma HLS DATAFLOW
    hls::stream_of_blocks<strip_t> strips;   // depth 2 = ping-pong
    compute_strips(haplotypes, loci, samples, strips);
    write_strips(counts, loci, strips);
}

} // namespace

extern "C" void ld_bs_top(const uint64_t *haplotypes, uint32_t *counts,
                          int loci, int samples) {
    #pragma HLS INTERFACE m_axi port=haplotypes offset=slave bundle=gmem0 depth=ld_cfg::HAP_DEPTH
    #pragma HLS INTERFACE m_axi port=counts offset=slave bundle=gmem1 depth=ld_cfg::COUNT_DEPTH
    #pragma HLS INTERFACE s_axilite port=haplotypes bundle=control
    #pragma HLS INTERFACE s_axilite port=counts bundle=control
    #pragma HLS INTERFACE s_axilite port=loci bundle=control
    #pragma HLS INTERFACE s_axilite port=samples bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control

    // Validity check outside the dataflow region (a DATAFLOW function must
    // be a straight sequence of process calls).
    if (loci < 1 || loci > MAX_LOCI || samples < 1 || samples > ld_cfg::MAX_K) return;
    ld_bs_dataflow(haplotypes, counts, loci, samples);
}
