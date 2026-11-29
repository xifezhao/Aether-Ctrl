/*
 * Native C++17 Systems Microbenchmark for AETHER-Ctrl (F04-01 & D04-01):
 *   1. Exact OS page-alignment padding overhead (4 KiB vs. Android 15/16 16 KiB pages)
 *      and OS RLIMIT_MEMLOCK inspection.
 *   2. Single-token GEMV kernel latency & bit-unpacking vs. byte-LUT (T-MAC/Vec-LUT style)
 *      comparison across Packed INT4, Slab-Separated 2/3/4-bit MAC, and 2/3-bit LUT.
 *   3. Real POSIX/Linux mmap + posix_fadvise(POSIX_FADV_DONTNEED) eviction + mincore()
 *      residency + asynchronous madvise(MADV_WILLNEED) prefetch tail latency.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

inline size_t align_up(size_t n, size_t page) {
    return ((n + page - 1) / page) * page;
}

struct PaddingStats {
    double raw_mib;
    double pad_4k_pct;
    double pad_16k_pct;
};

PaddingStats compute_slab_padding(int L, const std::array<size_t, 5>& mod_params) {
    size_t raw_total = 0;
    size_t aligned_4k = 0;
    size_t aligned_16k = 0;
    for (int l = 0; l < L; ++l) {
        for (size_t n_u : mod_params) {
            // Base slab (2-bit + FP16 scale per 128 weights), Refine 3 (1-bit + FP8 scale), Refine 4 (1-bit + FP8 scale)
            size_t b_base = n_u / 4 + (n_u / 128) * 2;
            size_t b_ref3 = n_u / 8 + (n_u / 128) * 1;
            size_t b_ref4 = n_u / 8 + (n_u / 128) * 1;
            for (size_t s : {b_base, b_ref3, b_ref4}) {
                raw_total += s;
                aligned_4k += align_up(s, 4096);
                aligned_16k += align_up(s, 16384);
            }
        }
    }
    return {
        static_cast<double>(raw_total) / (1024.0 * 1024.0),
        100.0 * static_cast<double>(aligned_4k - raw_total) / static_cast<double>(raw_total),
        100.0 * static_cast<double>(aligned_16k - raw_total) / static_cast<double>(raw_total),
    };
}

// Kernel 1: Standard nibble-packed INT4 unpack + FMA (Q4_0 baseline)
double bench_packed_int4(size_t rows, size_t cols, int iters) {
    std::vector<uint8_t> w_nibbles(rows * (cols / 2), 0x95);
    std::vector<float> x(cols, 0.125f);
    std::vector<float> y(rows, 0.0f);
    volatile float sink = 0.0f;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* w_row = w_nibbles.data() + r * (cols / 2);
            float acc = 0.0f;
            for (size_t c = 0; c < cols; c += 2) {
                uint8_t byte = w_row[c >> 1];
                int q0 = (byte & 0x0F) - 8;
                int q1 = (byte >> 4) - 8;
                acc += static_cast<float>(q0) * x[c] + static_cast<float>(q1) * x[c + 1];
            }
            y[r] = acc * 0.03125f;
        }
        sink += y[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

// Kernel 2: Slab-separated bit-plane unpack + FMA (active_bits in {2, 3, 4})
double bench_slab_mac(size_t rows, size_t cols, int active_bits, int iters) {
    std::vector<uint8_t> slab_base(rows * (cols / 4), 0xE4);   // 2-bit base (4 weights/byte)
    std::vector<uint8_t> slab_ref3(rows * (cols / 8), 0xAA);   // 1-bit refine 3 (8 weights/byte)
    std::vector<uint8_t> slab_ref4(rows * (cols / 8), 0x55);   // 1-bit refine 4 (8 weights/byte)
    std::vector<float> x(cols, 0.125f);
    std::vector<float> y(rows, 0.0f);
    volatile float sink = 0.0f;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* b2 = slab_base.data() + r * (cols / 4);
            const uint8_t* r3 = slab_ref3.data() + r * (cols / 8);
            const uint8_t* r4 = slab_ref4.data() + r * (cols / 8);
            float acc = 0.0f;
            for (size_t c = 0; c < cols; c += 8) {
                uint8_t b2_lo = b2[c >> 2];
                uint8_t b2_hi = b2[(c >> 2) + 1];
                uint8_t bits3 = (active_bits >= 3) ? r3[c >> 3] : 0;
                uint8_t bits4 = (active_bits >= 4) ? r4[c >> 3] : 0;
                for (int k = 0; k < 4; ++k) {
                    int v_lo = ((b2_lo >> (2 * k)) & 0x3) << 2;
                    int v_hi = ((b2_hi >> (2 * k)) & 0x3) << 2;
                    if (active_bits >= 3) {
                        v_lo |= (((bits3 >> k) & 1) << 1);
                        v_hi |= (((bits3 >> (k + 4)) & 1) << 1);
                    }
                    if (active_bits >= 4) {
                        v_lo |= ((bits4 >> k) & 1);
                        v_hi |= ((bits4 >> (k + 4)) & 1);
                    }
                    acc += static_cast<float>(v_lo - 8) * x[c + k] +
                           static_cast<float>(v_hi - 8) * x[c + 4 + k];
                }
            }
            y[r] = acc * 0.03125f;
        }
        sink += y[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

// Kernel 3: Byte-indexed Lookup Table (T-MAC / Vec-LUT style) eliminating bit-shift unpacking
double bench_slab_lut(size_t rows, size_t cols, int active_bits, int iters) {
    std::vector<uint8_t> slab_base(rows * (cols / 4), 0xE4);
    std::vector<uint8_t> slab_ref3(rows * (cols / 8), 0xAA);
    std::vector<float> x(cols, 0.125f);
    std::vector<float> y(rows, 0.0f);
    // Precompute 256-entry LUT per 4-element activation group (negligible O(cols * 64) per token)
    std::vector<std::array<float, 256>> lut2(cols / 4);
    std::vector<std::array<float, 16>> lut1(cols / 4);
    volatile float sink = 0.0f;

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (size_t g = 0; g < cols / 4; ++g) {
            float x0 = x[4 * g], x1 = x[4 * g + 1], x2 = x[4 * g + 2], x3 = x[4 * g + 3];
            for (int idx = 0; idx < 256; ++idx) {
                int q0 = (((idx >> 0) & 3) << 2) - 8;
                int q1 = (((idx >> 2) & 3) << 2) - 8;
                int q2 = (((idx >> 4) & 3) << 2) - 8;
                int q3 = (((idx >> 6) & 3) << 2) - 8;
                lut2[g][idx] = q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3;
            }
            if (active_bits >= 3) {
                for (int idx = 0; idx < 16; ++idx) {
                    lut1[g][idx] = 2.0f * (((idx >> 0) & 1) * x0 + ((idx >> 1) & 1) * x1 +
                                           ((idx >> 2) & 1) * x2 + ((idx >> 3) & 1) * x3);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* b2 = slab_base.data() + r * (cols / 4);
            const uint8_t* r3 = slab_ref3.data() + r * (cols / 8);
            float acc = 0.0f;
            if (active_bits == 2) {
                for (size_t g = 0; g < cols / 4; ++g) {
                    acc += lut2[g][b2[g]];
                }
            } else {
                for (size_t g = 0; g < cols / 4; g += 2) {
                    uint8_t m3 = r3[g >> 1];
                    acc += lut2[g][b2[g]] + lut1[g][m3 & 0x0F] +
                           lut2[g + 1][b2[g + 1]] + lut1[g + 1][m3 >> 4];
                }
            }
            y[r] = acc * 0.03125f;
        }
        sink += y[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

struct MmapPrefetchResult {
    double warm_read_ms;
    double evicted_sync_read_ms;
    double madvise_lead_read_ms;
    double evicted_resident_pct;
    double prefetched_resident_pct;
};

MmapPrefetchResult bench_mmap_prefetch() {
    const size_t kSlabBytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB Refine Slab burst
    // Use CWD (disk-backed filesystem on Linux/Colab rather than tmpfs /tmp)
    const char* path = "./aether_refine_slab_bench.bin";
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) return {0, 0, 0, 0, 0};

    std::vector<uint8_t> buf(1024 * 1024, 0x5A);
    for (size_t i = 0; i < 32; ++i) {
        if (write(fd, buf.data(), buf.size()) < 0) break;
    }
    fsync(fd);

    size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t n_pages = (kSlabBytes + page_sz - 1) / page_sz;

    auto touch_slab = [&](uint8_t* ptr) -> double {
        volatile uint64_t sum = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < kSlabBytes; off += page_sz) {
            sum += ptr[off];
        }
        auto t1 = std::chrono::steady_clock::now();
        (void)sum;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto check_residency = [&](void* ptr) -> double {
#ifdef __linux__
        std::vector<unsigned char> vec(n_pages, 0);
        if (mincore(ptr, kSlabBytes, vec.data()) == 0) {
            size_t res = 0;
            for (auto v : vec) if (v & 1) ++res;
            return 100.0 * static_cast<double>(res) / static_cast<double>(n_pages);
        }
#else
        std::vector<char> vec(n_pages, 0);
        if (mincore(ptr, kSlabBytes, vec.data()) == 0) {
            size_t res = 0;
            for (auto v : vec) if (v & 1) ++res;
            return 100.0 * static_cast<double>(res) / static_cast<double>(n_pages);
        }
#endif
        return -1.0;
    };

    uint8_t* map_ptr = static_cast<uint8_t*>(mmap(nullptr, kSlabBytes, PROT_READ, MAP_PRIVATE, fd, 0));
    if (map_ptr == MAP_FAILED) {
        close(fd);
        unlink(path);
        return {0, 0, 0, 0, 0};
    }

    // 1. Warm page cache touch
    (void)touch_slab(map_ptr);
    double warm_ms = touch_slab(map_ptr);

    // 2. Evict pages via MADV_DONTNEED + POSIX_FADV_DONTNEED and measure cold synchronous fault touch
#ifdef __linux__
    madvise(map_ptr, kSlabBytes, MADV_DONTNEED);
    posix_fadvise(fd, 0, kSlabBytes, POSIX_FADV_DONTNEED);
#else
    madvise(map_ptr, kSlabBytes, MADV_FREE);
#endif
    double evict_res_pct = check_residency(map_ptr);
    double cold_ms = touch_slab(map_ptr);

    // 3. Evict again, issue async madvise(MADV_WILLNEED) with 80 ms lead, then touch
#ifdef __linux__
    madvise(map_ptr, kSlabBytes, MADV_DONTNEED);
    posix_fadvise(fd, 0, kSlabBytes, POSIX_FADV_DONTNEED);
#endif
    madvise(map_ptr, kSlabBytes, MADV_WILLNEED);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    double pref_res_pct = check_residency(map_ptr);
    double pref_ms = touch_slab(map_ptr);

    munmap(map_ptr, kSlabBytes);
    close(fd);
    unlink(path);
    return {warm_ms, cold_ms, pref_ms, evict_res_pct, pref_res_pct};
}

}  // namespace

int main() {
    // Qwen2.5-3B elastic module parameter counts: Q(2048x2048), O(2048x2048), gate/up/down(2048x11008)
    std::array<size_t, 5> qwen3b_mods = {
        2048ULL * 2048ULL,
        2048ULL * 2048ULL,
        2048ULL * 11008ULL,
        2048ULL * 11008ULL,
        11008ULL * 2048ULL
    };
    auto pad = compute_slab_padding(36, qwen3b_mods);

    struct rlimit rl{};
    double memlock_kib = -1.0;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        memlock_kib = static_cast<double>(rl.rlim_cur) / 1024.0;
    }

    // Single FFN projection GEMV benchmark (2048 x 4096)
    const size_t kRows = 2048, kCols = 2048;
    const int kIters = 25;
    double ms_int4 = bench_packed_int4(kRows, kCols, kIters);
    double ms_mac2 = bench_slab_mac(kRows, kCols, 2, kIters);
    double ms_mac3 = bench_slab_mac(kRows, kCols, 3, kIters);
    double ms_mac4 = bench_slab_mac(kRows, kCols, 4, kIters);
    double ms_lut2 = bench_slab_lut(kRows, kCols, 2, kIters);
    double ms_lut3 = bench_slab_lut(kRows, kCols, 3, kIters);

    auto vm = bench_mmap_prefetch();

    std::cout << std::fixed << std::setprecision(4)
              << "{"
              << "\"os_page_bytes\": " << sysconf(_SC_PAGESIZE)
              << ", \"rlimit_memlock_kib\": " << memlock_kib
              << ", \"qwen2_5_3b_elastic_raw_mib\": " << pad.raw_mib
              << ", \"page_align_overhead_4k_pct\": " << pad.pad_4k_pct
              << ", \"page_align_overhead_16k_pct\": " << pad.pad_16k_pct
              << ", \"kernel_gemv_2048x2048_ms\": {"
              << "\"packed_int4_mac\": " << ms_int4
              << ", \"slab_2bit_naive_mac\": " << ms_mac2
              << ", \"slab_3bit_naive_mac\": " << ms_mac3
              << ", \"slab_4bit_naive_mac\": " << ms_mac4
              << ", \"slab_2bit_byte_lut\": " << ms_lut2
              << ", \"slab_3bit_byte_lut\": " << ms_lut3
              << "}"
              << ", \"linux_mmap_32mib_slab\": {"
              << "\"warm_touch_ms\": " << vm.warm_read_ms
              << ", \"evicted_sync_touch_ms\": " << vm.evicted_sync_read_ms
              << ", \"madvise_willneed_touch_ms\": " << vm.madvise_lead_read_ms
              << ", \"evicted_mincore_resident_pct\": " << vm.evicted_resident_pct
              << ", \"madvise_mincore_resident_pct\": " << vm.prefetched_resident_pct
              << "}"
              << "}\n";
    return 0;
}
