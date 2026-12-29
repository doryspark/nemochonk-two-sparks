// Standalone CUDA verification for cp2_kernels.cuh eq_ids > 16,384 overflow-proof exact Top-2048 tie-breaking!
// Tests a near-tie vector [0x3f800000]*N + [0x3f800001] at N = 16383, 16384, 16385,
// plus 20,000 all-zero exact ties, comparing GPU Top-2048 set against exact full CPU sort!
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "cp2_kernels.cuh"

using namespace nc422;

static inline void ck(cudaError_t e, const char* m) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", m, cudaGetErrorString(e)); std::exit(2); }
}

static bool test_case(const char* name, const std::vector<float>& h_scores) {
    int n = static_cast<int>(h_scores.size());
    DsaScratchV4 sc{};
    ck(cudaMalloc(&sc.idx_scores, n * sizeof(float)), "s");
    ck(cudaMalloc(&sc.hist1, 4096 * sizeof(uint32_t)), "h1");
    ck(cudaMalloc(&sc.hist2, 4096 * sizeof(uint32_t)), "h2");
    ck(cudaMalloc(&sc.meta, sizeof(TopKMeta)), "m");
    ck(cudaMalloc(&sc.topk_ids, DSA_TOPK * sizeof(int32_t)), "tk");
    ck(cudaMalloc(&sc.eq_ids, 16384 * sizeof(int32_t)), "eq");
    ck(cudaMemcpy(sc.idx_scores, h_scores.data(), n * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    cp2_launch_topk_select(sc, n, 0);
    ck(cudaDeviceSynchronize(), "sync");

    TopKMeta hm{};
    std::vector<int32_t> gpu_ids(DSA_TOPK);
    ck(cudaMemcpy(&hm, sc.meta, sizeof(TopKMeta), cudaMemcpyDeviceToHost), "m2h");
    ck(cudaMemcpy(gpu_ids.data(), sc.topk_ids, DSA_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost), "t2h");
    std::sort(gpu_ids.begin(), gpu_ids.end());

    // Exact full CPU sort ground truth!
    std::vector<int32_t> cpu_ids(n);
    for (int i = 0; i < n; i++) cpu_ids[i] = i;
    std::sort(cpu_ids.begin(), cpu_ids.end(), [&](int a, int b) {
        return (h_scores[a] > h_scores[b]) || (h_scores[a] == h_scores[b] && a < b);
    });
    cpu_ids.resize(DSA_TOPK);
    std::sort(cpu_ids.begin(), cpu_ids.end());

    int match = 0;
    for (int i = 0; i < DSA_TOPK; i++) if (gpu_ids[i] == cpu_ids[i]) match++;
    bool ok = (match == DSA_TOPK);
    std::printf("[EQ_OVERFLOW][%-20s] n=%6d eq_cnt=%6u exact_match=%4d/2048 PASS=%d\n",
                name, n, hm.eq_cnt, match, ok ? 1 : 0);

    cudaFree(sc.idx_scores); cudaFree(sc.hist1); cudaFree(sc.hist2);
    cudaFree(sc.meta); cudaFree(sc.topk_ids); cudaFree(sc.eq_ids);
    return ok;
}

int main() {
    auto fbits = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    float base = fbits(0x3f800000u);
    float win  = fbits(0x3f800001u);  // Same 24-bit bin (0x3f8000), strictly larger by 1 ULP!

    bool all_ok = true;
    for (int n_base : {16382, 16383, 16384, 16385, 20000}) {
        std::vector<float> s(n_base + 1, base);
        s[n_base] = win;  // Put strictly winning candidate at the VERY LAST index (worst case for 16384 cap!)
        char nm[64];
        std::snprintf(nm, sizeof(nm), "samebin_%d_plus1", n_base);
        all_ok &= test_case(nm, s);
    }
    // Full 20,000 all-zero exact ties -> must pick exact lowest 0..2047!
    all_ok &= test_case("all_zero_20000", std::vector<float>(20000, 0.0f));
    std::printf("ALL_EQ_OVERFLOW_TESTS_PASS=%d\n", all_ok ? 1 : 0);
    return all_ok ? 0 : 1;
}
