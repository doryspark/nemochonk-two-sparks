#include "../engine_v5/full_sampler.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

// CLI test harness: reads raw float32[262144] logits (+ optional q logits, prompt_present, gen_counts)
// and outputs exact dense probs[262144] + timing for comparison against 64-bit NumPy reference!
int main(int argc, char** argv) {
    if (argc < 10) {
        std::fprintf(stderr, "usage: %s logits_f32 out_probs_f32 temp top_k top_p min_p rep_p pres_p freq_p [prompt_u8 gen_i32]\n", argv[0]);
        return 1;
    }
    constexpr int V = 262144;
    std::vector<float> logits(V);
    {
        std::ifstream f(argv[1], std::ios::binary);
        f.read(reinterpret_cast<char*>(logits.data()), V * sizeof(float));
    }
    nc422::SamplerParams sp;
    sp.temperature = std::atof(argv[3]);
    sp.top_k = std::atoi(argv[4]);
    sp.top_p = std::atof(argv[5]);
    sp.min_p = std::atof(argv[6]);
    float rep_p = std::atof(argv[7]);
    float pres_p = std::atof(argv[8]);
    float freq_p = std::atof(argv[9]);

    std::vector<uint8_t> pp;
    std::vector<int32_t> gc;
    if (argc >= 12) {
        pp.resize(V); gc.resize(V);
        std::ifstream f1(argv[10], std::ios::binary); f1.read(reinterpret_cast<char*>(pp.data()), V);
        std::ifstream f2(argv[11], std::ios::binary); f2.read(reinterpret_cast<char*>(gc.data()), V * 4);
        nc422::apply_penalties_cpu(logits.data(), V, pp.data(), gc.data(), rep_p, pres_p, freq_p);
    }

    auto t0 = std::chrono::steady_clock::now();
    auto dist = nc422::build_full_vocab_dist(logits.data(), V, sp);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    {
        std::ofstream f(argv[2], std::ios::binary);
        f.write(reinterpret_cast<const char*>(dist.dense_probs.data()), V * sizeof(float));
    }
    std::printf("ok top1=%d active=%zu ms=%.3f\n", dist.top1_id, dist.active_ids.size(), ms);
    return 0;
}
