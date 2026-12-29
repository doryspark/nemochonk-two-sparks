#pragma once
// Exact 262,144-Vocabulary Full-Logits Sampler & Lossless Speculative Rejection Sampler.
// Matches upstream vLLM V1 Sampler canonical order:
//   1. Penalties (already applied to raw logits before calling build_full_dist):
//      repetition_penalty (prompt+output) -> frequency_penalty & presence_penalty (output only)
//   2. Temperature scaling: s_i = logit_i / temperature
//   3. min_p filtering (relative to global max prob, always preserving top-1)
//   4. top_k filtering (if top_k > 0 && top_k < V; tie-break by smaller token id)
//   5. top_p (nucleus) filtering (cumulative probability >= top_p on surviving tokens; always >= 1 token)
//   6. Exact normalization over ALL surviving tokens (ZERO 128/256 candidate cap!).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace nc422 {

struct FullVocabDist {
    // Exact normalized probability distribution over the full vocabulary V.
    // For fast O(1) lookup during speculative rejection sampling & residual sampling,
    // we store either sparse active (id, prob) entries + optional dense lookup or direct dense probs.
    // Storing active (ids, probs) sorted by descending logit (then ascending id) PLUS dense prob lookup
    // uses only 1 MB per dist and guarantees O(1) exact prob_of(tok) and exact 262K residual!
    int32_t vocab_size = 0;
    int32_t top1_id = 0;
    float top1_logit = -std::numeric_limits<float>::infinity();
    std::vector<int32_t> active_ids;
    std::vector<float> active_probs;
    // Dense exact probability table [vocab_size] (zero for filtered-out tokens)
    std::vector<float> dense_probs;

    float prob_of(int32_t tok) const {
        if (tok < 0 || tok >= vocab_size || dense_probs.empty()) return 0.0f;
        return dense_probs[tok];
    }
};

struct SamplerParams {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
};

// Apply canonical vLLM V1 penalties on CPU (for standalone testing / reference verification)
inline void apply_penalties_cpu(float* logits, int V,
                                const uint8_t* prompt_present,
                                const int32_t* gen_counts,
                                float rep_pen, float pres_pen, float freq_pen) {
    for (int i = 0; i < V; i++) {
        float v = logits[i];
        if (!std::isfinite(v)) continue;
        int gc = gen_counts ? gen_counts[i] : 0;
        bool in_p = prompt_present ? (prompt_present[i] != 0) : false;
        if (rep_pen != 1.0f && (in_p || gc > 0)) {
            v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
        }
        if (gc > 0 && (pres_pen != 0.0f || freq_pen != 0.0f)) {
            v -= pres_pen + freq_pen * static_cast<float>(gc);
        }
        logits[i] = v;
    }
}

// Build exact full-vocabulary probability distribution from raw (post-penalty) logits[0..V-1].
// Zero artificial candidate cap: supports top_k=0 (full V), arbitrary top_k, top_p, min_p.
inline FullVocabDist build_full_vocab_dist(const float* logits, int V, const SamplerParams& sp) {
    FullVocabDist d;
    d.vocab_size = V;
    d.dense_probs.assign(static_cast<size_t>(V), 0.0f);

    // 1. Find global argmax (tie-break: smaller token ID)
    float max_raw = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (int i = 0; i < V; i++) {
        float v = logits[i];
        if (v > max_raw) {
            max_raw = v;
            best_id = i;
        }
    }
    d.top1_id = best_id;
    d.top1_logit = max_raw;

    if (sp.temperature <= 1e-5f || !std::isfinite(max_raw)) {
        d.active_ids = {best_id};
        d.active_probs = {1.0f};
        d.dense_probs[best_id] = 1.0f;
        return d;
    }

    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    const double max_s = static_cast<double>(max_raw) * inv_t;

    // 2. min_p cutoff in scaled-logit space: exp(s - max_s) >= min_p  <=>  s >= max_s + log(min_p)
    const bool use_min_p = (sp.min_p > 0.0f);
    const double min_p_thresh = use_min_p ? (max_s + std::log(static_cast<double>(sp.min_p)))
                                          : -std::numeric_limits<double>::infinity();

    const bool use_topk = (sp.top_k > 0 && sp.top_k < V);
    const bool use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

    // Fast path: no top_k and no top_p -> single O(V) pass, NO sorting needed!
    if (!use_topk && !use_topp) {
        double sum_e = 0.0;
        std::vector<double> exps(static_cast<size_t>(V), 0.0);
        d.active_ids.reserve(use_min_p ? 256 : static_cast<size_t>(V));
        for (int i = 0; i < V; i++) {
            float raw = logits[i];
            if (!(raw > -1e30f)) continue;
            double s = static_cast<double>(raw) * inv_t;
            if (use_min_p && i != best_id && s < min_p_thresh) continue;
            double e = std::exp(s - max_s);
            exps[i] = e;
            sum_e += e;
            d.active_ids.push_back(i);
        }
        if (sum_e <= 0.0 || d.active_ids.empty()) {
            d.active_ids = {best_id};
            d.active_probs = {1.0f};
            d.dense_probs[best_id] = 1.0f;
            return d;
        }
        const double inv_sum = 1.0 / sum_e;
        d.active_probs.resize(d.active_ids.size());
        for (size_t idx = 0; idx < d.active_ids.size(); idx++) {
            int32_t id = d.active_ids[idx];
            float p = static_cast<float>(exps[id] * inv_sum);
            d.active_probs[idx] = p;
            d.dense_probs[id] = p;
        }
        return d;
    }

    // General path (top_k and/or top_p active):
    // Collect all tokens surviving min_p & finite check.
    struct Cand {
        int32_t id;
        float scaled;
    };
    auto cmp_desc = [](const Cand& a, const Cand& b) {
        return (a.scaled > b.scaled) || (a.scaled == b.scaled && a.id < b.id);
    };

    std::vector<Cand> cands;
    cands.reserve(use_min_p ? 1024 : static_cast<size_t>(V));
    for (int i = 0; i < V; i++) {
        float raw = logits[i];
        if (!(raw > -1e30f)) continue;
        double s = static_cast<double>(raw) * inv_t;
        if (use_min_p && i != best_id && s < min_p_thresh) continue;
        cands.push_back({i, static_cast<float>(s)});
    }
    if (cands.empty()) {
        d.active_ids = {best_id};
        d.active_probs = {1.0f};
        d.dense_probs[best_id] = 1.0f;
        return d;
    }

    // 3. Apply top_k (O(N) nth_element!)
    if (use_topk && static_cast<int>(cands.size()) > sp.top_k) {
        std::nth_element(cands.begin(), cands.begin() + sp.top_k, cands.end(), cmp_desc);
        cands.resize(static_cast<size_t>(sp.top_k));
    }

    // 4. Apply top_p (nucleus) on the exact surviving set
    if (use_topp && cands.size() > 1) {
        // Compute exact denominator across ALL surviving candidates BEFORE top_p truncation
        // (matching vLLM V1: softmax over post-min_p & post-top_k logits, then cumsum >= top_p).
        double sum_all = 0.0;
        for (const auto& c : cands) {
            sum_all += std::exp(static_cast<double>(c.scaled) - max_s);
        }
        const double target_mass = static_cast<double>(sp.top_p) * sum_all;

        // If candidate set is large (> 4096), use a 1024-bin exact threshold partition so we ONLY
        // sort the single boundary bin `cut_bin` instead of all 262K items!
        if (cands.size() > 4096) {
            constexpr int NBINS = 1024;
            constexpr double MAX_D = 64.0;
            constexpr double INV_W = NBINS / MAX_D;
            double bin_mass[NBINS + 1]{};
            for (const auto& c : cands) {
                double delta = max_s - static_cast<double>(c.scaled);
                int b = (delta <= 0.0) ? 0 : ((delta >= MAX_D) ? NBINS : static_cast<int>(delta * INV_W));
                bin_mass[b] += std::exp(-delta);
            }
            double acc = 0.0;
            int cut_bin = NBINS;
            for (int b = 0; b <= NBINS; b++) {
                if (acc + bin_mass[b] >= target_mass) {
                    cut_bin = b;
                    break;
                }
                acc += bin_mass[b];
            }
            // Partition into: strictly above cut_bin (all kept, no sort needed!),
            // equal to cut_bin (only these need sorting!), and strictly below (discarded!).
            std::vector<Cand> above, boundary;
            above.reserve(4096);
            boundary.reserve(1024);
            for (const auto& c : cands) {
                double delta = max_s - static_cast<double>(c.scaled);
                int b = (delta <= 0.0) ? 0 : ((delta >= MAX_D) ? NBINS : static_cast<int>(delta * INV_W));
                if (b < cut_bin) above.push_back(c);
                else if (b == cut_bin) boundary.push_back(c);
            }
            std::sort(boundary.begin(), boundary.end(), cmp_desc);
            double cum = acc;
            size_t bkeep = 0;
            for (; bkeep < boundary.size(); bkeep++) {
                cum += std::exp(static_cast<double>(boundary[bkeep].scaled) - max_s);
                if (cum >= target_mass) {
                    bkeep++;
                    break;
                }
            }
            if (above.empty() && bkeep < 1 && !boundary.empty()) bkeep = 1;
            above.insert(above.end(), boundary.begin(), boundary.begin() + static_cast<ptrdiff_t>(bkeep));
            cands.swap(above);
        } else {
            std::sort(cands.begin(), cands.end(), cmp_desc);
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < cands.size(); keep++) {
                cum += std::exp(static_cast<double>(cands[keep].scaled) - max_s);
                if (cum >= target_mass) {
                    keep++;
                    break;
                }
            }
            if (keep < 1) keep = 1;
            if (keep < cands.size()) cands.resize(keep);
        }
    } else {
        // Sort small sets for deterministic CDF order; for huge sets (no top_p) preserve id order!
        if (cands.size() <= 4096) std::sort(cands.begin(), cands.end(), cmp_desc);
    }

    // 5. Final exact renormalization over surviving tokens
    double z = 0.0;
    std::vector<double> w(cands.size());
    for (size_t i = 0; i < cands.size(); i++) {
        double e = std::exp(static_cast<double>(cands[i].scaled) - max_s);
        w[i] = e;
        z += e;
    }
    const double inv_z = 1.0 / std::max(1e-300, z);
    d.active_ids.resize(cands.size());
    d.active_probs.resize(cands.size());
    for (size_t i = 0; i < cands.size(); i++) {
        int32_t id = cands[i].id;
        float p = static_cast<float>(w[i] * inv_z);
        d.active_ids[i] = id;
        d.active_probs[i] = p;
        d.dense_probs[id] = p;
    }
    return d;
}

// Random number of (seed, position in the answer, token): a fixed function, so a token never depends on drafts, batch or timing.
inline double noise01(uint64_t seed, int64_t idx, int32_t tok) {
    auto mix = [](uint64_t z) { z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); };
    return static_cast<double>(mix(mix(mix(seed) ^ static_cast<uint64_t>(idx)) ^ static_cast<uint32_t>(tok)) >> 11) * 0x1.0p-53;
}
// Exact draw from the distribution (exponential race: the token with the smallest -log(1-u)/p wins). -log(1-u) >= u, so most tokens are dismissed without a logarithm.
inline int32_t sample_at(const int32_t* ids, const float* probs, size_t n, uint64_t seed, int64_t idx, int32_t dflt) {
    double best = std::numeric_limits<double>::infinity(); int32_t id = dflt;
    for (size_t i = 0; i < n; i++) {
        const double p = probs[i]; if (!(p > 0.0)) continue;
        const double u = noise01(seed, idx, ids[i]); if (u > best * p) continue;
        const double e = -std::log1p(-u) / p; if (e < best || (e == best && ids[i] < id)) { best = e; id = ids[i]; }
    }
    return id;
}
inline int32_t sample_at(const FullVocabDist& d, uint64_t seed, int64_t idx) { return sample_at(d.active_ids.data(), d.active_probs.data(), d.active_ids.size(), seed, idx, d.top1_id); }

inline int32_t sample_from_full_dist(const FullVocabDist& d, std::mt19937_64& rng) {
    if (d.active_ids.empty()) return d.top1_id;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.active_ids.size(); i++) {
        acc += static_cast<double>(d.active_probs[i]);
        if (r <= acc || i + 1 == d.active_ids.size()) return d.active_ids[i];
    }
    return d.active_ids.back();
}

// Exact full-vocabulary residual distribution sample: norm(max(0, p(x) - q(x))) across ALL 262,144 tokens!
inline int32_t sample_residual_full_dist(const FullVocabDist& p, const FullVocabDist& q, std::mt19937_64& rng) {
    const size_t n = p.active_ids.size();
    std::vector<double> res(n);
    double z = 0.0;
    for (size_t i = 0; i < n; i++) {
        int32_t id = p.active_ids[i];
        double diff = static_cast<double>(p.active_probs[i]) - static_cast<double>(q.prob_of(id));
        if (diff > 0.0) {
            res[i] = diff;
            z += diff;
        } else {
            res[i] = 0.0;
        }
    }
    if (z <= 1e-15) return sample_from_full_dist(p, rng);
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += res[i];
        if (r <= acc || i + 1 == n) return p.active_ids[i];
    }
    return p.top1_id;
}

}  // namespace nc422
