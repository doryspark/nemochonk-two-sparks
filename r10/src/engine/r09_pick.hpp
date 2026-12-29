#pragma once
// R09: random sampling without moving the whole vocabulary to the CPU. The winner of a draw is the token with the smallest -log(1-u)/p (full_sampler.hpp: sample_at); u is a fixed function of
// (seed, position, token). Each node lets its GPU find the few tokens that can win; the CPU decides among them with the formulas of full_sampler.hpp in double precision.
// Whenever rounding could matter the answer is "cannot tell" (-1) and the complete method runs, so the chosen token is always that of the complete method.
#include "full_sampler.hpp"
namespace nc422 {
constexpr int PICK_CAP = 512, PICK_BINS = 512; constexpr float PICK_W = 16.0f;                              // list per node and row; histogram of the distance to the best, 1/16 each
struct PickRow { uint64_t h; float inv_t, minp_d, mass; int32_t top_k, mode, li; };                         // mode 0: not sampled, 1: race over all tokens, 2: list of the most likely tokens
struct PickHead { float s[4]; int32_t id[4]; float v[4]; float mx, rest, cut; int32_t n; };                 // 64 bytes. s: scores relative to the best token of this node
struct PickCand { int32_t id; float v; };
inline uint64_t pick_mix(uint64_t z) { z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
inline PickRow pick_row(const SamplerParams& sp, uint64_t seed, int64_t idx, int V, int& lists) {
    PickRow r{}; r.h = pick_mix(pick_mix(seed) ^ static_cast<uint64_t>(idx)); r.li = -1; if (sp.temperature <= 1e-5f) return r;
    const bool k = sp.top_k > 0 && sp.top_k < V, p = sp.top_p > 0.0f && sp.top_p < 1.0f, m = sp.min_p > 0.0f;
    r.inv_t = static_cast<float>(1.0 / static_cast<double>(sp.temperature)); r.mode = k || p || m ? 2 : 1; if (r.mode == 2) r.li = lists++;
    r.top_k = k ? sp.top_k : 0; r.minp_d = m ? static_cast<float>(-std::log(static_cast<double>(sp.min_p))) + 0.01f : 0.0f; r.mass = p && !k && !m ? 0.4f * (1.0f - sp.top_p) : 0.0f;
    return r;
}
// H, L: heads and lists of both nodes for this row. best_id, best_v: best token of the whole vocabulary; tie: another token has the same value
inline int32_t pick_decide(const SamplerParams& sp, uint64_t seed, int64_t idx, int V, int32_t best_id, float best_v, bool tie, const PickHead* const H[2], const PickCand* const L[2]) {
    if (tie || !std::isfinite(best_v)) return -1;
    if (sp.temperature <= 1e-5f) return best_id;
    const double inv_t = 1.0 / static_cast<double>(sp.temperature), max_s = static_cast<double>(best_v) * inv_t;
    double e1 = std::numeric_limits<double>::infinity(), e2 = e1; int32_t w1 = -1; bool sure1 = true;
    auto race = [&](int32_t id, double w, bool sure) { const double e = -std::log1p(-noise01(seed, idx, id)) / w; if (e < e1) { e2 = e1; e1 = e; w1 = id; sure1 = sure; } else e2 = std::min(e2, e); };
    const bool use_k = sp.top_k > 0 && sp.top_k < V, use_p = sp.top_p > 0.0f && sp.top_p < 1.0f, use_m = sp.min_p > 0.0f;
    if (!use_k && !use_p && !use_m) {
        double lim = std::numeric_limits<double>::infinity();
        for (int n = 0; n < 2; n++) for (int i = 0; i < 4; i++) if (H[n]->id[i] >= 0) race(H[n]->id[i], std::exp(static_cast<double>(H[n]->v[i]) * inv_t - max_s), true);
        for (int n = 0; n < 2; n++) if (H[n]->id[3] >= 0) lim = std::min(lim, static_cast<double>(H[n]->s[3]) * std::exp(max_s - static_cast<double>(H[n]->mx) * inv_t));      // no other token has a smaller score
        return w1 >= 0 && e1 * 1.000001 < e2 && e1 * 1.001 < lim ? w1 : -1;
    }
    const double th = use_m ? max_s + std::log(static_cast<double>(sp.min_p)) : -std::numeric_limits<double>::infinity();
    // The complete method sorts and sums scaled values rounded to float. fr: largest change of a scaled value by that (tokens 80 below the best and more weigh nothing); mg: safe distance between two of them
    const double fr = (std::fabs(max_s) + 80.0) * 0x1p-24 * 1.01, mg = 1e-3 + 2.0 * fr; if (!(fr < 0.05)) return -1;
    double C = -std::numeric_limits<double>::infinity(), rest = 0, open = 0;                              // every token with a scaled value of C or more is listed. rest: weight of the others; open: the part of it that min_p may or may not remove
    for (int n = 0; n < 2; n++) { if (H[n]->n > PICK_CAP) return -1; C = std::max(C, static_cast<double>(H[n]->mx) * inv_t - static_cast<double>(H[n]->cut) + 1e-3); }
    struct It { float f; int32_t id; double s; }; It a[2 * PICK_CAP]; int m = 0;
    for (int n = 0; n < 2; n++) {
        for (int i = 0; i < H[n]->n; i++) {
            const PickCand& c = L[n][i]; if (!(c.v > -1e30f)) continue;
            const double s = static_cast<double>(c.v) * inv_t; if (use_m && c.id != best_id && s < th) continue;
            if (s >= C) a[m++] = It{static_cast<float>(s), c.id, s}; else rest += std::exp(s - max_s);
        }
        (use_m ? open : rest) += static_cast<double>(H[n]->rest) * std::exp(static_cast<double>(H[n]->mx) * inv_t - max_s);
    }
    bool whole = use_m && th >= C + 1e-3; rest += open; if (m == 0) return -1;                                           // whole: all tokens that pass so far are in a
    if (!use_k && !use_p) { if (!whole) return -1; for (int i = 0; i < m; i++) race(a[i].id, std::exp(a[i].s - max_s), true); return e1 * 1.000001 < e2 ? w1 : -1; }
    std::sort(a, a + m, [](const It& x, const It& y) { return x.f > y.f || (x.f == y.f && x.id < y.id); });
    if (use_k) { if (m > sp.top_k || (m == sp.top_k && !whole)) { if (a[sp.top_k - 1].s < C + mg) return -1; m = sp.top_k; whole = true; } else if (!whole) return -1; }
    double w[2 * PICK_CAP], sum = 0; for (int i = 0; i < m; i++) { w[i] = std::exp(static_cast<double>(a[i].f) - max_s); sum += w[i]; }
    if (!use_p || (whole && m == 1)) { if (!whole) return -1; for (int i = 0; i < m; i++) race(a[i].id, w[i], true); return e1 * 1.000001 < e2 ? w1 : -1; }
    if (whole) rest = open = 0;
    const double err = (1e-3 + 2.0 * fr) * rest + 1e-9 * (sum + rest), hi = static_cast<double>(sp.top_p) * (sum + rest) + err, lo = static_cast<double>(sp.top_p) * (sum + rest - open) - err; double cum = 0; int i = 0;      // the end of the kept part lies between lo and hi
    for (; i < m && (i == 0 || cum < hi); i++) { race(a[i].id, w[i], i == 0 || cum < lo); cum += w[i]; }
    if (!whole && (cum < hi || a[i - 1].s < C + mg)) return -1;                                 // the kept tokens may go on outside the list
    return sure1 && e1 * 1.000001 < e2 ? w1 : -1;
}
// The choice from all tokens that can matter (r09_head.cuh: draw_list), with their exact values. need: lower limit of the best value the list was made with, D: the assumed distance above it.
// best_id, best_v: best token. -1: cannot tell
inline bool draw_ok(const SamplerParams& sp, int V) { return !(sp.top_k > 0 && sp.top_k < V) && !(sp.top_p > 0.0f && sp.top_p < 1.0f); }
inline int32_t draw_decide(const SamplerParams& sp, bool on, uint64_t seed, int64_t idx, const PickCand* c, int n, float need, float D, int32_t& best_id, float& best_v) {
    best_id = -1; best_v = -std::numeric_limits<float>::infinity(); for (int i = 0; i < n; i++) if (c[i].v > best_v || (c[i].v == best_v && c[i].id < best_id)) best_v = c[i].v, best_id = c[i].id;
    if (best_id < 0 || !std::isfinite(best_v)) return -1; if (!on || sp.temperature <= 1e-5f) return best_id;
    const bool m = sp.min_p > 0.0f; if (m && !(best_v <= need + D)) return -1;
    const double inv_t = 1.0 / static_cast<double>(sp.temperature), max_s = static_cast<double>(best_v) * inv_t, th = m ? max_s + std::log(static_cast<double>(sp.min_p)) : -std::numeric_limits<double>::infinity();
    double e1 = std::numeric_limits<double>::infinity(), e2 = e1; int32_t w = -1;
    for (int i = 0; i < n; i++) { const double s = static_cast<double>(c[i].v) * inv_t; if (!(c[i].v > -1e30f) || (m && c[i].id != best_id && s < th)) continue; const double e = -std::log1p(-noise01(seed, idx, c[i].id)) / std::exp(s - max_s); if (e < e1) e2 = e1, e1 = e, w = c[i].id; else e2 = std::min(e2, e); }
    return e1 * 1.000001 < e2 ? w : -1;
}
}  // namespace nc422
