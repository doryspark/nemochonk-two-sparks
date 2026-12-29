#pragma once
// R09: drafts copied from the text so far (prompt and answer). Where the last tokens have stood before, what followed them there is proposed, up to DRAFT_MAX tokens; the main model checks every one as usual,
// so the answer never changes. Worth it when a text comes back almost unchanged (corrections, edits of programs). Decided by the driver only: the peer just sees longer drafts. Study: study/copy
#include <algorithm>
#include <cstdint>
#include <vector>
namespace nc422 {
struct CopyDraft {
    static constexpr int G = 8, BITS = 18, FULL = 64, WALK = 24;             // tokens of the hash, longest match looked at, places tried
    std::vector<int> h, prev, head; int off = -1;                             // off: distance of the copy in use (position - source)
    static uint32_t key(const int* p) { uint64_t z = 0; for (int i = 0; i < G; i++) z = (z ^ static_cast<uint32_t>(p[i])) * 0x9e3779b97f4a7c15ull, z ^= z >> 29; return static_cast<uint32_t>(z >> (64 - BITS)); }
    void clear() { h.clear(); prev.clear(); head.clear(); off = -1; }
    void push(const int* t, int n) {
        if (head.empty()) head.assign(size_t(1) << BITS, -1);
        for (int i = 0; i < n; i++) {                                         // the place becomes known once a token follows it
            const int e = static_cast<int>(h.size()); prev.push_back(-1); if (e >= G) { int& q = head[key(h.data() + e - G)]; prev[e] = q; q = e; } h.push_back(t[i]);
        }
    }
    int match(int p) const { const int e = static_cast<int>(h.size()); int m = 0; while (m < FULL && m < p && h[p - 1 - m] == h[e - 1 - m]) m++; return m; }
    // longest earlier occurrence of the last tokens -> its length (0: less than G), p: place of the token that followed. Equal lengths: the copy in use, then the latest
    int find(int& p) const {
        const int e = static_cast<int>(h.size()); p = -1; if (e < G + 1) return 0; int best = 0;
        if (off > 0 && off < e) { const int m = match(e - off); if (m >= G) best = m, p = e - off; }
        int q = head[key(h.data() + e - G)]; for (int i = 0; i < WALK && q >= 0 && best < FULL; i++, q = prev[q]) { const int m = match(q); if (m >= G && m > best) best = m, p = q; }
        return best;
    }
    int copy(int p, int n, int* out) { const int e = static_cast<int>(h.size()); off = e - p; for (int i = 0; i < n; i++) { out[i] = p + i < e ? h[p + i] : out[p + i - e]; if (out[i] >> 30 == 1) return i; } return n; }      // R10: image tokens are never drafts
};
}  // namespace nc422
