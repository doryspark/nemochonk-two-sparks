#pragma once
// R07 V7.6 "native" expert layout: lossless in-memory rearrangement of an MXFP4 expert, no entropy coding of weights.
//   [w1 raw 5505024][s1 packed][s2 packed][224 x {alive mask, rank}][alive W2 columns, 768 B each][sign bits of dead columns, 192 B each]
// A "dead" W2 column holds only +0/-0: it is never read for inference, but its 1536 sign bits are kept so the layout stays bit-exact.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

namespace nc422 {
static constexpr uint32_t NAT_W = 5505024u, NAT_S = 344064u, NAT_META = 224u * 8u;

// R08 scale format (lossless, read by the kernels directly): scales of one row differ by little, so a run of scales is a base byte plus 2-bit steps.
//   s1: [7168 bases][7168 x 12 bytes of codes (48 scales)][exceptions, 48 raw bytes each]; base 0x80 = exception, its first code word is the index
//   s2: [1536 rows][4 quarters] x 16 bytes {112 bits of codes (56 scales), base, exception flag}[exceptions, 56 raw bytes each]; exception: first word is the index
static constexpr uint32_t NAT_P1 = 7168u * 13u, NAT_P2 = 1536u * 64u;
inline bool nat_run(const uint8_t* v, int n, int top, uint8_t& lo) { uint8_t a = 255, b = 0; for (int i = 0; i < n; i++) { if (v[i] < a) a = v[i]; if (v[i] > b) b = v[i]; } lo = a; return b - a <= 3 && a < top; }
inline uint32_t nat_exc1(const uint8_t* s) { uint32_t n = 0; uint8_t lo; for (int r = 0; r < 7168; r++) n += !nat_run(s + r * 48, 48, 0x80, lo); return n; }
inline uint32_t nat_exc2(const uint8_t* s) { uint32_t n = 0; uint8_t lo; for (int r = 0; r < 6144; r++) n += !nat_run(s + r * 56, 56, 253, lo); return n; }
inline void nat_pack1(const uint8_t* s, uint8_t* o) {
    uint32_t x = 0; uint8_t* c = o + 7168;
    for (int r = 0; r < 7168; r++, s += 48, c += 12) { uint8_t lo; std::memset(c, 0, 12);
        if (nat_run(s, 48, 0x80, lo)) { o[r] = lo; for (int i = 0; i < 48; i++) c[i >> 2] |= static_cast<uint8_t>((s[i] - lo) << (2 * (i & 3))); }
        else { o[r] = 0x80; std::memcpy(c, &x, 4); std::memcpy(o + NAT_P1 + static_cast<size_t>(x++) * 48, s, 48); } }
}
inline void nat_pack2(const uint8_t* s, uint8_t* o) {
    uint32_t x = 0; uint8_t* c = o;
    for (int r = 0; r < 6144; r++, s += 56, c += 16) { uint8_t lo; std::memset(c, 0, 16);
        if (nat_run(s, 56, 253, lo)) { c[14] = lo; for (int i = 0; i < 56; i++) c[i >> 2] |= static_cast<uint8_t>((s[i] - lo) << (2 * (i & 3))); }
        else { c[15] = 1; std::memcpy(c, &x, 4); std::memcpy(o + NAT_P2 + static_cast<size_t>(x++) * 56, s, 56); } }
}
inline uint8_t nat_get1(const uint8_t* o, int r, int i) { const uint8_t* c = o + 7168 + r * 12; uint32_t x; std::memcpy(&x, c, 4); return o[r] == 0x80 ? o[NAT_P1 + static_cast<size_t>(x) * 48 + i] : static_cast<uint8_t>(o[r] + ((c[i >> 2] >> (2 * (i & 3))) & 3)); }
inline uint8_t nat_get2(const uint8_t* o, int q, int i) { const uint8_t* c = o + q * 16; uint32_t x; std::memcpy(&x, c, 4); return c[15] ? o[NAT_P2 + static_cast<size_t>(x) * 56 + i] : static_cast<uint8_t>(c[14] + ((c[i >> 2] >> (2 * (i & 3))) & 3)); }
// host copy of batch_unpack_scales_kernel
inline void nat_decode_scales(const uint8_t* s, uint8_t* out) {
    uint32_t tb[256]; std::memcpy(tb, s, 1024);
    for (int j = 0; j < 42; j++) { uint32_t pos, a[32]; std::memcpy(&pos, s + 1024 + 4 * j, 4); std::memcpy(a, s + pos, 128); pos += 128;
        for (int t = 0; t < 256; t++) for (int l = 0; l < 32; l++) { const uint32_t c = tb[a[l] & 255]; a[l] = (a[l] >> 8) * ((c >> 8) & 511) + (c >> 17); out[32 * (j * 256 + t) + l] = static_cast<uint8_t>(c); if (a[l] < 8388608u) a[l] = (a[l] << 8) | s[pos++]; } }
}

// The 192 words of a used W2 column are stored rotated left by 2 + 8 * (column & 3): the kernels then merge four columns before they shift.
inline void nat_rot(uint8_t* col, int c, bool back) { const int s = back ? 30 - 8 * (c & 3) : 2 + 8 * (c & 3); uint32_t w[192]; std::memcpy(w, col, 768); for (uint32_t& x : w) x = (x << s) | (x >> (32 - s)); std::memcpy(col, w, 768); }

struct NatLayout {            // offsets relative to blob start
    uint32_t s1_off, s2_off, meta_off, w2_off, n_alive, sign_off, total, meta1_off;      // meta1: 224 x {mask, rank} of the W1 rows that are computed (R10)
    uint32_t n_rows = 7168u, nb = 7168u, p1 = NAT_P1, save = 0, gid = 0, exc2 = 0;      // save: only the computed W1 rows are in memory, in the order of meta1 (r10_save.hpp); s1: codes at nb, exceptions at p1
};

inline NatLayout nat_layout(uint32_t n_alive, uint32_t exc1, uint32_t exc2) {
    NatLayout L{};
    auto pad = [](uint32_t v) { return (v + 127u) & ~127u; };
    L.n_alive = n_alive; L.exc2 = exc2;
    L.s1_off = NAT_W;
    L.s2_off = L.s1_off + pad(NAT_P1 + exc1 * 48u);
    L.meta_off = L.s2_off + pad(NAT_P2 + exc2 * 56u);
    L.meta1_off = L.meta_off + NAT_META;
    L.w2_off = L.meta1_off + NAT_META;
    L.sign_off = L.w2_off + n_alive * 768u;
    L.total = (L.sign_off + (7168u - n_alive) * 192u + 127u) & ~127u;
    return L;
}

inline uint32_t nat_count_alive(const uint8_t* w2 /*row-major nibbles*/, uint32_t mask[224]) {
    std::vector<uint8_t> any(3584, 0);
    for (int r = 0; r < 1536; r++) for (int b = 0; b < 3584; b++) any[b] |= w2[static_cast<size_t>(r) * 3584 + b];
    uint32_t n = 0;
    for (int g = 0; g < 224; g++) { mask[g] = 0; for (int c = 0; c < 32; c++) if ((any[g * 16 + c / 2] >> (4 * (c & 1))) & 7) { mask[g] |= 1u << c; n++; } }
    return n;
}

// R10, the official rule for the scale of 32 activations: the largest of all 32 counts, also of neurons whose W2 column is +-0 ("unused"). Their W1 rows are tiny (norm at most 0.023 over all
// 18,432 experts), so only the rows with a norm above nat_tau are computed with the used ones; the kernels prove for the others that they cannot raise the scale, or compute the whole group.
// nat_tau < 0: every row is computed (reference).
inline float nat_tau = 1e-5f;
inline double nat_row_norm(const uint8_t* raw, int n) {      // Euclidean norm of one W1 row
    static const double Q[8] = {0.0, 0.25, 1.0, 2.25, 4.0, 9.0, 16.0, 36.0}; const uint8_t *w = raw + static_cast<size_t>(n) * 768, *s = raw + NAT_W + static_cast<size_t>(n) * 48; double q = 0.0;
    for (int b = 0; b < 48; b++) { double u = 0.0; for (int j = 0; j < 16; j++) { const uint8_t x = w[b * 16 + j]; u += Q[x & 7] + Q[(x >> 4) & 7]; } q += std::ldexp(u, 2 * (static_cast<int>(s[b]) - 127)); }
    return std::sqrt(q);
}
inline void nat_rows(const uint8_t* raw, const uint32_t mask[224], uint32_t meta1[448]) {
    uint32_t rank = 0;
    for (int g = 0; g < 224; g++) { uint32_t m = mask[g]; for (int c = 0; c < 32; c++) if (!((m >> c) & 1u) && (nat_tau < 0.0f || nat_row_norm(raw, g * 32 + c) > static_cast<double>(nat_tau))) m |= 1u << c; meta1[2 * g] = m; meta1[2 * g + 1] = rank; rank += __builtin_popcount(m); }
}

// raw = decoded expert [w1][s1][w2][s2]
inline void nat_build(const uint8_t* raw, const uint32_t mask[224], const NatLayout& L, uint8_t* out) {
    const uint8_t *w2 = raw + NAT_W + NAT_S, *s2 = w2 + NAT_W;
    std::memcpy(out, raw, NAT_W);
    nat_pack1(raw + NAT_W, out + L.s1_off); nat_pack2(s2, out + L.s2_off);
    uint32_t meta[448], rank = 0;
    for (int g = 0; g < 224; g++) { meta[2 * g] = mask[g]; meta[2 * g + 1] = rank; rank += __builtin_popcount(mask[g]); }
    std::memcpy(out + L.meta_off, meta, NAT_META);
    nat_rows(raw, mask, meta); std::memcpy(out + L.meta1_off, meta, NAT_META);
    uint8_t* w2c = out + L.w2_off;
    std::memset(w2c, 0, L.total - L.w2_off);
    uint8_t* sg = out + L.sign_off;
    std::vector<int32_t> idx(7168, -1);
    for (int c = 0, k = 0, m = 0; c < 7168; c++) idx[c] = ((mask[c >> 5] >> (c & 31)) & 1u) ? k++ : -1 - m++;
    for (int r0 = 0; r0 < 1536; r0 += 64)       // small row tiles keep the scatter cache-friendly
        for (int c = 0; c < 7168; c++) { const int k = idx[c];
            if (k < 0) { uint8_t* q = sg + static_cast<size_t>(-1 - k) * 192; for (int r = r0; r < r0 + 64; r++) q[r >> 3] |= static_cast<uint8_t>(((w2[static_cast<size_t>(r) * 3584 + (c >> 1)] >> (4 * (c & 1) + 3)) & 1) << (r & 7)); continue; }
            uint8_t* o = w2c + static_cast<size_t>(k) * 768;
            for (int r = r0; r < r0 + 64; r++) o[r >> 1] |= static_cast<uint8_t>(((w2[static_cast<size_t>(r) * 3584 + (c >> 1)] >> (4 * (c & 1))) & 15) << (4 * (r & 1))); }
    for (int c = 0; c < 7168; c++) if (idx[c] >= 0) nat_rot(w2c + static_cast<size_t>(idx[c]) * 768, c, false);
}

// Full inverse check: everything in the native blob must reproduce the verified raw expert bit for bit.
inline bool nat_verify(const uint8_t* raw, const NatLayout& L, const uint8_t* nb) {
    const uint8_t *w2 = raw + NAT_W + NAT_S, *s2 = w2 + NAT_W;
    if (std::memcmp(nb, raw, NAT_W)) return false;
    for (int r = 0; r < 7168; r++) for (int i = 0; i < 48; i++) if (nat_get1(nb + L.s1_off, r, i) != raw[NAT_W + r * 48 + i]) return false;
    for (int q = 0; q < 6144; q++) for (int i = 0; i < 56; i++) if (nat_get2(nb + L.s2_off, q, i) != s2[q * 56 + i]) return false;
    std::vector<uint8_t> back(NAT_W, 0);
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(nb + L.meta_off);
    std::vector<int32_t> cols, dead; cols.reserve(L.n_alive);
    for (int g = 0; g < 224; g++) { if (meta[2 * g + 1] != cols.size()) return false; for (int c = 0; c < 32; c++) ((meta[2 * g] >> c) & 1u ? cols : dead).push_back(g * 32 + c); }
    if (cols.size() != L.n_alive) return false;
    { const uint32_t* m1 = reinterpret_cast<const uint32_t*>(nb + L.meta1_off); uint32_t rank = 0; for (int g = 0; g < 224; g++) { if ((meta[2 * g] & ~m1[2 * g]) || m1[2 * g + 1] != rank) return false; rank += __builtin_popcount(m1[2 * g]); } }
    std::vector<uint8_t> w2c(nb + L.w2_off, nb + L.w2_off + cols.size() * 768);
    for (size_t k = 0; k < cols.size(); k++) nat_rot(w2c.data() + k * 768, cols[k], true);
    for (int r0 = 0; r0 < 1536; r0 += 64)
        for (size_t k = 0; k < cols.size(); k++) { const int c = cols[k]; const uint8_t* o = w2c.data() + k * 768;
            for (int r = r0; r < r0 + 64; r++) back[static_cast<size_t>(r) * 3584 + (c >> 1)] |= static_cast<uint8_t>(((o[r >> 1] >> (4 * (r & 1))) & 15) << (4 * (c & 1))); }
    for (size_t m = 0; m < dead.size(); m++) { const int c = dead[m]; const uint8_t* q = nb + L.sign_off + m * 192;
        for (int r = 0; r < 1536; r++) back[static_cast<size_t>(r) * 3584 + (c >> 1)] |= static_cast<uint8_t>(((q[r >> 3] >> (r & 7)) & 1) << (4 * (c & 1) + 3)); }
    return std::memcmp(back.data(), w2, NAT_W) == 0;
}
}  // namespace nc422
