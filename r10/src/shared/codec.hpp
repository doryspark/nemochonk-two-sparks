#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <openssl/sha.h>

namespace nc422 {

constexpr uint32_t ITEM_BYTES = 11698176u;
constexpr uint32_t W_BYTES = 5505024u;
constexpr uint32_t S_BYTES = 344064u;

inline void sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    SHA256(reinterpret_cast<const unsigned char*>(data), len, out);
}

inline bool sha256_eq(const uint8_t a[32], const uint8_t b[32]) {
    return std::memcmp(a, b, 32) == 0;
}

// Exact bit-lossless inverse of R03 planes encoding (for BF16 dense/vision & MTP bank scales).
inline int decode_planes(const uint8_t* in, uint32_t size, uint8_t* out, uint32_t count, int bf) {
    if (count == 0 || (count % 128) || count > 5767168u || size > 12582912u) return 1;
    const uint32_t groups = count / 128u;
    const uint32_t cursor = (groups * 4u + 15u) & ~15u;
    if (cursor > size) return 2;
    for (uint32_t k = groups * 4u; k < cursor; k++) {
        if (in[k]) return 3;
    }
    for (uint32_t g = 0; g < groups; g++) {
        uint32_t v;
        std::memcpy(&v, in + g * 4u, 4);
        uint32_t low = v & 255u;
        uint32_t width = (v >> 8) & 15u;
        uint32_t offset = (v >> 12) * 16u;
        uint32_t expected = size;
        if (g + 1 < groups) {
            uint32_t next;
            std::memcpy(&next, in + 4u * g + 4u, 4);
            expected = (next >> 12) * 16u;
        }
        if (offset < cursor || (!g && offset != cursor) || width > 8u ||
            offset + 128u * bf + 16u * width > size ||
            offset + 128u * bf + 16u * width != expected) {
            return 4;
        }
        const uint8_t* start = in + offset;
        for (uint32_t row = 0; row < 4u; row++) {
            uint16_t exponent[32];
            for (uint32_t l = 0; l < 32u; l++) exponent[l] = static_cast<uint16_t>(low);
            for (uint32_t p = 0; p < width; p++) {
                uint32_t mask;
                std::memcpy(&mask, start + 128u * bf + 16u * p + 4u * row, 4);
                for (uint32_t l = 0; l < 32u; l++) {
                    exponent[l] += static_cast<uint16_t>(((mask >> l) & 1u) << p);
                }
            }
            for (uint32_t l = 0; l < 32u; l++) {
                uint32_t j = g * 128u + row * 32u + l;
                uint32_t e = exponent[l];
                if (e > 255u) return 5;
                if (bf) {
                    uint8_t signfrac = start[4u * l + row];
                    out[j * 2u] = static_cast<uint8_t>((signfrac & 127u) | (e << 7));
                    out[j * 2u + 1u] = static_cast<uint8_t>((signfrac & 128u) | (e >> 1));
                } else {
                    out[j + (j >= S_BYTES ? W_BYTES : 0u)] = static_cast<uint8_t>(e);
                }
            }
        }
    }
    return 0;
}

inline uint32_t get_u32(const uint8_t* p) {
    uint32_t x;
    std::memcpy(&x, p, 4);
    return x;
}

// Exact bit-lossless inverse of frozen 32-lane rANS expert layout.
// When parallel_streams is true, uses OpenMP across the 42/336 independent streams.
inline int unpack_rans(const uint8_t* src, uint32_t len, uint8_t* pair, int which, bool parallel_streams) {
    const bool sc = (which & 1) != 0;
    const uint32_t n = sc ? 42u : 336u;
    const uint32_t steps = sc ? 256u : 1024u;
    const uint32_t head = sc ? 1024u : 7040u;
    const uint32_t lower = head + 4u * n;
    constexpr uint32_t L = 8388608u;
    uint8_t* dst = pair + (sc ? W_BYTES : 0u);
    if (len < lower + 128u) return 1;
    int fail = 0;
    #pragma omp parallel for schedule(static) reduction(|:fail) if(parallel_streams)
    for (int j = 0; j < static_cast<int>(n); j++) {
        uint32_t pos = get_u32(src + head + 4u * j);
        uint32_t end = (j + 1 == static_cast<int>(n)) ? len : get_u32(src + head + 4u * j + 4u);
        if (pos < lower || (!j && pos != lower) || pos > end || end > len || end - pos < 128u || ((end | pos) & 3u)) {
            fail |= 2;
            continue;
        }
        uint32_t state[32];
        std::memcpy(state, src + pos, 128);
        pos += 128u;
        uint8_t symbols[32];
        const uint32_t* table_base = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t t = 0; t < steps; t++) {
            uint32_t g = static_cast<uint32_t>(j) * steps + t;
            uint32_t model = sc ? 0u : static_cast<uint32_t>(std::min(4, std::max(0, static_cast<int>(pair[W_BYTES + g]) - 117)));
            uint32_t mask = (which == 2) ? get_u32(src + 6144u + (g % 224u) * 4u) : 0u;
            for (int l = 0; l < 32; l++) {
                uint32_t a = state[l];
                uint32_t table = ((mask >> l) & 1u) ? 5u : model;
                uint32_t cell = table_base[(table << 8) + (a & 255u)];
                uint32_t freq = (cell >> 8) & 511u;
                uint32_t d = cell >> 17;
                symbols[l] = static_cast<uint8_t>(cell & 255u);
                if (a < L || a >= 0x80000000u || !freq || freq > 256u || d >= freq || (!sc && symbols[l] > 15u)) {
                    fail |= 4;
                }
                state[l] = (a >> 8) * freq + d;
            }
            if (sc) {
                std::memcpy(dst + 32u * g, symbols, 32);
            } else {
                uint8_t* out_p = dst + 16u * g;
                for (int l = 0; l < 16; l++) {
                    out_p[l] = static_cast<uint8_t>(symbols[2 * l] | (symbols[2 * l + 1] << 4));
                }
            }
            for (int l = 0; l < 32; l++) {
                if (state[l] < L) {
                    if (pos >= end) {
                        fail |= 8;
                        break;
                    }
                    state[l] = (state[l] << 8) | src[pos++];
                }
            }
        }
        for (uint32_t a : state) {
            if (a != L) fail |= 16;
        }
        uint32_t align = (j + 1 == static_cast<int>(n)) ? 127u : 3u;
        if (((pos + align) & ~align) != end) fail |= 32;
        while (pos < end) {
            if (src[pos++]) fail |= 64;
        }
    }
    return fail;
}

inline int decode_text4(const uint8_t* src, uint32_t len, uint8_t* out, bool parallel_streams = true) {
    if (len < 128u) return 256;
    int32_t sizes[4];
    std::memcpy(sizes, src, 16);
    for (int j = 16; j < 128; j++) {
        if (src[j]) return 257;
    }
    uint32_t off[4], size = 128u;
    for (int j = 0; j < 4; j++) {
        int n = sizes[j];
        int top = (j & 1) ? static_cast<int>(S_BYTES) : static_cast<int>(W_BYTES);
        if (!(n == -top || (n > 0 && n <= top)) || (n % 128 != 0)) return 258;
        off[j] = size;
        size += static_cast<uint32_t>(n < 0 ? -n : n);
    }
    if (size != len) return 259;
    const int order[4] = {1, 3, 0, 2};
    for (int j : order) {
        uint8_t* pair = out + (j / 2) * (W_BYTES + S_BYTES);
        if (sizes[j] < 0) {
            std::memcpy(pair + ((j & 1) ? W_BYTES : 0u), src + off[j], static_cast<size_t>(-sizes[j]));
        } else {
            int rc = unpack_rans(src + off[j], static_cast<uint32_t>(sizes[j]), pair, j, parallel_streams);
            if (rc) return rc;
        }
    }
    return 0;
}

inline int decode_bank(const uint8_t* src, uint32_t len, uint8_t* out) {
    if (len <= 2u * W_BYTES) return 300;
    std::memcpy(out, src, W_BYTES);
    std::memcpy(out + W_BYTES + S_BYTES, src + W_BYTES, W_BYTES);
    return decode_planes(src + 2u * W_BYTES, len - 2u * W_BYTES, out + W_BYTES, 2u * S_BYTES, 0);
}

}  // namespace nc422
