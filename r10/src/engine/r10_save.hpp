#pragma once
// R10, test version, off by default (NC422_SAVE=1): W1 rows that no output can use stay on the SSD.
// 27 % of all W1 rows belong to neurons whose W2 column is +-0, with a norm of at most nat_tau. They matter for one thing only: the common scale of their group of 32. The kernels prove for nearly
// every group and token that they cannot raise it (r10_rule.cuh). For the others the rows of the group are read back, compared with a checksum taken from the verified weights, and the whole group is computed.
// Also gone in this version: the signs of the +-0 columns (never read; the complete layout with them is built and verified first).
// File: expert k begins at k * SV_STRIDE; its rows in ascending order, each 768 bytes of weights and 48 bytes of scales. It is written when an expert's part does not have the right content yet.
#include <liburing.h>
#include <sys/mman.h>
#include <thread>
#include "canon.hpp"
#include "native_format.hpp"
namespace nc422 {
static constexpr size_t SV_ROW = 816, SV_STRIDE = 7168 * SV_ROW;      // = 1,428 pages of 4 KiB

// ---- layout: like nat_layout, with the computed rows only (order of meta1) and without the signs
inline NatLayout nat_layout_save(uint32_t n_alive, uint32_t n_rows, uint32_t exc1, uint32_t exc2) {
    NatLayout L{}; auto pad = [](uint32_t v) { return (v + 127u) & ~127u; };
    L.n_alive = n_alive; L.n_rows = n_rows; L.nb = (n_rows + 15u) & ~15u; L.p1 = L.nb + n_rows * 12u; L.save = 1;
    L.s1_off = pad(n_rows * 768u); L.s2_off = L.s1_off + pad(L.p1 + exc1 * 48u); L.meta_off = L.s2_off + pad(NAT_P2 + exc2 * 56u); L.meta1_off = L.meta_off + NAT_META; L.w2_off = L.meta1_off + NAT_META;
    L.sign_off = 0; L.total = (L.w2_off + n_alive * 768u + 127u) & ~127u; return L;
}
inline uint32_t nat_exc1_rows(const uint8_t* s, const uint32_t* meta1) { uint32_t n = 0; uint8_t lo; for (int r = 0; r < 7168; r++) if ((meta1[r >> 5 << 1] >> (r & 31)) & 1u) n += !nat_run(s + r * 48, 48, 0x80, lo); return n; }
// full: the complete layout F of the same expert, already verified
inline void nat_build_save(const uint8_t* raw, const NatLayout& F, const uint8_t* full, const NatLayout& L, uint8_t* out) {
    std::memset(out, 0, L.total); const uint32_t* m1 = reinterpret_cast<const uint32_t*>(full + F.meta1_off); uint8_t *s1 = out + L.s1_off; uint32_t k = 0, x = 0;
    for (int r = 0; r < 7168; r++) if ((m1[r >> 5 << 1] >> (r & 31)) & 1u) {
        std::memcpy(out + static_cast<size_t>(k) * 768, raw + static_cast<size_t>(r) * 768, 768); const uint8_t* s = raw + NAT_W + r * 48; uint8_t *c = s1 + L.nb + k * 12, lo;
        if (nat_run(s, 48, 0x80, lo)) { s1[k] = lo; for (int i = 0; i < 48; i++) c[i >> 2] |= static_cast<uint8_t>((s[i] - lo) << (2 * (i & 3))); }
        else { s1[k] = 0x80; std::memcpy(c, &x, 4); std::memcpy(s1 + L.p1 + static_cast<size_t>(x++) * 48, s, 48); }
        k++;
    }
    std::memcpy(out + L.s2_off, full + F.s2_off, L.w2_off - L.s2_off); std::memcpy(out + L.w2_off, full + F.w2_off, static_cast<size_t>(L.n_alive) * 768);
}
// Together with the rows in `gone` (in ascending order) every bit of the expert must be there again
inline bool nat_verify_save(const uint8_t* raw, const NatLayout& F, const uint8_t* full, const NatLayout& L, const uint8_t* nb, const uint8_t* gone, size_t n_gone) {
    if (L.n_alive != F.n_alive || L.w2_off - L.s2_off != F.w2_off - F.s2_off || std::memcmp(nb + L.s2_off, full + F.s2_off, L.w2_off - L.s2_off) || std::memcmp(nb + L.w2_off, full + F.w2_off, static_cast<size_t>(L.n_alive) * 768)) return false;
    const uint32_t *m1 = reinterpret_cast<const uint32_t*>(nb + L.meta1_off), *m = reinterpret_cast<const uint32_t*>(nb + L.meta_off); const uint8_t* s1 = nb + L.s1_off; uint32_t k = 0, q = 0;
    for (int g = 0; g < 224; g++) { if (m[2 * g] & ~m1[2 * g]) return false; if (m1[2 * g + 1] != k) return false;
        for (int c = 0; c < 32; c++) { const int r = g * 32 + c; const uint8_t *w = raw + static_cast<size_t>(r) * 768, *s = raw + NAT_W + r * 48;
            if ((m1[2 * g] >> c) & 1u) {
                if (k >= L.n_rows || std::memcmp(nb + static_cast<size_t>(k) * 768, w, 768)) return false; const uint8_t* d = s1 + L.nb + k * 12; uint32_t x; std::memcpy(&x, d, 4);
                for (int i = 0; i < 48; i++) if ((s1[k] == 0x80 ? s1[L.p1 + static_cast<size_t>(x) * 48 + i] : static_cast<uint8_t>(s1[k] + ((d[i >> 2] >> (2 * (i & 3))) & 3))) != s[i]) return false;
                k++;
            } else { if (q >= n_gone || std::memcmp(gone + q * SV_ROW, w, 768) || std::memcmp(gone + q * SV_ROW + 768, s, 48) || nat_row_norm(raw, r) > static_cast<double>(nat_tau)) return false; q++; } } }
    return k == L.n_rows && q == n_gone;
}

// ---- the rows on the SSD and the thread that brings them back
struct Saver {
    static constexpr uint32_t SLOTS = 2 * canon::SV_PART + 512, SLOT = canon::SV_SLOT, QD = 256;
    uint32_t CAP = 0;                                                    // longest list possible: every group of every row of a batch. Set by start()
    bool on = false; int node = 0, fd = -1; std::string dir; uint32_t n_exp = 0;
    std::vector<int32_t> key; std::vector<uint16_t> first; std::vector<uint64_t> sum; std::vector<float> gn;      // by place of the expert here: its number; [225] first row of every group in the file; [224] checksum, largest norm
    struct Plan { uint32_t rows, exc1; }; std::vector<Plan> plan; bool plan_new = false; std::atomic<uint64_t> written{0}, same{0}, left_out{0};
    canon::CanSave dev{}; uint8_t* stage = nullptr; canon::SaveBox* box = nullptr; uint32_t *want = nullptr, *slot = nullptr;
    std::vector<uint32_t> where, held; std::vector<uint8_t> ref; std::vector<uint64_t> use[2]; uint64_t tick = 0, now[2] = {0, 0}; uint32_t hand = 0; struct io_uring ring{}; std::thread th; std::atomic<bool> stop{false};
    std::atomic<uint64_t> calls{0}, groups{0}, unique{0}, reads{0}, wait_us{0}, worst_us{0}, parts{0};
    int test = 0;                                                        // NC422_SAVE_TEST (study): 1 a row comes back changed, 2 the wrong row, 3 a read fails; must all be noticed
    [[noreturn]] void die(const char* what) { std::fprintf(stderr, "FATAL: [SAVE] node %d: %s\n", node, what); std::fflush(stderr); std::_Exit(58); }

    ~Saver() { stop = true; if (th.joinable()) th.join(); }
    static uint64_t hash(const uint8_t* p, size_t n) {      // n: a multiple of 16
        uint64_t h[4] = {0x9E3779B97F4A7C15ull ^ n, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull}; const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
        for (size_t i = 0; i < n / 8; i++) { uint64_t& a = h[i & 3]; a = (a ^ w[i]) * 0x9FB21C651E98DF25ull; a ^= a >> 29; }
        uint64_t s = 0; for (uint64_t a : h) { s = (s ^ a) * 0xD6E8FEB86659FD93ull; s ^= s >> 32; } return s;
    }
    std::string path(const char* w) const { return dir + "/nc422_rows_node" + std::to_string(node) + w; }
    bool open(int nd, const char* d, int experts) {
        node = nd; dir = d; fd = ::open(path(".bin").c_str(), O_RDWR | O_CREAT | O_DIRECT | O_CLOEXEC, 0600); if (fd < 0) { std::fprintf(stderr, "[SAVE] node %d: no file in %s: %s\n", node, d, std::strerror(errno)); return false; }
        plan.assign(static_cast<size_t>(experts), Plan{0, 0}); if (FILE* f = std::fopen(path(".plan").c_str(), "rb")) { float t = -1; if (std::fread(&t, 4, 1, f) != 1 || t != nat_tau || std::fread(plan.data(), sizeof(Plan), plan.size(), f) != plan.size()) plan.assign(plan.size(), Plan{0, 0}); std::fclose(f); }
        on = true; return true;
    }
    void plan_done() { if (!plan_new) return; const std::string p = path(".plan"), t = p + ".new"; FILE* f = std::fopen(t.c_str(), "wb"); if (!f) return; const bool ok = std::fwrite(&nat_tau, 4, 1, f) == 1 && std::fwrite(plan.data(), sizeof(Plan), plan.size(), f) == plan.size(); if (std::fclose(f) == 0 && ok) std::rename(t.c_str(), p.c_str()); }
    void places(uint32_t n) { n_exp = n; key.assign(n, -1); first.assign(static_cast<size_t>(n) * 225, 0); sum.assign(static_cast<size_t>(n) * 224, 0); gn.assign(static_cast<size_t>(n) * 224, 0.0f); }
    // the rows that are not kept in memory -> buf (at least SV_STRIDE bytes, aligned to pages); norms, checksums, file. From several threads, one expert each.
    size_t take(uint32_t gid, int k, const uint8_t* raw, const uint32_t* meta1, uint8_t* buf, uint8_t* old) {
        size_t n = 0; key[gid] = k; uint16_t* f = &first[static_cast<size_t>(gid) * 225];
        for (int g = 0; g < 224; g++) { f[g] = static_cast<uint16_t>(n); double top = 0.0; const size_t a = n;
            for (int c = 0; c < 32; c++) if (!((meta1[2 * g] >> c) & 1u)) { const int r = g * 32 + c; std::memcpy(buf + n * SV_ROW, raw + static_cast<size_t>(r) * 768, 768); std::memcpy(buf + n * SV_ROW + 768, raw + NAT_W + r * 48, 48); top = std::max(top, nat_row_norm(raw, r)); n++; }
            gn[static_cast<size_t>(gid) * 224 + g] = static_cast<float>(top * 1.000001); if (n > a) sum[static_cast<size_t>(gid) * 224 + g] = hash(buf + a * SV_ROW, (n - a) * SV_ROW); }
        f[224] = static_cast<uint16_t>(n); const size_t by = (n * SV_ROW + 4095) & ~size_t(4095); std::memset(buf + n * SV_ROW, 0, by - n * SV_ROW); const off_t at = static_cast<off_t>(static_cast<uint64_t>(k) * SV_STRIDE);
        left_out += n; if (!by) return 0;
        size_t got = 0; while (got < by) { const ssize_t r = ::pread(fd, old + got, by - got, at + static_cast<off_t>(got)); if (r <= 0) { if (r < 0 && errno == EINTR) continue; break; } got += static_cast<size_t>(r); }
        if (got == by && std::memcmp(old, buf, by) == 0) { same += by; return n; }
        for (size_t o = 0; o < by;) { const ssize_t r = ::pwrite(fd, buf + o, by - o, at + static_cast<off_t>(o)); if (r <= 0) { if (r < 0 && errno == EINTR) continue; die("the file cannot be written"); } o += static_cast<size_t>(r); }
        written += by; return n;
    }
    void start(uint32_t rows) {      // rows: the largest batch
        CAP = rows * 224; plan_done(); ::fdatasync(fd); auto ck = [&](cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); die("no memory"); } };
        void* p = mmap(nullptr, static_cast<size_t>(SLOTS) * SLOT, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0); if (p == MAP_FAILED) die("no memory"); stage = static_cast<uint8_t*>(p);
        ck(cudaHostRegister(stage, static_cast<size_t>(SLOTS) * SLOT, cudaHostRegisterMapped), "stage"); ck(cudaHostGetDevicePointer((void**)(&dev.stage), stage, 0), "stage");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&box), 2 * sizeof(canon::SaveBox), cudaHostAllocMapped), "box"); std::memset(static_cast<void*>(box), 0, 2 * sizeof(canon::SaveBox)); ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev.box), box, 0), "box");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&want), static_cast<size_t>(CAP) * 8 * 2, cudaHostAllocMapped), "want"); ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev.want), want, 0), "want");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&slot), static_cast<size_t>(CAP) * 4 * 2, cudaHostAllocMapped), "slot"); ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev.slot), slot, 0), "slot");
        float* g = nullptr; ck(cudaMalloc(&g, gn.size() * 4), "norms"); ck(cudaMemcpy(g, gn.data(), gn.size() * 4, cudaMemcpyHostToDevice), "norms"); dev.gn = g; std::vector<float>().swap(gn); dev.cap = CAP;
        ck(cudaMalloc(&dev.cnt, 2 * 256 * 4), "count"); ck(cudaMemset(dev.cnt, 0, 2 * 256 * 4), "count");
        where.assign(static_cast<size_t>(n_exp) * 224, 0); held.assign(SLOTS, ~0u); ref.assign(SLOTS, 0); for (auto& u : use) u.assign(SLOTS, 0);
        if (int e = io_uring_queue_init(QD, &ring, 0); e < 0) die("no queue for the SSD"); if (const char* t = std::getenv("NC422_SAVE_TEST")) test = std::atoi(t);
        canon::moe_save(dev); th = std::thread([this] { serve(); });
        std::printf("[SAVE] node %d: %.2f GiB of W1 rows on the SSD (%.2f GiB written now), %u groups of them kept in memory after use\n", node, static_cast<double>(left_out) * SV_ROW / (1u << 30), static_cast<double>(written) / (1u << 30), SLOTS); std::fflush(stdout);
    }
    uint32_t pick() {      // a place that neither stream may still be reading
        for (uint32_t i = 0; i < 3 * SLOTS; i++) { const uint32_t h = hand; hand = (hand + 1) % SLOTS; if ((now[0] && use[0][h] == now[0]) || (now[1] && use[1][h] == now[1])) continue; if (ref[h]) { ref[h] = 0; continue; } return h; }
        die("no place for a group");      // cannot be: both streams together hold at most 2 x SV_PART places
    }
    void bring(int lane) {
        canon::SaveBox& b = box[lane]; const uint32_t all = b.count, sq = b.post; if (all > CAP) die("a wrong count");
        for (uint32_t part = 0; part * canon::SV_PART < all; part++) {      // more than one: only with made-up inputs so far
            if (part) { const auto t = std::chrono::steady_clock::now(); while (__atomic_load_n(&b.turn, __ATOMIC_ACQUIRE) != part) { if (stop) return; if (std::chrono::steady_clock::now() - t > std::chrono::seconds(30)) die("the GPU does not go on"); } }
            bring(lane, part * canon::SV_PART, std::min(all - part * canon::SV_PART, canon::SV_PART));
            __atomic_store_n(&b.ready, part + 1, __ATOMIC_RELEASE); if (!part) __atomic_store_n(&b.done, sq, __ATOMIC_RELEASE); __atomic_thread_fence(__ATOMIC_SEQ_CST); parts++;
        }
    }
    void bring(int lane, uint32_t from, uint32_t n) {
        const auto t0 = std::chrono::steady_clock::now(); const uint32_t* w = want + (static_cast<size_t>(lane) * CAP + from) * 2; uint32_t* o = slot + static_cast<size_t>(lane) * CAP + from; now[lane] = ++tick;
        struct Rd { uint32_t s, id; }; static std::vector<Rd> rd; rd.clear(); uint64_t uq = 0;
        for (uint32_t i = 0; i < n; i++) { const uint32_t id = (w[2 * i] >> 8) * 224 + (w[2 * i] & 255u); if ((w[2 * i] & 255u) >= 224 || id >= where.size()) die("a wrong request"); uint32_t s = where[id];
            if (!s) { s = pick() + 1; if (held[s - 1] != ~0u) where[held[s - 1]] = 0; held[s - 1] = id; where[id] = s; rd.push_back({s - 1, id}); }
            uq += use[lane][s - 1] != tick; use[lane][s - 1] = tick; ref[s - 1] = 1; o[i] = s - 1; }
        size_t sent = 0, done = 0; auto span = [&](const Rd& r, uint64_t& at, uint32_t& len, uint32_t& skew, uint32_t& by) { const uint32_t e = r.id / 224, g = r.id % 224; const uint16_t* f = &first[static_cast<size_t>(e) * 225]; const uint64_t a = static_cast<uint64_t>(key[e]) * SV_STRIDE + f[g] * SV_ROW; by = static_cast<uint32_t>((f[g + 1] - f[g]) * SV_ROW); skew = static_cast<uint32_t>(a & 4095); at = a - skew; len = (skew + by + 4095) & ~4095u; };
        auto good = [&](const Rd& r, bool first_try) { uint64_t at; uint32_t len, skew, by; span(r, at, len, skew, by); uint8_t* p = stage + static_cast<size_t>(r.s) * SLOT + skew; if (test && reads > 20 && (first_try || test == 3)) { if (test == 1) p[by / 2] ^= 1; else if (test == 2 && by > SV_ROW) std::memmove(p, p + SV_ROW, SV_ROW); else if (test == 3) return false; } return hash(p, by) == sum[r.id]; };
        while (done < rd.size()) {
            while (sent < rd.size() && sent - done < QD) { struct io_uring_sqe* q = io_uring_get_sqe(&ring); if (!q) break; uint64_t at; uint32_t len, skew, by; span(rd[sent], at, len, skew, by); io_uring_prep_read(q, fd, stage + static_cast<size_t>(rd[sent].s) * SLOT, len, at); io_uring_sqe_set_data64(q, sent); sent++; }
            io_uring_submit(&ring); struct io_uring_cqe* c = nullptr; while (io_uring_peek_cqe(&ring, &c) == 0 && c) {
                const Rd r = rd[io_uring_cqe_get_data64(c)]; const int got = c->res; io_uring_cqe_seen(&ring, c); done++; uint64_t at; uint32_t len, skew, by; span(r, at, len, skew, by); reads++;
                if (got < static_cast<int>(skew + by) || !good(r, true)) {      // once more, on its own
                    std::fprintf(stderr, "[SAVE] node %d: group %u of expert %d came back wrong (%d bytes), reading it again\n", node, r.id % 224, key[r.id / 224], got); size_t a = 0; while (a < len) { const ssize_t z = ::pread(fd, stage + static_cast<size_t>(r.s) * SLOT + a, len - a, static_cast<off_t>(at + a)); if (z <= 0) { if (z < 0 && errno == EINTR) continue; break; } a += static_cast<size_t>(z); }
                    if (a < skew + by || !good(r, false)) die("weights cannot be read back; no answer is given with unproved results"); }
                c = nullptr; }
        }
        const uint64_t us = static_cast<uint64_t>(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); calls++; groups += n; unique += uq; wait_us += us; if (us > worst_us) worst_us = us;
    }
    void serve() {
        uint32_t seen[2] = {0, 0}; auto last = std::chrono::steady_clock::now(); uint32_t idle = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            bool any = false; for (int l = 0; l < 2; l++) { const uint32_t p = __atomic_load_n(&box[l].post, __ATOMIC_ACQUIRE); if (p != seen[l]) { seen[l] = p; bring(l); any = true; } }
            if (any) { idle = 0; last = std::chrono::steady_clock::now(); continue; }
            if (++idle % 256) { asm volatile("yield"); continue; }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count(); if (s > 0.05) std::this_thread::sleep_for(std::chrono::microseconds(s > 2.0 ? 200 : 20));
        }
    }
    std::string status() const { char s[400]; if (!on) return "\"saving\":{\"on\":false}"; std::snprintf(s, sizeof s, "\"saving\":{\"on\":true,\"rows_GiB\":%.2f,\"calls\":%llu,\"parts\":%llu,\"groups\":%llu,\"different\":%llu,\"reads\":%llu,\"wait_ms\":%.1f,\"longest_ms\":%.2f}", static_cast<double>(left_out) * SV_ROW / (1u << 30), (unsigned long long)calls, (unsigned long long)parts, (unsigned long long)groups, (unsigned long long)unique, (unsigned long long)reads, static_cast<double>(wait_us) / 1000, static_cast<double>(worst_us) / 1000); return s; }
};
}  // namespace nc422
