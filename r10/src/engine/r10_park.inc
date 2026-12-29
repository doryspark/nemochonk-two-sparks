    // R10: conversations on the SSD of each Spark. A frame holds one page of attention history of all layers, or the recurrent state after some token with the draft ring and the last hidden state. The file has no name:
    // it disappears with the engine. Node 1 decides; both nodes use the same frame numbers. What comes back is compared with a checksum of what was written.
    // On by itself: NC422_PARK_GB (most per node, 200; 0: off), NC422_PARK_FREE_GB (stays free on the disk, 100) and NC422_PARK_DIR (home directory). When the disk has less room the limit is lowered, also later on. A conversation is written while it is kept in memory, so giving up its memory costs nothing later.
    struct ParkIo { int fd = -1; size_t frame = 0, page = 0; uint8_t* buf[2] = {}; int at = 0; std::future<bool> job[2]; int64_t fr[2] = {-1, -1}; std::vector<uint64_t> sum; bool bad = false; } pk;
    static constexpr size_t PK_CONV = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16), PK_REC = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float), PK_RING = static_cast<size_t>(r09::DR_RING) * 512 * 2;
    static uint64_t pk_hash(const uint8_t* p, size_t n) {
        uint64_t h[8]; for (int k = 0; k < 8; k++) h[k] = 0x9E3779B97F4A7C15ull * (k + 1); const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
        for (size_t i = 0; i + 8 <= n / 8; i += 8) for (int k = 0; k < 8; k++) { h[k] = (h[k] ^ w[i + k]) * 0x9FB21C651E98DF25ull; h[k] ^= h[k] >> 29; }
        uint64_t s = n; for (int k = 0; k < 8; k++) s = (s ^ h[k]) * 0xD6E8FEB86659FD93ull, s ^= s >> 32; return s;
    }
    // study switch /dev/shm/nc422_park_test: "free GB" (pretend that so much is free), "write N" (every Nth write fails), "read N" (every Nth frame comes back changed)
    static bool pk_test(const char* what, double& v) { char w[16] = {}; bool on = false; if (FILE* f = study_open("/dev/shm/nc422_park_test", "r")) { on = std::fscanf(f, "%15s %lf", w, &v) == 2 && !std::strcmp(w, what); std::fclose(f); } return on; }
    // how many frames the file may have now
    uint32_t pk_room() {
        struct statvfs v{}; struct stat t{}; if (pk.fd < 0 || fstatvfs(pk.fd, &v) != 0 || fstat(pk.fd, &t) != 0) return 0; double free = static_cast<double>(v.f_bavail) * v.f_frsize, g = 0; if (pk_test("free", g)) free = g * 1e9;
        static const double keep = [] { const char* e = std::getenv("NC422_PARK_FREE_GB"); return (e && *e ? std::max(0.0, std::atof(e)) : 100.0) * 1e9; }();
        const double n = (free + static_cast<double>(t.st_blocks) * 512 - keep) / static_cast<double>(pk.frame); return n < 1 ? 0u : static_cast<uint32_t>(std::min(n, static_cast<double>(pk.sum.size())));
    }
    bool pk_open(const char* dir, uint32_t frames) {
        pk.page = page_rows() * (DSA_KV_ROW_BYTES + DSA_IDX_ROW_BYTES) * NUM_DSA; pk.frame = (std::max(pk.page, PK_CONV + PK_REC + D_MODEL * 2 + PK_RING) + (1u << 20) - 1) >> 20 << 20;
        pk.fd = ::open(dir, O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600); if (pk.fd < 0) { std::printf("[PARK] node %d: no file in %s (%s)\n", node, dir, std::strerror(errno)); return false; }
        for (auto& b : pk.buf) { void* p = nullptr; if (posix_memalign(&p, 2u << 20, pk.frame)) return false; std::memset(p, 0, pk.frame); check_cuda(cudaHostRegister(p, pk.frame, cudaHostRegisterDefault), "park buf"); b = static_cast<uint8_t*>(p); }
        pk.sum.assign(frames, 0); std::printf("[PARK] node %d: %u frames of %zu MiB in %s\n", node, frames, pk.frame >> 20, dir); std::fflush(stdout); return true;
    }
    void pk_wait() { for (auto& j : pk.job) if (j.valid()) pk.bad |= !j.get(); }
    // device <-> buffer. what: 0 page `idx` of slot sid, 1 checkpoint buffer idx (and the draft ring of slot sid), 2 the state of slot sid as it is now
    size_t pk_copy(int what, int sid, int idx, uint8_t* b, bool out) {
        auto cp = [&](void* d, size_t at, size_t n) { check_cuda(out ? cudaMemcpyAsync(b + at, d, n, cudaMemcpyDeviceToHost, mst::main_st) : cudaMemcpyAsync(d, b + at, n, cudaMemcpyHostToDevice, mst::main_st), "park copy"); };
        size_t at = 0;
        if (what == 0) { const size_t kb = page_rows() * DSA_KV_ROW_BYTES, xb = page_rows() * DSA_IDX_ROW_BYTES; for (int l = 0; l < NUM_DSA; l++) { cp(kv_page(sid, l, idx), at, kb); at += kb; cp(idx_page(sid, l, idx), at, xb); at += xb; } }
        else {
            if (what == 1) cp_buf(idx); cp(what == 1 ? d_prefix_conv[idx] : slot_gdp_conv(sid), 0, PK_CONV); cp(what == 1 ? d_prefix_state[idx] : slot_gdp_state(sid), PK_CONV, PK_REC); at = PK_CONV + PK_REC;
            if (what == 1) { if (!d_keep_h) check_cuda(cudaMalloc(&d_keep_h, static_cast<size_t>(MAX_PREFIX_CPS) * D_MODEL * 2), "keep h"); cp(d_keep_h + static_cast<size_t>(idx) * D_MODEL, at, D_MODEL * 2); } at += D_MODEL * 2;
            if (dr_ring[sid]) cp(dr_ring[sid], at, PK_RING); at += PK_RING;
        }
        check_cuda(cudaStreamSynchronize(mst::main_st), "park sync"); return at;
    }
    void pk_out(int what, int sid, int idx, uint32_t f) {
        const int b = pk.at ^= 1; if (pk.job[b].valid()) pk.bad |= !pk.job[b].get(); if (pk.fr[b ^ 1] == f && pk.job[b ^ 1].valid()) pk.bad |= !pk.job[b ^ 1].get(); pk.fr[b] = f;      // never two writes to one frame at a time
        if (what == 2) commit_gdp(); check_cuda(cudaDeviceSynchronize(), "park sync"); pk_copy(what, sid, idx, pk.buf[b], true);
        pk.job[b] = std::async(std::launch::async, [this, b, f] {
            pk.sum[f] = pk_hash(pk.buf[b], pk.frame); size_t at = 0; double g = 0; if (static uint64_t n = 0; pk_test("write", g) && ++n % static_cast<uint64_t>(std::max(1.0, g)) == 0) { pk.sum[f] = 0; std::printf("[PARK] write failed (test)\n"); std::fflush(stdout); return false; }
            while (at < pk.frame) { const ssize_t n = ::pwrite(pk.fd, pk.buf[b] + at, pk.frame - at, static_cast<off_t>(f * static_cast<uint64_t>(pk.frame) + at)); if (n <= 0) { if (n < 0 && errno == EINTR) continue; pk.sum[f] = 0; std::printf("[PARK] write failed: %s\n", std::strerror(errno)); std::fflush(stdout); return false; } at += static_cast<size_t>(n); }
            return true; });
    }
    bool pk_in(int what, int sid, int idx, uint32_t f) {
        pk_wait(); size_t at = 0; uint8_t* b = pk.buf[0];
        while (at < pk.frame) { const ssize_t n = ::pread(pk.fd, b + at, pk.frame - at, static_cast<off_t>(f * static_cast<uint64_t>(pk.frame) + at)); if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; } at += static_cast<size_t>(n); }
        if (double g = 0; pk_test("read", g)) if (static uint64_t n = 0; ++n % static_cast<uint64_t>(std::max(1.0, g)) == 0) b[(n * 7919) % pk.frame] ^= 1;
        if (at < pk.frame || pk_hash(b, pk.frame) != pk.sum[f]) { std::printf("[PARK] node %d: frame %u cannot be read back\n", node, f); std::fflush(stdout); return false; }
        check_cuda(cudaDeviceSynchronize(), "park sync"); pk_copy(what, sid, idx, b, false); return true;
    }
    struct ParkCmd { uint32_t cmd, op, what, sid, idx, frame; char dir[232]; };      // op: 0 open (frame: how many), 1 write, 2 read, 3 the page becomes cold (r10_cold.inc), 4 how many frames may there be now, 5 the disk gets the room of this frame back
    uint32_t park_local(const ParkCmd& c) {                             // 0: failed
        const int sid = static_cast<int>(c.sid), idx = static_cast<int>(c.idx);
        switch (c.op) {
            case 0: return pk_open(c.dir, c.frame) ? pk_room() : 0; case 1: pk_out(static_cast<int>(c.what), sid, idx, c.frame); return 1; case 3: return pk_cold(sid, idx, c.frame); case 4: return pk_room();
            case 5: pk_wait(); return ::fallocate(pk.fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(c.frame * static_cast<uint64_t>(pk.frame)), static_cast<off_t>(pk.frame)) == 0;
            default: return pk_in(static_cast<int>(c.what), sid, idx, c.frame);
        }
    }
    void park_serve(uint32_t cmd) { ParkCmd c{}; c.cmd = cmd; RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&c) + 4, sizeof(c) - 4); const uint32_t r = park_local(c); if (c.op != 1) RdmaPeerLink::tcp_send_all(peer_fd, &r, 4); }
    uint32_t driver_park(uint32_t op, int what, int sid, int idx, uint32_t f, const char* dir = "") {      // the smaller answer of both nodes
        ParkCmd c{}; c.cmd = SPMD_PARK; c.op = op; c.what = static_cast<uint32_t>(what); c.sid = static_cast<uint32_t>(sid); c.idx = static_cast<uint32_t>(idx); c.frame = f; std::snprintf(c.dir, sizeof c.dir, "%s", dir);
        RdmaPeerLink::tcp_send_all(peer_fd, &c, sizeof c); uint32_t r = park_local(c); if (op != 1) { uint32_t q = 0; RdmaPeerLink::tcp_recv_all(peer_fd, &q, 4); r = std::min(r, q); } return r;
    }

    // ---- node 1: what is on the disks
    int park_mode = 0; std::vector<int> pf_own; int park_ids = 0; uint64_t park_in_n = 0, park_in_tok = 0;      // park_mode: 0 not tried, 1 on, -1 off; pf_own: owners of a frame
    struct ParkSt { int pos = 0, frame = -1; bool head = false, dr = false; int64_t dlo = 0, dhi = 0; };
    // An entry may not be given up while it is read (busy) and while the request it belongs to still waits (wait). The waiting request itself holds the other end of `wait`: when it goes on, ends, or its client leaves,
    // the protection is gone with it, whichever way that happens. (Up to g2 a flag was set and never taken back: every request that gave way kept its frames until the engine was started anew.)
    struct GoOn; struct Parked { int id = 0; std::vector<int> tok, pg; std::vector<ParkSt> st; double used = 0; int base = 0, owner = 0; bool shared = false, busy = false; std::weak_ptr<GoOn> wait{}; bool held() const { return busy || !wait.expired(); } };
    std::vector<Parked> parked; static constexpr int PARK_LEAST = 512, PARK_STATES = 3;
    // the limit: pf_cap frames may be in use. Only node 1 counts, both disks are asked. Read by the status thread: pf_say
    size_t pf_cap = 0; std::vector<uint8_t> pf_disk, pf_cold; double pf_look = 0; uint64_t pf_wrote = 0; std::atomic<uint32_t> pf_say[5]{}, gave_way[3]{}; std::atomic<uint64_t> pf_say_w{0}; const char* pf_why = "not started"; static constexpr size_t PF_LEAST = 64;      // PF_LEAST: 2.5 GB; less is of no use
    static double pf_gb(size_t n) { return static_cast<double>(n) * static_cast<double>(PF_MIB << 20) / 1e9; } static constexpr size_t PF_MIB = 33;      // size of a frame
    size_t pf_used() const { size_t n = 0; for (int o : pf_own) n += o > 0; return n; }
    void pf_tell() { pf_say[0] = park_mode > 0; pf_say[1] = static_cast<uint32_t>(pf_cap); pf_say[2] = static_cast<uint32_t>(pf_used()); pf_say[3] = static_cast<uint32_t>(parked.size()); pf_say[4] = static_cast<uint32_t>(std::count_if(parked.begin(), parked.end(), [](const Parked& e) { return e.held(); })); pf_say_w = pf_wrote; }
    bool park_on() {
        if (park_mode) return park_mode > 0;
        const char *g = std::getenv("NC422_PARK_GB"), *d = std::getenv("NC422_PARK_DIR"), *h = std::getenv("HOME"); if (!d || !*d) d = h && *h ? h : "/var/tmp"; const double gb = g && *g ? std::atof(g) : 200; park_mode = -1; if (node != 1) return false;
        const uint32_t n = static_cast<uint32_t>(std::min(1e5, std::max(0.0, gb) * 1e9 / (PF_MIB << 20))); if (n < PF_LEAST) { pf_why = "switched off (NC422_PARK_GB)"; return false; }
        const uint32_t r = driver_park(0, 0, 0, 0, n, d);
        if (r < PF_LEAST) { pf_why = "no room on the disk or no file"; std::printf("[PARK] OFF: the disks have room for %.1f GB only (or no file in %s); conversations stay in memory\n", pf_gb(r), d); std::fflush(stdout); return false; }
        if (pk.frame != PF_MIB << 20) std::printf("[PARK] a frame has %zu MiB, the numbers in GB are wrong\n", pk.frame >> 20);
        pf_own.assign(n, 0); pf_disk.assign(n, 0); pf_cold.assign(n, 0); pf_cap = r; pf_look = now_sec(); park_mode = 1; pf_why = "on"; pf_tell(); std::printf("[PARK] ON: up to %.0f GB on each disk%s\n", pf_gb(r), r < n ? ", less than asked for: the disks have no more room" : ""); std::fflush(stdout); return true;
    }
    // now and then: the disks may have less room than before (then conversations are given up and the room is handed back) or more
    void pf_check() {
        if (park_mode <= 0 || now_sec() - pf_look < 10) return; pf_look = now_sec(); const size_t r = driver_park(4, 0, 0, 0, 0), was = pf_cap;
        size_t blocks = 0; for (uint8_t b : pf_disk) blocks += b; pf_cap = r; if (r == was && r >= blocks) { pf_tell(); return; }      // g4: with the same limit too, as long as the file is larger than that: frames that were in use when the disk lost its room are given back when they are free
        if (r < blocks) {
            while (pf_used() > pf_cap && park_least()) {}
            // g4: a page that one node could move and the other could not counts as moved: up to g3 only node 1 was looked at, and node 2 would have read from a frame that was given away
            if (pf_used() > pf_cap) for (Kept& k : kept) if (k.cp >= 0 && !k.fr.empty() && pf_used() > pf_cap) { bool is = false; for (int f : k.fr) is |= f >= 0 && pf_cold[f]; if (!is) { pf_free(k.fr); k.disk = false; } }
            for (size_t f = 0; f < pf_own.size(); f++) if (pf_disk[f] && !pf_own[f]) { driver_park(5, 0, 0, 0, static_cast<uint32_t>(f)); pf_disk[f] = 0; }
        }
        if (r + 64 < was || r > was + 64 || (r < PF_LEAST) != (was < PF_LEAST)) { std::printf("[PARK] limit %.0f -> %.0f GB on each disk (room on the disks), %.1f GB in use\n", pf_gb(was), pf_gb(r), pf_gb(pf_used())); std::fflush(stdout); }
        pf_tell();
    }
    bool park_least() {                                                        // gives up the entry that is worth least; not one of a request that will go on
        int w = -1; double lo = 0; for (size_t i = 0; i < parked.size(); i++) if (const Parked& e = parked[i]; !e.held()) { const double v = (e.shared ? 2.0 : 1.0) * (1.0 + (static_cast<double>(e.tok.size()) - e.base) / 1024.0) / (60.0 + now_sec() - e.used); if (w < 0 || v < lo) { w = static_cast<int>(i); lo = v; } }
        if (w < 0) return false; park_erase(static_cast<size_t>(w)); return true;
    }
    void pf_free(int f) { if (f >= 0) pf_own[f]--; }
    void pf_free(std::vector<int>& v, size_t from = 0) { for (size_t i = from; i < v.size(); i++) pf_free(v[i]); if (v.size() > from) v.resize(from); }
    std::vector<int> pf_share(const std::vector<int>& v, size_t n) { std::vector<int> r(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(std::min(n, v.size()))); for (int f : r) if (f >= 0) pf_own[f]++; return r; }      // the first n pages belong to one more owner
    void park_erase(size_t i) { Parked& e = parked[i]; pf_free(e.pg); for (ParkSt& s : e.st) pf_free(s.frame); parked.erase(parked.begin() + static_cast<std::ptrdiff_t>(i)); pf_tell(); }
    int pf_new() {                                                             // a free frame, the lowest one; conversations that are worth least are given up for it
        while (pf_used() >= pf_cap) if (!park_least()) return -1;
        for (size_t f = 0; f < pf_own.size(); f++) if (!pf_own[f]) { pf_own[f] = 1; pf_disk[f] = 1; pf_cold[f] = 0; pf_wrote += static_cast<uint64_t>(PF_MIB) << 20; pf_tell(); return static_cast<int>(f); }
        return -1;
    }
    int page_out(int sid, int pg) { const int f = pf_new(); if (f >= 0) driver_park(1, 0, sid, pg, static_cast<uint32_t>(f)); return f; }
    // new entry; older ones that are its beginning are merged into it
    void park_add(Parked&& e) {
        for (size_t i = parked.size(); i-- > 0;) {
            Parked& q = parked[i]; if (q.held() || q.shared != e.shared || q.owner != e.owner || q.tok.size() > e.tok.size() || common(q.tok, e.tok) != static_cast<int>(q.tok.size())) continue;
            for (ParkSt& s : q.st) if (static_cast<int>(e.st.size()) < PARK_STATES && std::none_of(e.st.begin(), e.st.end(), [&](const ParkSt& t) { return t.pos == s.pos; })) { e.st.push_back(s); s.frame = -1; }
            park_erase(i);
        }
        e.id = ++park_ids; parked.push_back(std::move(e));
    }
    // One piece of work: writes a page or the states of a kept conversation that is not on the disks yet. only: that slot, else the one that is worth most
    bool park_tick(int only = -1) {
        if (park_mode < 0 || keep_on() == 0) return false; int w = only;
        if (only < 0) { for (int i = 0; i < MAX_CONC_SLOTS; i++) if (kept[i].cp >= 0 && !kept[i].disk && static_cast<int>(kept[i].tok.size()) >= PARK_LEAST && (w < 0 || keep_worth(kept[i]) > keep_worth(kept[w]))) w = i; if (w < 0) return false; }
        Kept& k = kept[w]; if (k.cp < 0 || k.disk || static_cast<int>(k.tok.size()) < PARK_LEAST || !park_on()) return false;
        pf_check();                                                            // only here and before other work of this kind begins: it may take away the frames of a kept conversation, so never while pages of one are being written
        const int np = keep_pages(k.tok.size()); pf_free(k.fr, static_cast<size_t>(np)); k.fr.resize(static_cast<size_t>(np), -1);      // slot 0 may hold a page more than its text needs
        for (int pg = 0; pg < np; pg++) if (k.fr[pg] < 0) { k.fr[pg] = page_out(w, pg); return k.fr[pg] >= 0; }
        Parked e; e.tok = k.tok; e.used = k.used; e.base = k.base; e.shared = k.shared;
        auto state = [&](int c, int pos) { if (!cp_fits(c, pos)) return false; const int f = pf_new(); if (f < 0) return false; driver_park(1, 1, w, c, static_cast<uint32_t>(f)); e.st.push_back(ParkSt{pos, f, (cp_head >> c & 1u) != 0, k.dr, k.dlo, k.dhi}); return true; };
        if (!state(k.cp, static_cast<int>(k.tok.size()))) return false; if (k.cp2 >= 0) state(k.cp2, k.pos2);
        e.pg = pf_share(k.fr, k.fr.size()); park_add(std::move(e)); k.disk = true; return true;
    }
    void park_flush(int sid) { while (park_tick(sid)) {} }
    // what a request that shares nothing has left on the SSDs goes with it. owner: its number; 0: an entry for everybody
    void park_forget(int owner) { for (size_t i = parked.size(); i-- > 0;) if (owner && parked[i].owner == owner && !parked[i].held()) park_erase(i); }
    // the entry and state with most of prompt p; returns the tokens. owner: only entries of that request (0: those for everybody)
    int best_parked(const std::vector<int>& p, int& id, int& at, int owner = 0) const {
        int m = 0; const int n = static_cast<int>(p.size()); id = at = -1;
        for (const Parked& e : parked) { if (e.owner != owner) continue; const int c = common(e.tok, p); if (c <= m) continue; for (size_t j = 0; j < e.st.size(); j++) if (const ParkSt& s = e.st[j]; s.pos <= c && s.pos > m && (s.pos < n || s.head)) { m = s.pos; id = e.id; at = static_cast<int>(j); } }
        return m;
    }
    Parked* park_find(int id) { for (Parked& e : parked) if (e.id == id) return &e; return nullptr; }
