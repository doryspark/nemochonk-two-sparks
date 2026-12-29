    // R10: contexts that are longer than memory. The oldest full pages of a long context are cold: their key/value rows stay in the page's frame on the SSD (r10_park.inc) and in whatever memory the system has to spare
    // (it takes that back when somebody needs it), their index rows stay in GPU memory. After the merge has chosen the rows of a pass, the CPU copies the chosen cold rows into a fixed buffer and the list of rows is pointed there:
    // same rows, same order, same bytes, same kernels. The GPU never reads the file mapping itself: on the GB10 it can get wrong values without an error while page table entries are missing (fmap_err.cu).
    struct ColdIo { uint8_t* stage = nullptr; int32_t *ids = nullptr, *ns = nullptr; std::vector<uint64_t> bits[MAX_CONC_SLOTS]; std::vector<int32_t> rank[MAX_CONC_SLOTS]; bool failed = false; int pages = 0; uint64_t calls = 0, rows = 0, parts = 0; double t_wait = 0, t_copy = 0, said = 0; } cold;
    static constexpr int STAGE_PAGES = 24, STAGE_ROWS = STAGE_PAGES * CP2_LOCAL_PAGE_TOKENS;      // 54 MiB; table entries from MAX_KV_PAGES on (free with a divided history)
    static_assert(STAGE_PAGES <= MAX_KV_PAGES);
    bool cold_open() {
        if (cold.stage) return true; if (cold.failed || pk.fd < 0 || !cp2_sharded) return false;
        const size_t len = pk.sum.size() * pk.frame; struct stat s{}; if (fstat(pk.fd, &s) == 0 && static_cast<size_t>(s.st_size) < len && ftruncate(pk.fd, static_cast<off_t>(len)) != 0) { cold.failed = true; return false; }
        void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, pk.fd, 0); if (m == MAP_FAILED) { cold.failed = true; return false; }
        check_cuda(cudaMallocHost(&cold.stage, static_cast<size_t>(STAGE_ROWS) * DSA_KV_ROW_BYTES), "cold stage"); check_cuda(cudaMallocHost(&cold.ids, static_cast<size_t>(MAX_CHUNK) * DSA_TOPK * 4), "cold ids"); check_cuda(cudaMallocHost(&cold.ns, MAX_CHUNK * 4), "cold ns");
        pg_cold_lo = static_cast<uint8_t*>(m); pg_cold_hi = pg_cold_lo + len; return true;
    }
    // the page's rows on the SSD are compared with those in GPU memory, then these are given up
    bool pk_cold(int sid, int pg, uint32_t f) {
        if (!cold_open()) return false; pk_wait(); pk.bad = false; const size_t kb = page_rows() * DSA_KV_ROW_BYTES, xb = page_rows() * DSA_IDX_ROW_BYTES; const uint8_t* m = pg_cold_lo + static_cast<size_t>(f) * pk.frame;
        if (pg_cold(kv_page(sid, 0, pg))) return true;
        check_cuda(cudaDeviceSynchronize(), "cold sync"); for (int l = 0; l < NUM_DSA; l++) check_cuda(cudaMemcpyAsync(pk.buf[0] + l * kb, kv_page(sid, l, pg), kb, cudaMemcpyDeviceToHost, mst::main_st), "cold out"); check_cuda(cudaStreamSynchronize(mst::main_st), "cold out");
        madvise(const_cast<uint8_t*>(m), pk.frame, MADV_WILLNEED); int bad = 0;
        #pragma omp parallel for num_threads(6) schedule(dynamic, 1) reduction(+ : bad)
        for (int l = 0; l < NUM_DSA; l++) bad += std::memcmp(pk.buf[0] + l * kb, m + l * (kb + xb), kb) != 0;
        if (bad) { std::printf("[COLD] node %d: page %d of slot %d reads back differently, it stays in memory\n", node, pg, sid); std::fflush(stdout); return false; }
        if (study_access("/dev/shm/nc422_cold_fail", F_OK) == 0) return false;      // study switch, one node only: the nodes disagree about this page
        for (int l = 0; l < NUM_DSA; l++) { uint8_t* const old = kv_page(sid, l, pg); for (int o = 0; o < MAX_CONC_SLOTS; o++) if (pg < slot_pages(o) && kv_page(o, l, pg) == old) { kv_page(o, l, pg) = const_cast<uint8_t*>(m) + l * (kb + xb); page_table(o, l, pg); pg_free(old); } }      // all slots that share the page
        cold.pages++; return true;
    }
    // cold rows chosen by tokens a .. a+n-1 -> marks and places in the buffer; returns their number
    int cold_plan(const FwdCtx& c, int layer, int a, int n) {
        int total = 0;
        for (int g = 0; g < c.n_g; g++) {
            const canon::DsaGrp& G = c.h->d[layer][g]; const int t0 = std::max(a, G.t0), t1 = std::min(a + n, G.t0 + G.n), sid = G.pad; auto& B = cold.bits[g]; auto& R = cold.rank[g]; B.clear(); if (t0 >= t1) continue;
            bool is[MAX_KV_PAGES]; int last = -1; const int np = slot_pages(sid); for (int p = 0; p < np; p++) if ((is[p] = pg_cold(kv_page(sid, layer, p)))) last = p; if (last < 0) continue;
            const int lim = (last + 1) * CP2_LOCAL_PAGE_TOKENS; B.assign(static_cast<size_t>(lim / 64), 0); R.resize(B.size());
            #pragma omp parallel for if (t1 - t0 >= 16) num_threads(10) schedule(static)
            for (int t = t0; t < t1; t++) { const int32_t* id = cold.ids + static_cast<size_t>(t) * DSA_TOPK; for (int j = 0; j < cold.ns[t]; j++) if (const int v = id[j]; v < lim && is[v >> CP2_LOCAL_SHIFT]) { const uint64_t b = 1ull << (v & 63); if (!(__atomic_load_n(&B[v >> 6], __ATOMIC_RELAXED) & b)) __atomic_fetch_or(&B[v >> 6], b, __ATOMIC_RELAXED); } }
            for (size_t w = 0; w < B.size(); w++) { R[w] = total; total += __builtin_popcountll(B[w]); }
        }
        return total;
    }
    void cold_fill(const FwdCtx& c, int layer, int a, int n, int rows) {
        for (int g = 0; g < c.n_g; g++) {
            auto& B = cold.bits[g]; if (B.empty()) continue; auto& R = cold.rank[g]; const canon::DsaGrp& G = c.h->d[layer][g]; const int t0 = std::max(a, G.t0), t1 = std::min(a + n, G.t0 + G.n), sid = G.pad, lim = static_cast<int>(B.size()) * 64;
            uint8_t* pp[MAX_KV_PAGES] = {}; for (int p = 0; p < lim / CP2_LOCAL_PAGE_TOKENS; p++) pp[p] = kv_page(sid, layer, p);
            #pragma omp parallel for if (rows >= 6000) num_threads(10) schedule(dynamic, 64)
            for (size_t w = 0; w < B.size(); w++) { int k = R[w]; for (uint64_t b = B[w]; b; b &= b - 1, k++) { const int v = static_cast<int>(w * 64) + __builtin_ctzll(b); std::memcpy(cold.stage + static_cast<size_t>(k) * DSA_KV_ROW_BYTES, pp[v >> CP2_LOCAL_SHIFT] + static_cast<size_t>(v & CP2_LOCAL_MASK) * DSA_KV_ROW_BYTES, DSA_KV_ROW_BYTES); } }
            #pragma omp parallel for if (t1 - t0 >= 16) num_threads(10) schedule(static)
            for (int t = t0; t < t1; t++) { int32_t* id = cold.ids + static_cast<size_t>(t) * DSA_TOPK; for (int j = 0; j < cold.ns[t]; j++) if (const int v = id[j]; v < lim && (B[v >> 6] >> (v & 63) & 1u)) id[j] = (MAX_KV_PAGES << CP2_LOCAL_SHIFT) + R[v >> 6] + __builtin_popcountll(B[v >> 6] & ((1ull << (v & 63)) - 1)); }
        }
    }
    // attention over the chosen rows (d_cp2_local_surv, d_nsel); q, o: heads 0-15 and 16-31
    void dsa_attend(const FwdCtx& c, int layer, const __nv_bfloat16* q0, const __nv_bfloat16* q1, float* o0, float* o1) {
        bool any = false; if (pg_cold_lo) for (int g = 0; g < c.n_g && !any; g++) { const int sid = c.h->d[layer][g].pad, np = slot_pages(sid); for (int p = 0; p < np && !any; p++) any = pg_cold(kv_page(sid, layer, p)); }
        if (!any) { canon::dsa_mqa_split(q0, q1, c.d->d[layer], c.d->of, d_cp2_local_surv, d_nsel, o0, o1, c.T); return; }
        const double t0 = now_sec(); const int T = c.T;
        check_cuda(cudaMemcpyAsync(cold.ids, d_cp2_local_surv, static_cast<size_t>(T) * DSA_TOPK * 4, cudaMemcpyDeviceToHost, mst::main_st), "cold ids"); check_cuda(cudaMemcpyAsync(cold.ns, d_nsel, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost, mst::main_st), "cold ns");
        check_cuda(cudaStreamSynchronize(mst::main_st), "cold ids");      // from here on nobody reads the buffer either: only this stream uses it
        const double t1 = now_sec(); cold.t_wait += t1 - t0; cold.calls++;
        for (int a = 0; a < T;) {
            int n = T - a, r; while ((r = cold_plan(c, layer, a, n)) > STAGE_ROWS) n = std::max(1, n / 2);
            if (a) check_cuda(cudaStreamSynchronize(mst::main_st), "cold part");
            cold_fill(c, layer, a, n, r); cold.rows += static_cast<uint64_t>(r); cold.parts++; const size_t at = static_cast<size_t>(a) * DSA_TOPK;
            check_cuda(cudaMemcpyAsync(d_cp2_local_surv + at, cold.ids + at, static_cast<size_t>(n) * DSA_TOPK * 4, cudaMemcpyHostToDevice, mst::main_st), "cold ids in");
            canon::dsa_mqa_split(q0 + static_cast<size_t>(a) * 4096, q1 + static_cast<size_t>(a) * 4096, c.d->d[layer], c.d->of + a, d_cp2_local_surv + at, d_nsel + a, o0 + static_cast<size_t>(a) * 16 * 258, o1 + static_cast<size_t>(a) * 16 * 258, n); a += n;
        }
        const double t2 = now_sec(); cold.t_copy += t2 - t1;
        if (t2 - cold.said > 20.0) { std::printf("[COLD] node %d: %d pages so far; %llu layer passes in %llu parts, per layer pass: %.0f rows, waiting %.3f ms, copying %.3f ms\n", node, cold.pages, (unsigned long long)cold.calls, (unsigned long long)cold.parts, double(cold.rows) / cold.calls, 1e3 * cold.t_wait / cold.calls, 1e3 * cold.t_copy / cold.calls); std::fflush(stdout); cold.said = t2; cold.calls = cold.rows = cold.parts = 0; cold.t_wait = cold.t_copy = 0; }
    }
