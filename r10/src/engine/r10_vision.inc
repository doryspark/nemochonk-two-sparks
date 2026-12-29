    // ================= R10: requests with images go the same way as all others (members of the engine; node 1) =================
    // An image is known by the SHA-256 of its pixels. In a prompt its k-th token is IMG_BIT | uid << IMG_ROWS | k instead of 10, so two prompts have a common beginning exactly as far as the pictures are the same ones,
    // and everything that compares prompts (kept conversations, shared beginnings) works unchanged. Where tokens become embeddings these rows are filled from the store. Encoding is cut into steps of some 50 ms which run
    // between the passes of other requests. Same arithmetic as encode_vision_native_gpu, bit for bit (scripts/vis_same.py).
    static constexpr int IMG_BIT = 1 << 30, IMG_TOK = 10, IMG_ROWS = 12;
    static bool is_img(int t) { return (t >> 30) == 1; }
    static int real_tok(int t) { return is_img(t) ? IMG_TOK : t; }
    std::unordered_map<std::string, int> vis_uid; std::unordered_map<int, VisPtr> vis_store; static constexpr size_t VIS_STORE = 256ull << 20; const size_t VIS_UIDS = [] { const size_t most = (1u << (30 - IMG_ROWS)) - 1; const char* e = std::getenv("NC422_VIS_UIDS"); return e ? std::min<size_t>(most, static_cast<size_t>(std::max(1, std::atoi(e)))) : most; }();      // the numbers that fit in a token; the variable: only for the test of what happens when they are used up; one is never given to a second image, because kept conversations are found by it
   
    std::mutex vis_mu;                                           // vis_uid and vis_store: the thread that accepts requests looks images up, the working thread uses them
    struct VisTask { VisPtr out; int H = 0, W = 0; int stage = 0, sub = 0, slices = 1, steps = 0; uint8_t* buf = nullptr; double t0 = 0, gpu = 0; };
    std::deque<VisTask> vis_tasks; std::deque<PendingJob> vis_waits, vis_holds;      // vis_holds: "images" requests: a client that sends the images of one request in parts keeps them here as long as it stays connected
    size_t vis_bytes() { std::lock_guard<std::mutex> lk(vis_mu); size_t n = 0; for (const auto& [u, p] : vis_store) n += p->e.size() * 2 + p->px(); return n; }

    // How much memory images may take, whatever the clients do. Pixels stay in the client's file in /dev/shm (held open, so the client may delete it at once) until they are encoded: at most VIS_IN of them; who comes with more is told
    // to wait. Embeddings that requests are waiting for or read: at most VIS_RAM in memory, the others go to files without names on the SSD of node 1 and come back, compared with a checksum, just before they are read.
    // Images nobody uses stay for the next question: VIS_STORE of them in memory, VIS_DISK on the SSD.
    static constexpr size_t VIS_IN = 160ull << 20, VIS_DISK = 8ull << 30; const size_t VIS_RAM = [] { const char* e = std::getenv("NC422_VIS_RAM_MB"); return static_cast<size_t>(e && *e ? std::max(0, std::atoi(e)) : 1024) << 20; }();
    double vis_short = 0, vis_trimmed = 0; std::atomic<uint32_t> vis_say[4]{};      // vis_short: since when an image waits for memory; vis_say: went to the SSD, came back from it, could not be read back, clients told to wait
    // embeddings -> file; -1: they stay in memory
    int vis_out(const std::vector<uint16_t>& e, uint64_t& sum) {
        if (park_mode <= 0 || pk_room() < pf_used() + 4) return -1; const char *d = std::getenv("NC422_PARK_DIR"), *h = std::getenv("HOME"); if (!d || !*d) d = h && *h ? h : "/var/tmp";
        const int fd = ::open(d, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600); if (fd < 0) return -1; const uint8_t* p = reinterpret_cast<const uint8_t*>(e.data()); const size_t n = e.size() * 2; size_t at = 0; sum = pk_hash(p, n);
        double g = 0; if (pk_test("viswrite", g)) at = n + 1;
        while (at < n) { const ssize_t k = ::pwrite(fd, p + at, n - at, static_cast<off_t>(at)); if (k <= 0) { if (k < 0 && errno == EINTR) continue; break; } at += static_cast<size_t>(k); }
        if (at != n || ::fdatasync(fd) != 0) { std::printf("[VISION] an image could not be written to the SSD, it stays in memory\n"); std::fflush(stdout); ::close(fd); return -1; }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); vis_say[0]++; return fd;
    }
    bool vis_in(VisEmb& v) {      // file -> memory (vis_mu is held)
        if (!v.e.empty()) return true; if (v.fe < 0) return false; std::vector<uint16_t> e(static_cast<size_t>(v.rows) * D_MODEL); uint8_t* p = reinterpret_cast<uint8_t*>(e.data()); const size_t n = e.size() * 2; size_t at = 0;
        while (at < n) { const ssize_t k = ::pread(v.fe, p + at, n - at, static_cast<off_t>(at)); if (k <= 0) { if (k < 0 && errno == EINTR) continue; break; } at += static_cast<size_t>(k); }
        double g = 0; if (pk_test("visread", g)) if (static uint64_t k = 0; ++k % static_cast<uint64_t>(std::max(1.0, g)) == 0) p[(k * 7919) % n] ^= 1;
        ::posix_fadvise(v.fe, 0, 0, POSIX_FADV_DONTNEED); if (at != n || pk_hash(p, n) != v.sum) { vis_say[2]++; std::printf("[VISION] image %d cannot be read back from the SSD\n", v.uid); std::fflush(stdout); return false; } v.e = std::move(e); vis_say[1]++; return true;
    }
    // the images of tokens [from, to) of a prompt are made ready for the next pass; false: one of them is lost (it is forgotten; nothing was calculated with it)
    bool vis_load(const std::vector<int>& toks, int from, int to) {
        std::lock_guard<std::mutex> lk(vis_mu); int last = 0;
        for (int i = from; i < to; i++) if (is_img(toks[i])) if (const int u = (toks[i] & (IMG_BIT - 1)) >> IMG_ROWS; u != last) {
            last = u; const auto f = vis_store.find(u); if (f == vis_store.end() || !f->second->ready) return false; f->second->used = now_sec(); if (!vis_in(*f->second)) { vis_store.erase(f); return false; } }
        return true;
    }
    void vis_trim() {      // vis_mu is held
        const double now = now_sec(); vis_trimmed = now; size_t ram = 0, disk = 0;
        for (auto& [u, p] : vis_store) { if (p->fe >= 0 && !p->e.empty() && now - p->used > 2) std::vector<uint16_t>().swap(p->e); (p->fe >= 0 ? disk : ram) += static_cast<size_t>(p->ready ? p->rows : 0) * D_MODEL * 2; }
        for (const bool ssd : {false, true}) for (size_t& sum = ssd ? disk : ram; sum > (ssd ? VIS_DISK : VIS_STORE);) {
            int w = -1; for (const auto& [i, p] : vis_store) if (p.use_count() == 1 && p->ready && (p->fe >= 0) == ssd && (w < 0 || p->used < vis_store[w]->used)) w = i; if (w < 0) break; sum -= static_cast<size_t>(vis_store[w]->rows) * D_MODEL * 2; vis_store.erase(w); }
    }

    // tokens -> embeddings in d_emb_b
    void upload_tokens(const int* toks, int T) {
        bool any = false; for (int i = 0; i < T; i++) any |= is_img(toks[i]);
        std::vector<int> r; if (any) { r.resize(T); for (int i = 0; i < T; i++) r[i] = real_tok(toks[i]); }
        check_cuda(cudaMemcpy(d_tokens_b, any ? r.data() : toks, T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok"); gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, T, d_emb_b);
        if (!any) return;
        check_cuda(cudaStreamSynchronize(mst::main_st), "img emb"); std::lock_guard<std::mutex> lk(vis_mu);
        for (int i = 0; i < T;) {
            if (!is_img(toks[i])) { i++; continue; }
            int n = 1; while (i + n < T && toks[i + n] == toks[i] + n) n++;
            const int uid = (toks[i] & (IMG_BIT - 1)) >> IMG_ROWS, row = toks[i] & ((1 << IMG_ROWS) - 1); const auto f = vis_store.find(uid);
            if (f == vis_store.end() || !f->second->ready || row + n > f->second->rows || !vis_in(*f->second)) { std::fprintf(stderr, "FATAL: image %d is not there\n", uid); std::exit(61); }
            check_cuda(cudaMemcpy(d_emb_b + static_cast<size_t>(i) * D_MODEL, f->second->e.data() + static_cast<size_t>(row) * D_MODEL, static_cast<size_t>(n) * D_MODEL * 2, cudaMemcpyHostToDevice), "img rows"); i += n;
        }
    }

    const __nv_bfloat16* vis_weight(int canonical, uint8_t* d) {
        for (uint32_t b : vis_by_tensor[static_cast<uint32_t>(vis_ids[canonical])]) {
            const auto& vb = vision_blocks[b]; const uint8_t* p = comp_pool + vb.pool_off;
            if (vb.kind == 0) check_cuda(cudaMemcpyAsync(d + vb.t, p, vb.raw_n, cudaMemcpyHostToDevice, mst::main_st), "vis raw");
            else if (reinterpret_cast<uintptr_t>(p) % 4 == 0) gpu_vision_planes(p, static_cast<uint32_t>(vb.raw_n / 2), d + vb.t);
            else { std::fprintf(stderr, "FATAL: image weights not aligned\n"); std::exit(61); }
        }
        return reinterpret_cast<const __nv_bfloat16*>(d);
    }
    // the images of a prompt that has to be read again; false: not all of them are in the store any more
    bool vis_again(const std::vector<int>& toks, std::vector<VisPtr>& out) {
        std::lock_guard<std::mutex> lk(vis_mu); int last = 0; out.clear();
        for (int t : toks) if (is_img(t)) if (const int u = (t & (IMG_BIT - 1)) >> IMG_ROWS; u != last) { const auto f = vis_store.find(u); if (f == vis_store.end() || !f->second->ready) { out.clear(); return false; } out.push_back(f->second); last = u; }
        return true;
    }
    void vis_forget(int uid) { std::lock_guard<std::mutex> lk(vis_mu); vis_store.erase(uid); }
    // the products that the official server divides between its two GPUs by inputs (output of the attention, second matrix of the FFN). tmp: room for the result
    void row_parallel(const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y, __nv_bfloat16* tmp, int K, int N) {
        if (canon::calc_mode & canon::CM_IMG_HALF) gpu_linear_bf16_halves(cublas, W, X, Y, tmp, 2048, K, N); else gpu_linear_bf16_batch(cublas, W, X, Y, 2048, K, N);
    }
    // one step of the first task. false: it cannot start now (memory)
    bool vis_step(bool alone) {
        VisTask& t = vis_tasks.front(); const int gh = t.H / 14, gw = t.W / 14, N = gh * gw, M = N / 4; const size_t u = static_cast<size_t>(N) * 4096, need = 8 * u + (64ull << 20); const double t0 = now_sec();
        if (!t.buf) {
            while (both_avail() < need + KEEP_MIN && (keep_trim(0) || keep_drop_one(0))) {}
            if (both_avail() < need + page_floor()) { if (!alone) { if (!vis_short) vis_short = t0; return false; } std::fprintf(stderr, "[VISION] not enough memory for an image of %d x %d\n", t.H, t.W); t.out->failed = true; vis_forget(t.out->uid); vis_tasks.pop_front(); return true; }
            vis_short = 0; check_cuda(cudaMalloc(&t.buf, need), "vis buf"); t.t0 = t0; t.slices = std::clamp(static_cast<int>(std::ceil(33e-3 * N / 5476 * N / 5476 / 0.05)), 1, 16);
        }
        auto at = [&](int k) { return reinterpret_cast<__nv_bfloat16*>(t.buf + (64ull << 20) + u * k); }; auto W = [&](int c) { return vis_weight(c, t.buf); };
        __nv_bfloat16 *const x = at(0), *const h = at(1), *const q = at(2), *const k = at(3), *const v = at(4), *const a = at(5), *const f1 = q, *const f3 = a;      // the FFN runs when q, k, v and a are used up
        if (t.stage == 0) {
            std::vector<uint16_t> px(t.out->px() / 2); size_t got = 0; while (got < px.size() * 2) { const ssize_t k = ::pread(t.out->fp, reinterpret_cast<char*>(px.data()) + got, px.size() * 2 - got, static_cast<off_t>(got)); if (k <= 0) break; got += static_cast<size_t>(k); }
            if (px.empty() || got != px.size() * 2) { std::fprintf(stderr, "[VISION] the pixels of image %d are gone\n", t.out->uid); cudaFree(t.buf); t.out->failed = true; vis_forget(t.out->uid); vis_tasks.pop_front(); return true; }
            { std::lock_guard<std::mutex> lk(vis_mu); t.out->shut(t.out->fp); } std::vector<float> img(px.size()); for (size_t i = 0; i < img.size(); i++) { const uint32_t z = static_cast<uint32_t>(px[i]) << 16; std::memcpy(&img[i], &z, 4); }
            check_cuda(cudaMemcpy(a, img.data(), img.size() * 4, cudaMemcpyHostToDevice), "vis img");
            gpu_vision_patch_conv(reinterpret_cast<const float*>(a), t.H, t.W, W(0), x); gpu_rmsnorm_bf16(x, W(1), x, 2048, 1e-5f, N); t.stage = 1;
        } else if (t.stage <= 30) {
            const int b = 6 + (t.stage - 1) * 9;
            if (t.sub == 0) {
                gpu_rmsnorm_bf16(x, W(b), h, 2048, 1e-5f, N);
                gpu_linear_bf16_batch(cublas, W(b + 1), h, q, 2048, 2048, N); gpu_linear_bf16_batch(cublas, W(b + 2), h, k, 2048, 2048, N); gpu_linear_bf16_batch(cublas, W(b + 3), h, v, 2048, 2048, N); gpu_vision_rope_2d(q, k, gh, gw); t.sub = 1;
            }
            if (t.sub <= t.slices) { const int h0 = 16 * (t.sub - 1) / t.slices, h1 = 16 * t.sub / t.slices; if (h1 > h0) gpu_vision_attn_fast(q, k, v, N, a, mst::main_st, h0, h1); t.sub++; }
            if (t.sub > t.slices) {
                row_parallel(W(b + 4), a, h, q, 2048, N); gpu_add_bf16(x, h, x, N * 2048);
                gpu_rmsnorm_bf16(x, W(b + 5), h, 2048, 1e-5f, N); gpu_linear_bf16_batch(cublas, W(b + 6), h, f1, 6144, 2048, N); gpu_linear_bf16_batch(cublas, W(b + 8), h, f3, 6144, 2048, N);
                gpu_vision_silu_mul(f1, f3, f1, N * 6144, mst::main_st, canon::calc_mode & canon::CM_SILU); row_parallel(W(b + 7), f1, h, f3, 6144, N); gpu_add_bf16(x, h, x, N * 2048); t.stage++; t.sub = 0;
            }
        } else {
            gpu_rmsnorm_bf16(x, W(2), x, 2048, 1e-5f, N); gpu_vision_patch_merge_unfold(x, gh, gw, q); gpu_linear_bf16_batch(cublas, W(3), q, h, 2048, 8192, M); gpu_linear_bf16_batch(cublas, W(4), h, k, D_MODEL, 2048, M);
            gpu_vision_gelu_tanh(k, M * D_MODEL); gpu_linear_bf16_batch(cublas, W(5), k, v, D_MODEL, D_MODEL, M); check_cuda(cudaStreamSynchronize(mst::main_st), "vis out");
            std::vector<uint16_t> e(static_cast<size_t>(M) * D_MODEL); check_cuda(cudaMemcpy(e.data(), v, e.size() * 2, cudaMemcpyDeviceToHost), "vis d2h"); cudaFree(t.buf); t.gpu += now_sec() - t0;
            std::printf("[VISION] image %d, %d x %d, %d tokens: %.3f s of work in %d steps, %.3f s in all\n", t.out->uid, t.H, t.W, M, t.gpu, t.steps + 1, now_sec() - t.t0); std::fflush(stdout);
            size_t ram = e.size() * 2; { std::lock_guard<std::mutex> lk(vis_mu); for (const auto& [u, p] : vis_store) if (p.use_count() > 1 && p->fe < 0) ram += p->e.size() * 2; } uint64_t sum = 0; const int fe = ram > VIS_RAM ? vis_out(e, sum) : -1;
            std::lock_guard<std::mutex> lk(vis_mu); if (fe >= 0) { t.out->fe = fe; t.out->sum = sum; } else t.out->e = std::move(e); t.out->used = now_sec(); t.out->ready = true; vis_tasks.pop_front(); vis_trim();
            return true;
        }
        check_cuda(cudaStreamSynchronize(mst::main_st), "vis step"); t.gpu += now_sec() - t0; t.steps++; return true;
    }
    void vis_tick(double budget, bool alone) {
        const double t0 = now_sec();
        for (size_t i = 0; i < vis_tasks.size();) {               // nobody waits for it any more (the store and the task hold it)
            { std::lock_guard<std::mutex> lk(vis_mu); if (vis_tasks[i].out.use_count() > 2) { i++; continue; } vis_store.erase(vis_tasks[i].out->uid); }
            if (vis_tasks[i].buf) { check_cuda(cudaDeviceSynchronize(), "vis drop"); cudaFree(vis_tasks[i].buf); } vis_tasks.erase(vis_tasks.begin() + static_cast<std::ptrdiff_t>(i));
        }
        while (!vis_tasks.empty() && now_sec() - t0 < budget) if (!vis_step(alone)) break;
        if (vis_tasks.empty()) vis_short = 0;
    }
    static std::vector<std::string> split_list(const std::string& s) { std::vector<std::string> v; std::stringstream f(s); std::string x; while (std::getline(f, x, ',')) v.push_back(x); return v; }
    static void vis_refuse(PendingJob& j, const std::string& why, const std::string& more = "") { const std::string m = "{\"event\":\"error\",\"error\":\"" + why + "\"" + more + "}\n"; try_send_all(j.cli, m.data(), m.size()); ::close(j.cli); j.cli = -1; }
    // reads the images of a request (image_ids: hex, separated by commas; image_hw: [h, w, h, w ...]; image_files: BF16 pixels, 3 x h x w, needed for images that are not in the store; an empty name: not sent) and answers at once: an "images" event,
    // or an error: need_images (need: which ones; send again with these files), images_wait (others have to be encoded first; ask again a little later). Runs in the thread that accepts requests; the files are not needed after the answer.
    // The operation "images" has the same fields without a prompt: the engine keeps these images for this client until it hangs up and says images_ready when all are encoded, so many images can come in parts. false: refused
    bool vis_prepare(PendingJob& j) {
        const auto ids = split_list(extract_str(j.line, "image_ids")), files = split_list(extract_str(j.line, "image_files")); const auto hw = extract_int_array(j.line, "image_hw");
        if (ids.empty() || ids.size() > 999 || hw.size() != ids.size() * 2) { vis_refuse(j, "bad image list"); return false; }
        std::vector<int> rows; for (size_t i = 0; i < ids.size(); i++) { const int H = hw[2 * i], W = hw[2 * i + 1]; if (H <= 0 || W <= 0 || H % 28 || W % 28 || H > 1540 || W > 1540) { vis_refuse(j, "bad image size"); return false; } rows.push_back(H / 28 * (W / 28)); }
        std::vector<VisPtr> got(ids.size()), fresh; std::vector<int> need; size_t add = 0; std::string list; auto find = [&](size_t i) { const auto known = vis_uid.find(ids[i]); if (known == vis_uid.end() && vis_uid.size() >= VIS_UIDS) return -1; int& uid = vis_uid[ids[i]]; if (!uid) uid = static_cast<int>(vis_uid.size()); const auto f = vis_store.find(uid); got[i] = f == vis_store.end() ? nullptr : f->second; return uid; };
        for (size_t i = 0; i < ids.size(); i++) {
            int uid; { std::lock_guard<std::mutex> lk(vis_mu); uid = find(i); } if (uid < 0) { vis_refuse(j, "image numbers are used up, restart the engine"); return false; }
            if (!got[i]) for (const VisPtr& p : fresh) if (p->uid == uid) got[i] = p;
            if (!got[i]) {
                if (std::find(need.begin(), need.end(), uid) != need.end()) continue; const std::string path = i < files.size() && !files[i].empty() ? staged_path(files[i]) : std::string(); auto p = std::make_shared<VisEmb>(); p->uid = uid; p->rows = rows[i]; p->H = hw[2 * i]; p->W = hw[2 * i + 1];
                struct stat s{}; p->fp = path.empty() ? -1 : ::open(path.c_str(), O_RDONLY | O_CLOEXEC); if (p->fp < 0 || ::fstat(p->fp, &s) != 0 || static_cast<size_t>(s.st_size) != p->px()) { need.push_back(uid); list += (list.empty() ? "" : ",") + std::to_string(i); continue; }
                add += p->px(); fresh.push_back(p); got[i] = p;
            }
            if (got[i]->rows != rows[i]) { vis_refuse(j, "bad image size"); return false; }
        }
        if (!need.empty()) { vis_refuse(j, "need_images", ",\"need\":[" + list + "]"); return false; }
        if (add) { size_t in = 0; { std::lock_guard<std::mutex> lk(vis_mu); for (const auto& [u, p] : vis_store) in += p->px(); } if (in + add > VIS_IN) { vis_say[3]++; vis_refuse(j, add > VIS_IN ? "too many new images at once, send them in parts" : "images_wait"); return false; } }
        const bool hold = j.op == "images"; auto tok = std::make_shared<std::vector<int>>(hold ? std::vector<int>() : load_job_tokens(j.line)); size_t k = hold ? got.size() : 0; int r = 0;
        for (int& t : *tok) if (t == IMG_TOK) { if (k >= got.size()) { k++; break; } t = IMG_BIT | got[k]->uid << IMG_ROWS | r; if (++r == rows[k]) { r = 0; k++; } } else if (is_img(t)) { k = got.size() + 1; break; }
        if (k != got.size() || r) { vis_refuse(j, "image tokens do not match the images"); return false; }
        { std::lock_guard<std::mutex> lk(vis_mu); for (const VisPtr& p : fresh) vis_store.emplace(p->uid, p); for (const VisPtr& p : got) p->used = now_sec(); }
        j.tok = tok; j.imgs = std::move(got); const std::string m = "{\"event\":\"images\",\"new\":" + std::to_string(fresh.size()) + "}\n"; try_send_all(j.cli, m.data(), m.size()); return true;
    }
    // requests with images leave the queue until all their images are encoded, then they come back to its front
    void vis_take(std::mutex& q_mu, std::deque<PendingJob>& q) {
        std::vector<PendingJob> in, out; if (now_sec() - vis_trimmed > 1) { std::lock_guard<std::mutex> lk(vis_mu); vis_trim(); }
        for (size_t i = 0; i < vis_holds.size();) if (client_socket_alive(vis_holds[i].cli)) i++; else { ::close(vis_holds[i].cli); vis_holds.erase(vis_holds.begin() + static_cast<std::ptrdiff_t>(i)); }
        { std::lock_guard<std::mutex> lk(q_mu); for (size_t i = 0; i < q.size();) if (q[i].vis == 1) { in.push_back(std::move(q[i])); q.erase(q.begin() + static_cast<std::ptrdiff_t>(i)); } else i++; if (!in.empty()) queued_jobs.store(static_cast<int>(q.size()), std::memory_order_relaxed); }
        for (PendingJob& j : in) {
            for (const VisPtr& p : j.imgs) if (!p->ready && !p->failed && !p->tasked) { p->tasked = true; VisTask t; t.out = p; t.H = p->H; t.W = p->W; vis_tasks.push_back(std::move(t)); }
            vis_waits.push_back(std::move(j));
        }
        for (size_t i = 0; i < vis_waits.size();) {
            PendingJob& j = vis_waits[i]; bool all = true, bad = false; for (const VisPtr& p : j.imgs) { all &= p->ready; bad |= p->failed; }
            if (!client_socket_alive(j.cli)) { ::close(j.cli); j.cli = -1; } else if (bad) vis_refuse(j, "not enough memory for this image"); else if (all && j.op == "images") { const char m[] = "{\"event\":\"images_ready\"}\n"; try_send_all(j.cli, m, sizeof m - 1); vis_holds.push_back(std::move(j)); } else if (all) { j.vis = 2; out.push_back(std::move(j)); } else { i++; continue; }
            vis_waits.erase(vis_waits.begin() + static_cast<std::ptrdiff_t>(i));
        }
        if (out.empty()) return;
        std::lock_guard<std::mutex> lk(q_mu); for (size_t i = out.size(); i-- > 0;) q.push_front(std::move(out[i])); queued_jobs.store(static_cast<int>(q.size()), std::memory_order_relaxed);
    }
