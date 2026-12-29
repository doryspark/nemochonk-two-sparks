    // ================= R09: drafts =================
    // Both nodes run the same passes of the draft layer and take the same decisions (same bits in, same code), so one command starts all passes of a step.
    //   linear: node 1 multiplies the token half (it has the embeddings), node 2 the hidden-state half; attention: 16 of 32 query heads each;
    //   router, latents, final projection: complete on both; shared expert: half of the neurons each; experts: as in the main model.
    // Drafts are proposals; the main model checks each one. Nothing here can change an answer.
    // Cache: ring of the last positions per request, equal on both nodes; no limit on the length of an answer.
    struct DrMats { canon::C12Mat lin, q, k, v, wo, router, latent, up, sh1, sh2; } dm; canon::C12Mat dm_half[2];
    std::vector<uint8_t> dr_pool;                                       // draft tensors in the order of dr_dim, until dr_convert
    static constexpr int DR_NT = 24;
    static uint64_t dr_bytes(int i) {
        const uint64_t D = D_MODEL;
        const uint64_t n[DR_NT] = {D * 2 * D, D, D, D, D, D, 8192 * D, 256 * D, 256 * D, D * 8192, D, D, 1024 * D, 128 * D, 8 * D, 128, 128, MOE_NUM_EXPERTS * D, MOE_NUM_EXPERTS * 2, MOE_LATENT * D, MOE_LATENT, D * MOE_LATENT, 7168 * D, D * 7168};
        return n[i] * 2;                                                // 18 (router bias) is FP32
    }
    // node 1: the hash-verified pool goes to node 2 with the hash of every tensor; both keep only their part, as 12-bit matrices
    void dr_load(const std::unordered_map<uint32_t, const G012Check*>* sums) {
        uint64_t off[DR_NT + 1] = {0}; for (int i = 0; i < DR_NT; i++) off[i + 1] = off[i] + ((dr_bytes(i) + 255) & ~uint64_t(255));
        std::vector<uint8_t> h(off[DR_NT]), sha(DR_NT * 32);
        if (node == 1) {
            for (int i = 0; i < DR_NT; i++) {
                const auto& mi = mtp_info[mtp_ids[i]]; if (mi.nbytes != dr_bytes(i)) { std::fprintf(stderr, "unexpected draft tensor size %d\n", i); std::exit(39); }
                check_cuda(cudaMemcpy(h.data() + off[i], d_mtp_dense_pool + mi.offset, mi.nbytes, cudaMemcpyDeviceToHost), "dr d2h"); std::memcpy(sha.data() + i * 32, sums->at(static_cast<uint32_t>(mtp_ids[i]))->key_sha, 32);
            }
            cudaFree(d_mtp_dense_pool); d_mtp_dense_pool = nullptr;
            rdma.send_bulk(sha.data(), sha.size()); rdma.send_bulk(h.data(), h.size());
        } else { rdma.recv_bulk(sha.data(), sha.size()); rdma.recv_bulk(h.data(), h.size()); }
        for (int i = 0; i < DR_NT; i++) { uint8_t s[32]; sha256_bytes(h.data() + off[i], dr_bytes(i), s); if (!sha256_eq(s, sha.data() + i * 32)) { std::fprintf(stderr, "FATAL: draft tensor %d differs from its hash\n", i); std::exit(39); } }
        auto src = [&](int i) { return reinterpret_cast<const uint16_t*>(h.data() + off[i]); };
        auto cols = [&](int i, int M, int K, int k0, int n) { std::vector<uint16_t> o(static_cast<size_t>(M) * n); for (int r = 0; r < M; r++) std::memcpy(o.data() + static_cast<size_t>(r) * n, src(i) + static_cast<size_t>(r) * K + k0, static_cast<size_t>(n) * 2); return o; };
        const int me = node - 1; const size_t b0 = c12.bytes12;
        dm.lin = c12.add(cols(0, D_MODEL, 2 * D_MODEL, me * D_MODEL, D_MODEL).data(), D_MODEL, D_MODEL, false);
        dm.q = c12.add(src(6) + static_cast<size_t>(me) * 4096 * D_MODEL, 4096, D_MODEL, false); dm.k = c12.add(src(7), 256, D_MODEL, false); dm.v = c12.add(src(8), 256, D_MODEL, false);
        dm.wo = c12.add(cols(9, D_MODEL, 8192, me * 4096, 4096).data(), D_MODEL, 4096, false);
        dm.router = c12.add(src(17), MOE_NUM_EXPERTS, D_MODEL, false); dm.latent = c12.add(src(19), MOE_LATENT, D_MODEL, false); dm.up = c12.add(src(21), D_MODEL, MOE_LATENT, false);
        c12.add_pair(src(22) + static_cast<size_t>(me) * 3584 * D_MODEL, 3584, D_MODEL, cols(23, D_MODEL, 7168, me * 3584, 3584).data(), D_MODEL, dm.sh1, dm.sh2);
        const int small[] = {1, 2, 3, 4, 5, 18, 20}; uint64_t at = 0; for (int i : small) { mtp_off[i] = at; at += (dr_bytes(i) + 255) & ~uint64_t(255); }
        check_cuda(cudaMalloc(&d_mtp_dense_pool, at), "dr small"); for (int i : small) check_cuda(cudaMemcpy(d_mtp_dense_pool + mtp_off[i], src(i), dr_bytes(i), cudaMemcpyHostToDevice), "dr h2d");
        std::printf("[Node %d] draft layer: 24 tensors verified, this node's part kept (%.1f MB)\n", node, (c12.bytes12 - b0) / 1e6); std::fflush(stdout);
    }

    __nv_bfloat16 *d_dr_res = nullptr, *d_dr_out = nullptr; float *d_dr_part = nullptr, *d_dr_ml = nullptr; __nv_bfloat16* dr_ring[MAX_CONC_SLOTS]{};
    r09::DrRow *h_dr_rows = nullptr, *d_dr_rows = nullptr; uint32_t dr_blk = 0; static constexpr uint32_t DR_BLKS = 16; cudaEvent_t ev_dr = nullptr;
    int dr_win = r09::DR_WMAX;                                          // positions the draft attention sees
    void dr_init() {
        check_cuda(cudaMalloc(&d_dr_res, static_cast<size_t>(r09::DR_ROWS) * D_MODEL * 2), "dr res"); check_cuda(cudaMalloc(&d_dr_out, static_cast<size_t>(MAX_MULTI_T) * D_MODEL * 2), "dr out");
        check_cuda(cudaMalloc(&d_dr_part, static_cast<size_t>(MAX_CONC_SLOTS) * r09::DR_NCH * r09::DR_HEADS * 256 * 4), "dr part"); check_cuda(cudaMalloc(&d_dr_ml, static_cast<size_t>(MAX_CONC_SLOTS) * r09::DR_NCH * r09::DR_HEADS * 2 * 4), "dr ml");
        check_cuda(cudaHostAlloc(&h_dr_rows, sizeof(r09::DrRow) * r09::DR_ROWS * DR_BLKS, cudaHostAllocMapped), "dr rows"); check_cuda(cudaHostGetDevicePointer(&d_dr_rows, h_dr_rows, 0), "dr rowsp");
        check_cuda(cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming), "dr ev"); dr_slot(0);
    }
    void dr_slot(int sid) { if (!dr_ring[sid]) check_cuda(cudaMalloc(&dr_ring[sid], static_cast<size_t>(r09::DR_RING) * 512 * 2), "dr ring"); }
    void dr_free(int sid) { if (dr_ring[sid]) cudaFree(dr_ring[sid]); dr_ring[sid] = nullptr; }

    struct DrIn { int sid, src, tok; int64_t pos, lo; };                // one position: hidden state row src, the token after it, its place in the request; lo: first position with a valid cache row
    // rows of the cache for T positions (any requests); afterwards d_dr_res and d_x hold residual and normalized input, d_q the queries of the first n_q rows
    void dr_rows(const DrIn* in, int T, int n_q, const __nv_bfloat16* hidden, const r09::DrRow*& rows) {
        r09::DrRow* h = h_dr_rows + static_cast<size_t>(dr_blk % DR_BLKS) * r09::DR_ROWS; rows = d_dr_rows + static_cast<size_t>(dr_blk % DR_BLKS) * r09::DR_ROWS; dr_blk++;
        for (int t = 0; t < T; t++) h[t] = r09::DrRow{dr_ring[in[t].sid], in[t].src, in[t].tok, static_cast<int32_t>(in[t].pos % r09::DR_RING), static_cast<int32_t>(std::min<int64_t>(dr_win, in[t].pos - in[t].lo + 1))};
        const bool one = node == 1;
        r09::dr_pick_kernel<<<T, 256, 0, mst::main_st>>>(one ? dense_bf16(global_ids[0]) : hidden, rows, mtp_bf16(one ? 2 : 3), d_x, one);
        canon::cgemm({{&dm.lin, rdma_tx_cur_dev(), true}}, d_x, T);
        link_exchange(mark(), static_cast<size_t>(T) * D_MODEL * sizeof(float));
        r09::dr_join_kernel<<<T, 256, 0, mst::main_st>>>(rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, nullptr, d_dr_res, mtp_bf16(4), d_x);
        if (n_q && T <= 8) canon::cgemm({{&dm.q, d_q, false}, {&dm.k, d_k, false}, {&dm.v, d_v, false}}, d_x, T);
        else { canon::cgemm({{&dm.k, d_k, false}, {&dm.v, d_v, false}}, d_x, T); if (n_q) canon::cgemm({{&dm.q, d_q, false}}, d_x, n_q); }
        r09::dr_store_kernel<<<T, 256, 0, mst::main_st>>>(d_k, d_v, rows);
    }
    // the rest of the layer for the first T rows of dr_rows -> normalized outputs d_dr_out and the candidates of the output layer (dcand)
    void dr_finish(int T, const r09::DrRow* rows, int max_n) {
        r09::dr_attn_kernel<<<dim3((max_n + r09::DR_CH - 1) / r09::DR_CH, T), 256, 0, mst::main_st>>>(d_q, rows, d_dr_part, d_dr_ml);
        r09::dr_attn_join_kernel<<<dim3(r09::DR_HEADS, T), 256, 0, mst::main_st>>>(rows, d_dr_part, d_dr_ml, d_attn_mid);
        canon::cgemm({{&dm.wo, rdma_tx_cur_dev(), true}}, d_attn_mid, T);
        dp(1);
        const size_t yn = static_cast<size_t>(T) * D_MODEL, mn = static_cast<size_t>(T) * MOE_LATENT;
        link_exchange(mark(), yn * sizeof(float));
        r09::dr_join_kernel<<<T, 256, 0, mst::main_st>>>(rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, d_dr_res, d_dr_res, mtp_bf16(5), d_x);
        // R09: half of the router and latent rows on each node, exchanged while the shared experts run (as half_start / half_finish)
        const bool half = half_mode() != 0; float* tx = rdma_tx_slot_dev(rdma.seq_id + half);
        if (half) {
            if (!dm_half[0].q) { dm_half[0] = rows_of(dm.router, (node - 1) * 256, 256); dm_half[1] = rows_of(dm.latent, (node - 1) * 768, 768); }
            float* hx = rdma_tx_cur_dev(); canon::cgemm({{&dm_half[0], hx, true}, {&dm_half[1], hx + static_cast<size_t>(T) * 256, false}}, d_x, T);
        } else {
            canon::cgemm({{&dm.router, d_router_logits, true}, {&dm.latent, d_latent_bf16, false}}, d_x, T);
            gpu_router_topk(d_router_logits, mtp_f32(18), d_router_ids, d_router_weights, T);
            check_cuda(cudaMemcpyAsync(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, mst::main_st), "dr ids"); check_cuda(cudaMemcpyAsync(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, mst::main_st), "dr w");
            gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);
        }
        check_cuda(cudaEventRecord(ev_dr, mst::main_st), "dr evr");
        canon::cgemm({{&dm.sh1, d_ffn_mid, false}}, d_x, T); gpu_clamped_relu2(d_ffn_mid, T * 3584); canon::cgemm({{&dm.sh2, tx, true}}, d_ffn_mid, T);
        cudaEvent_t sh = mark(); dp(2);
        if (half) {
            { auto* idle = rdma.idle; rdma.idle = nullptr; link_exchange(ev_dr, static_cast<size_t>(T) * (256 * 4 + 768 * 2)); rdma.idle = idle; } const cudaStream_t es = exp_runner.stream; const float *me = rdma_tx_last_dev(), *pe = rdma_rx_last_dev();
            nc422::moe_join_kernel<<<T, 256, 0, es>>>(node == 1 ? me : pe, node == 1 ? pe : me, d_router_logits, d_latent_f32); gpu_router_topk(d_router_logits, mtp_f32(18), d_router_ids, d_router_weights, T, es);
            check_cuda(cudaMemcpyAsync(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, es), "dr ids"); check_cuda(cudaMemcpyAsync(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, es), "dr w"); check_cuda(cudaEventRecord(ev_dr, es), "dr evr");
        }
        check_cuda(cudaEventSynchronize(ev_dr), "dr evs");
        exp_runner.launch_local_gpu_async(comp_pool, experts, NUM_MOE, T, h_ids_pin, h_weights_pin, d_latent_f32, tx + yn, false, nullptr, 0, true);
        check_cuda(cudaEventSynchronize(exp_runner.ev_done), "dr moe"); exp_runner.check_native(); dp(3);
        link_exchange(sh, (yn + mn) * sizeof(float)); dp(4);
        gpu_combine_rmsnorm_add(rdma_tx_last_dev() + yn, rdma_rx_last_dev() + yn, mtp_bf16(20), d_moe_normed, T);
        canon::cgemm({{&dm.up, d_extra, false}}, d_moe_normed, T);
        r09::dr_join_kernel<<<T, 256, 0, mst::main_st>>>(rdma_tx_last_dev(), rdma_rx_last_dev(), d_extra, d_dr_res, nullptr, mtp_bf16(1), d_dr_out);
        dp(5);
        const double t1 = now_sec(); dcand.clear();
        if (draft_head.on()) {
            int32_t id[MAX_CONC_SLOTS]; float v[MAX_CONC_SLOTS]; draft_head.run(mat(global_ids[3]), d_dr_out, T, d_logits_batch, id, v);
            const size_t nc = static_cast<size_t>(T) * DH_CAP; float* tx = reinterpret_cast<float*>(rdma.cur_tx()); std::memcpy(tx, draft_head.h_cand, nc * 4); std::memcpy(tx + nc, draft_head.h_val, nc * 4);
            rdma.exchange_inplace(nc * 8); const float* b = reinterpret_cast<const float*>(rdma.last_rx());
            dcand.assign(T, {});
            for (int t = 0; t < T; t++) for (int w = 0; w < 2; w++) for (int c = 0; c < DH_CAP; c++) {              // same order on both nodes
                const bool mine = w == node - 1; int32_t r; float x;
                if (mine) { r = draft_head.h_cand[t * DH_CAP + c]; x = draft_head.h_val[t * DH_CAP + c]; } else { std::memcpy(&r, b + t * DH_CAP + c, 4); x = b[nc + t * DH_CAP + c]; }
                if (x > -INFINITY) dcand[t].push_back({r + (w ? VOCAB_LOCAL : 0), x});
            }
        } else {
            const uint8_t so[MAX_MULTI_T] = {}; const uint32_t zf[MAX_CONC_SLOTS] = {}; const float zp[MAX_CONC_SLOTS] = {};
            run_lm_head_multi_local(d_dr_out, T, false, so, zf, zp, zp, zp, dr_t5);
        }
        mstat.mtp_head += now_sec() - t1; dp(6);
    }
    std::vector<Top5Pack> dr_t5;

    // ---- one drafting stage. Rows first .. first + n_row - 1 of the last forward pass are positions pos ... of request sid; tok: the token after each of them.
    struct DrSlot { int32_t sid, first, n_row, kmax; int64_t pos, lo, gen; uint64_t seed; SamplerParams sp; int32_t tok[DRAFT_MAX + 1]; float hit, miss; };
    struct DrCmd { uint32_t cmd; int32_t n, room, win; float thr; int32_t cal; float row, pass, tok; int32_t cand; float sharp[MTP_DEPTH]; CalW w; DrSlot s[MAX_CONC_SLOTS]; };      // cal: use the calibrated confidences
    // both nodes choose the drafts themselves: whatever the choice depends on must come with the command, never from a file or a clock of one node

    struct DrFill { uint32_t cmd; int32_t sid, first, n; int64_t pos; };
    void dr_stage(const DrCmd& c, Draft out[][DRAFT_MAX], int* n_out) {
        const double t0 = now_sec(); dp(10); dr_win = c.win; if (c.cand > 0) dh_want = c.cand;
        cm_arm();                                                        // the accepted lengths of the last pass are final now
        DrIn in[MAX_MULTI_T + MAX_CONC_SLOTS]; int T = 0, n_e = 0, act[MAX_CONC_SLOTS]; float conf[MAX_CONC_SLOTS]; CalS cs[MAX_CONC_SLOTS]; int room = c.room;
        for (int i = 0; i < c.n; i++) { n_out[i] = 0; conf[i] = 1; const DrSlot& s = c.s[i]; if (s.kmax > 0) { const int e = s.n_row - 1; act[n_e++] = i; in[T++] = DrIn{s.sid, s.first + e, s.tok[e], s.pos + e, s.lo}; } }
        for (int i = 0; i < c.n; i++) { const DrSlot& s = c.s[i]; for (int e = 0; e < s.n_row - (s.kmax > 0); e++) in[T++] = DrIn{s.sid, s.first + e, s.tok[e], s.pos + e, s.lo}; }
        const __nv_bfloat16* hidden = d_x_final;
        for (int d = 0; ; d++) {
            const r09::DrRow* rows; dr_rows(in, T, n_e, hidden, rows); dp(0);
            mstat.mtp_n++; mstat.mtp_t += T;
            if (!n_e) break;
            int mx = 1; for (int t = 0; t < n_e; t++) mx = std::max<int>(mx, std::min<int64_t>(dr_win, in[t].pos - in[t].lo + 1));
            dr_finish(n_e, rows, mx); hidden = d_dr_out;
            int m = 0; DrIn nx[MAX_CONC_SLOTS];
            for (int j = 0; j < n_e; j++) {
                if (mid_on && c.n == 1) { if (!d) mid_c.clear(); mid_c.emplace_back(); for (const DCand& w : dcand[j]) mid_c.back().push_back({w.id, w.v}); std::sort(mid_c.back().begin(), mid_c.back().end(), [](const auto& a, const auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); }); }
                const int i = act[j]; const DrSlot& s = c.s[i]; const Draft q = choose_draft(j, dr_t5, s.sp, s.seed, s.gen + d, c.sharp[std::min(d, MTP_DEPTH - 1)]); conf[i] *= c.cal ? cal_conf(c.w, d, q, cs[i], s.hit, s.miss) : q.p;
                if (conf[i] < c.thr || room <= 0) continue;
                out[i][n_out[i]++] = q; room--;
                if (n_out[i] < s.kmax && room > 0) { nx[m] = DrIn{s.sid, j, q.tok, in[j].pos + 1, s.lo}; act[m++] = i; }
            }
            dp(7);
            if (!m) break;
            // one more pass reads all matrices of the draft layer again, however few requests are left: is what it can add worth it? (study/mtp/stop_sim.py; prices in tokens: time x speed)
            if (c.pass > 0) { float gain = 0; for (int j = 0; j < m; j++) gain += std::max(0.0f, conf[act[j]] * 0.72f - c.row); if (gain < c.pass + c.tok * m) break; }
            std::copy_n(nx, m, in); T = n_e = m;
        }
        mstat.mtp += now_sec() - t0;
    }
    // prompt positions pos .. pos + n - 1 enter the cache of request sid; tok[i]: the token after position pos + i (needed on node 1)
    void dr_fill_local(const DrFill& f, const int* tok) {
        for (int a = 0; a < f.n; a += r09::DR_ROWS) {
            const int n = std::min(r09::DR_ROWS, f.n - a); std::vector<DrIn> in(n);
            for (int i = 0; i < n; i++) in[i] = DrIn{f.sid, f.first + a + i, tok ? real_tok(tok[a + i]) : 0, f.pos + a + i, f.pos + a + i};
            const r09::DrRow* rows; dr_rows(in.data(), n, 0, d_x_final, rows);
        }
        check_cuda(cudaStreamSynchronize(mst::main_st), "dr fill");
    }
    // ---- node 1
    void driver_dr_fill(int sid, const int* tok, int first, int n, int64_t pos) { if (n <= 0) return; const DrFill f{SPMD_DR_FILL, sid, first, n, pos}; RdmaPeerLink::tcp_send_all(peer_fd, &f, sizeof(f)); dr_fill_local(f, tok); }
    void driver_dr_stage(DrCmd& c, Draft out[][DRAFT_MAX], int* n_out) {
        c.cmd = SPMD_DR_STAGE; static double at = 0; static int win = r09::DR_WMAX, cand = 32;
        if (now_sec() - at > 1.0) { at = now_sec(); win = r09::DR_WMAX; cand = 32; if (FILE* h = study_open("/dev/shm/nc422_draft_cand", "r")) { int w; if (std::fscanf(h, "%d", &w) == 1) cand = std::clamp(w, 2, 100); std::fclose(h); } if (FILE* h = study_open("/dev/shm/nc422_draft_win", "r")) { int w; if (std::fscanf(h, "%d", &w) == 1) win = std::clamp(w, 1, r09::DR_WMAX); std::fclose(h); } }      // study switch
        c.win = win; c.cand = cand; for (int k = 0; k < MTP_DEPTH; k++) c.sharp[k] = draft_sharp(k);
        if (rdma.rdma_ok) { std::memcpy(rdma.cur_tx() + 32, &c, sizeof(c)); rdma.send_boxed(sizeof(c)); } else RdmaPeerLink::tcp_send_all(peer_fd, &c, sizeof(c));
        dr_stage(c, out, n_out);
    }
    // positions of a prompt chunk (rows of d_x_final from xf_row on) that the draft attention can still reach at the end of the prompt
    void dr_prompt_chunk(int sid, const std::vector<int>& prompt, int off, int chunk, int xf_row, int end = 0) {      // end: where the reading stops for now (a beginning stored for others)
        const int np = end > 0 ? end : static_cast<int>(prompt.size()), a = std::max(off, np - r09::DR_WMAX), b = std::min(off + chunk, static_cast<int>(prompt.size()) - 1);      // the last position waits for the first token of the answer
        if (b > a) driver_dr_fill(sid, prompt.data() + a + 1, xf_row + (a - off), b - a, a);
    }
