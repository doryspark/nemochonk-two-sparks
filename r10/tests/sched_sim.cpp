// see sched_sim.py. The parts between the marks are the engine's own code
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using __nv_bfloat16 = uint16_t;
static constexpr int MAX_CONC_SLOTS = 6, MTP_DEPTH = 6, DRAFT_MAX = 63, KV_PAGE_TOKENS = 1024, MAX_PREFIX_CPS = 10, MAX_CHUNK = 512, D_MODEL = 8, NUM_GDP = 1, GDP_CONV_CH_LOCAL = 1, GDP_HEADS_LOCAL = 1, GDP_V_DIM = 1024, GDP_K_DIM = 7680, PF_LONG = 3072, NUM_DSA = 1; static constexpr uint32_t RULE_FLAG = 1u << 22;
namespace r09 { constexpr int DR_WMAX = 4096, DR_RING = 4224; }
struct SamplerParams { float a = 0, b = 0, c = 0, d = 0; SamplerParams() = default; SamplerParams(float t, int k, float p, float m) : a(t), b(static_cast<float>(k)), c(p), d(m) {} };
struct Top5Pack {}; struct SamplePack {}; struct Draft {}; struct CopyDraft { std::vector<int> h; }; struct NodeStats { uint64_t io_read_bytes, sealed_io_read_bytes, vm_swap_bytes, mem_avail_bytes, resident_bytes, cache_hits, cache_misses, bypass_count; uint32_t verified_keys, active_cache_slots, active_kv_pages; };
struct RuleSlot { struct O { bool pen() const { return false; } } opt; bool grammar() const { return false; } bool stops(int) const { return false; } };
struct VisEmb { int uid = 0; bool ready = true; double used = 0; }; using VisPtr = std::shared_ptr<VisEmb>; static constexpr int IMG_BIT = 1 << 30, IMG_ROWS = 12; static bool is_img(int t) { return (t >> 30) == 1; }
template <class... A> static void quiet(const char*, A&&...) {}
static double clk = 1e6; static double now_sec() { return clk; } static int64_t now_epoch_ms() { return 0; } static FILE* study_open(const char*, const char*) { return nullptr; } static std::mt19937_64 rng; static int rnd(int n) { return n <= 1 ? 0 : static_cast<int>(rng() % static_cast<uint64_t>(n)); } static bool chance(double p) { return static_cast<double>(rng() >> 11) * 0x1p-53 < p; }
static std::map<std::string, int> bad, seen_; static int run_no = 0; static void fault(const std::string& k, const std::string& why) { if (bad[k]++ < 2) std::printf("## FAULT %s (run %d): %s\n", k.c_str(), run_no, why.c_str()); }
struct St { int n = 0; uint64_t h = 1469598103934665603ull; long priv = 0; void add(int t) { h = (h ^ static_cast<uint64_t>(t + 7)) * 1099511628211ull; h ^= h >> 29; n++; } bool operator==(const St& o) const { return n == o.n && h == o.h; } };
static St of(const std::vector<int>& t, size_t n) { St s; for (size_t i = 0; i < n; i++) s.add(t[i]); return s; }
static int word(const St& s, int seed) { const uint64_t x = (s.h ^ static_cast<uint64_t>(seed) * 0xD6E8FEB86659FD93ull) * 0x9FB21C651E98DF25ull; return seed < 100 && (x >> 40) % 4000 == 0 ? 2 : 3 + static_cast<int>((x >> 20) % 50); }      // the next word is a fixed function of everything read
struct Pg { std::vector<int> t = std::vector<int>(KV_PAGE_TOKENS, -7); bool cold = false; int frame = -1; bool cold2 = false; int frame2 = -1; }; using PgP = std::shared_ptr<Pg>;
struct Frame { int what = -1; std::vector<int> t; St s; bool ok = false; };
static bool try_send_all(int, const char*, size_t) { return true; }
struct Req { long id; int seed = 0; std::vector<int> prompt; int most; bool keep, gone = false, done = false, cut = false; std::vector<int> got; int leave = -1; };
static std::map<int, Req*> by_cli; static bool client_socket_alive(int c) { return !by_cli.at(c)->gone; }
struct Eng {
    int node = 1; bool cp2_sharded = true, enable_2way_default = true; int max_concurrent_default = MAX_CONC_SLOTS; uint32_t cp_dummy = 0;
    __nv_bfloat16* d_prefix_conv[MAX_PREFIX_CPS] = {}; __nv_bfloat16 one = 0; std::vector<PgP> pages[MAX_CONC_SLOTS]; St state[MAX_CONC_SLOTS], cps[MAX_PREFIX_CPS]; std::vector<Frame> frames = std::vector<Frame>(6000); double p_write = 0, p_read = 0, p_cold = 0; uint32_t room = 400; size_t base = 0;
    struct { struct { Eng* e; int load() const { return static_cast<int>(e->pages[0].size()); } } num_pages; bool ensure_capacity(int t, int, int) { Eng& e = *num_pages.e; return e.add1(0, (t + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS); } } kv_cache{{this}};
    // the pages of node 2 are only counted. The engine's own driver_slot_pages and driver_ensure_cap run here (PAGES), with a stand-in for the wire; either node may lack the room for a page (p_add)
    int n2[MAX_CONC_SLOTS] = {}; double p_add = 0; bool bad_state = false; int exp_runner = 0, dsa_scratch = 0, peer_fd = 0; enum { SPMD_ENSURE_CAP = 2, SPMD_SLOT_PAGES = 34 }; static bool any_extra_allocated() { return false; } static void driver_free_extra_slots() {}
    bool add1(int s, int w) { while (slot_pages(s) < w) { if (chance(p_add)) return false; pages[s].push_back(std::make_shared<Pg>()); } return true; } bool add2(int s, int w) { while (n2[s] < w) { if (chance(p_add)) return false; n2[s]++; } return true; }
    void cut(int s, int w) { while (slot_pages(s) > w) pages[s].pop_back(); n2[s] = std::min(n2[s], w); } bool set_slot_pages_local(int s, int w) { while (slot_pages(s) > w) pages[s].pop_back(); return add1(s, w); }
    struct RdmaPeerLink { static inline Eng* e; static inline uint32_t r; static void tcp_send_all(int, const uint32_t* m, size_t) { if (m[0] == SPMD_ENSURE_CAP) r = e->add2(0, (static_cast<int>(m[1]) + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS); else { const int s = static_cast<int>(m[1]), w = static_cast<int>(m[2]); e->n2[s] = std::min(e->n2[s], w); r = e->add2(s, w); } } static void tcp_recv_all(int, uint32_t* p, size_t) { *p = r; } };
    void on_both(int s, int p, const char* what) { if (p >= slot_pages(s) || p >= n2[s]) fault("pages_node2", std::string(what) + ": slot " + std::to_string(s) + " page " + std::to_string(p) + ", node 1 has " + std::to_string(slot_pages(s)) + " pages, node 2 " + std::to_string(n2[s]) + " (the engine would stop)"); }
    std::mutex work_mu, snap_mu; struct { NodeStats last_s2; bool has_s2; int64_t last_peer_stats_ms; } snap; std::shared_ptr<RuleSlot> rule_of_[MAX_CONC_SLOTS]; RuleSlot* rule_of[MAX_CONC_SLOTS] = {}; std::atomic<int> queued_jobs{0}; NodeStats local_stats() { return {}; } NodeStats query_peer_stats() { return {}; } std::string rule_info(RuleSlot*) { return ""; }
    static bool interleave_ok() { return true; } struct GrpIn { int sid, n, pos0, n_snap; }; struct Snap { int32_t sid, k, cp; }; void driver_snaps(const std::vector<Snap>&) {}
    int slot_pages(int s) const { return static_cast<int>(pages[s].size()); } const uint8_t* kv_page(int s, int, int p) const { return reinterpret_cast<const uint8_t*>(pages[s][p].get()); }
    static bool pg_cold(const uint8_t* p) { return reinterpret_cast<const Pg*>(p)->cold; } bool pg_shared(const uint8_t* p) const { if (pg_cold(p)) return true; int n = 0; for (auto& v : pages) for (auto& q : v) n += reinterpret_cast<const uint8_t*>(q.get()) == p; return n > 1; }
    size_t both_avail() const { std::set<const Pg*> hot, cool; size_t slots = 0, c = 0; for (int s = 0; s < MAX_CONC_SLOTS; s++) { slots += s && !pages[s].empty(); for (auto& p : pages[s]) (p->cold ? cool : hot).insert(p.get()); } for (auto* p : d_prefix_conv) c += p != nullptr; const size_t u = (hot.size() * 33 + cool.size() + slots * 37 + c * 30) << 20; return base > u ? base - u : 0; }
    size_t raw_avail() const { return both_avail(); }
    bool free_cps(int first) { bool any = false; for (int c = first; c < MAX_PREFIX_CPS; c++) if (d_prefix_conv[c] && !(cp_busy >> c & 1u)) { d_prefix_conv[c] = nullptr; cps[c] = St{}; any = true; } return any; }
    void own(int s, int from, bool content) { int back = 0; for (int p = from + (content ? 1 : 0); p < slot_pages(s); p++) back += pages[s][p]->cold; if (back > 2) fault("cold_back", std::to_string(back) + " cold pages of slot " + std::to_string(s) + " come back into memory at once"); for (int p = from; p < slot_pages(s); p++) if (pages[s][p]->cold || pages[s][p]->cold2 || pages[s][p].use_count() > 1) { auto q = std::make_shared<Pg>(); if (content && p == from) q->t = read(*pages[s][p]); pages[s][p] = q; } }
    std::vector<int> read(const Pg& p) const { return p.cold ? (frames[p.frame].ok && frames[p.frame].what == 0 ? frames[p.frame].t : std::vector<int>(KV_PAGE_TOKENS, -9)) : p.t; }
    void driver_reset_slot(int s) { state[s] = St{}; own(s, 0, false); } void driver_dec_from(int, int) {} void driver_set_pen_prompt_slot(int, const std::vector<int>&) {} void driver_inc_pen_gen_slot(int, int) {}
    bool driver_ensure_slot(int s, int) { if (s == 0) return true; const bool a = add1(s, 1), b = add2(s, 1); return a && b; }
//@PAGES@
    void driver_shrink_cap(int k) { cut(0, k); }
    void driver_keep_own(int s, int pos) { own(s, pos / KV_PAGE_TOKENS, true); }
    void driver_keep_state(int s, int c, bool save, int row = -1) { if (save) { cp_head = row >= 0 ? cp_head | 1u << c : cp_head & ~(1u << c); cps[c] = state[s]; d_prefix_conv[c] = &one; } else state[s] = cps[c]; }
    void driver_keep_copy(int f, int t, int n) { const int k = n / KV_PAGE_TOKENS; const int all = k + (n % KV_PAGE_TOKENS != 0); if (all) on_both(f, all - 1, "copy"); while (slot_pages(t) < all) pages[t].push_back(std::make_shared<Pg>()); n2[t] = std::max(n2[t], all); for (int p = 0; p < k; p++) pages[t][p] = pages[f][p]; if (n % KV_PAGE_TOKENS) { auto q = std::make_shared<Pg>(); q->t = read(*pages[f][k]); pages[t][k] = q; } own(t, k + (n % KV_PAGE_TOKENS != 0), false); }
    uint32_t driver_park(uint32_t op, int what, int sid, int idx, uint32_t f, const char* = "") {
        if (op == 0) return std::min(f, room); if (op == 4) return room; if (op == 5) { frames[f].ok = false; return 1; } Frame& F = frames[f];
        if (what == 0 && op != 5) { on_both(sid, idx, op == 1 ? "written out" : op == 2 ? "read back" : "goes cold"); if (idx >= slot_pages(sid)) return 0; }
        if (op == 1) { if (what == 0 && (pages[sid][idx]->cold || pages[sid][idx]->cold2)) fault("cold_out", "a page that lies on the SSD is copied out as if it were in GPU memory (the engine would stop)"); F.what = what == 0 ? 0 : 1; F.ok = !chance(p_write); if (what == 0) F.t = read(*pages[sid][idx]); else F.s = what == 1 ? cps[idx] : state[sid]; return 1; }
        if (op == 3) { Pg& p = *pages[sid][idx]; if (F.ok && F.what == 0 && !p.cold2 && chance(0.7)) { p.cold2 = true; p.frame2 = static_cast<int>(f); } if (!F.ok || chance(p_cold)) return 0; if (F.what != 0 || F.t != p.t) fault("cold_frame", "a page goes cold on a frame that holds something else"); if (!p.cold2) { if (chance(p_cold)) { p.cold = true; p.frame = static_cast<int>(f); std::vector<int>().swap(p.t); return 0; } p.cold2 = true; p.frame2 = static_cast<int>(f); } p.cold = true; p.frame = static_cast<int>(f); std::vector<int>().swap(p.t); return 1; }
        if (!F.ok || chance(p_read) || (bad_state && what)) return 0; if (F.what != (what == 0 ? 0 : 1)) { fault("frame_kind", "a page is read as a state or the other way round"); return 0; }
        if (what == 0) { PgP& p = pages[sid][idx]; if (p->cold || p.use_count() > 1) fault("shared_write", "a frame is read into a page that others read as well"); p->t = F.t; } else if (what == 1) { cps[idx] = F.s; d_prefix_conv[idx] = &one; } else state[sid] = F.s; return 1;
    }
    struct CpRef {}; bool draft_allowed(bool w, int, bool) { return false; } static bool penalties_active(float r, float p, float f) { return false; } static int parse_moe_mode(const std::string&) { return 0; } std::mutex vis_mu; std::unordered_map<int, VisPtr> vis_store; double p_img = 0; bool vis_in(VisEmb&) { return !chance(p_img); }
//@VISION@
 size_t vis_bytes() { return 0; } double vis_short = 0;
    static int keep_on() { return 2; } template <class J> bool is_multi_eligible(const J&) const { return true; } struct { size_t frame = 33ull << 20; } pk; static std::vector<int> load_job_tokens(const std::string&) { return {}; }
//@MEMBERS@
    void simulate(int steps);
};
void Eng::simulate(int steps) { RdmaPeerLink::e = this;
    std::mutex q_mu; std::deque<PendingJob> job_q; bool pf_dropped = false; (void)pf_dropped;
//@BODY@
    const int play = run_no % 24 >= 12 ? run_no % 24 - 11 : 0; int act = 0, tail = 0; const bool tiny = chance(0.5), dips = chance(0.6), mono = chance(0.35); int dip = 0; size_t high = base; std::vector<std::unique_ptr<Req>> all; struct Talk { std::vector<int> p, a; }; std::vector<Talk> talks; std::vector<std::vector<int>> cut_at, sys; int open = 0, finished = 0, evicted = 0; long ids = 0; std::set<std::pair<int, int>> gone_;
    int uids = 0; auto text = [&](int n) { std::vector<int> v(n); for (int& t : v) t = 100 + rnd(5000); if (n > 900 && chance(play ? 0 : 0.3)) { const int u = ++uids, m = 40 + rnd(400), at_ = rnd(n - m); for (int i = 0; i < m; i++) v[at_ + i] = IMG_BIT | u << IMG_ROWS | i; } return v; };
    auto images = [&](PendingJob& j) { std::set<int> u; for (int t : *j.tok) if (is_img(t)) u.insert((t & (IMG_BIT - 1)) >> IMG_ROWS); for (int i : u) { auto& p = vis_store[i]; if (!p) { p = std::make_shared<VisEmb>(); p->uid = i; } j.imgs.push_back(p); } j.vis = u.empty() ? 0 : 2; }; for (int i = 0; i < 3; i++) sys.push_back(text(2100 + rnd(3000)));
    auto truth = [&](const std::vector<int>& p, int most, int seed) { St s = of(p, p.size()); std::vector<int> v; while (static_cast<int>(v.size()) < most) { const int t = word(s, seed); v.push_back(t); if (t == 2) break; s.add(t); } return v; };
    auto add = [&](std::vector<int> p) {
        if (p.empty() || p.size() > 14000) p = text(20 + rnd(1500)); auto r = std::make_unique<Req>(); r->id = ++ids; r->seed = rnd(5); r->prompt = std::move(p); r->most = chance(0.2) ? 1 + rnd(4) : 20 + rnd(chance(0.4) ? chance(0.3) ? 9000 : 3500 : 500); r->keep = !chance(0.12); if (chance(0.08)) r->leave = rnd(400); const int cli = 100000 + static_cast<int>(ids); by_cli[cli] = r.get();
        PendingJob j{cli, "generate", std::string("{\"max_tokens\":") + std::to_string(r->most) + (r->keep ? "" : ",\"keep\":false") + "}"}; j.tok = std::make_shared<std::vector<int>>(r->prompt); images(j); job_q.push_back(std::move(j)); queued_jobs = static_cast<int>(job_q.size()); all.push_back(std::move(r)); open++; };
    auto arrive = [&] {
        if (mono && chance(0.85)) return add(sys[rnd(2)]);      // always the same two questions, as in a test that asks one question many times
        if (chance(tiny ? 0.35 : 0.12)) { std::vector<int> p = text(chance(0.2) ? 30 + rnd(300) : 500 + rnd(3000)); for (int i = 2 + rnd(5); i > 0; i--) add(p); return; }      // one question asked several times at once
        if (chance(0.15)) { std::vector<const Req*> o; for (auto& r : all) if (!r->done) o.push_back(r.get()); if (!o.empty()) return add(o[rnd(static_cast<int>(o.size()))]->prompt); }      // the question of somebody at work
        const int k = rnd(100); if (talks.empty() || k < 12) return add(text(20 + rnd(3000))); const Talk& c = talks[talks.size() - 1 - rnd(std::min<int>(12, static_cast<int>(talks.size())))]; std::vector<int> p = c.p; auto more = [&](const std::vector<int>& v) { p.insert(p.end(), v.begin(), v.end()); };
        if (k < 45) { more(c.a); more(text(1 + rnd(600))); } else if (k < 55) { more(std::vector<int>(c.a.begin(), c.a.begin() + rnd(static_cast<int>(c.a.size()) + 1))); more(text(rnd(40))); }
        else if (k < 80 && !cut_at.empty()) { p = cut_at[cut_at.size() - 1 - rnd(std::min<int>(6, static_cast<int>(cut_at.size())))]; if (chance(0.7)) more(text(1 + rnd(30))); } else if (k < 88) {} else { p = sys[rnd(3)]; more(text(1 + rnd(1200))); }
        add(p); };
    // the state and the pages of a request against its text
    auto check = [&](ActiveSlot& st, const std::vector<int>& t, int n, const char* where) {
        const Req& r = *by_cli.at(st.cli); const St w = of(t, n); std::ostringstream o; o << where << ": request " << r.id << ", " << n << " tokens by the text, the state has read " << state[st.slot_id].n << " (taken over " << st.reused << ", answer tokens in the prompt " << st.back << ")"; if (!(state[st.slot_id] == w)) { fault("state", o.str()); state[st.slot_id].n = w.n; state[st.slot_id].h = w.h; }
        if (slot_pages(st.slot_id) * KV_PAGE_TOKENS < n) return fault("pages", o.str()); if (n) on_both(st.slot_id, (n - 1) / KV_PAGE_TOKENS, "a pass"); for (int pg = 0; pg * KV_PAGE_TOKENS < n; pg++) { const std::vector<int> v = read(*pages[st.slot_id][pg]); const int m = std::min(KV_PAGE_TOKENS, n - pg * KV_PAGE_TOKENS); if (!std::equal(v.begin(), v.begin() + m, t.begin() + pg * KV_PAGE_TOKENS)) return fault("kv", o.str() + ", page " + std::to_string(pg) + (pages[st.slot_id][pg]->cold ? " (cold)" : "")); const Pg& q = *pages[st.slot_id][pg]; if (q.cold2) { const Frame& F = frames[q.frame2]; if (!F.ok || F.what != 0 || !std::equal(F.t.begin(), F.t.begin() + m, t.begin() + pg * KV_PAGE_TOKENS)) return fault("kv_node2", o.str() + ", page " + std::to_string(pg) + ": node 2 reads something else from its SSD"); } }
        const long p = state[st.slot_id].priv; if (p && p != r.id) fault("private", o.str() + ": goes on from what request " + std::to_string(p) + ", which shares nothing, has read"); if (!r.keep && !p && n > 0) fault("private_in", o.str() + ": shares nothing, but goes on from another request"); };
    auto absorb = [&](ActiveSlot& st, int t) { if (is_img(t) && !vis_store.count((t & (IMG_BIT - 1)) >> IMG_ROWS)) { fault("image", "an image that has to be read is not there (the engine would stop), taken over " + std::to_string(st.reused) + ", answer tokens in the prompt " + std::to_string(st.back)); } St& s = state[st.slot_id]; const Req& r = *by_cli.at(st.cli); PgP& p = pages[st.slot_id][s.n / KV_PAGE_TOKENS]; if (p->cold || p->cold2 || p.use_count() > 1) { fault("shared_write", "a request writes into a page that others read as well"); own(st.slot_id, s.n / KV_PAGE_TOKENS, true); } pages[st.slot_id][s.n / KV_PAGE_TOKENS]->t[s.n % KV_PAGE_TOKENS] = t; s.add(t); s.priv = r.keep ? 0 : r.id; };
    auto ended = [&](Req* r) { if (r->done) return; r->done = true; open--; finished++; if (!r->gone) { const auto w = truth(r->prompt, r->most, r->seed); if (r->cut ? r->got.size() > w.size() || !std::equal(r->got.begin(), r->got.end(), w.begin()) : r->got != w) fault("answer", "request " + std::to_string(r->id) + " got another answer than alone"); } talks.push_back({r->prompt, r->got}); if (talks.size() > 60) talks.erase(talks.begin()); };
    auto end_slot = [&](ActiveSlot& st) { Req* r = by_cli.at(st.cli); finish_slot(st); ended(r); };
    auto put = [&](ActiveSlot& st) { Req* r = by_cli.at(st.cli); if (static_cast<int>(r->got.size()) != st.generated - 1) fault("order", "tokens lost or said twice"); r->got.push_back(st.cur_tok); if (st.ends(st.cur_tok)) st.hit_eos = true; if (st.hit_eos || st.generated >= st.max_tokens) { end_slot(st); return false; } return true; };
    auto first = [&](ActiveSlot& st, int xf_row, int chunk) {
        if (st.back > 0) { seen_[st.reused ? "(gone on from a shorter state)" : "(gone on from nothing)"]++; }  if (st.reused && st.cp_at >= 0 && cp_len[st.cp_at] < st.n_prompt && (st.back || !st.keep || st.n_prompt < KEEP_LEAST)) seen_[st.back ? "(an older state still there when an answer goes on)" : !st.keep ? "(same, shares nothing, paused while its prompt was read)" : "(same, short prompt)"]++;
        st.prefill_done = true; if (park_on()) st.imgs.clear(); st.cur_pos = st.n_prompt; //@FIN@
        st.generated = st.back + 1; st.out.assign(1, st.cur_tok); put(st); };
    auto over = [&](ActiveSlot& st, Req* r) { if (st.active || std::any_of(job_q.begin(), job_q.end(), [&](const PendingJob& j) { return by_cli.at(j.cli) == r; })) return; r->cut = true; ended(r); };      // no room: it waits, gave way, or was cut off
    auto prompt_step = [&](ActiveSlot& st) {
        if (!client_socket_alive(st.cli)) { st.client_ok = false; return end_slot(st); }
        if (st.reused == st.n_prompt) { if (st.cp_at < 0 || !(cp_head >> st.cp_at & 1u)) { fault("repeat", std::string("a repeated prompt without its state, ") + (st.cp_at < 0 ? "the buffer was taken away (the engine would stop here)" : "no last hidden state") + ", answer tokens in the prompt " + std::to_string(st.back)); st.client_ok = false; Req* r = by_cli.at(st.cli); r->gone = true; finish_slot(st); ended(r); return; } check(st, st.prompt, st.n_prompt, "repeated"); st.cur_tok = word(cps[st.cp_at], by_cli.at(st.cli)->seed); seen_["prompts repeated"]++; return first(st, 0, 1); }
        const int off = st.prefill_off, chunk = std::min(chance(0.5) ? PF_LONG : MAX_CHUNK, st.to_go()); Req* me = by_cli.at(st.cli); if (!grow_to(st, off + chunk)) return over(st, me); st.piece_end = off + st.to_go(); if (chunk > MAX_CHUNK) plan_snaps({GrpIn{st.slot_id, chunk, off, 0}}); check(st, st.prompt, off, "reading");
        for (int i = 0; i < chunk; i++) { absorb(st, st.prompt[off + i]); if (chunk > MAX_CHUNK && st.snap_next == off + i + 1) { cps[st.snap_cp] = state[st.slot_id]; d_prefix_conv[st.snap_cp] = &one; cp_head &= ~(1u << st.snap_cp); } } if (chunk > MAX_CHUNK) snaps_done(st);
        st.prefill_off += chunk; const bool last = st.prefill_off == st.n_prompt; if (!last && st.prefill_off == st.piece_end) store_branch(st, st.piece_end); if (!last) return; st.cur_tok = word(state[st.slot_id], by_cli.at(st.cli)->seed); first(st, 0, chunk); };
    auto write_step = [&](ActiveSlot& st) {
        Req* me = by_cli.at(st.cli); if (slot_pages(st.slot_id) * KV_PAGE_TOKENS < std::min(st.total(), st.cur_pos + DRAFT_MAX + 2) && !grow(st)) return over(st, me); std::vector<int> t = st.prompt; t.insert(t.end(), st.out.begin(), st.out.end() - 1); check(st, t, st.cur_pos, "writing");
        for (int k = 1 + rnd(chance(0.3) ? 60 : 8); k > 0; k--) { absorb(st, st.cur_tok); st.cur_pos++; st.cur_tok = word(state[st.slot_id], by_cli.at(st.cli)->seed); st.generated++; st.out.push_back(st.cur_tok); if (!put(st)) return; } };
    std::map<int, double> left_; auto owners = [&] { std::vector<int> n(pf_own.size(), 0); auto c = [&](const std::vector<int>& v) { for (int f : v) if (f >= 0) n[f]++; }; for (auto& k : kept) c(k.fr); for (auto& s : slots) if (s.active) c(s.fr); for (auto& e : parked) { c(e.pg); for (auto& s : e.st) if (s.frame >= 0) n[s.frame]++; } for (size_t f = 0; f < n.size(); f++) { if (pf_own[f] > n[f]) { fault("leak", "a frame that nobody has counts as taken"); pf_own[f] = n[f]; } else if (pf_own[f] < n[f]) { fault("owners", "a frame in use counts as free"); pf_own[f] = n[f]; } }
        for (int k = 0; k < MAX_CONC_SLOTS; k++) if (const std::vector<int>* v = slots[k].active ? &slots[k].fr : kept[k].cp >= 0 ? &kept[k].fr : nullptr) for (int p = 0; p < std::min(slot_pages(k), (slots[k].active ? slots[k].prefill_done ? slots[k].cur_pos : slots[k].prefill_off : static_cast<int>(kept[k].tok.size())) / KV_PAGE_TOKENS); p++) { const Pg& g = *pages[k][p]; const int have = p < static_cast<int>(v->size()) ? (*v)[p] : -1; if ((g.cold && g.frame != have) || (g.cold2 && g.frame2 != have)) fault("not_written_down", "slot " + std::to_string(k) + " reads page " + std::to_string(p) + " from frame " + std::to_string(g.cold ? g.frame : g.frame2) + ", and frame " + std::to_string(have) + " is written down for it"); }
        for (const Parked& e : parked) for (const ParkSt& q : e.st) if (const Frame& F = frames[static_cast<size_t>(q.frame)]; q.frame >= 0 && F.ok && F.what == 1 && F.s.n != q.pos) fault("filed", "a state on the disks has read " + std::to_string(F.s.n) + " tokens and is filed under " + std::to_string(q.pos));
        for (const Parked& e : parked) if (e.owner && std::none_of(slots, slots + MAX_CONC_SLOTS, [&](const ActiveSlot& q) { return q.active && q.seq == e.owner; }) && std::none_of(job_q.begin(), job_q.end(), [&](const PendingJob& j) { return j.on && j.on->seq == e.owner; }) && !left_.count(e.id)) left_[e.id] = clk; for (const auto& [i, t] : left_) if (clk - t < 0.001) fault("private_left", "what a request that shares nothing put on the disks is still there after its end"); };
    // twelve plays with random sizes, because chance alone goes there too rarely. used(): what everything takes now; low(x): memory for x MiB above the line at which somebody has to give way
    auto used = [&] { const size_t b = base; base = 1ull << 50; const size_t u = (1ull << 50) - both_avail(); base = b; return u; }; auto low = [&](int x) { base = used() + ((2300ull + x) << 20); };
    std::vector<int> P; Req *A = nullptr, *B = nullptr; auto ask = [&](std::vector<int> p, int most, bool keep) { add(p); Req* r = all.back().get(); r->most = most; r->leave = -1; r->seed = 100 + static_cast<int>(all.size()); r->keep = keep; auto& j = job_q.back(); j.line = std::string("{\"max_tokens\":") + std::to_string(most) + (keep ? "" : ",\"keep\":false") + "}"; return r; };
    auto paused = [&](Req* r) { return std::any_of(job_q.begin(), job_q.end(), [&](const PendingJob& j) { return j.on && by_cli.at(j.cli) == r; }); }; auto whole = [&](Req* r) { std::vector<int> v = r->prompt; v.insert(v.end(), r->got.begin(), r->got.end()); return v; }; std::vector<int> at_pause; const int lenA = 300 + rnd(500), lenB = 5000 + rnd(2500), at = 150 + rnd(600); static bool never = false;
    auto stage = [&] {
        if (play == 1 || play == 2) {      // two ask the same; one gives way, no room on the disks; the other ends and leaves the state of the question; the first reads its answer again from there. play 2: it gives way once more, this time onto the disks. Then: go on from its text
            if (act == 0) { room = 100; base = 6000ull << 20; P = text(600 + rnd(2500)); B = ask(text(100), 60, true); A = ask(P, 4000 + lenA, true); if (play == 2) ask(text(100), 9000, true); act = 1; } else if (act == 1 && A->got.size() > 3 && B->done) {      // (a small one first, so that B gets the lower slot: of two equal states that of the lower slot is given up first)
                 B = ask(P, lenB, true); act = 2; }
            else if (act == 2 && static_cast<int>(B->got.size()) > at && !B->done) { room = 0; clk += 11; act = 3; } else if (act == 3) { if (paused(B)) { for (auto& j : job_q) if (j.on) at_pause = *j.tok; act = 4; } else if (B->done || A->done) act = 9; else low(10); }
            else if (act == 4) { if (A->done) { base = 6000ull << 20; act = 5; } else low(125); } else if (act == 5 && !paused(B)) { if (play == 2 && !B->done) { room = 100; clk += 11; act = 6; } else act = 8; }
            else if (act == 6) { if (B->done || never) { base = 6000ull << 20; act = 8; } else if (paused(B)) { base = 6000ull << 20; act = 7; } else if (B->got.size() > at_pause.size() - P.size() + 5) low(10); } else if (act == 7 && !paused(B)) act = 8;
            else if (act == 8 && B->done) { std::vector<int> p = whole(B); if (p.size() < 13000) { p.push_back(7); ask(p, 30, true); } p = at_pause; p.push_back(9); ask(p, 30, true); ask(at_pause, 30, true); act = 9; }
        } else if (play == 3) {      // a long answer to a short question; its oldest pages go to the disks; then the conversation is stored
            if (act == 0) { room = 100; base = 6000ull << 20; A = ask(text(550 + rnd(450)), 6500, true); act = 1; } else if (act == 1) { if (A->done) { base = 6000ull << 20; act = 9; } else if (A->got.size() > 4600) low(30); }
        } else if (play == 5) {      // a request that shares nothing gives way while its long prompt is read (no room on the disks); somebody else ends and leaves a shorter state on the disks; it must not go on from there, and nobody from it
            if (act == 0) { room = 100; base = 6000ull << 20; P = text(600 + rnd(1500)); ask(text(100), 9000, true); A = ask(P, 3500 + lenA, true); act = 1; } else if (act == 1 && A->got.size() > 3) { std::vector<int> p = P, q = text(6000 + rnd(3000)); p.insert(p.end(), q.begin(), q.end()); B = ask(p, 20, false); act = 2; }
            else if (act == 2) { if (std::any_of(slots, slots + MAX_CONC_SLOTS, [&](const ActiveSlot& q) { return q.active && by_cli.at(q.cli) == B && q.prefill_off >= 512 && !q.prefill_done; })) { room = 0; clk += 11; low(10); act = 3; } else if (B->done) act = 9; }
            else if (act == 3) { if (paused(B)) { room = 100; clk += 11; act = 4; } else if (B->done || A->done) act = 9; else low(10); } else if (act == 4) { if (!parked.empty()) { base = 6000ull << 20; act = 5; } else low(125); }
            else if (act == 5 && B->done) { std::vector<int> p = whole(B); p.push_back(8); ask(p, 20, true); act = 9; }
        } else if (play == 6) {      // B: a long text, an image, some words. The state behind its question is given up. A, which came later, asks the long text alone and gives way in the middle of reading it: stored. Then the disks are full and B gives way without being stored; nobody holds its image any more and it is thrown away. B goes on from what A has stored, which ends before the image
            if (act == 0) { room = 100; base = 6000ull << 20; P = text(9000 + rnd(4000)); ask(text(100), 9000, true); std::vector<int> p = P, q = text(100 + rnd(500)); const int u = ++uids; for (int i = 0; i < 200; i++) p.push_back(IMG_BIT | u << IMG_ROWS | i); p.insert(p.end(), q.begin(), q.end()); B = ask(p, 6000, true); act = 1; }
            else if (act == 1 && B->got.size() > 3) { while (give_back(0)) {} for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0) keep_drop(i); A = ask(P, 6000, true); act = 2; }
            else if (act == 2 && std::any_of(slots, slots + MAX_CONC_SLOTS, [&](const ActiveSlot& q) { return q.active && !q.prefill_done && q.prefill_off >= 2048 && q.n_prompt == static_cast<int>(P.size()); })) { for (auto& q : slots) if (q.active && !q.prefill_done && q.n_prompt == static_cast<int>(P.size())) { evict(q); break; } room = static_cast<uint32_t>(pf_used()); clk += 11; for (auto& q : slots) if (q.active && by_cli.at(q.cli) == B) { evict(q); break; } if (rnd(3)) vis_store.clear(); act = 9; } else if (act == 2 && A->got.size() > 0) act = 9;
        } else if (play == 7) {      // a long conversation: memory is short for a moment, node 1 cannot move its oldest page to the SSD, node 2 can. It is kept; then the disks lose their room; then somebody goes on with it
            if (act == 0) { room = 100; base = 6000ull << 20; A = ask(text(9500 + rnd(3000)), 40, true); act = 1; } else if (act == 1 && A->got.size() > 3) { cool(false, true); act = 2; }
            else if (act == 2 && std::any_of(kept, kept + MAX_CONC_SLOTS, [](const Kept& q) { return q.cp >= 0 && q.disk; })) { room = 2 + rnd(3); clk += 11; ask(text(600 + rnd(300)), 5, true); act = 3; } else if (act == 3 && pf_cap <= 5) { std::vector<int> p = whole(A); p.push_back(8); room = 100; ask(p, 20, true); act = 9; }
        } else if (play == 8) {      // a request with two states (one in the middle of its long question) gives way onto the disks; afterwards two ask what each of them is good for
            if (act == 0) { room = 200; base = 6000ull << 20; P = text(6000 + rnd(3000)); ask(text(100), 3000, true); A = ask(P, 2000, true); act = 1; }
            else if (act == 1 && A->got.size() > 3) { for (auto& q : slots) if (q.active && by_cli.at(q.cli) == A) { if (q.cp2 >= 0) { seen_["(gives way with two states)"]++; at_pause = std::vector<int>(P.begin(), P.begin() + q.pos2); } evict(q); break; } for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0) keep_drop(i); act = 2; }
            else if (act == 2) { std::vector<int> p = at_pause; p.push_back(11); ask(p, 30, true); p = P; p.push_back(12); ask(p, 30, true); act = 9; }
        } else if (play == 9 || play == 10) {      // by the second round of the review (round2/work/test_unpark_cool*.cpp), unchanged but for the names: R3 comes back from the SSD while memory is short and R1 reads the same beginning; R1 ends; 9: others write, 10: the disks lose their room
            static Req *R1 = nullptr, *R2 = nullptr, *R2b = nullptr, *F1 = nullptr, *R3 = nullptr;
            static std::vector<int> S, P2;
            if (act == 0) {
                room = 64; base = 6000ull << 20;
                S = text(4096);
                auto t1 = text(4000);
                std::vector<int> p1 = S; p1.insert(p1.end(), t1.begin(), t1.end());
                R1 = ask(p1, 2000, true);
                // R2 triggers must_wait -> store_branch creates kept[5] (4096 tokens, shared with R1, R1.fr EMPTY!)
                auto t2 = text(1000);
                P2 = S; P2.insert(P2.end(), t2.begin(), t2.end());
                R2 = ask(P2, 5, true);
                act = 1;
            } else if (act == 1 && R2->done && std::any_of(kept, kept + MAX_CONC_SLOTS, [](const Kept& k){ return k.cp >= 0 && k.shared && k.disk; })) {
                // NOW kept[5] is parked on SSD (kept[5].fr = [f0, f1, f2, f3]), while R1 (slots[0]) STILL has R1.fr EMPTY!
                // Drop R2's kept slot, then ask R2b (S + 1000 new tokens) so R2b copies kept[5] WITH kept[5].fr = [f0, f1, f2, f3]!
                for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0 && !kept[i].shared) keep_drop(i);
                auto t2b = text(1000);
                P2 = S; P2.insert(P2.end(), t2b.begin(), t2b.end());
                R2b = ask(P2, 5, true);
                act = 11;
            } else if (act == 11 && R2b->done) {
                // Wait until R2b's kept slot (5096 tokens, sharing [f0..f3]) is parked on SSD!
                bool r2b_parked = false;
                for (auto& e : parked) if (e.tok == P2) r2b_parked = true;
                if (r2b_parked) {
                    for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0 && !kept[i].shared) keep_drop(i);
                    F1 = ask(text(50), 2, false); // unshare slot 1 page 0, keep 1 free allocated cp
                    act = 10;
                }
            } else if (act == 10 && F1->done) {
                std::vector<int> p3 = P2; auto t3 = text(200); p3.insert(p3.end(), t3.begin(), t3.end());
                R3 = ask(p3, 1500, true);
                // Slot 1 has 1 unshared page (add==0 in room()), 1 free cp for free_cp() in unpark.
                // Inside unpark: +33M (keep_copy frees slot1 pg0), +30M (keep_drop_one drops kept[5]), +32M (go_cold pg0) = +95M.
                // low(-15) -> 2285 + 95 = 2380M < 2388M -> MUST call cool() on R1 pg1!
                low(-40);
                act = 2;
            } else if (act == 2 && std::any_of(slots, slots + MAX_CONC_SLOTS, [&](const ActiveSlot& s){ return s.active && by_cli.at(s.cli) == R3; })) {
                base = 6000ull << 20;
                R1->gone = true;
                act = 3;
            } else if (act == 3 && R1->done) {
                for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0) keep_drop(i);
                if (play == 10) { room = 1; clk += 11; }
                else {
                // NO disk shrink! room stays 200! Just send a new request R_other whose pages get written via pf_new() -> overwrites freed frame 13!
                clk += 1000; for (int z = 0; z < 10; z++) ask(text(7500), 1, true);
                }
                act = 9;
            }
        } else if (play == 11) {      // a long text comes back from the SSD while memory is short: its own first pages go cold on the way; then its state cannot be read
            if (act == 0) { LAZY = 2; room = 200; base = 6000ull << 20; A = ask(text(10500 + rnd(1500)), 5, true); act = 1; }
            else if (act == 1 && A->done && std::any_of(kept, kept + MAX_CONC_SLOTS, [](const Kept& q) { return q.cp >= 0 && q.disk; })) { for (int i = 0; i < MAX_CONC_SLOTS; i++) if (kept[i].cp >= 0) keep_drop(i); low(200); bad_state = true; std::vector<int> p = whole(A); p.push_back(8); ask(p, 20, true); act = 9; }
        } else if (play == 12) {      // the oldest pages of a long conversation are cold; somebody changes a turn far back. (That the second state lies so far back needs a moment without a free buffer; it is put there by hand)
            if (act == 0) { room = 200; base = 6000ull << 20; A = ask(text(9500 + rnd(2000)), 5, true); act = 1; }
            else if (act == 1 && A->done) for (Kept& k : kept) if (k.cp >= 0 && k.cp2 >= 0 && k.disk) { cps[k.cp2] = of(k.tok, 1500); cp_len[k.cp2] = k.pos2 = 1500; cp_head &= ~(1u << k.cp2); P.assign(k.tok.begin(), k.tok.begin() + 1600); while (cool(true)) {} const std::vector<int> x = text(300); P.insert(P.end(), x.begin(), x.end()); ask(P, 20, true); act = 9; break; }
        } else {      // a long conversation is being written to the disks when they lose their room
            if (act == 0) { room = 100; base = 6000ull << 20; A = ask(text(7000 + rnd(5000)), 5, true); act = 1; } else if (act == 1 && std::any_of(kept, kept + MAX_CONC_SLOTS, [](const Kept& q) { return q.cp >= 0 && std::count_if(q.fr.begin(), q.fr.end(), [](int x) { return x >= 0; }) >= 5; })) { room = 2 + rnd(3); clk += 11; act = 2; } else if (act == 2) act = 3; else if (act == 3) { std::vector<int> p = whole(A); p.push_back(8); room = 100; clk += 11; ask(p, 20, true); act = 9; }
        } };
    int k = 0; for (; k < steps + 60000; k++) {
        clk += chance(0.02) ? 40 : 0.02 + rnd(100) * 0.02; const bool coming = !play && k < steps; if (play) { stage(); if (act == 9 && !open && ++tail > 60) break; if (k > 20000) break; } else if (!coming && !open) break;
        if (coming && open < 14 && chance(0.2)) for (int i = chance(0.2) ? 5 : 1; i > 0; i--) arrive(); if (k == 60 && tiny && !play) room = rnd(14); if (!tiny && !play && chance(0.002)) room = chance(0.3) ? 10 + rnd(60) : 80 + rnd(400); if (coming && chance(0.01)) base = (2450ull + rnd(1300)) << 20; if (coming && dips) { if (dip > 0 ? --dip == 0 : false) base = high; else if (dip <= 0 && chance(0.02)) { high = std::max<size_t>(base, (3300ull + rnd(1200)) << 20); base = (2380ull + rnd(500)) << 20; dip = chance(0.5) ? 2 + rnd(25) : 40 + rnd(160); } }      // another program takes memory for a while
         if (play) { p_read = p_write = p_img = 0; p_cold = play == 7; } else if (!coming) { base += 200ull << 10; p_read = p_write = 0; }
        for (auto& r : all) if (!r->done && r->leave >= 0 && r->leave-- == 0) r->gone = true;
        if (chance(0.3)) for (auto it = vis_store.begin(); it != vis_store.end();) { if (it->second.use_count() == 1 && chance(0.5)) { it = vis_store.erase(it); seen_["images nobody holds taken away"]++; } else ++it; }      // vis_trim, vis_spill
        for (auto& st : slots) if (st.active && !client_socket_alive(st.cli)) { st.client_ok = false; end_slot(st); }
        try_fill_free_slots(); for (auto& st : slots) if (st.active && !st.prefill_done && st.reused == st.n_prompt) prompt_step(st);      // run_repeats: at once, as in the engine
        const uint32_t e0 = gave_way[0] + gave_way[1];
        std::vector<int> ord(MAX_CONC_SLOTS); for (int i = 0; i < MAX_CONC_SLOTS; i++) ord[i] = i; std::shuffle(ord.begin(), ord.end(), rng); bool busy = false;
        for (int i : ord) if (slots[i].active && !slots[i].prefill_done) { busy = true; prompt_step(slots[i]); break; } for (int i : ord) if (slots[i].active && slots[i].prefill_done) { busy = true; write_step(slots[i]); }
        if (gave_way[0] + gave_way[1] != e0) { evicted++; for (auto& j : job_q) if (j.on && j.on->back > 0) { if (j.on.use_count() == 1 && j.on.get()->park < 0 && gone_.insert({j.cli, j.on->back}).second) seen_[std::any_of(parked.begin(), parked.end(), [&](const Parked& e) { return e.wait.lock() == j.on; }) ? "(answer paused, stored)" : "(answer paused, to be read again)"]++;  cut_at.push_back(std::vector<int>(j.tok->begin(), j.tok->end() - 1)); cut_at.push_back(*j.tok); if (cut_at.size() > 40) cut_at.erase(cut_at.begin(), cut_at.begin() + 10); } }
        if (!busy || chance(0.3)) for (int i = 0; i < (play == 4 ? 1 : 6) && park_tick(); i++) {} owners();
    }
    if (open) { std::ostringstream o; o << open << " requests never ended; waiting " << job_q.size(); for (auto& j : job_q) o << " [prompt " << j.tok->size() << " op " << j.op << " cli " << j.cli << " gone on " << (j.on ? j.on->back : -1) << " " << j.line << "]"; for (auto& st : slots) if (st.active) o << " slot " << st.slot_id << ": prompt " << st.n_prompt << " reused " << st.reused << " read " << st.prefill_off << " to go " << st.to_go() << " branch " << st.branch << " done " << st.prefill_done << " written " << st.generated << "/" << st.max_tokens << " pages " << slot_pages(st.slot_id); o << "; free " << (both_avail() >> 20) << " MiB"; for (auto& r : all) if (!r->done) o << "; request " << r->id << " prompt " << r->prompt.size() << " got " << r->got.size() << " gone " << r->gone; fault("stuck", o.str()); } seen_["requests ended"] += finished; if (play) seen_["(play " + std::to_string(play) + (act == 9 ? " to its end)" : " not finished)")]++; seen_["gave way, stored"] += gave_way[0]; seen_["gave way, read again"] += gave_way[1]; seen_["cut off for memory"] += gave_way[2]; seen_["came back from the disks"] += static_cast<int>(park_in_n);
    if (cp_bad) fault("length_offered", std::to_string(cp_bad) + " times a state was offered for a text of another length"); for (int i = 0; i < 3; i++) { clk += 11; pf_check(); } if (size_t n = std::count(pf_disk.begin(), pf_disk.end(), 1); park_mode > 0 && n > pf_cap) for (size_t f = 0; f < pf_disk.size(); f++) if (pf_disk[f] && !pf_own[f]) { fault("disk_room", "the disks have less room, and frames that nobody has are not given back"); break; }
    for (auto& s : slots) if (s.active) s.active = false; by_cli.clear(); vis_store.clear();
}
int main(int n, char** v) {
    const int runs = std::atoi(v[1]), steps = std::atoi(v[3]); if (!freopen("/dev/null", "a", stderr)) {} 
    for (run_no = 0; run_no < runs; run_no++) { rng.seed(static_cast<uint64_t>(std::atoi(v[2])) * 1000003 + run_no); auto e = std::make_unique<Eng>(); e->base = (2700ull + rnd(700)) << 20; e->room = 70 + rnd(400); if (chance(0.5)) { e->p_write = 0.05 * rnd(5); e->p_read = 0.03 * rnd(5); e->p_cold = chance(0.5) ? 1.0 : 0.05 * rnd(3); e->p_img = chance(0.3) ? 0.05 : 0; } if (run_no % 24 < 12) { if (run_no % 2) e->LAZY = 2; if (run_no % 3 == 0) e->p_add = 0.05; } e->simulate(steps); }
    std::printf("##"); for (auto& [k, c] : seen_) std::printf(" %s %d |", k.c_str(), c); std::printf("\n## faults:"); int all = 0; for (auto& [k, c] : bad) { std::printf(" %s %d", k.c_str(), c); all += c; } std::printf("%s\n## %s\n", all ? "" : " none", all ? "FAIL" : "PASS"); return all != 0;
}
