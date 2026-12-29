#pragma once
// Output rules (JSON, JSON Schema, tool calls) for the engine. Host code only; everything that decides a token is here, so it can be tested without a GPU.
//
// Order of the official server: mask -> penalties -> temperature -> min_p -> top_k -> top_p -> draw. The masked distribution is needed at every place, but almost never
// has to be computed. A token is chosen by a race of fixed random numbers: the allowed token with the smallest -log(1-u)/p wins. Forbidden tokens only take part in the race
// and in the threshold of min_p (relative to the best token). So if the winner of the race without the mask is allowed (and with min_p also the best token), it also wins
// with the mask. Only the other places need the values of the complete output layer (rule_first says which rows, rule_second decides them).
// top_k / top_p count tokens, so removed tokens let others in: rows with these limits always use the complete values.
//
// Same result for every draft, batch and path: the decision for a row depends on its values, the rule state after the tokens before it, seed and place only.
#include <bitset>
#include <utility>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "full_sampler.hpp"
#include "nc422_llg.h"

namespace nc422 {

// Options of a request that change or report single values. Order of the official server (vllm/v1/worker/gpu/sample/sampler.py): grammar -> allowed tokens, bias, min_tokens -> penalties -> bad words
// -> thinking budget -> temperature ... ; log-probabilities are those after the grammar and before everything else.
struct RowOpts {
    std::vector<std::pair<int, float>> bias; std::vector<int> stops, allow, lp_ids; std::vector<std::vector<int>> bad; int min_tokens = 0, think = -1, logprobs = -1;      // think: most tokens of a thinking part, -1 no limit; logprobs: how many of the best tokens to report, -1 none at all; lp_ids: report these instead
    std::vector<int> force; int force_draft = 15; bool experts = false; float rep = 1, pres = 0, freq = 0; bool some = false;                // some: only the tokens of allow; force (tests): the answer is this text, its values are reported, at most force_draft of its tokens are drafts of one pass; experts: also the chosen experts
    bool pen() const { return rep != 1 || pres != 0 || freq != 0; }
    bool any() const { return !bias.empty() || !stops.empty() || some || !bad.empty() || min_tokens > 0 || think >= 0 || logprobs >= 0 || pen() || !force.empty() || experts; }
};
struct RowLp { float own = -INFINITY; int rank = 1; std::vector<std::pair<int, float>> top; std::vector<float> raw; };      // raw (tests): the values themselves

class RuleSlot {
public:
    static constexpr int V = 262144, WORDS = V / 32, ROWS = 96, TOK_EOS = 2, TOK_CALLS = 9, TOK_THINK = 34, TOK_END_THINK = 35;
    static constexpr int NEED = -1, FAIL = -2;                          // answers of quick(): complete values needed; the rule allows nothing or the library failed

    // after: the rule begins when the thinking ends (regex, choice, own grammars of structured_outputs), as in the official server; else it covers everything from the first token
    static std::unique_ptr<RuleSlot> make(const NcTok* tok, const std::string& text, bool after, const std::vector<int>& prompt, std::string& err) {
        char msg[600] = {}; if (!tok || nc_tok_size(tok) != static_cast<uint32_t>(V)) { err = "no output rules in this engine"; return nullptr; }
        NcGram* g = nc_gram_new(tok, text.data(), text.size(), msg, sizeof msg); if (!g) { err = msg; return nullptr; }
        std::unique_ptr<RuleSlot> r(new RuleSlot(g)); r->on = !after;
        if (after) { for (size_t i = prompt.size(); i-- > 0;) if (prompt[i] == TOK_CALLS || prompt[i] == TOK_THINK || prompt[i] == TOK_END_THINK) { r->on = prompt[i] != TOK_THINK; break; } }
        const uint32_t c = TOK_CALLS; r->no_call = !r->on && nc_gram_fits(g, &c, 1) != 1;
        return r;
    }
    // without a grammar: only options
    static std::unique_ptr<RuleSlot> plain() { std::unique_ptr<RuleSlot> r(new RuleSlot(nullptr)); r->on = false; return r; }
    void options(RowOpts o, const std::vector<int>& prompt) {
        opt = std::move(o); std::sort(opt.bias.begin(), opt.bias.end());
        if (opt.some) { allow.assign(WORDS, 0); for (int t : opt.allow) if (t >= 0 && t < V) allow[t >> 5] |= 1u << (t & 31); }
        if (opt.pen()) { met.assign(V, 0); for (int t : prompt) if (t >= 0 && t < V && !met[t]) { met[t] = 1; ids.push_back(t); } cnt.assign(V, 0); }      // ids: every token of the prompt or the answer, once
        if (opt.think >= 0) for (size_t i = prompt.size(); i-- > 0;) if (prompt[i] == TOK_THINK || prompt[i] == TOK_END_THINK) { if (prompt[i] == TOK_THINK) in_think = static_cast<int64_t>(prompt.size() - i) - 1; break; }
    }
    ~RuleSlot() { wait(); if (g) nc_gram_free(g); }
    RuleSlot(const RuleSlot&) = delete; RuleSlot& operator=(const RuleSlot&) = delete;

    // Before a pass: which of the drafts could follow (the others are not worth a row). Then the masks of rows 0 .. result are worked out in the background while the GPUs run.
    int begin(const int* draft, int kd) {
        wait(); d.assign(draft, draft + std::max(0, std::min(kd, ROWS - 1))); int use = 0; bool o = on;
        for (size_t i = 0; i < d.size(); i++) if (d[i] == TOK_EOS) { d.resize(i); break; }      // the end needs no draft: the last row chooses it. The library must never be given it: when a rule is complete it stops by itself, and a further token breaks its state for good
        while (use < static_cast<int>(d.size())) {
            if (o) { std::vector<uint32_t> t(d.begin() + use, d.end()); const int k = nc_gram_fits(g, t.data(), t.size()); use += std::max(0, k); break; }
            const int t = d[use]; if (t == TOK_CALLS && no_call) break;
            if (t == TOK_CALLS && g) { o = true; continue; }            // belongs to the rule itself
            use++; if (t == TOK_END_THINK && g) o = true;
        }
        d.resize(use); at = 0; rows = use + 1; if (static_cast<int>(buf.size()) < rows * WORDS) buf.resize(static_cast<size_t>(rows) * WORDS);
        job = std::async(std::launch::async, [this] { work(); }); return use;
    }
    void wait() { if (job.valid()) job.get(); }
    const uint32_t* mask(int r) { wait(); return buf.data() + static_cast<size_t>(r) * WORDS; }
    bool allowed(int r, int t) { return t >= 0 && t < V && (mask(r)[t >> 5] >> (t & 31) & 1u); }

    // Choice of row r from the best token and the winner of the race without the mask
    int quick(int r, int top, int drawn, bool random, const SamplerParams& sp) {
        wait(); if (r >= rows || state[r] < 0) return FAIL;
        if (!opt.force.empty()) seen_[r] = random ? drawn : top;
        if (opt.logprobs >= 0 || !opt.bias.empty() || opt.pen()) return NEED;
        if (only[r] >= 0) return only[r];                               // a single token is possible: no values needed
        if (free[r]) return !random ? top : drawn >= 0 ? drawn : NEED;      // nothing is forbidden here
        if (!random) return allowed(r, top) ? top : NEED;
        if ((sp.top_k > 0 && sp.top_k < V) || (sp.top_p > 0 && sp.top_p < 1)) return NEED;
        if (sp.min_p > 0 && !allowed(r, top)) return NEED;              // without min_p there is no threshold, and the engine's quick path (head_draw) does not know the best token then
        return allowed(r, drawn) ? drawn : NEED;
    }
    // Choice of row r from all values (after penalties)
    int full(int r, const float* x, bool random, const SamplerParams& sp, uint64_t seed, int64_t idx) {
        wait(); if (r >= rows || state[r] < 0) return FAIL;
        const uint32_t* m = mask(r); const uint32_t* const m0 = r < static_cast<int>(all.size()) && !all[r].empty() ? all[r].data() : m; if (opt.logprobs >= 0) score(r, x, m0);
        if (!opt.force.empty() && seen_[r] >= 0) {                      // tests: the quick choice of this row against the choice from all values
            const int c = random ? sample_at(build_full_vocab_dist(x, V, sp), seed, idx) : static_cast<int>(std::max_element(x, x + V) - x); (random ? q_drawn : q_best)++; if (c != seen_[r]) { (random ? q_drawn_bad : q_best_bad)++; std::fprintf(stderr, "[HEAD] WRONG: quick choice %d, from all values %d (%s)\n", seen_[r], c, random ? "drawn" : "best"); }
        }
        if (only[r] >= 0) { if (opt.logprobs >= 0) own(r, x, m0, only[r]); return only[r]; }
        std::vector<float> y(V); float best = -INFINITY; int id = -1;
        for (int i = 0; i < V; i++) { const float v = m[i >> 5] >> (i & 31) & 1u ? x[i] : -INFINITY; y[i] = v; }
        for (const auto& [i, b] : opt.bias) y[i] += b;
        if (opt.pen()) penalties(r, y.data());
        for (int i = 0; i < V; i++) if (y[i] > best) { best = y[i]; id = i; }
        if (id < 0) return FAIL;                                        // no allowed token has a finite value
        if (random) id = sample_at(build_full_vocab_dist(y.data(), V, sp), seed, idx);
        if (opt.logprobs >= 0) own(r, x, m0, id);
        return id;
    }

    // After a pass: the tokens that were really written
    void commit(const int* t, int n) {
        wait();
        for (int i = 0; i < n; i++) {
            if (opt.logprobs >= 0) said = at < static_cast<int>(lp.size()) ? lp[at] : RowLp{};
            at++; n_tok++; think_on(t[i]); if (!opt.bad.empty()) hist.push_back(t[i]); if (opt.pen()) { if (!met[t[i]]) { met[t[i]] = 1; ids.push_back(t[i]); } cnt[t[i]]++; } if (done) continue;
            if (t[i] == TOK_EOS) done = true; else if (!step(g, t[i])) { failed = true; return; }
        }
    }
    bool stops(int t) const { return std::find(opt.stops.begin(), opt.stops.end(), t) != opt.stops.end(); }
    bool grammar() const { return g != nullptr; }
    RowOpts opt; RowLp said;                                            // said: of the token that was committed last
    bool complete() { wait(); return g && on && !failed && (done || nc_gram_accepting(g) == 1); }
    bool applied() const { return on; }
    bool is_done() const { return done; }
    std::string error() { wait(); char m[300] = {}; if (g) nc_gram_error(g, m, sizeof m); return m; }
    uint64_t n_tok = 0, n_rows = 0, n_full = 0; double mask_ms = 0, mask_ms_max = 0;      // rows decided; rows that needed the complete values
    std::atomic<uint64_t> q_best{0}, q_best_bad{0}, q_drawn{0}, q_drawn_bad{0};      // only with force
    bool failed = false;

private:
    explicit RuleSlot(NcGram* p) : g(p) {}
    void think_on(int t) { if (t == TOK_THINK) in_think = 0; else if (t == TOK_END_THINK) in_think = -1; else if (in_think >= 0) in_think++; }
    void keep_all(int r, const uint32_t* m) { if (opt.logprobs >= 0 && all[r].empty()) all[r].assign(m, m + WORDS); }
    // log-probabilities of the values under the grammar (m), without the options
    static bool in(const uint32_t* m, int i) { return m[i >> 5] >> (i & 31) & 1u; }
    void score(int r, const float* x, const uint32_t* m) {
        float top = -INFINITY; for (int i = 0; i < V; i++) if (in(m, i) && x[i] > top) top = x[i];
        double s = 0; for (int i = 0; i < V; i++) if (in(m, i)) s += std::exp(static_cast<double>(x[i]) - top);
        norm[r] = top + std::log(s); RowLp& o = lp[r]; o = RowLp{}; if (!opt.lp_ids.empty()) { for (int i : opt.lp_ids) o.top.push_back({i, lp_of(r, x, m, i)}); return; }
        if (!opt.logprobs) return;
        std::vector<std::pair<float, int>> q; const size_t k = static_cast<size_t>(opt.logprobs); q.reserve(k + 1);      // the k smallest pairs {-value, token}; a heap with the largest of them in front
        for (int i = 0; i < V; i++) if ((q.size() < k || -x[i] <= q.front().first) && in(m, i)) { const std::pair<float, int> e{-x[i], i}; if (q.size() == k) { if (!(e < q.front())) continue; std::pop_heap(q.begin(), q.end()); q.back() = e; } else q.push_back(e); std::push_heap(q.begin(), q.end()); }
        std::sort_heap(q.begin(), q.end()); for (const auto& e : q) { o.top.push_back({e.second, static_cast<float>(-e.first - norm[r])}); if (opt.experts) o.raw.push_back(-e.first); }
        for (int i = 0; i < V && static_cast<int>(o.top.size()) < opt.logprobs; i++) if (!in(m, i)) o.top.push_back({i, -INFINITY});      // the official server always reports as many as were asked for
    }
    float lp_of(int r, const float* x, const uint32_t* m, int i) const { return in(m, i) ? static_cast<float>(x[i] - norm[r]) : -INFINITY; }
    void own(int r, const float* x, const uint32_t* m, int id) { lp[r].own = lp_of(r, x, m, id); int k = 1; for (int i = 0; i < V; i++) k += in(m, i) && x[i] > x[id]; lp[r].rank = k; }
    // as the official kernel: first the factor, then the two subtractions. The drafts before row r count as written
    void penalties(int r, float* y) {
        auto one = [&](int i, int n) { float v = y[i]; if (opt.rep != 1) v *= v > 0 ? 1.0f / opt.rep : opt.rep; v -= opt.freq * static_cast<float>(n); v -= opt.pres * static_cast<float>(n > 0); y[i] = v; };
        std::vector<int> add(d.begin(), d.begin() + r); std::sort(add.begin(), add.end()); auto more = [&](int i) { const auto p = std::equal_range(add.begin(), add.end(), i); return static_cast<int>(p.second - p.first); };
        for (int i : ids) one(i, cnt[i] + (add.empty() ? 0 : more(i)));
        for (size_t k = 0; k < add.size(); k++) if ((!k || add[k] != add[k - 1]) && !met[add[k]]) one(add[k], more(add[k]));
    }
    // x: the rule's state, or a copy of it for the drafts. The state itself never goes back: after rollback() the library can return the mask of the branch that was given up (llguidance issue 389; tests/rules/back.cpp)
    bool step(NcGram* x, int t) {                                       // one token onwards; false: the rule does not take it
        if (!g) return true;
        if (on) return nc_gram_take(x, static_cast<uint32_t>(t)) == 0;
        if (t == TOK_CALLS) { on = true; return nc_gram_take(x, static_cast<uint32_t>(t)) == 0; }
        if (t == TOK_END_THINK) on = true;
        return true;
    }
    void work() {
        const bool on0 = on; NcGram* c = nullptr; const int64_t think0 = in_think; bool bad = false; state.assign(rows, 0); only.assign(rows, -1); free.assign(rows, 0); all.assign(rows, {}); norm.assign(rows, 0); if (!opt.force.empty()) seen_.assign(rows, -1); if (opt.logprobs >= 0) lp.assign(rows, RowLp{});
        for (int r = 0; r < rows; r++) {
            const auto a = std::chrono::steady_clock::now(); uint32_t* m = buf.data() + static_cast<size_t>(r) * WORDS;
            if (bad) { state[r] = -1; continue; }
            if (on) { if (nc_gram_mask(c ? c : g, m, WORDS) != 0) { bad = true; state[r] = -1; continue; } }
            else { std::memset(m, 0xff, WORDS * 4); if (no_call) m[TOK_CALLS >> 5] &= ~(1u << (TOK_CALLS & 31)); free[r] = !no_call; }
            if (opt.some) { keep_all(r, m); for (int w = 0; w < WORDS; w++) m[w] &= allow[w]; free[r] = 0; }
            auto away = [&](int t) { if (t >= 0 && t < V && (m[t >> 5] >> (t & 31) & 1u)) { keep_all(r, m); m[t >> 5] &= ~(1u << (t & 31)); free[r] = 0; } };
            if (static_cast<int64_t>(n_tok) + r < opt.min_tokens) { away(TOK_EOS); for (int t : opt.stops) away(t); }
            for (const auto& b : opt.bad) {
                const int pre = static_cast<int>(b.size()) - 1, len = static_cast<int>(hist.size()) + r; if (pre < 0 || pre > len) continue; bool hit = true;
                for (int i = 0; i < pre && hit; i++) { const int p = len - pre + i; hit = b[i] == (p < static_cast<int>(hist.size()) ? hist[p] : d[p - static_cast<int>(hist.size())]); }
                if (hit) away(b.back());
            }
            int n = 0, id = -1; for (int w = 0; w < WORDS && n < 2; w++) if (m[w]) { n += __builtin_popcount(m[w]); id = w * 32 + __builtin_ctz(m[w]); }
            if (opt.think >= 0 && in_think >= opt.think) only[r] = TOK_END_THINK;      // the last word, as in the official server
            else if (n == 0) state[r] = -1; else if (n == 1) only[r] = id;
            if (n_tok + r < opt.force.size()) only[r] = opt.force[n_tok + r];
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); mask_ms += ms; mask_ms_max = std::max(mask_ms_max, ms);
            if (r + 1 < rows) { think_on(d[r]); if (g && !c && (on || d[r] == TOK_CALLS) && !(c = nc_gram_copy(g))) bad = true; else if (!step(c, d[r])) bad = true; }
        }
        in_think = think0;
        if (c) nc_gram_free(c);
        on = on0;
    }
    NcGram* g; bool on = true, no_call = false, done = false; int rows = 0, at = 0; int64_t in_think = -1;      // in_think: tokens since the thinking began, -1 outside; at: row of the next token to be committed
    std::vector<uint8_t> free; std::vector<std::vector<uint32_t>> all; std::vector<uint32_t> allow; std::vector<uint8_t> met; std::vector<int> cnt, ids, hist;      // all: mask of the grammar alone, where the options took something away and log-probabilities are wanted
    std::vector<double> norm; std::vector<RowLp> lp; std::vector<int> seen_;
    std::vector<int> d, state, only; std::vector<uint32_t> buf; std::future<void> job;
};

// One row of a pass that belongs to a request with a rule
struct RuleRow { RuleSlot* r = nullptr; int k = 0, draft = -1; bool random = false; SamplerParams sp{}; uint64_t seed = 0; int64_t idx = 0; };      // k: row within the request; draft: token of the next row, -1: last row

using RowSet = std::bitset<RuleSlot::ROWS>;      // rows of a pass; 32 requests can fill more than 64

// rows of one request follow each other. out: choices without the mask on entry, final ones on return, except for the rows whose bit is set in the result
inline RowSet rule_first(const RuleRow* q, int T, const int* top, int* out) {
    RowSet want; bool skip = false;
    for (int t = 0; t < T; t++) {
        if (!q[t].r) continue;
        if (q[t].k == 0) skip = false;
        if (skip) continue;
        const int c = q[t].r->quick(q[t].k, top[t], out[t], q[t].random, q[t].sp); q[t].r->n_rows++;
        if (c == RuleSlot::NEED) { want.set(static_cast<size_t>(t)); q[t].r->n_full++; continue; }
        out[t] = c; skip = c != q[t].draft;                             // the rows after a wrong draft are not used
    }
    return want;
}
template <class Values> void rule_second(const RuleRow* q, int T, const RowSet& want, Values&& values, int* out) {      // values(t): all values of row t
    bool skip = false; std::vector<int> given;
    for (int t = 0; t < T; t++) if (q[t].r && !q[t].r->opt.force.empty() && want[static_cast<size_t>(t)]) { q[t].r->wait(); given.push_back(t); }      // a given text: every row counts, they can be looked at side by side
#pragma omp parallel for schedule(dynamic) num_threads(10) if (given.size() > 1)
    for (int i = 0; i < static_cast<int>(given.size()); i++) { const int t = given[static_cast<size_t>(i)]; out[t] = q[t].r->full(q[t].k, values(t), q[t].random, q[t].sp, q[t].seed, q[t].idx); }
    for (int t = 0; t < T; t++) {
        if (!q[t].r || !q[t].r->opt.force.empty()) continue;
        if (q[t].k == 0) skip = false;
        if (skip) continue;
        if (want[static_cast<size_t>(t)]) out[t] = q[t].r->full(q[t].k, values(t), q[t].random, q[t].sp, q[t].seed, q[t].idx);
        skip = out[t] != q[t].draft;
    }
}

}  // namespace nc422
