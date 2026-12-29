#include <memory>
// Dual Spark research runtime. See docs/r05.md for measured limits.
#include <arpa/inet.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <errno.h>
#include <fstream>
#include <list>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <functional>
#include <vector>

#include "../shared/codec.hpp"
#include "../shared/study.hpp"
#include "full_sampler.hpp"
#include "rule_guard.hpp"
#include <fcntl.h>
#include <future>
#include <sys/statvfs.h>
#include "draft_policy.hpp"
#include "kernels_v4_v62.cuh"
#include "cp2_kernels.cuh"
#include "dsa_batched_kernels.cuh"
#include "dsa_gpu_merge.cuh"
namespace nc422 {
__global__ void dsa_gpu_all_kernel(int start_pos, int rank, int32_t* __restrict__ ids_all, int32_t* __restrict__ n_sel_all) {   // n_pos <= DSA_TOPK: attend to everything
    const int t = blockIdx.x, n_pos = start_pos + t + 1, n = rank == 0 ? (n_pos + 1) / 2 : n_pos / 2;
    int32_t* ids = ids_all + static_cast<size_t>(t) * DSA_TOPK;
    for (int i = threadIdx.x; i < n; i += 256) ids[i] = i;
    if (threadIdx.x == 0) n_sel_all[t] = n;
}
}
#include "gdp_batched_kernels.cuh"
#include "native_format.hpp"
#include "r10_save.hpp"
#include <malloc.h>
#include "native_kernels.cuh"
#include "canon.hpp"
#include "c12_load.hpp"
#include "draft_head.cuh"
#include "r09_draft.cuh"
#include "r09_pf.cuh"
#include "r09_pre.cuh"
#include "r09_small.cuh"
#include "copy_draft.hpp"
#include "r09_pick.cuh"
#include "../shared/rdma_link.hpp"

namespace {

using namespace nc422;
// R09 study: with /dev/shm/nc422_alloc present every allocation of 16 MiB or more is listed
static bool alloc_log(size_t n) { static const bool on = study_access("/dev/shm/nc422_alloc", F_OK) == 0; return on && n >= (size_t(16) << 20); }
template <class T> static cudaError_t malloc_logged(T** p, size_t n, int line) { if (alloc_log(n)) std::fprintf(stderr, "[ALLOC] %7.1f MiB line %d\n", n / 1048576.0, line); return cudaMalloc(p, n); }
#define cudaMalloc(p, n) malloc_logged(p, n, __LINE__)

static constexpr int NUM_LAYERS = 92;
static constexpr int NUM_GDP = 40;
static constexpr int NUM_DSA = 12;
static constexpr int NUM_MOE = 36;
static constexpr int EID_SPLIT = 246;           // Text experts: eid<246 on Node 1, eid>=246 on Node 2 (balanced with 256/256 MTP!)
static constexpr int MTP_EID_SPLIT = 256;       // MTP experts: eid<256 on Node 1, eid>=256 on Node 2!
static constexpr int MTP_DEPTH = 6, SNAP_POOL = canon::JR_T, DRAFT_MAX = 63;      // DRAFT_MAX: longest draft of a request, copied ones included
static constexpr size_t W_BYTES = 5505024;
static constexpr size_t S_BYTES = 344064;
static constexpr size_t PAIR_BYTES = W_BYTES + S_BYTES;
static constexpr size_t ITEM_BYTES = 2 * PAIR_BYTES;  // 11,698,176 B
static constexpr int SLAB_SLOTS = 32;           // 32 expert slots per Elastic Cache slab (~374 MB)
static constexpr int MAX_CACHE_SLABS = 14;      // Up to 448 slots/Spark (896 total!) during short context!
static constexpr int MAX_PREFIX_CPS = 32;       // GDP states of prompts, 29.5 MB each on each node, allocated when first used
static constexpr int PREFIX_RING = 8;           // the exclusive path uses the first ones in turn
static constexpr int EXP_BATCH_CAP = 32;

static constexpr int BYPASS_BATCH_CAP = 32;     // Up to 32 experts in ONE fused launch (templated K=1/4/8!)
static constexpr int SAMPLE_TOPK = 128;         // Local top-K per Spark for exact global sampling
static constexpr int PEER_PORT = 19422;
static constexpr int API_PORT = 18422;

enum ShardMode : uint32_t { SHARD_N1_ONLY = 0, SHARD_ROW = 1, SHARD_COL = 2, SHARD_REP = 3 };

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static uint64_t now_epoch_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

static bool client_socket_alive(int fd) {
    char b = 0;
    ssize_t r = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return false;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return false;
    return true;
}

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA FATAL (%s): %s\n", msg, cudaGetErrorString(err));
        std::exit(20);
    }
}

static uint64_t get_io_read_bytes() {
    std::ifstream f("/proc/self/io");
    std::string k; uint64_t v = 0;
    while (f >> k >> v) if (k == "read_bytes:") return v;
    return 0;
}

static uint64_t get_vm_swap_bytes() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmSwap:", 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str() + 7, "%llu", reinterpret_cast<unsigned long long*>(&kb));
            return kb * 1024ull;
        }
    }
    return 0;
}

static uint64_t get_mem_avail_bytes();
static void mem_log(int node, const char* what) {
    std::printf("[MEM] node %d %-24s MemAvail=%.0f MiB\n", node, what, get_mem_avail_bytes() / 1048576.0); std::fflush(stdout);
}
static uint64_t get_mem_avail_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string k; uint64_t v = 0; std::string unit;
    while (f >> k >> v >> unit) if (k == "MemAvailable:") return v * 1024ull;
    return 0;
}

static void pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r <= 0) { std::perror("pread"); std::exit(30); }
        p += r; off += static_cast<uint64_t>(r); n -= static_cast<size_t>(r);
    }
}

static bool try_send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {      // R10: a client that does not read may not hold up the others: megabytes lie in its way already, it gets 2 s
            pollfd x{fd, POLLOUT, 0}; if (::poll(&x, 1, 2000) > 0) continue;
            std::printf("[CLIENT] a client does not read its answer, the connection is given up\n"); std::fflush(stdout); ::shutdown(fd, SHUT_RDWR); watch.beat(); return false;
        }
        if (w <= 0) return false;
        p += w; n -= static_cast<size_t>(w);
    }
    return true;
}

static void set_tcp_fast(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf = 16 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

static int connect_peer_tcp(int node, const std::string& spark1_ip) {
    if (node == 1) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(PEER_PORT);
        inet_pton(AF_INET, spark1_ip.c_str(), &addr.sin_addr);
        for (int i = 0; ::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0; i++) {      // R10: without the cable the address may be gone for a while (restart after a fault): up to 10 minutes
            if (errno != EADDRNOTAVAIL || i >= 1200) { std::perror("bind peer"); std::exit(43); }
            if (i == 0) { std::printf("[Node 1] waiting for the address %s (cable?)\n", spark1_ip.c_str()); std::fflush(stdout); }
            usleep(500000);
        }
        ::listen(srv, 1);
        std::printf("[Node 1] Listening on %s:%d for Spark 2...\n", spark1_ip.c_str(), PEER_PORT);
        std::fflush(stdout);
        int fd = ::accept(srv, nullptr, nullptr);
        ::close(srv);
        if (fd < 0) { std::perror("accept peer"); std::exit(44); }
        set_tcp_fast(fd);
        std::printf("[Node 1] Connected to Spark 2!\n");
        std::fflush(stdout);
        return fd;
    } else {
        for (const int64_t t0 = Watch::now(); Watch::now() - t0 < 600000;) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(PEER_PORT);
            inet_pton(AF_INET, spark1_ip.c_str(), &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                set_tcp_fast(fd);
                std::printf("[Node 2] Connected to Spark 1 (%s:%d)!\n", spark1_ip.c_str(), PEER_PORT);
                std::fflush(stdout);
                return fd;
            }
            ::close(fd);
            usleep(200000);
        }
        std::fprintf(stderr, "[Node 2] Timeout connecting to Spark 1\n");
        std::exit(45);
    }
}

// ---------- Binary Plan V4 Structures ----------

#pragma pack(push, 1)
struct PlanHeaderV4 {
    char magic[8];
    uint32_t node;
    uint64_t shard_size;
    uint32_t n_blocks;
    uint32_t n_dense_tensors;
    uint64_t local_dense_pool_bytes;
    uint32_t n_mtp_tensors;
    uint64_t mtp_dense_pool_bytes;
    uint32_t n_g012_checks;
    uint32_t n_g34_checks;
};
struct DenseEntryV4 { uint32_t shard_mode, rows, cols, bpe; uint64_t local_offset, local_bytes; };
struct MtpEntryV4 { uint64_t offset, nbytes; };
struct BlockRec {
    uint32_t g, kind, k;
    uint64_t t, raw_n, file_pos, comp_z;
    int32_t desc[4];
    uint8_t raw_sha[32], enc_sha[32];
};
struct G012Check { uint32_t group, k; uint64_t expected_n; uint8_t key_sha[32]; };
struct G34Check { uint32_t bi; uint8_t shas[4][32]; };
struct LayerSpec { int32_t op, base; int32_t tids[17]; };
struct MoveMeta {
    uint32_t g, kind, k;
    uint64_t comp_z;
    int32_t desc[4];
    uint8_t raw_sha[32], enc_sha[32], sub_shas[4][32];
};
struct Top5Pack { int32_t ids[5]; float vals[5]; };
struct SamplePack { int32_t ids[SAMPLE_TOPK]; float vals[SAMPLE_TOPK]; float max_s; float sum_e; };
struct NodeStats {
    uint64_t io_read_bytes, sealed_io_read_bytes, vm_swap_bytes, mem_avail_bytes, resident_bytes;
    uint64_t cache_hits, cache_misses, bypass_count;
    uint32_t verified_keys, active_cache_slots, active_kv_pages;
};
#pragma pack(pop)

enum SpmdCmd : uint32_t {
    SPMD_RESET = 1,
    SPMD_ENSURE_CAP = 2,
    SPMD_FORWARD = 3,
    SPMD_RESTORE_GDP = 4,
    SPMD_SAVE_PREFIX_CP = 5,
    SPMD_LOAD_PREFIX_CP = 6,
    SPMD_MTP_EXPERTS = 7,
    SPMD_LM_HEAD_TP2 = 8,
    SPMD_LM_HEAD_SAMPLE = 9,
    SPMD_STATS = 10,
    SPMD_SET_PEN_HIST = 11,
    SPMD_SHRINK_CAP = 12,
    SPMD_INC_PEN_GEN = 13,
    SPMD_SET_PEN_PROMPT = 14,
    SPMD_CLEAR_CACHE = 15,
    SPMD_ENSURE_S1 = 16,
    SPMD_FREE_S1 = 17,
    SPMD_RESET_S1 = 18,
    SPMD_SET_PEN_PROMPT_S1 = 19,
    SPMD_INC_PEN_GEN_S1 = 20,
    SPMD_FORWARD_SLOT1 = 21,
    SPMD_FORWARD_2WAY = 22,
    SPMD_ENSURE_SLOT = 23,
    SPMD_FREE_EXTRA_SLOTS = 24,
    SPMD_RESET_SLOT = 25,
    SPMD_RESTORE_GDP_SLOT = 26,
    SPMD_SET_PEN_PROMPT_SLOT = 27,
    SPMD_INC_PEN_GEN_SLOT = 28,
    SPMD_FORWARD_SLOT = 29,
    SPMD_FORWARD_MULTI = 30,
    SPMD_LM_HEAD_MULTI = 31,
    SPMD_FORWARD_MACRO = 32,
    SPMD_FORWARD_GROUPS = 33,
    SPMD_SLOT_PAGES = 34,
    SPMD_DR_FILL = 35,
    SPMD_DR_STAGE = 36,
    SPMD_PF_GO = 37,          // the long pass goes on
    SPMD_FORWARD_MGROUPS = 38,
    SPMD_KEEP_SAVE = 39,      // state of a slot -> checkpoint buffer
    SPMD_KEEP_LOAD = 40,
    SPMD_KEEP_OWN = 43,       // the slot is written from this position on
    SPMD_KEEP_HEAD = 44,      // logits for a prompt that was read before
    SPMD_KEEP_FREE = 42,      // checkpoint buffer no longer needed
    SPMD_SNAPS = 45,          // the next long pass also stores the states at places inside it
    SPMD_PARK = 48,           // conversations on the SSD (r10_park.inc)
    SPMD_DEC_FROM = 49,       // from which position on a slot's tokens are generated ones (matters in the official mode)
    SPMD_KEEP_COPY = 41,      // attention pages (and draft ring) of one slot -> another
    SPMD_QUIT = 99,
};

static constexpr int GRP = 3;            // prefill chunks per call for the small matrices
#ifndef NC422_MACRO_MAX
#define NC422_MACRO_MAX 8192
#endif
static constexpr int MACRO_MAX = NC422_MACRO_MAX;  // V7.5: experts see up to this many prefill tokens per unpack
static constexpr int MAX_CONC_SLOTS = 32;
static constexpr int MAX_MULTI_T = canon::JR_T; static_assert(MAX_CONC_SLOTS <= canon::JR_G, "journal");

struct FwdCmdHdr {
    uint32_t cmd;
    int32_t T;
    int32_t start_pos;
    int32_t need_logits_count;  // 0, 1, or T
    uint32_t flags;             // bit0: snap_gdp, bit1: use_sampling, bit2: allow_cache_admit
    float inv_temp;
    float rep_pen, pres_pen, freq_pen;
};

struct Fwd2WayHdr {
    uint32_t cmd;
    int32_t pos0, pos1;
    uint32_t flags0, flags1;
    float inv_t0, rep0, pres0, freq0;
    float inv_t1, rep1, pres1, freq1;
};

struct FwdMultiHdr {
    uint32_t cmd;
    int32_t T;                  // 1..16
    uint8_t slot_of[MAX_MULTI_T];
    int8_t snap_of[MAX_MULTI_T]; // -1 or 0..2
    int32_t pos_of[MAX_MULTI_T];
    uint32_t flags_s[MAX_CONC_SLOTS];
    float rep_s[MAX_CONC_SLOTS], pres_s[MAX_CONC_SLOTS], freq_s[MAX_CONC_SLOTS];
    // R09: random choices prepared on the GPUs (r09_pick.hpp). quick: 0 off, 1 on, 2 on and compared with the complete method
    int32_t quick, pad; uint64_t seed_s[MAX_CONC_SLOTS]; int64_t idx_s[MAX_CONC_SLOTS]; SamplerParams sp_s[MAX_CONC_SLOTS];      // idx: place in the answer of the first token of the request in this pass
};

struct LmMultiHdr {
    uint32_t cmd;
    int32_t T;                  // 1..16
    uint8_t need_full;          // 1 if any slot uses sampling
    uint8_t slot_of[MAX_MULTI_T];
    uint32_t flags_s[MAX_CONC_SLOTS];
    float rep_s[MAX_CONC_SLOTS], pres_s[MAX_CONC_SLOTS], freq_s[MAX_CONC_SLOTS];
};

struct ResidentExpert {
    uint64_t offset = 0;
    uint32_t size = 0;
    int32_t desc[4]{};
    bool present = false;
};

struct NatRef { uint64_t off = 0; NatLayout L{}; bool present = false; };
struct NatPool {                                       // device memory; chunks hold whole experts and are exactly as large as their content; offset = chunk << 40 | position
    static constexpr uint64_t CH = 256ull << 20, LOW = (1ull << 40) - 1; std::vector<uint8_t*> c; std::vector<uint64_t> sz; std::vector<std::pair<void*, size_t>> todo; std::mutex m; uint64_t size = 0, low = ~0ull;
    uint64_t place(uint64_t n) { if (sz.empty() || sz.back() + n > CH) sz.push_back(0); const uint64_t o = (sz.size() - 1) << 40 | sz.back(); sz.back() += n; size += n; return o; }
    void release(void* p, size_t n) { std::lock_guard<std::mutex> l(m); todo.emplace_back(p, n); }
    // While loading, from several threads. Pages go back and chunks are taken on one CPU: otherwise up to 10 GB of free pages wait in the per-CPU lists of the other CPUs.
    uint8_t* make(uint64_t o) {
        std::lock_guard<std::mutex> l(m); uint8_t*& p = c[o >> 40];
        if (!p) {
            cpu_set_t old, one; sched_getaffinity(0, sizeof old, &old); CPU_ZERO(&one); CPU_SET(5, &one); sched_setaffinity(0, sizeof one, &one);
            for (auto& r : todo) madvise(r.first, r.second, MADV_DONTNEED);
            todo.clear(); void* q = nullptr;
            if (cudaMalloc(&q, sz[o >> 40]) != cudaSuccess) { std::fprintf(stderr, "FATAL: expert pool allocation failed\n"); std::exit(38); }
            sched_setaffinity(0, sizeof old, &old); p = static_cast<uint8_t*>(q); low = std::min<uint64_t>(low, get_mem_avail_bytes());
        }
        return p + (o & LOW);
    }
    bool put(uint64_t o, const std::vector<uint8_t>& b, std::vector<uint8_t>& back) {      // copy to the device and compare every byte
        uint8_t* d = make(o); back.resize(b.size());
        return cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(back.data(), d, b.size(), cudaMemcpyDeviceToHost) == cudaSuccess && std::memcmp(back.data(), b.data(), b.size()) == 0;
    }
    void done() { for (auto& r : todo) madvise(r.first, r.second, MADV_DONTNEED); todo.clear(); }
    const uint8_t* at(uint64_t o) const { return c[o >> 40] + (o & LOW); }
};

struct MtpResidentExpert {
    uint64_t w1_off = 0, w2_off = 0;  // direct offsets of raw uncompressed MXFP4 weights in comp_pool!
    uint32_t local_idx = 0;           // 0..255 index into d_mtp_scales!
    bool present = false;
};

#include "placement.hpp"
static inline int text_expert_owner(uint32_t ek) { const uint32_t e = ek % 512u; return (NODE1_EXPERTS[ek / 512u][e >> 5] >> (e & 31u)) & 1u ? 1 : 2; }
static inline int mtp_expert_owner(uint32_t eid) { return (static_cast<int>(eid) < MTP_EID_SPLIT) ? 1 : 2; }

// ---------- Elastic 2Q/LFU Hot Expert Cache + Batched Fused rANS-MXFP4 + Direct GPU MTP Runner ----------

struct PrefillProf {
    bool active = false;
    double wall_s = 0.0;
    double expert_decomp_s = 0.0;
    double expert_gemm_s = 0.0;
    double dsa_attn_s = 0.0;
    double gdp_s = 0.0;
    double dense_shared_s = 0.0;
    double rdma_wait_s = 0.0;
    double cpu_sync_s = 0.0;
    double mtp_prefill_s = 0.0;
    // Sub-diagnostics (non-additive)
    double gdp_proj_s = 0.0;
    double gdp_loop_s = 0.0;
    double dsa_proj_s = 0.0;
    double dsa_core_s = 0.0;
    double dsa_cp2_rdma_s = 0.0;
    double dsa_cp2_omp_s = 0.0;
    double moe_group_cpu_s = 0.0;
    double moe_bypass_cpu_s = 0.0;
    uint64_t n_cache_hits = 0;
    uint64_t n_admit_misses = 0;
    uint64_t n_bypass_eks = 0;
    uint64_t n_bypass_subbatches = 0;
    uint64_t n_gemm_launches = 0;
    uint64_t n_chunks = 0;
    void reset() { *this = PrefillProf{}; }
};

static std::string mode_name() { return canon::calc_mode == canon::CM_PRECISE ? "precise" : canon::calc_mode == canon::CM_OFFICIAL ? "official" : "bits-" + std::to_string(canon::calc_mode); }
struct ElasticExpertRunner {
    PrefillProf* pf_prof = nullptr;
    // Slab-allocated Elastic Cache: each slab is SLAB_SLOTS (32) experts = 374.34 MB in cudaMalloc!
    std::vector<uint8_t*> slabs;
    std::atomic<int> active_slots{0};
    std::list<int> lru_order;
    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> ek_to_slot;
    std::vector<int> free_slots;
    std::vector<uint16_t> freq_cnt;  // [18432] 2Q/LFU frequency filter

    std::atomic<uint64_t> hits{0}, misses{0}, bypasses{0};
    uint64_t token_ops = 0;  // Periodic TinyLFU aging counter (halves freq_cnt every 1024 tokens!)

    // Scratch buffers
    RansSegDesc* d_s_segs = nullptr;        // [EXP_BATCH_CAP * 2]
    RansSegDesc* d_w_segs = nullptr;        // [EXP_BATCH_CAP * 2]
    float* d_latents_q_all = nullptr;       // [MAX_CHUNK * MOE_LATENT]
    uint8_t* d_latents_e4m3 = nullptr;      // [MAX_CHUNK * MOE_LATENT] E4M3 for Blackwell TC
    uint8_t* d_latents_sf = nullptr;        // [MAX_CHUNK * (MOE_LATENT/32)] UE8M0 for Blackwell TC
    float* d_hidden_batch = nullptr;        // [64 * MOE_HIDDEN] for batched GEMM
    uint8_t* d_hid_e4m3 = nullptr;          // [64 * MOE_HIDDEN] E4M3 for Blackwell TC W2
    uint8_t* d_hid_sf = nullptr;            // [64 * (MOE_HIDDEN/32)] UE8M0 for Blackwell TC W2
    int32_t* d_exp_tok_ids = nullptr;       // [MAX_CHUNK]
    float* d_exp_tok_weights = nullptr;     // [MAX_CHUNK]
    float* d_partial_batch = nullptr;       // [MAX_CHUNK * MOE_LATENT]

    // Fused On-the-Fly rANS+MXFP4 bypass scratch (~25 MB total!)
    FusedBypassDesc* d_bypass_descs = nullptr; // [BYPASS_BATCH_CAP]
    RansSegDesc* d_bs_segs = nullptr;          // [BYPASS_BATCH_CAP * 2]
    uint8_t* d_bypass_scales = nullptr;        // [BYPASS_BATCH_CAP * 2 * S_BYTES] (~22 MB)
    float* d_bypass_hidden = nullptr;          // [BYPASS_BATCH_CAP * 4 * MOE_HIDDEN] (~3.67 MB)

    // On-demand 8-slot prefill scratch (93.6 MB) for 6x faster Blackwell e2m1x2 batched prefill!
    // Lazily allocated ONLY during T >= 8 prefill and freed immediately upon decode (T <= 4) or shrink_one_slab()!
    static constexpr int PREFILL_SCRATCH_SLOTS = 8;
    static constexpr int BYPASS_DESC_ALL_CAP = 1024;
    uint8_t* d_prefill_scratch = nullptr;
    bool decomp_overlap = true;
    bool rans_opt = true;

    inline void launch_unpack_weights(const RansSegDesc* d_segs, int n_segs, cudaStream_t st) const {
        if (rans_opt) gpu_batch_unpack_weights_v3(d_segs, n_segs, st);
        else gpu_batch_unpack_weights(d_segs, n_segs, st);
    }

    // Pre-decoded Group 3 MTP expert scales (256 local experts × 2 × 344,064 B = 176 MB)
    uint8_t* d_mtp_scales = nullptr;

    // Persistent host staging for async kernel descriptors (ZERO host stall during decode overlap!)
    RansSegDesc h_s_stage[EXP_BATCH_CAP * 2]{};
    RansSegDesc h_w_stage[EXP_BATCH_CAP * 2]{};
    RansSegDesc h_bs_stage[BYPASS_BATCH_CAP * 2]{};
    FusedBypassDesc h_bd_stage[BYPASS_BATCH_CAP]{};

    // Dual-stream double-buffer descriptor staging (~96 KB total, zero sync inside bypass loop!)
    RansSegDesc* d_pf_s_segs = nullptr;
    RansSegDesc* d_pf_w_segs = nullptr;
    RansSegDesc* h_pf_s_stage = nullptr;
    RansSegDesc* h_pf_w_stage = nullptr;

    cudaStream_t stream = 0;
    cudaStream_t unpack_stream = 0;
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_unpack_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_gemm_done[2] = {nullptr, nullptr};

    void init(int initial_slabs) {
        freq_cnt.assign(NUM_MOE * 512, 0);
        check_cuda(cudaMalloc(&d_s_segs, EXP_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_s_segs");
        check_cuda(cudaMalloc(&d_w_segs, EXP_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_w_segs");
        check_cuda(cudaMalloc(&d_latents_q_all, static_cast<size_t>(MAX_CHUNK) * MOE_LATENT * sizeof(float)), "d_lat_q");
        check_cuda(cudaMalloc(&d_latents_e4m3, static_cast<size_t>(MACRO_MAX) * MOE_LATENT), "d_lat_e4m3");
        check_cuda(cudaMalloc(&d_latents_sf, static_cast<size_t>(MACRO_MAX) * (MOE_LATENT / 32)), "d_lat_sf");
        check_cuda(cudaMalloc(&d_hidden_batch, MAX_MULTI_T * MOE_HIDDEN * sizeof(float)), "d_hid_b");
        check_cuda(cudaMalloc(&d_hid_e4m3, MAX_MULTI_T * MOE_HIDDEN), "d_hid_e4m3");
        check_cuda(cudaMalloc(&d_hid_sf, MAX_MULTI_T * (MOE_HIDDEN / 32)), "d_hid_sf");
        check_cuda(cudaMalloc(&d_exp_tok_ids, MAX_CHUNK * sizeof(int32_t)), "d_etids");
        check_cuda(cudaMalloc(&d_exp_tok_weights, MAX_CHUNK * sizeof(float)), "d_etw");
        check_cuda(cudaMalloc(&d_partial_batch, static_cast<size_t>(MACRO_MAX) * MOE_LATENT * sizeof(float)), "d_p_b");
        check_cuda(cudaMalloc(&d_bypass_descs, BYPASS_BATCH_CAP * sizeof(FusedBypassDesc)), "d_bdesc");
        check_cuda(cudaMalloc(&d_bs_segs, BYPASS_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_bss");
        check_cuda(cudaMalloc(&d_bypass_scales, static_cast<size_t>(BYPASS_BATCH_CAP) * 2 * S_BYTES), "d_bsc");
        check_cuda(cudaMalloc(&d_bypass_hidden, static_cast<size_t>(BYPASS_BATCH_CAP) * BYPASS_K_MAX * MOE_HIDDEN * sizeof(float)), "d_bhid");
        if (!native) check_cuda(cudaMalloc(&d_mtp_scales, static_cast<size_t>(256) * 2 * S_BYTES), "d_mtp_sc");
        check_cuda(cudaMalloc(&d_pf_s_segs, BYPASS_DESC_ALL_CAP * sizeof(RansSegDesc)), "d_pf_s");
        check_cuda(cudaMalloc(&d_pf_w_segs, BYPASS_DESC_ALL_CAP * sizeof(RansSegDesc)), "d_pf_w");
        check_cuda(cudaMallocHost(&h_pf_s_stage, BYPASS_DESC_ALL_CAP * sizeof(RansSegDesc)), "h_pf_s");
        check_cuda(cudaMallocHost(&h_pf_w_stage, BYPASS_DESC_ALL_CAP * sizeof(RansSegDesc)), "h_pf_w");
        int lo_p = 0, hi_p = 0;
        cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "exp stream");
        check_cuda(cudaStreamCreateWithPriority(&unpack_stream, cudaStreamNonBlocking, hi_p), "unpack stream");
        check_cuda(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ev_done");
        for (int b = 0; b < 2; b++) {
            check_cuda(cudaEventCreateWithFlags(&ev_unpack_done[b], cudaEventDisableTiming), "ev_ud");
            check_cuda(cudaEventCreateWithFlags(&ev_gemm_done[b], cudaEventDisableTiming), "ev_gd");
        }
        if (native) init_native();
        else grow_to_slabs(initial_slabs);
    }

    uint8_t* slot_ptr(int slot) const {
        return slabs[slot / SLAB_SLOTS] + static_cast<size_t>(slot % SLAB_SLOTS) * ITEM_BYTES;
    }

    bool grow_one_slab() {
        if (static_cast<int>(slabs.size()) >= MAX_CACHE_SLABS) return false;
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(SLAB_SLOTS) * ITEM_BYTES) != cudaSuccess) return false;
        int base_slot = static_cast<int>(slabs.size()) * SLAB_SLOTS;
        slabs.push_back(p);
        for (int i = SLAB_SLOTS - 1; i >= 0; i--) free_slots.push_back(base_slot + i);
        active_slots += SLAB_SLOTS;
        return true;
    }

    void grow_to_slabs(int target) {
        while (!native && static_cast<int>(slabs.size()) < target) {
            if (get_mem_avail_bytes() < (3400ull << 20)) break;  // Keep >= 3.0 GiB safe floor after 374 MB slab!
            if (!grow_one_slab()) break;
        }
    }

    void free_prefill_scratch() {
        if (d_prefill_scratch) {
            if (unpack_stream) check_cuda(cudaStreamSynchronize(unpack_stream), "free psc usync");
            check_cuda(cudaStreamSynchronize(stream), "free psc sync");
            cudaFree(d_prefill_scratch);
            d_prefill_scratch = nullptr;
        }
    }

    bool lock_cache_slabs = false;
    // Shrink by 1 slab (32 slots = +374 MB freed immediately for ultra-long DSA KV pages!)
    bool shrink_one_slab() {
        if (lock_cache_slabs) return false;
        free_prefill_scratch();
        if (slabs.size() <= 1) return false;  // Keep at least 1 slab (32 slots)
        int drop_slab = static_cast<int>(slabs.size()) - 1;
        int lo = drop_slab * SLAB_SLOTS;
        int hi = lo + SLAB_SLOTS;
        // Evict any resident experts stored in [lo, hi)
        for (auto it = ek_to_slot.begin(); it != ek_to_slot.end(); ) {
            if (it->second.first >= lo && it->second.first < hi) {
                lru_order.erase(it->second.second);
                it = ek_to_slot.erase(it);
            } else {
                ++it;
            }
        }
        // Remove slots in [lo, hi) from free_slots
        free_slots.erase(
            std::remove_if(free_slots.begin(), free_slots.end(), [&](int s) { return s >= lo && s < hi; }),
            free_slots.end());
        check_cuda(cudaStreamSynchronize(stream), "shrink sync");
        cudaFree(slabs.back());
        slabs.pop_back();
        active_slots -= SLAB_SLOTS;
        return true;
    }

    void destroy() {
        if (native) destroy_native();
        for (uint8_t* p : slabs) cudaFree(p);
        slabs.clear();
        if (d_s_segs) cudaFree(d_s_segs);
        if (d_w_segs) cudaFree(d_w_segs);
        if (d_latents_q_all) cudaFree(d_latents_q_all);
        if (d_latents_e4m3) cudaFree(d_latents_e4m3);
        if (d_latents_sf) cudaFree(d_latents_sf);
        if (d_hidden_batch) cudaFree(d_hidden_batch);
        if (d_hid_e4m3) cudaFree(d_hid_e4m3);
        if (d_hid_sf) cudaFree(d_hid_sf);
        if (d_exp_tok_ids) cudaFree(d_exp_tok_ids);
        if (d_exp_tok_weights) cudaFree(d_exp_tok_weights);
        if (d_partial_batch) cudaFree(d_partial_batch);
        if (d_bypass_descs) cudaFree(d_bypass_descs);
        if (d_bs_segs) cudaFree(d_bs_segs);
        if (d_bypass_scales) cudaFree(d_bypass_scales);
        if (d_bypass_hidden) cudaFree(d_bypass_hidden);
        if (d_prefill_scratch) cudaFree(d_prefill_scratch);
        if (d_mtp_scales) cudaFree(d_mtp_scales);
        if (d_pf_s_segs) cudaFree(d_pf_s_segs);
        if (d_pf_w_segs) cudaFree(d_pf_w_segs);
        if (h_pf_s_stage) cudaFreeHost(h_pf_s_stage);
        if (h_pf_w_stage) cudaFreeHost(h_pf_w_stage);
        for (int b = 0; b < 2; b++) {
            if (ev_unpack_done[b]) cudaEventDestroy(ev_unpack_done[b]);
            if (ev_gemm_done[b]) cudaEventDestroy(ev_gemm_done[b]);
        }
        if (ev_done) cudaEventDestroy(ev_done);
        if (unpack_stream) cudaStreamDestroy(unpack_stream);
        if (stream) cudaStreamDestroy(stream);
    }

    int alloc_slot_for(int ek) {
        int slot = -1;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else {
            int victim_ek = lru_order.back();
            lru_order.pop_back();
            auto vit = ek_to_slot.find(victim_ek);
            slot = vit->second.first;
            ek_to_slot.erase(vit);
        }
        lru_order.push_front(ek);
        ek_to_slot[ek] = {slot, lru_order.begin()};
        return slot;
    }

    void decode_misses_into_cache(const uint8_t* comp_pool,
                                  const std::vector<ResidentExpert>& experts,
                                  const std::vector<std::pair<int, int>>& miss_ek_slots) {
        for (size_t base = 0; base < miss_ek_slots.size(); base += EXP_BATCH_CAP) {
            if (base > 0) check_cuda(cudaStreamSynchronize(stream), "sync miss sub");
            int cnt = static_cast<int>(std::min<size_t>(EXP_BATCH_CAP, miss_ek_slots.size() - base));
            int ns = 0, nw = 0;
            for (int i = 0; i < cnt; i++) {
                int ek = miss_ek_slots[base + i].first;
                int slot = miss_ek_slots[base + i].second;
                const uint8_t* src = comp_pool + experts[ek].offset;
                uint8_t* dst_base = slot_ptr(slot);
                int32_t sizes[4];
                std::memcpy(sizes, src, 16);
                uint32_t off[4], cur = 128u;
                for (int j = 0; j < 4; j++) {
                    off[j] = cur;
                    cur += static_cast<uint32_t>(sizes[j] < 0 ? -sizes[j] : sizes[j]);
                }
                for (int j : {1, 3}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair + W_BYTES, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "raw sc");
                    } else {
                        h_s_stage[ns++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                    }
                }
                for (int j : {0, 2}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "raw wt");
                    } else {
                        h_w_stage[nw++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                    }
                }
            }
            if (ns > 0) {
                check_cuda(cudaMemcpyAsync(d_s_segs, h_s_stage, ns * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "h2d s");
                gpu_batch_unpack_scales(d_s_segs, ns, stream);
            }
            if (nw > 0) {
                check_cuda(cudaMemcpyAsync(d_w_segs, h_w_stage, nw * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "h2d w");
                launch_unpack_weights(d_w_segs, nw, stream);
            }
            if (pf_prof && pf_prof->active) check_cuda(cudaStreamSynchronize(stream), "prof miss dec");
        }
    }

    // Run Batched Fused On-the-Fly rANS+MXFP4 for cache-bypass experts (zero DRAM weight write-back, zero eviction!)
    void run_bypass_fused(const uint8_t* comp_pool,
                          const std::vector<ResidentExpert>& experts,
                          const std::vector<int>& bypass_eks,
                          const std::unordered_map<int, std::vector<std::pair<int, float>>>& grouped) {
        int nb = 0, nbs = 0, max_k = 1;
        bool flushed_once = false;
        auto flush_batch = [&]() {
            if (nb == 0) return;
            if (flushed_once) check_cuda(cudaStreamSynchronize(stream), "sync bypass sub");
            if (nbs > 0) {
                check_cuda(cudaMemcpyAsync(d_bs_segs, h_bs_stage, nbs * sizeof(RansSegDesc),
                                           cudaMemcpyHostToDevice, stream), "h2d bs");
                gpu_batch_unpack_scales(d_bs_segs, nbs, stream);
            }
            check_cuda(cudaMemcpyAsync(d_bypass_descs, h_bd_stage, nb * sizeof(FusedBypassDesc),
                                       cudaMemcpyHostToDevice, stream), "h2d bd");
            gpu_fused_rans_experts_batch(d_bypass_descs, nb, max_k, d_latents_q_all, d_bypass_hidden, d_partial_batch, stream);
            flushed_once = true;
            nb = 0; nbs = 0; max_k = 1;
        };

        for (int ek : bypass_eks) {
            const auto& toks = grouped.at(ek);
            const uint8_t* src = comp_pool + experts[ek].offset;
            int32_t sizes[4];
            std::memcpy(sizes, src, 16);
            uint32_t off[4], cur = 128u;
            for (int j = 0; j < 4; j++) {
                off[j] = cur;
                cur += static_cast<uint32_t>(sizes[j] < 0 ? -sizes[j] : sizes[j]);
            }
            for (size_t base = 0; base < toks.size(); base += BYPASS_K_MAX) {
                if (nb >= BYPASS_BATCH_CAP) flush_batch();
                int idx = nb;
                uint8_t* s1_dst = d_bypass_scales + static_cast<size_t>(idx) * 2 * S_BYTES;
                uint8_t* s2_dst = s1_dst + S_BYTES;
                if (sizes[1] < 0) {
                    check_cuda(cudaMemcpyAsync(s1_dst, src + off[1], S_BYTES, cudaMemcpyHostToDevice, stream), "raw bs1");
                } else {
                    h_bs_stage[nbs++] = RansSegDesc{src + off[1], s1_dst, 255};
                }
                if (sizes[3] < 0) {
                    check_cuda(cudaMemcpyAsync(s2_dst, src + off[3], S_BYTES, cudaMemcpyHostToDevice, stream), "raw bs2");
                } else {
                    h_bs_stage[nbs++] = RansSegDesc{src + off[3], s2_dst, 255};
                }
                FusedBypassDesc bd{};
                bd.w1_comp = src + off[0];
                bd.w2_comp = src + off[2];
                bd.s1_buf = s1_dst;
                bd.s2_buf = s2_dst;
                bd.w1_is_raw = (sizes[0] < 0) ? 1 : 0;
                bd.w2_is_raw = (sizes[2] < 0) ? 1 : 0;
                int k_cnt = static_cast<int>(std::min<size_t>(BYPASS_K_MAX, toks.size() - base));
                bd.K = k_cnt;
                if (k_cnt > max_k) max_k = k_cnt;
                for (int k = 0; k < k_cnt; k++) {
                    bd.tok_ids[k] = toks[base + k].first;
                    bd.tok_weights[k] = toks[base + k].second;
                }
                h_bd_stage[nb++] = bd;
            }
        }
        flush_batch();
    }

    // Ultra-fast 6x Prefill Bypass: Unpack 8 experts at a time into on-demand d_prefill_scratch (93.6 MB)
    // and run 476 GB/s Blackwell hardware e2m1x2 Batched GEMM across ALL tokens per expert (0 cache eviction!)
    void run_one_expert_auto(const uint8_t* dbuf, const std::vector<std::pair<int, float>>& toks, bool use_tc) {
        const bool prof_on = (pf_prof && pf_prof->active);
        if (use_tc && toks.size() >= 4) {
            for (size_t off = 0; off < toks.size(); off += 64) {
                size_t rem = std::min<size_t>(64, toks.size() - off);
                if (rem >= 4) {
                    TokBatch64 tb{};
                    tb.K = static_cast<int32_t>(rem);
                    for (int k = 0; k < tb.K; k++) {
                        tb.ids[k] = toks[off + k].first;
                        tb.weights[k] = toks[off + k].second;
                    }
                    gpu_mxfp4_expert_tc(dbuf, dbuf + W_BYTES, dbuf + PAIR_BYTES, dbuf + PAIR_BYTES + W_BYTES,
                                        d_latents_e4m3, d_latents_sf, tb,
                                        d_hidden_batch, d_hid_e4m3, d_hid_sf, d_partial_batch, stream);
                    if (prof_on) pf_prof->n_gemm_launches++;
                } else {
                    TokBatch8 tb{};
                    tb.K = static_cast<int32_t>(rem);
                    for (int k = 0; k < tb.K; k++) {
                        tb.ids[k] = toks[off + k].first;
                        tb.weights[k] = toks[off + k].second;
                    }
                    gpu_mxfp4_expert_batched(dbuf, dbuf + W_BYTES, dbuf + PAIR_BYTES, dbuf + PAIR_BYTES + W_BYTES,
                                             d_latents_q_all, tb, d_hidden_batch, d_partial_batch, stream);
                    if (prof_on) pf_prof->n_gemm_launches++;
                }
            }
        } else {
            for (size_t off = 0; off < toks.size(); off += 8) {
                TokBatch8 tb{};
                tb.K = static_cast<int32_t>(std::min<size_t>(8, toks.size() - off));
                for (int k = 0; k < tb.K; k++) {
                    tb.ids[k] = toks[off + k].first;
                    tb.weights[k] = toks[off + k].second;
                }
                gpu_mxfp4_expert_batched(dbuf, dbuf + W_BYTES, dbuf + PAIR_BYTES, dbuf + PAIR_BYTES + W_BYTES,
                                         d_latents_q_all, tb, d_hidden_batch, d_partial_batch, stream);
                if (prof_on) pf_prof->n_gemm_launches++;
            }
        }
    }

    void run_bypass_prefill_e2m1(const uint8_t* comp_pool,
                                 const std::vector<ResidentExpert>& experts,
                                 const std::vector<int>& bypass_eks,
                                 const std::unordered_map<int, std::vector<std::pair<int, float>>>& grouped,
                                 bool use_tc = true) {
        if (!d_prefill_scratch) {
            if (get_mem_avail_bytes() < (1900ull << 20) ||
                cudaMalloc(&d_prefill_scratch, static_cast<size_t>(PREFILL_SCRATCH_SLOTS) * ITEM_BYTES) != cudaSuccess) {
                d_prefill_scratch = nullptr;
                run_bypass_fused(comp_pool, experts, bypass_eks, grouped);
                return;
            }
        }
        const bool prof_on = (pf_prof && pf_prof->active);
        if (decomp_overlap) {
            // R07 Phase 2A: Dual-stream double-buffered overlap (2 banks x 4 slots = exact same 93.6 MB!)
            // Removes all per-8-expert cudaStreamSynchronize stalls and overlaps rANS unpack with TC GEMM!
            constexpr int HALF_SLOTS = PREFILL_SCRATCH_SLOTS / 2;  // 4
            struct RawCopyRec { uint8_t* dst; const uint8_t* src; size_t bytes; };
            struct BankPlan {
                size_t base;
                int cnt;
                int bank;
                int s_off, ns;
                int w_off, nw;
                int raw_off, nraw;
            };
            double t_cpu0 = prof_on ? now_sec() : 0.0;
            std::vector<BankPlan> plans;
            std::vector<RawCopyRec> raw_recs;
            plans.reserve((bypass_eks.size() + HALF_SLOTS - 1) / HALF_SLOTS);
            int tot_ns = 0, tot_nw = 0;
            int step = 0;
            for (size_t base = 0; base < bypass_eks.size(); base += HALF_SLOTS, step++) {
                int cnt = static_cast<int>(std::min<size_t>(HALF_SLOTS, bypass_eks.size() - base));
                int bank = step & 1;
                BankPlan bp{base, cnt, bank, tot_ns, 0, tot_nw, 0, static_cast<int>(raw_recs.size()), 0};
                for (int i = 0; i < cnt; i++) {
                    int ek = bypass_eks[base + i];
                    const uint8_t* src = comp_pool + experts[ek].offset;
                    uint8_t* dst_base = d_prefill_scratch + static_cast<size_t>(bank * HALF_SLOTS + i) * ITEM_BYTES;
                    int32_t sizes[4];
                    std::memcpy(sizes, src, 16);
                    uint32_t off[4], cur = 128u;
                    for (int j = 0; j < 4; j++) {
                        off[j] = cur;
                        cur += static_cast<uint32_t>(sizes[j] < 0 ? -sizes[j] : sizes[j]);
                    }
                    for (int j : {1, 3}) {
                        uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                        if (sizes[j] < 0) {
                            raw_recs.push_back({pair + W_BYTES, src + off[j], static_cast<size_t>(-sizes[j])});
                            bp.nraw++;
                        } else {
                            h_pf_s_stage[tot_ns++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                            bp.ns++;
                        }
                    }
                    for (int j : {0, 2}) {
                        uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                        if (sizes[j] < 0) {
                            raw_recs.push_back({pair, src + off[j], static_cast<size_t>(-sizes[j])});
                            bp.nraw++;
                        } else {
                            h_pf_w_stage[tot_nw++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                            bp.nw++;
                        }
                    }
                }
                plans.push_back(bp);
            }
            if (prof_on) {
                double dt = now_sec() - t_cpu0;
                pf_prof->cpu_sync_s += dt;
                pf_prof->moe_bypass_cpu_s += dt;
                pf_prof->n_bypass_subbatches += static_cast<uint64_t>(plans.size());
                check_cuda(cudaStreamSynchronize(stream), "prof ov pre");
                t_cpu0 = now_sec();
            }
            if (tot_ns > 0) {
                check_cuda(cudaMemcpyAsync(d_pf_s_segs, h_pf_s_stage, tot_ns * sizeof(RansSegDesc),
                                           cudaMemcpyHostToDevice, unpack_stream), "ov h2d s");
            }
            if (tot_nw > 0) {
                check_cuda(cudaMemcpyAsync(d_pf_w_segs, h_pf_w_stage, tot_nw * sizeof(RansSegDesc),
                                           cudaMemcpyHostToDevice, unpack_stream), "ov h2d w");
            }
            for (int st = 0; st < static_cast<int>(plans.size()); st++) {
                const BankPlan& bp = plans[st];
                if (st >= 2) {
                    check_cuda(cudaStreamWaitEvent(unpack_stream, ev_gemm_done[bp.bank], 0), "ov wait g");
                }
                for (int r = 0; r < bp.nraw; r++) {
                    const RawCopyRec& rc = raw_recs[bp.raw_off + r];
                    check_cuda(cudaMemcpyAsync(rc.dst, rc.src, rc.bytes, cudaMemcpyHostToDevice, unpack_stream), "ov raw");
                }
                if (bp.ns > 0) gpu_batch_unpack_scales(d_pf_s_segs + bp.s_off, bp.ns, unpack_stream);
                if (bp.nw > 0) launch_unpack_weights(d_pf_w_segs + bp.w_off, bp.nw, unpack_stream);
                check_cuda(cudaEventRecord(ev_unpack_done[bp.bank], unpack_stream), "ov rec u");

                check_cuda(cudaStreamWaitEvent(stream, ev_unpack_done[bp.bank], 0), "ov wait u");
                for (int i = 0; i < bp.cnt; i++) {
                    int ek = bypass_eks[bp.base + i];
                    const auto& toks = grouped.at(ek);
                    const uint8_t* dbuf = d_prefill_scratch + static_cast<size_t>(bp.bank * HALF_SLOTS + i) * ITEM_BYTES;
                    run_one_expert_auto(dbuf, toks, use_tc);
                }
                check_cuda(cudaEventRecord(ev_gemm_done[bp.bank], stream), "ov rec g");
            }
            if (prof_on) {
                check_cuda(cudaStreamSynchronize(stream), "prof ov post");
                // In overlapped mode, GEMM is hidden behind unpack; wall time is attributed to expert_decomp_s!
                pf_prof->expert_decomp_s += (now_sec() - t_cpu0);
            }
            return;
        }
        for (size_t base = 0; base < bypass_eks.size(); base += PREFILL_SCRATCH_SLOTS) {
            double tp0 = prof_on ? now_sec() : 0.0;
            check_cuda(cudaStreamSynchronize(stream), "sync pf sub");
            int cnt = static_cast<int>(std::min<size_t>(PREFILL_SCRATCH_SLOTS, bypass_eks.size() - base));
            if (prof_on) pf_prof->n_bypass_subbatches++;
            int ns = 0, nw = 0;
            for (int i = 0; i < cnt; i++) {
                int ek = bypass_eks[base + i];
                const uint8_t* src = comp_pool + experts[ek].offset;
                uint8_t* dst_base = d_prefill_scratch + static_cast<size_t>(i) * ITEM_BYTES;
                int32_t sizes[4];
                std::memcpy(sizes, src, 16);
                uint32_t off[4], cur = 128u;
                for (int j = 0; j < 4; j++) {
                    off[j] = cur;
                    cur += static_cast<uint32_t>(sizes[j] < 0 ? -sizes[j] : sizes[j]);
                }
                for (int j : {1, 3}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair + W_BYTES, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "pf raw sc");
                    } else {
                        h_s_stage[ns++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                    }
                }
                for (int j : {0, 2}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "pf raw wt");
                    } else {
                        h_w_stage[nw++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j), static_cast<uint32_t>(sizes[j])};
                    }
                }
            }
            if (prof_on) {
                double dt = now_sec() - tp0;
                pf_prof->cpu_sync_s += dt;
                pf_prof->moe_bypass_cpu_s += dt;
                tp0 = now_sec();
            }
            if (ns > 0) {
                check_cuda(cudaMemcpyAsync(d_s_segs, h_s_stage, ns * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "pf h2d s");
                gpu_batch_unpack_scales(d_s_segs, ns, stream);
            }
            if (nw > 0) {
                check_cuda(cudaMemcpyAsync(d_w_segs, h_w_stage, nw * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "pf h2d w");
                launch_unpack_weights(d_w_segs, nw, stream);
            }
            if (prof_on) {
                check_cuda(cudaStreamSynchronize(stream), "prof pf dec");
                pf_prof->expert_decomp_s += (now_sec() - tp0);
                tp0 = now_sec();
            }
            for (int i = 0; i < cnt; i++) {
                int ek = bypass_eks[base + i];
                const auto& toks = grouped.at(ek);
                const uint8_t* dbuf = d_prefill_scratch + static_cast<size_t>(i) * ITEM_BYTES;
                run_one_expert_auto(dbuf, toks, use_tc);
            }
            if (prof_on) {
                check_cuda(cudaStreamSynchronize(stream), "prof pf gemm");
                pf_prof->expert_gemm_s += (now_sec() - tp0);
            }
        }
    }

    void clear_cache() {
        check_cuda(cudaStreamSynchronize(stream), "clear_cache sync");
        lru_order.clear();
        ek_to_slot.clear();
        free_slots.clear();
        int total = active_slots.load();
        for (int s = total - 1; s >= 0; s--) free_slots.push_back(s);
        std::fill(freq_cnt.begin(), freq_cnt.end(), 0);
        token_ops = 0;
    }

    // Async launch on exp_runner.stream! Caller waits on stream/ev_done after Attention+RDMA finishes!
    // moe_mode: 0=auto, 1=e2m1_only (bypass cache), 2=fused_only (bypass cache), 3=canonical_e2m1 (sorted ek, bypass cache)

    // ---------- V7.6 native-layout experts ----------
    bool native = false;
    int nat_sparse_k = 2;                      // experts with at most this many tokens use the activation-sparse path (1, 2 or 4)
    const NatPool* nat_pool = nullptr;
    std::vector<NatRef> nat;
    Saver saver;                               // W1 rows on the SSD (r10_save.hpp), off by default
    bool xp_on = false; int xp_kind = 0; std::vector<uint16_t> xp[4][36];      // tests ("experts": true): chosen experts of the last pass, by row; 1 decoding, 2 long prompts, 3 short prompts
    static constexpr int NAT_ROWS = 4096, PART_ROWS = MACRO_MAX * 11 / 2, NAT_MAXJ = 128, LANE_ROWS = 1024;
    static_assert(PART_ROWS >= MACRO_MAX / 2 * 10, "half a macro chunk must fit");
    static constexpr size_t NAT_ARENA = 12u << 20;
    uint8_t *h_arena = nullptr, *d_arena = nullptr, *d_nat_he = nullptr, *d_nat_hs = nullptr;
    float* d_nat_part = nullptr;
    // R09: experts with an unusual number of tokens make small batches. They run on a stream of their own next to the large batches, with work space of their own.
    cudaStream_t lane_st = nullptr; cudaEvent_t lane_go = nullptr, lane_done = nullptr; uint8_t *lane_he = nullptr, *lane_hs = nullptr; uint32_t* lane_um = nullptr; int lanes = 1;
    std::vector<std::array<uint8_t, canon::CAN_MAXT + 2>> nat_tile;       // W1 tiles of every expert, filled at first use; last byte: number of tiles
    uint32_t *d_nat_um = nullptr, *h_bad = nullptr, *d_bad = nullptr;     // used-column masks; counter of values outside the fixed-point range (mapped)
    void check_native() const { if (h_bad && *static_cast<volatile uint32_t*>(h_bad)) { std::fprintf(stderr, "FATAL: expert output outside the fixed-point range\n"); std::exit(54); } }
    void init_native() {
        check_cuda(cudaMallocHost(&h_arena, NAT_ARENA), "nat ha");
        check_cuda(cudaMalloc(&d_arena, NAT_ARENA), "nat da");
        check_cuda(cudaMalloc(&d_nat_um, static_cast<size_t>(NAT_MAXJ) * 224 * sizeof(uint32_t)), "nat um");
        check_cuda(cudaHostAlloc(&h_bad, 64, cudaHostAllocMapped), "nat bad"); *h_bad = 0; check_cuda(cudaHostGetDevicePointer(&d_bad, h_bad, 0), "nat badp");
        check_cuda(cudaMalloc(&d_nat_he, static_cast<size_t>(NAT_ROWS) * MOE_HIDDEN + 65536), "nat he");
        check_cuda(cudaMalloc(&d_nat_hs, static_cast<size_t>(NAT_ROWS) * 224 + 4096), "nat hs");
        check_cuda(cudaMalloc(&d_nat_part, static_cast<size_t>(PART_ROWS) * MOE_LATENT * sizeof(float)), "nat part");
        check_cuda(cudaStreamCreateWithPriority(&lane_st, cudaStreamNonBlocking, -3), "lane stream"); check_cuda(cudaEventCreateWithFlags(&lane_go, cudaEventDisableTiming), "lane ev"); check_cuda(cudaEventCreateWithFlags(&lane_done, cudaEventDisableTiming), "lane ev");
        check_cuda(cudaMalloc(&lane_he, static_cast<size_t>(LANE_ROWS) * MOE_HIDDEN + 65536), "lane he"); check_cuda(cudaMalloc(&lane_hs, static_cast<size_t>(LANE_ROWS) * 224 + 4096), "lane hs"); check_cuda(cudaMalloc(&lane_um, static_cast<size_t>(NAT_MAXJ) * 224 * sizeof(uint32_t)), "lane um");
    }
    void destroy_native() {
        if (h_arena) cudaFreeHost(h_arena);
        for (void* p : {(void*)d_arena, (void*)d_nat_um, (void*)d_nat_he, (void*)d_nat_hs, (void*)d_nat_part, (void*)lane_he, (void*)lane_hs, (void*)lane_um}) if (p) cudaFree(p);
    }

    // Study switch /dev/shm/nc422_um_study: share of the W2 columns of an expert that have a non-zero input, by tokens per expert. /dev/shm/nc422_w2_nt: limit for the sparse W2 kernel.
    bool um_on = false; double um_s[5][3] = {}; int um_k[9][2] = {};
    void um_study(int BN, int n, const canon::CanJob* hj) {
        if (!um_on) return;
        std::vector<uint32_t> u(static_cast<size_t>(n) * 224); check_cuda(cudaStreamSynchronize(stream), "um"); check_cuda(cudaMemcpy(u.data(), d_nat_um, u.size() * 4, cudaMemcpyDeviceToHost), "um copy");
        const int c = BN == 8 ? 0 : BN == 16 ? 1 : BN == 32 ? 2 : BN == 64 ? 3 : 4;
        for (int j = 0; j < n; j++) { int a = 0; for (int i = 0; i < 224; i++) a += __builtin_popcount(u[static_cast<size_t>(j) * 224 + i]); um_s[c][0]++; um_s[c][1] += a; um_s[c][2] += hj[j].K; if (hj[j].K <= 8) { um_k[hj[j].K][0]++; um_k[hj[j].K][1] += a; } }
    }
    void um_report() {
        std::fprintf(stderr, "[UM] class:jobs,mean tokens,%% of 7168 columns used");
        for (int c = 0; c < 5; c++) if (um_s[c][0] > 0) std::fprintf(stderr, " | %d: %.0f, %.1f, %.1f%%", 8 << c, um_s[c][0], um_s[c][2] / um_s[c][0], um_s[c][1] / um_s[c][0] / 71.68);
        std::fprintf(stderr, " || by tokens"); for (int k = 1; k <= 8; k++) if (um_k[k][0]) std::fprintf(stderr, " %d: %d, %.1f%%", k, um_k[k][0], um_k[k][1] / 71.68 / um_k[k][0]);
        std::fprintf(stderr, "\n"); std::memset(um_s, 0, sizeof um_s); std::memset(um_k, 0, sizeof um_k);
    }
    // Everything is planned on the CPU into one arena, uploaded once. The plan only decides which tokens are computed side by side; see canon_moe.cuh.
    // Study only: writes the real inputs of the experts (switch file /dev/shm/nc422_w1_study) for a few layers, and each of their W1 matrices once.
    FILE* w1s_f = nullptr; int w1s_n = 0; std::unordered_set<int> w1s_seen;
    void w1_study(uint32_t layer, int T, const canon::CanJob* jobs, int n) {
        if (!w1s_f || saver.on) return;
        auto put = [&](const void* d, size_t b) { static std::vector<uint8_t> h; h.resize(b); check_cuda(cudaMemcpy(h.data(), d, b, cudaMemcpyDeviceToHost), "w1 study"); std::fwrite(h.data(), 1, b, w1s_f); };
        const int32_t hd[4] = {1, static_cast<int32_t>(layer), T, n}; std::fwrite(hd, 4, 4, w1s_f); put(d_latents_e4m3, static_cast<size_t>(T) * MOE_LATENT); put(d_latents_sf, static_cast<size_t>(T) * 48);
        for (int j = 0; j < n; j++) {
            const canon::CanJob& J = jobs[j]; int e = -1; for (int k = 0; k < 512 && e < 0; k++) { const NatRef& R = nat[static_cast<size_t>(layer) * 512 + k]; if (R.present && nat_pool->at(R.off) == J.w1) e = k; }
            const int key = static_cast<int>(layer) * 512 + e; int in_layer = 0; for (int k : w1s_seen) in_layer += k / 512 == static_cast<int>(layer); const bool add = !w1s_seen.count(key) && in_layer < 24;
            const int32_t jh[3] = {e, J.K, add ? 1 : 0}; std::fwrite(jh, 4, 3, w1s_f); std::fwrite(J.ids, 4, J.K, w1s_f);
            if (add) { w1s_seen.insert(key); put(J.w1, NAT_W); const uint32_t sb = nat[static_cast<size_t>(key)].L.s2_off - NAT_W; std::fwrite(&sb, 4, 1, w1s_f); put(J.s1, sb); put(J.meta, NAT_META); }
        }
    }
    // Study switch of R10: /dev/shm/nc422_latents: latents, expert numbers and weights of every pass go to /dev/shm/nc422_latents.bin
    FILE* lat_f = nullptr; unsigned long long fixed_groups = 0;
    void rule_poll() {
        const bool on = study_access("/dev/shm/nc422_latents", F_OK) == 0; if (on && !lat_f) lat_f = study_open("/dev/shm/nc422_latents.bin", "wb"); if (!on && lat_f) { std::fclose(lat_f); lat_f = nullptr; }
        if (study_access("/dev/shm/nc422_fixed", F_OK) == 0) { uint32_t n[2]; canon::moe_fixed(n); fixed_groups += n[0]; FILE* f = study_open("/dev/shm/nc422_fixed.txt", "w"); if (f) { std::fprintf(f, "%llu\n", fixed_groups); std::fclose(f); } }
    }
    void lat_dump(uint32_t layer, int T, const int32_t* ids, const float* w, int t0) {
        const size_t n = static_cast<size_t>(T); static std::vector<uint8_t> h; h.resize(n * (MOE_LATENT + 48)); check_cuda(cudaStreamSynchronize(stream), "latents");
        check_cuda(cudaMemcpy(h.data(), d_latents_e4m3 + static_cast<size_t>(t0) * MOE_LATENT, n * MOE_LATENT, cudaMemcpyDeviceToHost), "latents"); check_cuda(cudaMemcpy(h.data() + n * MOE_LATENT, d_latents_sf + static_cast<size_t>(t0) * 48, n * 48, cudaMemcpyDeviceToHost), "latents");
        const int32_t hd[4] = {2, static_cast<int32_t>(layer), T, 0}; std::fwrite(hd, 4, 4, lat_f); std::fwrite(h.data(), 1, h.size(), lat_f); std::fwrite(ids, 4, n * 10, lat_f); std::fwrite(w, 4, n * 10, lat_f);
    }
    void run_native(uint32_t layer, int T, const int32_t* h_ids, const float* h_weights, float* out, int t0 = 0) {
        if (layer == 0) { const bool on = study_access("/dev/shm/nc422_w1_study", F_OK) == 0; if (on && !w1s_f) { w1s_f = study_open("/dev/shm/nc422_w1.bin", "wb"); w1s_n = 0; w1s_seen.clear(); } if (!on && w1s_f) { std::fclose(w1s_f); w1s_f = nullptr; } }
        struct Tok { int t; float w; };
        static thread_local std::vector<Tok> toks; static thread_local std::vector<int> eids;
        if (nat_tile.empty()) nat_tile.resize(nat.size());
        if (layer == 0) { rule_poll(); lanes = 1; if (FILE* f = study_open("/dev/shm/nc422_lanes", "r")) { if (std::fscanf(f, "%d", &lanes) != 1) lanes = 1; std::fclose(f); } um_on = study_access("/dev/shm/nc422_um_study", F_OK) == 0; static const int nt0 = canon::moe_sparse_nt; int v = nt0; if (FILE* f = study_open("/dev/shm/nc422_w2_nt", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = nt0; std::fclose(f); } canon::moe_sparse_nt = v; canon::moe_new128 = study_access("/dev/shm/nc422_moe_old", F_OK) != 0; }
        int cnt[513] = {0};
        const NatRef* L0 = nat.data() + static_cast<size_t>(layer) * 512;
        const int N = T * 10;
        for (int i = 0; i < N; i++) if (L0[h_ids[i]].present) cnt[h_ids[i] + 1]++;
        eids.clear();
        for (int e = 0; e < 512; e++) if (cnt[e + 1]) eids.push_back(e);
        size_t mine = 0; for (int e = 0; e < 512; e++) mine += cnt[e + 1];
        if (mine > static_cast<size_t>(PART_ROWS) || (T >= 2048 && T * 2 > MACRO_MAX && study_access("/dev/shm/nc422_test_halves", F_OK) == 0)) {      // uneven layer (or a test asks for it): two halves of the tokens, one after the other
            const int h = T / 2; run_native(layer, h, h_ids, h_weights, out, t0); check_cuda(cudaStreamSynchronize(stream), "nat half");      // the plan buffer is used again
            run_native(layer, T - h, h_ids + static_cast<size_t>(h) * 10, h_weights + static_cast<size_t>(h) * 10, out + static_cast<size_t>(h) * MOE_LATENT, t0 + h); return;
        }
        misses.fetch_add(eids.size(), std::memory_order_relaxed);
        if (lat_f) lat_dump(layer, T, h_ids, h_weights, t0);
        if (um_on && layer < 36) {                                                        // expert numbers of every pass, for the study of the split between the nodes
            static FILE* f = study_open("/dev/shm/nc422_ids.bin", "wb");
            if (f) { const int32_t hd[2] = {static_cast<int32_t>(layer), T}; std::fwrite(hd, 4, 2, f); std::vector<uint16_t> v(h_ids, h_ids + N); std::fwrite(v.data(), 2, v.size(), f); if (layer == 35) std::fflush(f); }
        }
        for (int e = 0; e < 512; e++) cnt[e + 1] += cnt[e];
        toks.resize(cnt[512]);
        { int pos[512]; std::memcpy(pos, cnt, sizeof(pos));
          for (int i = 0; i < N; i++) { const int e = h_ids[i]; if (L0[e].present) toks[pos[e]++] = Tok{i / 10, h_weights[i]}; } }
        size_t cur = 0;
        auto alloc = [&](size_t b, uint8_t*& h) { cur = (cur + 127) & ~size_t(127); if (cur + b > NAT_ARENA) { std::fprintf(stderr, "native arena overflow\n"); std::exit(3); } h = h_arena + cur; uint8_t* d = d_arena + cur; cur += b; return d; };
        struct Run { int BN; int n; uint8_t* descs; int lane; };
        static thread_local std::vector<Run> runs; runs.clear();
        struct Ent { int t; uint32_t row; float w; };
        static thread_local std::vector<Ent> ents; ents.clear();
        int row = 0;
        struct Job { int e, first, n; };
        static thread_local std::vector<Job> cls[5]; for (auto& c : cls) c.clear();      // side by side: 8, 16, 32, 64, 128 tokens; all parts of an expert with more than 128 tokens run together
        for (int e : eids) {
            const int n = cnt[e + 1] - cnt[e];
            for (int o = 0; o < n; o += canon::CAN_MAXK) { const int k = std::min(canon::CAN_MAXK, n - o); cls[n > canon::CAN_MAXK ? 4 : k <= 8 ? 0 : k <= 16 ? 1 : k <= 32 ? 2 : k <= 64 ? 3 : 4].push_back({e, cnt[e] + o, k}); }
        }
        int most = 0; for (int c = 1; c < 5; c++) if (cls[c].size() > cls[most].size()) most = c;
        bool side = false;                                               // anything for the second stream?
        for (int c = 0; c < 5; c++) {
            const int BN = 8 << c, ln = lanes && c != most, cap = std::min(NAT_MAXJ, (ln ? LANE_ROWS : NAT_ROWS) / BN); side |= ln && !cls[c].empty();
            for (size_t j0 = 0; j0 < cls[c].size(); j0 += cap) {
                const int n = static_cast<int>(std::min<size_t>(cap, cls[c].size() - j0));
                Run r{}; r.BN = BN; r.n = n; r.lane = ln; uint8_t* hd;
                r.descs = alloc(n * sizeof(canon::CanJob), hd);
                for (int j = 0; j < n; j++) {
                    const Job& J = cls[c][j0 + j]; const NatRef& R = L0[J.e]; const uint8_t* p = nat_pool->at(R.off);
                    canon::CanJob& d = reinterpret_cast<canon::CanJob*>(hd)[j];
                    d.w1 = p; d.s1 = p + R.L.s1_off; d.w2c = p + R.L.w2_off; d.s2 = p + R.L.s2_off;
                    d.meta = reinterpret_cast<const uint32_t*>(p + R.L.meta_off); d.meta1 = reinterpret_cast<const uint32_t*>(p + R.L.meta1_off); d.K = J.n; d.row = row; d.save = R.L.save; d.gid = R.L.gid; d.nb = static_cast<int32_t>(R.L.nb); d.p1 = static_cast<int32_t>(R.L.p1);
                    auto& tl = nat_tile[static_cast<size_t>(layer) * 512 + J.e];
                    d.n_tiles = tl.back(); std::memcpy(d.tile, tl.data(), canon::CAN_MAXT + 1);
                    for (int k = 0; k < J.n; k++) { const int t = toks[J.first + k].t; d.ids[k] = t0 + t; ents.push_back({t, static_cast<uint32_t>(row++), toks[J.first + k].w}); }
                }
                runs.push_back(r);
            }
        }
        if (row != static_cast<int>(toks.size()) || row > PART_ROWS) { std::fprintf(stderr, "FATAL: %d expert rows for %zu results\n", row, toks.size()); std::exit(57); }
        // entries of every token next to each other: start[t] .. start[t + 1]
        uint8_t *hs, *he; uint8_t* ds = alloc(static_cast<size_t>(T + 1) * 4, hs); uint8_t* de = alloc((ents.size() + 1) * sizeof(canon::CanAcc), he);
        int32_t* st = reinterpret_cast<int32_t*>(hs); std::memset(st, 0, static_cast<size_t>(T + 1) * 4);
        for (const Ent& x : ents) st[x.t + 1]++;
        for (int t = 0; t < T; t++) st[t + 1] += st[t];
        static thread_local std::vector<int32_t> at; at.assign(st, st + T);
        for (const Ent& x : ents) reinterpret_cast<canon::CanAcc*>(he)[at[x.t]++] = canon::CanAcc{x.row, x.w};
        check_cuda(cudaMemcpyAsync(d_arena, h_arena, cur, cudaMemcpyHostToDevice, stream), "nat h2d");
        if (canon::moe_rule & 1) canon::moe_bound(d_latents_e4m3, d_latents_sf, t0, T, MACRO_MAX, nat_tau, stream);
        if (!cls[4].empty()) canon::moe_order(d_latents_e4m3, t0, T, MACRO_MAX, stream);
        if (side) { check_cuda(cudaEventRecord(lane_go, stream), "lane rec"); check_cuda(cudaStreamWaitEvent(lane_st, lane_go, 0), "lane wait"); }
        auto go = [&](const Run& r) { const bool l = r.lane; canon::moe_jobs(r.BN, reinterpret_cast<const canon::CanJob*>(r.descs), r.n, d_latents_e4m3, d_latents_sf, l ? lane_he : d_nat_he, l ? lane_hs : d_nat_hs, l ? lane_um : d_nat_um, d_nat_part, l ? lane_st : stream, l);
            if (!l) um_study(r.BN, r.n, reinterpret_cast<const canon::CanJob*>(h_arena + (r.descs - d_arena))); };
        size_t at0 = 0; while (side && at0 < runs.size() && runs[at0].lane) at0++;
        if (side && at0 < runs.size()) go(runs[at0]);                    // the first large batch, then all small ones, then the rest
        if (side) { for (const Run& r : runs) if (r.lane) go(r); check_cuda(cudaEventRecord(lane_done, lane_st), "lane rec"); }
        for (size_t k = 0; k < runs.size(); k++) if (!runs[k].lane && !(side && k == at0)) go(runs[k]);
        if (side) check_cuda(cudaStreamWaitEvent(stream, lane_done, 0), "lane wait");
        if (w1s_f && T <= 64 && T >= 2 && (layer == 1 || layer == 12 || layer == 24 || layer == 34) && w1s_n < 160) { check_cuda(cudaStreamSynchronize(stream), "w1 study"); for (const Run& r : runs) w1_study(layer, T, reinterpret_cast<const canon::CanJob*>(h_arena + (r.descs - d_arena)), r.n); w1s_n++; }
        if (um_on && layer == 35) um_report();
        canon::moe_sum(reinterpret_cast<const int32_t*>(ds), reinterpret_cast<const canon::CanAcc*>(de), T, d_nat_part, out, d_bad, stream);
    }

    void launch_local_gpu_async(const uint8_t* comp_pool,
                                const std::vector<ResidentExpert>& experts,
                                uint32_t layer_order, int T,
                                const int32_t* h_ids, const float* h_weights,
                                const float* d_latents_f32, float* h_partial_out,
                                bool allow_admit, cudaEvent_t ev_wait_input,
                                int moe_mode = 0,
                                bool keep_prefill_scratch = false, int kind = 0) {
        if (xp_on && kind && layer_order < 36) xp[kind][layer_order].assign(h_ids, h_ids + static_cast<size_t>(T) * 10);
        const bool prof_on = (pf_prof && pf_prof->active);
        double tg0 = prof_on ? now_sec() : 0.0;
        if (T <= 4 && moe_mode == 0 && !keep_prefill_scratch && d_prefill_scratch) free_prefill_scratch();
        if (ev_wait_input) check_cuda(cudaStreamWaitEvent(stream, ev_wait_input, 0), "wait shortcut");

        if (native) {
            if (d_latents_f32) gpu_mxfp8_quant_dual(d_latents_f32, nullptr, d_latents_e4m3, d_latents_sf, T, MOE_LATENT, stream);      // R09: long prompts come quantized (r8_moe_in)
            run_native(layer_order, T, h_ids, h_weights, h_partial_out ? h_partial_out : d_partial_batch);
            check_cuda(cudaEventRecord(ev_done, stream), "rec nd");
            if (prof_on) { const double tc = now_sec(); pf_prof->cpu_sync_s += tc - tg0; check_cuda(cudaStreamSynchronize(stream), "prof nat"); pf_prof->expert_decomp_s += now_sec() - tc; }
            return;
        }
        std::unordered_map<int, std::vector<std::pair<int, float>>> grouped;
        std::vector<int> unique_eks;
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < 10; j++) {
                int ek = static_cast<int>(layer_order) * 512 + h_ids[t * 10 + j];
                if (experts[ek].present) {
                    auto& vec = grouped[ek];
                    if (vec.empty()) unique_eks.push_back(ek);
                    vec.emplace_back(t, h_weights[t * 10 + j]);
                }
            }
        }
        if (prof_on) {
            double dt = now_sec() - tg0;
            pf_prof->cpu_sync_s += dt;
            pf_prof->moe_group_cpu_s += dt;
            tg0 = now_sec();
        }
        check_cuda(cudaMemsetAsync(d_partial_batch, 0, static_cast<size_t>(T) * MOE_LATENT * sizeof(float), stream), "zero p");
        if (unique_eks.empty()) {
            if (h_partial_out) check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                       cudaMemcpyDefault, stream), "d2h z");
            if (prof_on) { check_cuda(cudaStreamSynchronize(stream), "prof z"); pf_prof->cpu_sync_s += (now_sec() - tg0); }
            check_cuda(cudaEventRecord(ev_done, stream), "rec done");
            return;
        }

        // Pre-quantize all T latent vectors ONCE into d_latents_q_all + d_latents_e4m3/sf!
        gpu_mxfp8_quant_dual(d_latents_f32, d_latents_q_all, d_latents_e4m3, d_latents_sf, T, MOE_LATENT, stream);
        if (prof_on) {
            check_cuda(cudaStreamSynchronize(stream), "prof q");
            pf_prof->expert_gemm_s += (now_sec() - tg0);
            tg0 = now_sec();
        }

        // Diagnostic forced paths (bypass LRU cache completely for controlled A/B comparison!)
        if (moe_mode == 1 || moe_mode == 3) {
            if (moe_mode == 3) std::sort(unique_eks.begin(), unique_eks.end());
            misses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            bypasses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            run_bypass_prefill_e2m1(comp_pool, experts, unique_eks, grouped, moe_mode != 3);
            if (h_partial_out) check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                       cudaMemcpyDefault, stream), "d2h p");
            check_cuda(cudaEventRecord(ev_done, stream), "rec done");
            return;
        }
        if (moe_mode == 2) {
            misses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            bypasses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            run_bypass_fused(comp_pool, experts, unique_eks, grouped);
            if (h_partial_out) check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                       cudaMemcpyDefault, stream), "d2h p");
            check_cuda(cudaEventRecord(ev_done, stream), "rec done");
            return;
        }

        // Periodic 2Q/LFU aging every 512 tokens so topic shifts adapt immediately!
        token_ops += static_cast<uint64_t>(T);
        if (token_ops >= 18432ull) {
            token_ops = 0;
            for (auto& c : freq_cnt) c >>= 1;
        }

        // Classify unique experts into: (1) Cache Hits, (2) Fast-Adapting Zero-Thrash 2Q Admitted Misses, (3) Specialized Fused Bypass!
        std::vector<std::pair<int, int>> cached_ek_slots;
        std::vector<int> miss_admit_eks;
        std::vector<int> bypass_eks;
        int free_rem = static_cast<int>(free_slots.size());

        for (int ek : unique_eks) {
            if (freq_cnt[ek] < 65000u) freq_cnt[ek]++;
            auto it = ek_to_slot.find(ek);
            if (it != ek_to_slot.end()) {
                hits.fetch_add(1, std::memory_order_relaxed);
                lru_order.splice(lru_order.begin(), lru_order, it->second.second);
                cached_ek_slots.emplace_back(ek, it->second.first);
            } else {
                misses.fetch_add(1, std::memory_order_relaxed);
                bool want_admit = false;
                if (allow_admit) {
                    if (free_rem > 0) {
                        want_admit = true;
                        free_rem--;
                    } else if (T <= 1 && freq_cnt[ek] >= 2) {
                        want_admit = true;
                    } else if (T <= 4 && (grouped[ek].size() >= 2 || (freq_cnt[ek] >= 3 && miss_admit_eks.size() < 4))) {
                        want_admit = true;
                    } else if (T > 4 && grouped[ek].size() >= 6 && miss_admit_eks.size() < 6) {
                        want_admit = true;
                    }
                }
                if (want_admit) miss_admit_eks.push_back(ek);
                else { bypasses.fetch_add(1, std::memory_order_relaxed); bypass_eks.push_back(ek); }
            }
        }
        if (prof_on) {
            double dt = now_sec() - tg0;
            pf_prof->cpu_sync_s += dt;
            pf_prof->moe_group_cpu_s += dt;
            pf_prof->n_cache_hits += cached_ek_slots.size();
            pf_prof->n_admit_misses += miss_admit_eks.size();
            pf_prof->n_bypass_eks += bypass_eks.size();
            tg0 = now_sec();
        }

        // 1. Run ALL cache hits FIRST (before any eviction can touch them!) using Blackwell e2m1x2 Batched GEMM!
        // TokBatch8 passed BY VALUE directly in CUDA kernel args -> ZERO H2D memcpy, ZERO race!
        auto run_cached_list = [&](const std::vector<std::pair<int, int>>& list) {
            for (const auto& es : list) {
                int ek = es.first, slot = es.second;
                const auto& toks = grouped[ek];
                const uint8_t* dbuf = slot_ptr(slot);
                run_one_expert_auto(dbuf, toks, true);
            }
        };
        run_cached_list(cached_ek_slots);
        if (prof_on) {
            check_cuda(cudaStreamSynchronize(stream), "prof hit gemm");
            pf_prof->expert_gemm_s += (now_sec() - tg0);
        }

        // 2. Decode & run admitted misses in safe chunks <= active_slots/2
        if (!miss_admit_eks.empty()) {
            const size_t SAFE_CHUNK = std::max<size_t>(1, static_cast<size_t>(active_slots.load() / 2));
            for (size_t base = 0; base < miss_admit_eks.size(); base += SAFE_CHUNK) {
                size_t cnt = std::min(SAFE_CHUNK, miss_admit_eks.size() - base);
                std::vector<std::pair<int, int>> batch_slots;
                batch_slots.reserve(cnt);
                for (size_t i = 0; i < cnt; i++) {
                    int ek = miss_admit_eks[base + i];
                    batch_slots.emplace_back(ek, alloc_slot_for(ek));
                }
                double tm0 = prof_on ? now_sec() : 0.0;
                decode_misses_into_cache(comp_pool, experts, batch_slots);
                if (prof_on) { pf_prof->expert_decomp_s += (now_sec() - tm0); tm0 = now_sec(); }
                run_cached_list(batch_slots);
                if (prof_on) { check_cuda(cudaStreamSynchronize(stream), "prof adm gemm"); pf_prof->expert_gemm_s += (now_sec() - tm0); }
            }
        }

        // 3. Run bypass misses:
        //    - During prefill (T >= 8): 8-slot unpack + 476 GB/s Blackwell e2m1x2 Batched GEMM (6x faster prefill!)
        //    - During decode (T <= 4): split K==1 vs K>=2 fused rANS+MXFP4 (0 DRAM weight write-back!)
        if (!bypass_eks.empty()) {
            if (T >= 8) {
                run_bypass_prefill_e2m1(comp_pool, experts, bypass_eks, grouped);
            } else {
                std::vector<int> b_k1, b_k2p;
                for (int ek : bypass_eks) {
                    if (grouped.at(ek).size() <= 1) b_k1.push_back(ek);
                    else b_k2p.push_back(ek);
                }
                if (!b_k1.empty()) run_bypass_fused(comp_pool, experts, b_k1, grouped);
                if (!b_k2p.empty()) run_bypass_fused(comp_pool, experts, b_k2p, grouped);
            }
        }

        double t_out0 = prof_on ? now_sec() : 0.0;
        if (h_partial_out) check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                   cudaMemcpyDefault, stream), "d2h p");
        if (prof_on) {
            check_cuda(cudaStreamSynchronize(stream), "prof d2h p");
            pf_prof->cpu_sync_s += (now_sec() - t_out0);
        }
        check_cuda(cudaEventRecord(ev_done, stream), "rec done");
    }

    // 50/50 Sharded GPU-Native MTP Bank Experts!
    // Reads raw uncompressed MXFP4 weights DIRECTLY from coherent comp_pool + pre-decoded d_mtp_scales (0.35 ms/step!)
    void run_mtp_local_gpu(const uint8_t* comp_pool,
                           const std::vector<MtpResidentExpert>& mtp_experts,
                           int T, const int32_t* h_ids, const float* h_weights,
                           const float* d_latents_f32, float* h_partial_out) {
        if (native) {
            gpu_mxfp8_quant_dual(d_latents_f32, nullptr, d_latents_e4m3, d_latents_sf, T, MOE_LATENT, stream);
            run_native(NUM_MOE, T, h_ids, h_weights, d_partial_batch);
            check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h mnp");
            check_cuda(cudaStreamSynchronize(stream), "sync mnp"); check_native();
            return;
        }
        std::unordered_map<int, std::vector<std::pair<int, float>>> grouped;
        std::vector<int> unique_eids;
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < 10; j++) {
                int eid = h_ids[t * 10 + j];
                if (mtp_experts[eid].present) {
                    auto& vec = grouped[eid];
                    if (vec.empty()) unique_eids.push_back(eid);
                    vec.emplace_back(t, h_weights[t * 10 + j]);
                }
            }
        }
        check_cuda(cudaMemsetAsync(d_partial_batch, 0, static_cast<size_t>(T) * MOE_LATENT * sizeof(float), stream), "zero mp");
        if (unique_eids.empty()) {
            std::memset(h_partial_out, 0, static_cast<size_t>(T) * MOE_LATENT * sizeof(float));
            return;
        }
        gpu_mxfp8_quant_batch(d_latents_f32, d_latents_q_all, T, MOE_LATENT, stream);

        for (int eid : unique_eids) {
            const MtpResidentExpert& mx = mtp_experts[eid];
            const auto& toks = grouped[eid];
            const uint8_t* w1_q = comp_pool + mx.w1_off;
            const uint8_t* w2_q = comp_pool + mx.w2_off;
            const uint8_t* w1_sf = d_mtp_scales + static_cast<size_t>(mx.local_idx) * 2 * S_BYTES;
            const uint8_t* w2_sf = w1_sf + S_BYTES;
            for (size_t off = 0; off < toks.size(); off += 8) {
                TokBatch8 tb{};
                tb.K = static_cast<int32_t>(std::min<size_t>(8, toks.size() - off));
                for (int k = 0; k < tb.K; k++) {
                    tb.ids[k] = toks[off + k].first;
                    tb.weights[k] = toks[off + k].second;
                }
                gpu_mxfp4_expert_batched(w1_q, w1_sf, w2_q, w2_sf, d_latents_q_all, tb,
                                         d_hidden_batch, d_partial_batch, stream);
            }
        }
        if (h_partial_out) check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "d2h mp");
        check_cuda(cudaStreamSynchronize(stream), "sync mp");
    }
};

// ---------- Dynamic Paged Ultra-Long KV/DSA Manager (8K-token pages, elastic up to 512K–1M!) ----------

// second half of a page (replicated history only)
static inline void put_odd_half(uint8_t** table, int pg, uint8_t* page, size_t row_bytes) {
    uint8_t* p = page ? page + static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) * row_bytes : nullptr;
    check_cuda(cudaMemcpy(table + MAX_KV_PAGES + pg, &p, sizeof(p), cudaMemcpyHostToDevice), "odd half");
}
// R09: a full page of attention history can belong to several slots (prompts with the same beginning); it is only read then. The table counts the additional owners.
static std::unordered_map<const void*, int> pg_more;
static uint8_t *pg_cold_lo = nullptr, *pg_cold_hi = nullptr;      // R10: rows that live in a file mapping (r10_cold.inc); never written, never freed, not for the GPU
static inline bool pg_cold(const uint8_t* p) { return p >= pg_cold_lo && p < pg_cold_hi; }
static inline bool pg_shared(const uint8_t* p) { return pg_cold(p) || pg_more.count(p) != 0; }
static inline void pg_free(uint8_t* p) { if (!p || pg_cold(p)) return; if (auto it = pg_more.find(p); it != pg_more.end()) { if (--it->second == 0) pg_more.erase(it); return; } cudaFree(p); }
struct PagedDsaCache {
    // Host mirrors of page pointer tables [NUM_DSA][MAX_KV_PAGES] and device copies!
    uint8_t* h_kv_pages[NUM_DSA][MAX_KV_PAGES]{};
    uint8_t* h_idx_pages[NUM_DSA][MAX_KV_PAGES]{};
    uint8_t** d_kv_ptrs[NUM_DSA]{};
    uint8_t** d_idx_ptrs[NUM_DSA]{};

    // MTP BF16 KV + FP8 Idx pages (Node 1 only!)
    __nv_bfloat16* h_mtp_kv_pages[MAX_KV_PAGES]{};
    uint8_t* h_mtp_idx_pages[MAX_KV_PAGES]{};
    __nv_bfloat16** d_mtp_kv_ptrs = nullptr;
    uint8_t** d_mtp_idx_ptrs = nullptr;

    std::atomic<int> num_pages{0};  // currently allocated pages (capacity = num_pages * 8192 global tokens)
    bool has_mtp = false;
    bool cp2_sharded = false;

    void init(bool is_node1, bool sharded = false) {
        has_mtp = is_node1;
        cp2_sharded = sharded;
        for (int l = 0; l < NUM_DSA; l++) {
            check_cuda(cudaMalloc(&d_kv_ptrs[l], 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "kv_ptrs");
            check_cuda(cudaMalloc(&d_idx_ptrs[l], 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "idx_ptrs");
            check_cuda(cudaMemset(d_kv_ptrs[l], 0, 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "z kv_ptrs");
            check_cuda(cudaMemset(d_idx_ptrs[l], 0, 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "z idx_ptrs");
        }
        if (has_mtp) {
            check_cuda(cudaMalloc(&d_mtp_kv_ptrs, MAX_KV_PAGES * sizeof(__nv_bfloat16*)), "mkv_ptrs");
            check_cuda(cudaMalloc(&d_mtp_idx_ptrs, MAX_KV_PAGES * sizeof(uint8_t*)), "midx_ptrs");
            check_cuda(cudaMemset(d_mtp_kv_ptrs, 0, MAX_KV_PAGES * sizeof(__nv_bfloat16*)), "z mkv_ptrs");
            check_cuda(cudaMemset(d_mtp_idx_ptrs, 0, MAX_KV_PAGES * sizeof(uint8_t*)), "z midx_ptrs");
        }
    }

    int capacity_tokens() const { return num_pages.load() * KV_PAGE_TOKENS; }
    int mtp_capacity_tokens() const { return std::min(2, num_pages.load()) * KV_PAGE_TOKENS; }

    // Ensure at least `need_tokens` capacity; automatically shrinks Elastic Expert Cache slabs if needed!
    bool ensure_capacity(int need_tokens, ElasticExpertRunner& exp_runner, DsaScratchV4& scratch) {
        int need_pages = (need_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        if (need_pages < 1) need_pages = 1;
        if (need_pages > MAX_KV_PAGES) return false;

        while (num_pages.load() < need_pages) {
            // Each new 8K page takes ~64.9 MB (Node 2) or ~74.4 MB (Node 1).
            // Shrink Elastic Expert Cache slabs whenever MemAvailable < 3.0 GiB!
            while (get_mem_avail_bytes() < (3072ull << 20) && exp_runner.shrink_one_slab()) {
                std::printf("[ElasticPool] Yielded 32 expert cache slots -> active=%d slots (MemAvail=%.2f GiB) for KV page %d\n",
                            exp_runner.active_slots.load(), get_mem_avail_bytes() / 1073741824.0, num_pages.load());
                std::fflush(stdout);
            }
            if (get_mem_avail_bytes() < (2200ull << 20)) {
                std::fprintf(stderr, "ERROR: Insufficient RAM for KV page %d (MemAvail=%.2f GiB)\n",
                             num_pages.load(), get_mem_avail_bytes() / 1073741824.0);
                return false;
            }
            int pg = num_pages.load();
            const size_t rows_pg = cp2_sharded ? static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) : static_cast<size_t>(KV_PAGE_TOKENS);
            for (int l = 0; l < NUM_DSA; l++) {
                check_cuda(cudaMalloc(&h_kv_pages[l][pg], rows_pg * DSA_KV_ROW_BYTES), "kv_pg");
                check_cuda(cudaMalloc(&h_idx_pages[l][pg], rows_pg * DSA_IDX_ROW_BYTES), "idx_pg");
                check_cuda(cudaMemcpy(d_kv_ptrs[l] + pg, &h_kv_pages[l][pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp kvp");
                check_cuda(cudaMemcpy(d_idx_ptrs[l] + pg, &h_idx_pages[l][pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp idxp");
                if (!cp2_sharded) { put_odd_half(d_kv_ptrs[l], pg, h_kv_pages[l][pg], DSA_KV_ROW_BYTES); put_odd_half(d_idx_ptrs[l], pg, h_idx_pages[l][pg], DSA_IDX_ROW_BYTES); }
            }
            // Cap MTP BF16 KV pages to 2 pages (16K); Engine V5 enforces strict mtp_capacity_tokens() guard + seamless fallback!
            if (has_mtp && pg < 2) {
                check_cuda(cudaMalloc(&h_mtp_kv_pages[pg], static_cast<size_t>(KV_PAGE_TOKENS) * 512 * sizeof(__nv_bfloat16)), "mkv_pg");
                check_cuda(cudaMalloc(&h_mtp_idx_pages[pg], static_cast<size_t>(KV_PAGE_TOKENS) * DSA_IDX_ROW_BYTES), "midx_pg");
                check_cuda(cudaMemcpy(d_mtp_kv_ptrs + pg, &h_mtp_kv_pages[pg], sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "cp mkvp");
                check_cuda(cudaMemcpy(d_mtp_idx_ptrs + pg, &h_mtp_idx_pages[pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp midxp");
            }
            num_pages.store(pg + 1);
        }

        // Grow idx_scores buffer if needed (halved in CP=2 sharded mode!)
        // The draft layer is not sharded: node 1 scores every draft position (up to 2 pages) in this buffer.
        int cap = std::max(cp2_sharded ? (capacity_tokens() / 2) : capacity_tokens(), has_mtp ? 2 * KV_PAGE_TOKENS : 0);
        if (scratch.cap_tokens < cap) {
            if (scratch.idx_scores) cudaFree(scratch.idx_scores);
            check_cuda(cudaMalloc(&scratch.idx_scores, static_cast<size_t>(cap) * sizeof(float)), "idx_scores");
            scratch.cap_tokens = cap;
        }
        return true;
    }

    // Release high KV pages (> keep_pages) when a huge request is replaced by a short one, returning RAM to Elastic Cache!
    void shrink_to_pages(int keep_pages, ElasticExpertRunner& exp_runner, int max_target_slabs) {
        if (keep_pages < 1) keep_pages = 1;
        while (num_pages.load() > keep_pages) {
            int pg = num_pages.load() - 1;
            num_pages.store(pg);
            void* nullp = nullptr;
            for (int l = 0; l < NUM_DSA; l++) {
                pg_free(h_kv_pages[l][pg]); h_kv_pages[l][pg] = nullptr;
                pg_free(h_idx_pages[l][pg]); h_idx_pages[l][pg] = nullptr;
                cudaMemcpy(d_kv_ptrs[l] + pg, &nullp, sizeof(uint8_t*), cudaMemcpyHostToDevice);
                cudaMemcpy(d_idx_ptrs[l] + pg, &nullp, sizeof(uint8_t*), cudaMemcpyHostToDevice);
                if (!cp2_sharded) { put_odd_half(d_kv_ptrs[l], pg, nullptr, 0); put_odd_half(d_idx_ptrs[l], pg, nullptr, 0); }
            }
            if (has_mtp && pg < 2) {
                if (h_mtp_kv_pages[pg]) { cudaFree(h_mtp_kv_pages[pg]); h_mtp_kv_pages[pg] = nullptr; }
                if (h_mtp_idx_pages[pg]) { cudaFree(h_mtp_idx_pages[pg]); h_mtp_idx_pages[pg] = nullptr; }
                cudaMemcpy(d_mtp_kv_ptrs + pg, &nullp, sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice);
                cudaMemcpy(d_mtp_idx_ptrs + pg, &nullp, sizeof(uint8_t*), cudaMemcpyHostToDevice);
            }
        }
        exp_runner.grow_to_slabs(max_target_slabs);
    }

    void destroy() {
        while (num_pages.load() > 0) {
            int pg = num_pages.load() - 1;
            num_pages.store(pg);
            for (int l = 0; l < NUM_DSA; l++) {
                if (h_kv_pages[l][pg]) pg_free(h_kv_pages[l][pg]);
                if (h_idx_pages[l][pg]) pg_free(h_idx_pages[l][pg]);
            }
            if (has_mtp) {
                if (h_mtp_kv_pages[pg]) cudaFree(h_mtp_kv_pages[pg]);
                if (h_mtp_idx_pages[pg]) cudaFree(h_mtp_idx_pages[pg]);
            }
        }
        for (int l = 0; l < NUM_DSA; l++) {
            if (d_kv_ptrs[l]) cudaFree(d_kv_ptrs[l]);
            if (d_idx_ptrs[l]) cudaFree(d_idx_ptrs[l]);
        }
        if (d_mtp_kv_ptrs) cudaFree(d_mtp_kv_ptrs);
        if (d_mtp_idx_ptrs) cudaFree(d_mtp_idx_ptrs);
    }
};

// ---------- Full V4 SPMD TP=2 + RoCE v2 RDMA + Elastic LRU + Ultra-Long DSA + MTP-3 + Native Vision Engine ----------

struct EngineV4 {
    int node = 0;
    int peer_fd = -1;
    RdmaPeerLink rdma;

    PlanHeaderV4 hdr{};
    std::vector<DenseEntryV4> dense_info;
    std::vector<MtpEntryV4> mtp_info;
    int32_t mtp_ids[24]{};
    std::vector<BlockRec> blocks;
    std::vector<G012Check> g012_checks;
    std::vector<G34Check> g34_checks;
    int32_t global_ids[4]{};
    LayerSpec layers[NUM_LAYERS]{};
    int32_t vis_ids[276]{};

    uint8_t* d_dense_pool = nullptr;
    uint8_t* d_mtp_dense_pool = nullptr;
    uint8_t* comp_pool = nullptr;
    size_t comp_pool_size = 0;
    NatPool nat_pool;
    std::vector<ResidentExpert> experts;
    std::vector<MtpResidentExpert> mtp_experts;
    struct VisBlockInfo { uint32_t k, kind; uint64_t t, raw_n, pool_off, comp_z; };
    std::vector<VisBlockInfo> vision_blocks;
    std::vector<std::vector<uint32_t>> vis_by_tensor;  // [276] indices into vision_blocks

    uint64_t sealed_io_read_bytes = 0;
    uint32_t verified_keys = 0;
    int default_target_slabs = 13;
    int fixed_cache_slabs = 0;  // If >0, lock Elastic Cache to exact slab count (no grow/shrink) for isolated CP=2 A/B!
    std::atomic<bool> running{true};

    cublasHandle_t cublas = nullptr;
    ElasticExpertRunner exp_runner;
    PagedDsaCache kv_cache;
    DsaScratchV4 dsa_scratch{};

    // Batched activation buffers (MAX_CHUNK = 128!)
    int32_t* d_tokens_b = nullptr;
    __nv_bfloat16* d_emb_b = nullptr;
    __nv_bfloat16* d_wide = nullptr;
    __nv_bfloat16* d_xb = nullptr;                      // [MACRO_MAX * D_MODEL]; the other buffer is d_x_final, where the last layer's result belongs anyway
    const __nv_bfloat16* xin = nullptr;                 // input of the layer being computed
    // after layer i (-1: embeddings): apply its output if there is one and prepare what follows; off = first token of the chunk
    void wide_next(int i, const float* mine, const float* peer, const __nv_bfloat16* extra, int T, int off = 0) {
        canon::WideWrite w{mine, peer, nullptr, nullptr, extra}; canon::WideRead a{}, b{}; const size_t o = static_cast<size_t>(off) * D_MODEL;
        if (mine) { w.write = dense_bf16(layers[i].tids[1]); w.ret = dense_bf16(layers[i].tids[2]); }
        a.out = d_x_final + o;
        if (i + 1 == NUM_LAYERS) { a.logit = dense_bf16(global_ids[1]); a.norm = dense_bf16(global_ids[2]); }
        else {
            a.logit = dense_bf16(layers[i + 1].tids[0]); a.norm = dense_bf16(layers[i + 1].tids[3]); const char op = static_cast<char>(layers[i + 1].op);
            if ((op == 'M' || op == '*') && i + 2 < NUM_LAYERS && static_cast<char>(layers[i + 2].op) == 'E') { b.logit = dense_bf16(layers[i + 2].tids[4]); b.norm = dense_bf16(layers[i + 2].tids[5]); b.out = d_xb + o; }
        }
        if (!wide_side || !mine) { canon::wide_step(d_wide + o * NUM_WIDE, w, a, b, T); return; }
        // Long prompts: on a stream of its own, next to the dense products of the chunks behind this one. The output of the layer is complete (the exchange waited for it); only `extra` may still be on its way.
        const int k = off / MAX_CHUNK; if (extra) { check_cuda(cudaEventRecord(ev_extra, mst::main_st), "wide ex"); check_cuda(cudaStreamWaitEvent(st_wide, ev_extra, 0), "wide ex"); }
        if (k + 1 < wide_nc) canon::wide_step_few(d_wide + o * NUM_WIDE, w, a, b, T, wide_side, st_wide); else canon::wide_step(d_wide + o * NUM_WIDE, w, a, b, T, st_wide);      // the last chunk: the next layer waits for it
        check_cuda(cudaEventRecord(wide_ev[k], st_wide), "wide rec"); wide_on[k] = true;
    }
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_y = nullptr;
    __nv_bfloat16* d_extra = nullptr;
    __nv_bfloat16* d_ffn_mid = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_dec = nullptr;
    __nv_bfloat16* d_beta = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_attn_mid = nullptr;
    __nv_bfloat16* d_idx_t = nullptr;
    __nv_bfloat16* d_iq = nullptr;
    __nv_bfloat16* d_ik = nullptr;
    __nv_bfloat16* d_ik_norm = nullptr;
    __nv_bfloat16* d_iw = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_router_ids = nullptr;
    float* d_router_weights = nullptr;
    __nv_bfloat16* d_latent_bf16 = nullptr;
    float* d_latent_f32 = nullptr;
    float* d_moe_sum = nullptr;
    __nv_bfloat16* d_moe_normed = nullptr;
    __nv_bfloat16* d_x_final = nullptr;

    // Batched LM Head & Exact 262,144-Vocab Sampling buffers (T <= 4!)
    float* d_logits_batch = nullptr;       // [4 * VOCAB_LOCAL] (2 MB!)
    int32_t* d_top5_ids = nullptr;         // [4 * 5]
    float* d_top5_vals = nullptr;          // [4 * 5]
    int32_t* d_samp_ids = nullptr;         // [SAMPLE_TOPK]
    float* d_samp_vals = nullptr;          // [SAMPLE_TOPK]
    float* d_samp_lse = nullptr;           // [2]
    SampleScratchV4 samp_scratch{};        // Legacy scratch (kept for cleanup compat)
    int32_t* d_hist_counts = nullptr;      // [VOCAB_LOCAL] (512 KB) -> V5 d_gen_counts!
    uint32_t* d_prompt_bits = nullptr;     // [VOCAB_LOCAL / 32] (16 KB) -> V5 prompt token bitmask!
    uint32_t* d_allowed_mask = nullptr;    // [VOCAB_LOCAL / 32] (16 KB)
    std::vector<float> h_full_logits;      // Node 1: [4 * VOCAB_SIZE] (4 MB exact full 262K logits!)
    std::vector<float> h_logits_local;     // [4 * VOCAB_LOCAL] (2 MB staging!)

    // Diagnostic layer trace capture (Node 1, zero overhead when trace_layers_active == false!)
    bool trace_layers_active = false;
    struct LayerTraceRec {
        int layer;
        char op;
        std::vector<float> wide_last;      // [3 * D_MODEL] float32 of last token in batch
        int32_t router_ids[10]{};
        float router_weights[10]{};
        bool has_router = false;
    };
    std::vector<LayerTraceRec> layer_traces;

    // Non-blocking /health live status snapshot (protected by snap_mu)
    std::mutex snap_mu;
    std::mutex work_mu;
    std::atomic<bool> worker_busy{false};
    std::atomic<uint64_t> cached_tokens_len{0};
    struct LiveSnap {
        std::string phase = "idle";
        int prefill_done = 0;
        int prefill_total = 0;
        int generated = 0;
        uint64_t last_heartbeat_ms = 0;
        uint64_t last_peer_stats_ms = 0;
        NodeStats last_s2{};
        bool has_s2 = false;
    } snap;

    // TP=2 Sequence State: GDP + 3 MTP Rollback Snapshots + 8 Prefix-Cache GDP Checkpoints!
    __nv_bfloat16* d_gdp_conv = nullptr;
    float* d_gdp_state = nullptr;
    canon::GdpJournal jr{};                           // recurrence inputs of the last verification pass, all layers
    canon::GdpCommit jc{};                            // requests of that pass whose state still has to be advanced
    int jc_sid[MAX_CONC_SLOTS] = {};
    // R09: once the accepted lengths are known the states can be advanced layer by layer while the GPU has nothing else to do: during the waits for the peer (cm_idle), at the latest just before
    // the next pass reaches the layer (cm_need). cm: what is being advanced; layers from cm_at on are still to be launched; st_cm runs next to stream 0.
    canon::GdpCommit cm{}; int cm_at = NUM_GDP; cudaStream_t st_cm = nullptr; cudaEvent_t ev_cm = nullptr; bool cm_side = false; uint64_t cm_n[2] = {};
    int cm_lazy = -1;                                 // 0: all layers at the start of the next pass (switch NC422_COMMIT_LATE)
    void cm_arm() {
        if (cm_lazy < 0) { const char* e = std::getenv("NC422_COMMIT_LATE"); cm_lazy = e ? std::atoi(e) : 1; check_cuda(cudaStreamCreateWithFlags(&st_cm, cudaStreamNonBlocking), "cm stream"); check_cuda(cudaEventCreateWithFlags(&ev_cm, cudaEventDisableTiming), "cm ev"); }
        if (!jc.n_g || !cm_lazy) return;
        cm_need(NUM_GDP - 1); cm = jc; jc.n_g = 0; cm_at = 0;
    }
    void cm_idle() {
        if (cm_at >= NUM_GDP || (cm_study & 1) || (cm_side && cudaEventQuery(ev_cm) != cudaSuccess)) return;
        const int n = std::min(NUM_GDP - cm_at, std::max(1, 16 / cm.n_g)); canon::gdp_commit_part(cm, jr, cm_at, n, st_cm); check_cuda(cudaEventRecord(ev_cm, st_cm), "cm rec"); cm_at += n; cm_side = true; cm_n[0] += n;
    }
    // a15 - a18 queued these commits on the default stream while the pass itself ran on mst::main_st: nothing ordered the two, and now and then a layer read a state that had not been advanced yet.
    // Study switch /dev/shm/nc422_cm_study: 1: never use the pauses, every state goes through cm_need; 3: also with that mistake
    int cm_study = 0; double cm_study_at = 0;
    cudaStream_t cm_st() { return cm_study & 2 ? nullptr : mst::main_st; }
    void cm_need(int layer) {                         // work queued on the main stream after this call finds the states of layers 0 .. layer advanced
        if (now_sec() - cm_study_at > 1.0) { cm_study_at = now_sec(); int v = 0; if (FILE* f = study_open("/dev/shm/nc422_cm_study", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 0; std::fclose(f); } cm_study = v; }
        if (cm_at <= layer) { const int n = layer + 1 - cm_at; canon::gdp_commit_part(cm, jr, cm_at, n, cm_st()); cm_at += n; cm_n[1] += n; }
        if (cm_side) { check_cuda(cudaStreamWaitEvent(mst::main_st, ev_cm, 0), "cm wait"); if (cm_at >= NUM_GDP && layer >= NUM_GDP - 1) cm_side = false; }
    }
    void commit_gdp() { cm_need(NUM_GDP - 1); if (jc.n_g) { canon::gdp_commit(jc, jr, NUM_GDP, cm_st()); jc.n_g = 0; } }
    void keep_gdp(int sid, int n) { if (!jc.n_g && cm_at < NUM_GDP) { std::fprintf(stderr, "FATAL: rollback after the states were advanced\n"); std::exit(55); } for (int i = 0; i < jc.n_g; i++) if (jc_sid[i] == sid) { if (n < 1 || n > jc.g[i].n) { std::fprintf(stderr, "FATAL: bad rollback\n"); std::exit(55); } jc.g[i].n = n; return; } std::fprintf(stderr, "FATAL: rollback without a verification pass\n"); std::exit(55); }
    void drop_gdp(int sid) { if (cm_at < NUM_GDP || cm_side) { cm_need(NUM_GDP - 1); check_cuda(cudaStreamSynchronize(mst::main_st), "cm sync"); } for (int i = 0; i < jc.n_g; i++) if (jc_sid[i] == sid) { jc.g[i] = jc.g[jc.n_g - 1]; jc_sid[i] = jc_sid[jc.n_g - 1]; jc.n_g--; return; } }
    __nv_bfloat16* d_prefix_conv[MAX_PREFIX_CPS]{};
    float* d_prefix_state[MAX_PREFIX_CPS]{};

    // Isolated extra slots 1..15 (lazy-allocated; base ~91 MiB/slot, dynamic MTP D=1/2/3 = +37..94 MiB/slot!)
    struct ExtraSlotState {
        bool allocated = false;
        bool mtp_allocated = false;
        int mtp_snaps_allocated = 0;            // 0..3 GDP snapshots (dynamic depth saves ~56 MiB/slot at D=1!)
        uint8_t* h_kv[NUM_DSA]{};
        uint8_t* h_idx[NUM_DSA]{};
        uint8_t** d_kv_ptrs[NUM_DSA]{};
        uint8_t** d_idx_ptrs[NUM_DSA]{};
        std::vector<uint8_t*> more_kv[NUM_DSA], more_idx[NUM_DSA];     // pages 1, 2, ... (page 0: h_kv / h_idx)
        __nv_bfloat16* d_gdp_conv = nullptr;
        float* d_gdp_state = nullptr;
        __nv_bfloat16* h_mtp_kv = nullptr;      // Node 1 only: 1 page (8,192 tok)
        uint8_t* h_mtp_idx = nullptr;           // Node 1 only: 1 page (8,192 tok)
        __nv_bfloat16** d_mtp_kv_ptrs = nullptr;
        uint8_t** d_mtp_idx_ptrs = nullptr;
        uint32_t* d_prompt_bits = nullptr;
        int32_t* d_hist_counts = nullptr;
    };
    ExtraSlotState extra[MAX_CONC_SLOTS - 1];   // extra[0]=Slot 1, extra[1]=Slot 2, extra[2]=Slot 3
    std::atomic<int> active_2way_slots{0};
    bool enable_2way_default = false;
    int max_concurrent_default = 1;
    bool cp2_sharded = false;
    bool interleave_long = false;
    int interleave_decode_steps = 8;
    bool dsa_batched = true;
    int max_prefill_chunk = MAX_CHUNK;
    bool gdp_batched = true;
    int macro_chunk = MACRO_MAX;        // 0 = off
    bool macro_pipe = true, sorted_topk = true, gpu_merge = true;
    int shared_chunk = 2048;            // prefill chunk while other requests are waiting or decoding
    GdpBatchedScratch gdp_bscratch;
    std::atomic<int> queued_jobs{0};
    int macro_cap() const {
        int m = macro_chunk; if (FILE* f = study_open("/dev/shm/nc422_macro", "r")) { int v; if (std::fscanf(f, "%d", &v) == 1) m = v; std::fclose(f); }      // study switch
        return (rdma_zc_ok && dsa_batched && m > MAX_CHUNK) ? std::min(m, MACRO_MAX) : 0;
    }
    int pick_chunk(int force_chunk, bool shared) const {
        const int mc = macro_cap();
        if (force_chunk > 0) return std::min(std::max(MAX_CHUNK, mc), force_chunk);
        if (shared) return mc ? std::min(mc, shared_chunk) : std::min(MAX_CHUNK, 512);
        return mc ? mc : std::min(MAX_CHUNK, max_prefill_chunk);
    }

    // Experimental CP=2 (Mode B) scratch buffers (allocated ONLY when cp2_sharded == true!)
    __nv_bfloat16* d_cp2_q_full = nullptr;      // [MAX_CHUNK, 32 * 256]
    float* d_cp2_head_oml = nullptr;            // [MAX_CHUNK, 32 * 258]
    int32_t* d_cp2_local_surv = nullptr;        // [MAX_CHUNK, DSA_TOPK]
    int32_t* d_nsel = nullptr;                  // [MAX_CHUNK]

    inline __nv_bfloat16* slot_gdp_conv(int sid) const { return (sid == 0) ? d_gdp_conv : extra[sid - 1].d_gdp_conv; }
    inline float* slot_gdp_state(int sid) const { return (sid == 0) ? d_gdp_state : extra[sid - 1].d_gdp_state; }
    inline uint8_t** slot_kv_ptrs(int sid, int dsa_idx) const { return (sid == 0) ? kv_cache.d_kv_ptrs[dsa_idx] : extra[sid - 1].d_kv_ptrs[dsa_idx]; }
    inline uint8_t** slot_idx_ptrs(int sid, int dsa_idx) const { return (sid == 0) ? kv_cache.d_idx_ptrs[dsa_idx] : extra[sid - 1].d_idx_ptrs[dsa_idx]; }

    inline uint32_t* slot_prompt_bits(int sid) const { return (sid == 0) ? d_prompt_bits : extra[sid - 1].d_prompt_bits; }
    inline int32_t* slot_hist_counts(int sid) const { return (sid == 0) ? d_hist_counts : extra[sid - 1].d_hist_counts; }

    // Prefix Cache metadata (Node 1 authoritative, mirrored via SPMD commands!)
    std::vector<int32_t> cached_tokens;
    bool cached_has_vision = false;
    bool cached_mtp_valid = false; int64_t dr_lo0 = 0, dr_hi0 = 0;      // positions of the prefix-cached request that are in the draft ring of slot 0
    struct PrefixCp { int pos = -1; int slot = -1; };
    std::vector<PrefixCp> prefix_cps;
    // R09: conversations kept after their answer. The next turn begins with the whole prompt of the turn before, so its pages stay in the slot and the
    // state after the prompt stays in one of the checkpoint buffers (used by the exclusive path otherwise). Given up when memory or the slot is needed.
    // cp: state after all of tok; cp2: state after the first pos2 of them (the prompt of the turn before), for a last message that was changed
    struct Kept { std::vector<int> tok; int cp = -1, cp2 = -1, pos2 = 0; double used = 0; int64_t dlo = 0, dhi = 0; bool dr = false, shared = false; int base = 0; std::vector<int> fr{}; bool disk = false; };      // base: tokens that a shared beginning holds as well; fr: frames on the SSD that hold its pages; disk: all of it is there
    double floor_at = 0; size_t floor_now = 2300ull << 20;
    size_t page_floor() {      // study switch nc422_floor (MiB): at least 2300, looked at once a second
        if (now_sec() - floor_at > 1.0) { floor_at = now_sec(); int v = 2300; if (FILE* f = study_open("/dev/shm/nc422_floor", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 2300; std::fclose(f); } floor_now = static_cast<size_t>(std::max(v, 2300)) << 20; }
        return floor_now;
    }
         // shared: a beginning that several prompts have in common; it is copied, not moved
    Kept kept[MAX_CONC_SLOTS]; uint32_t cp_busy = 0, cp_head = 0; __nv_bfloat16* d_keep_h = nullptr;      // cp_head: buffers with the final hidden state of the last token (d_keep_h)
    static constexpr int SHARE_LEAST = 2048;                       // reading this again costs 0.8 s more; one more pass costs 0.4 s
    static constexpr size_t KEEP_MIN = 2800ull << 20, KEEP_PAGE = 44ull << 20; static constexpr int KEEP_LEAST = 256;
    // R10 g4: how many tokens the state in each buffer has read. The one place that knows it: whatever gives a state a text (a kept conversation, an entry on the SSDs) takes the length from here, and a state whose length does not fit its text is not used.
    int cp_len[MAX_PREFIX_CPS] = {}; mutable uint32_t cp_bad = 0;
    bool cp_fits(int b, int pos) const { if (cp_len[b] == pos) return true; if (cp_bad++ < 20) { std::printf("[KEEP] the state in buffer %d has read %d tokens, not %d: it is not used\n", b, cp_len[b], pos); std::fflush(stdout); } return false; }
    void cp_store(int sid, int cp, int pos, int row = -1) { driver_keep_state(sid, cp, true, row); cp_len[cp] = pos; }
    int next_cp_slot = 0;

    // MTP activation buffers (Node 1 only)

    // Reusable GPU buffer for Native CUDA Pixtral Vision (Node 1, allocated on-demand & freed right after!)
    std::vector<uint16_t> cached_vision_embeds;

    cudaEvent_t ev_shortcut_ready = nullptr;
    cudaEvent_t ev_router_ready = nullptr;

    // Zero-copy CUDA-mapped RDMA buffers (GB10 coherent unified memory -> ZERO cudaMemcpy D2H/H2D on all 92 layers!)
    uint8_t* rdma_tx_base_dev = nullptr;
    uint8_t* rdma_rx_base_dev = nullptr;
    bool rdma_zc_ok = false;

    inline float* rdma_tx_slot_dev(uint32_t slot) const {
        return reinterpret_cast<float*>(rdma_tx_base_dev + static_cast<size_t>(slot % RdmaPeerLink::SLOTS) * rdma.buf_bytes);
    }
    inline float* rdma_tx_cur_dev() const { return rdma_tx_slot_dev(rdma.seq_id); }
    inline float* rdma_tx_last_dev() const { return rdma_tx_slot_dev(rdma.seq_id - 1u); }
    inline float* rdma_rx_last_dev() const {
        return reinterpret_cast<float*>(rdma_rx_base_dev + static_cast<size_t>((rdma.seq_id - 1u) % RdmaPeerLink::SLOTS) * rdma.buf_bytes);
    }

    // Host staging buffers (router ids/weights pinned via cudaHostAlloc for zero-bounce D2H!)
    std::vector<float> h_tx_buf;
    std::vector<float> h_rx_buf;
    int32_t* h_ids_pin = nullptr;
    float* h_weights_pin = nullptr;

    // Optional per-step profiling accumulators (seconds)
    struct ProfStats {
        double dense_attn_s = 0, moe_wait_s = 0, rdma_s = 0, lm_head_s = 0, mtp_s = 0;
        void reset() { dense_attn_s = moe_wait_s = rdma_s = lm_head_s = mtp_s = 0; }
    } prof;
    PrefillProf pf_prof;

    // matrices live in the 12-bit store, everything else (norms, small vectors, embedding) as stored in the compacted pool
    canon::C12Store c12;
    std::vector<canon::C12Mat> mats; std::vector<uint64_t> raw_off; std::vector<int32_t> pair_down;   // pair_down[up tid] = tid of the matching down matrix
    std::vector<uint8_t> held_up; int32_t held_tid = -1;
    inline const canon::C12Mat& mat(int32_t tid) const { if (!mats[tid].q) { std::fprintf(stderr, "FATAL: tensor %d is not a 12-bit matrix\n", tid); std::exit(39); } return mats[tid]; }
    inline const uint8_t* dense_raw(int32_t tid) const { if (raw_off[tid] == ~0ull) { std::fprintf(stderr, "FATAL: tensor %d is stored as a 12-bit matrix\n", tid); std::exit(39); } return d_dense_pool + raw_off[tid]; }
    inline const __nv_bfloat16* dense_bf16(int32_t tid) const { return reinterpret_cast<const __nv_bfloat16*>(dense_raw(tid)); }
    inline const float* dense_f32(int32_t tid) const { return reinterpret_cast<const float*>(dense_raw(tid)); }
    uint64_t plan_dense() {                      // returns the size of the compacted pool
        const size_t n = dense_info.size();
        mats.assign(n, canon::C12Mat{}); raw_off.assign(n, ~0ull); pair_down.assign(n, -1);
        std::vector<uint8_t> conv(n, 0); auto mark = [&](std::initializer_list<int32_t> l) { for (int32_t t : l) conv[t] = 1; };
        for (int i = 0; i < NUM_LAYERS; i++) {
            const int32_t* t = layers[i].tids;
            switch (static_cast<char>(layers[i].op)) {
                case 'M': mark({t[4], t[5], t[6], t[7], t[8], t[9], t[16]}); break;
                case '*': mark({t[4], t[5], t[6], t[9], t[10], t[11], t[14]}); break;
                case 'E': mark({t[6], t[8], t[10], t[11], t[12]}); pair_down[t[11]] = t[12]; break;
                default: mark({t[4], t[5]}); pair_down[t[4]] = t[5]; break;
            }
        }
        conv[global_ids[3]] = 1;
        uint64_t at = 0;
        for (size_t t = 0; t < n; t++) if (!conv[t]) { raw_off[t] = at; at += (dense_info[t].local_bytes + 255) & ~uint64_t(255); }
        return std::max<uint64_t>(at, 256);
    }
    // R09: main directions of the output layer's inputs, "NCHD0001", int32 64, int32 K, FP32 [64][K] (study/head/dump.py). Without the file the output layer stays in 12-bit tiles
    std::vector<float> head_dirs(int K) const {
        std::vector<float> d; const char* fn = std::getenv("NC422_HEAD_DIRS"); FILE* f = fn && *fn ? std::fopen(fn, "rb") : nullptr; if (!f) return d;
        char mg[8]; int32_t h[2]; if (std::fread(mg, 1, 8, f) != 8 || std::memcmp(mg, "NCHD0001", 8) || std::fread(h, 4, 2, f) != 2 || h[0] != 64 || h[1] != K) { std::fprintf(stderr, "bad file of directions\n"); std::exit(56); }
        d.resize(static_cast<size_t>(64) * K); if (std::fread(d.data(), 4, d.size(), f) != d.size()) { std::fprintf(stderr, "short file of directions\n"); std::exit(56); } std::fclose(f); return d;
    }
    void out_full(const __nv_bfloat16* x, int T) {                // all logits, exactly
        if (!canon::head_mat()) { canon::cgemm({{&mat(global_ids[3]), d_logits_batch, true}}, x, T); return; }
        for (int a = 0; a < T; a += 64) canon::head_full(d_logits_batch + static_cast<size_t>(a) * VOCAB_LOCAL, x + static_cast<size_t>(a) * D_MODEL, std::min(64, T - a));
    }
    // R09: greedy choice of T tokens in two passes (canon::head_first). false: two rows are too close (or too many are left), the complete product must decide
    uint64_t hg_n = 0, hg_tok = 0, hg_close = 0, hg_open = 0, hg_cmp = 0, hg_bad = 0; const bool hg_full = [] { const char* e = std::getenv("NC422_HEAD"); return e && std::string(e) == "full"; }(); int hg_on = hg_full ? 0 : 1, hg_use = 1; double hg_at = 0;      // NC422_HEAD=full: every choice from the complete output layer, never in two steps
    int head_mode() { if (now_sec() - hg_at > 1.0) { hg_at = now_sec(); int v = 1; if (FILE* f = study_open("/dev/shm/nc422_head", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 1; std::fclose(f); } hg_on = hg_full ? 0 : v; } return hg_on; }      // study switch: 0 off, 2 compare with the complete product
    bool head_greedy(const __nv_bfloat16* x, int T, std::vector<Top5Pack>& out) {
        struct R { int32_t id; float lo, hi, other; }; float need[MAX_MULTI_T]; canon::HeadWin w[MAX_MULTI_T];
        canon::head_first(x, T, d_logits_batch); check_cuda(cudaStreamSynchronize(mst::main_st), "head 1"); canon::head_limits(need);
        const int use = head_mode(); int32_t* tx = reinterpret_cast<int32_t*>(rdma.cur_tx()); tx[0] = use; std::memcpy(tx + 4, need, T * 4); rdma.exchange_inplace(16 + T * 4);
        const int32_t* rx = reinterpret_cast<const int32_t*>(rdma.last_rx()); hg_use = use && rx[0] ? std::max<int>(use, rx[0]) : 0; if (!hg_use) return false;
        const float* pn = reinterpret_cast<const float*>(rx + 4); for (int t = 0; t < T; t++) need[t] = std::max(need[t], pn[t]);
        const bool ok = canon::head_second(x, need, d_logits_batch); check_cuda(cudaStreamSynchronize(mst::main_st), "head 2");
        tx = reinterpret_cast<int32_t*>(rdma.cur_tx()); tx[0] = ok; R a[MAX_MULTI_T], b[MAX_MULTI_T]; std::memset(a, 0, sizeof a);
        if (ok) { canon::head_result(w); for (int t = 0; t < T; t++) { const float s = w[t].val > -INFINITY ? canon::head_slack(w[t].id, t) : 0.0f; a[t] = R{w[t].id + (node == 1 ? 0 : VOCAB_LOCAL), w[t].val - s, w[t].val + s, w[t].unsure}; } }
        std::memcpy(tx + 4, a, T * sizeof(R)); rdma.exchange_inplace(16 + T * sizeof(R)); rx = reinterpret_cast<const int32_t*>(rdma.last_rx()); std::memcpy(b, rx + 4, T * sizeof(R)); hg_n++;
        bool sure = ok && rx[0]; uint8_t open[MAX_MULTI_T] = {}; float lo[MAX_MULTI_T]; int n_open = 0; out.assign(T, Top5Pack{});
        for (int t = 0; t < T && sure; t++) {
            const R &p = a[t].lo > b[t].lo ? a[t] : b[t], &q = a[t].lo > b[t].lo ? b[t] : a[t]; open[t] = !(p.lo > std::max(q.hi, std::max(p.other, q.other))); n_open += open[t]; lo[t] = p.lo;      // the same decision on both nodes
            for (int j = 0; j < 5; j++) { out[t].ids[j] = 0; out[t].vals[j] = -INFINITY; } out[t].ids[0] = p.id; out[t].vals[0] = 0.5f * (p.lo + p.hi);
        }
        hg_tok += T; hg_close += n_open;
        if (sure && n_open) {                                      // several rows closer together than the rounding of plain sums: their values in the complete product, bit for bit
            const bool ok3 = canon::head_third(x, open, lo, w); for (int t = 0; t < T; t++) w[t].id += node == 1 ? 0 : VOCAB_LOCAL;
            tx = reinterpret_cast<int32_t*>(rdma.cur_tx()); tx[0] = ok3; std::memcpy(tx + 4, w, T * sizeof(w[0])); rdma.exchange_inplace(16 + T * sizeof(w[0])); rx = reinterpret_cast<const int32_t*>(rdma.last_rx()); canon::HeadWin v[MAX_MULTI_T]; std::memcpy(v, rx + 4, T * sizeof(v[0])); sure = ok3 && rx[0];
            for (int t = 0; t < T && sure; t++) if (open[t]) { const canon::HeadWin& c = w[t].val > v[t].val || (w[t].val == v[t].val && w[t].id < v[t].id) ? w[t] : v[t]; sure = c.val > -INFINITY; out[t].ids[0] = c.id; out[t].vals[0] = c.val; }
        }
        hg_open += !sure; if (hg_n % 2000 == 0) { std::printf("[HEAD] %llu greedy passes in two steps, %llu needed the complete product, %llu of %llu tokens close | %llu choices compared, %llu wrong\n", (unsigned long long)hg_n, (unsigned long long)hg_open, (unsigned long long)hg_close, (unsigned long long)hg_tok, (unsigned long long)hg_cmp, (unsigned long long)hg_bad); std::fflush(stdout); }
        return sure;
    }
    void store_dense(uint32_t tid, const uint8_t* p, uint64_t n) {      // p: this node's shard, already hash-verified
        const DenseEntryV4& de = dense_info[tid];
        if (n != de.local_bytes) { std::fprintf(stderr, "dense shard size mismatch\n"); std::exit(39); }
        if (raw_off[tid] != ~0ull) { check_cuda(cudaMemcpy(d_dense_pool + raw_off[tid], p, n, cudaMemcpyHostToDevice), "h2d dense"); return; }
        const int M = static_cast<int>(de.shard_mode == SHARD_ROW ? de.rows / 2 : de.rows), K = static_cast<int>(de.shard_mode == SHARD_COL ? de.cols / 2 : de.cols);
        if (static_cast<uint64_t>(M) * K * 2 != n || K % 256) { std::fprintf(stderr, "unexpected matrix shape\n"); std::exit(39); }
        if (pair_down[tid] >= 0) { if (held_tid >= 0) std::exit(39); held_up.assign(p, p + n); held_tid = static_cast<int32_t>(tid); return; }
        if (held_tid >= 0) {
            if (pair_down[held_tid] != static_cast<int32_t>(tid)) { std::fprintf(stderr, "FFN pair order\n"); std::exit(39); }
            const int KU = static_cast<int>(dense_info[held_tid].cols);
            c12.add_pair(reinterpret_cast<const uint16_t*>(held_up.data()), K, KU, reinterpret_cast<const uint16_t*>(p), M, mats[held_tid], mats[tid]);
            held_tid = -1; std::vector<uint8_t>().swap(held_up); return;
        }
        if (tid == global_ids[3]) if (const std::vector<float> dirs = head_dirs(K); !dirs.empty() && canon::head_load(reinterpret_cast<const uint16_t*>(p), M, K, dirs.data(), MAX_MULTI_T)) { mats[tid] = *canon::head_mat(); std::printf("[Node %d] output layer stored in bit planes\n", node); return; }
        c12.allow11 = tid != global_ids[3];                       // single rows of the output layer are read by dh_exact_kernel
        mats[tid] = c12.add(reinterpret_cast<const uint16_t*>(p), M, K, false); c12.allow11 = true;
    }
    canon::C12Mat mtp_mat[24]; uint64_t mtp_off[24]{};
    inline const uint8_t* mtp_raw(int idx) const { if (mtp_mat[idx].q) { std::fprintf(stderr, "FATAL: draft tensor %d is a 12-bit matrix\n", idx); std::exit(39); } return d_mtp_dense_pool + mtp_off[idx]; }
    inline const __nv_bfloat16* mtp_bf16(int idx) const { return reinterpret_cast<const __nv_bfloat16*>(mtp_raw(idx)); }
    inline const float* mtp_f32(int idx) const { return reinterpret_cast<const float*>(mtp_raw(idx)); }
    void load_plan(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::perror("open plan"); std::exit(32); }
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, "NC422V04", 8) != 0 || hdr.node != static_cast<uint32_t>(node)) {
            std::fprintf(stderr, "Bad V4 plan header\n"); std::exit(33);
        }
        const uint64_t expected_size = sizeof(hdr) + sizeof(mtp_ids) + sizeof(global_ids)
            + sizeof(layers) + sizeof(vis_ids) + sizeof(DenseEntryV4) * hdr.n_dense_tensors
            + sizeof(MtpEntryV4) * hdr.n_mtp_tensors + sizeof(BlockRec) * hdr.n_blocks
            + sizeof(G012Check) * hdr.n_g012_checks + sizeof(G34Check) * hdr.n_g34_checks;
        f.seekg(0, std::ios::end);
        if (!f || f.tellg() != static_cast<std::streamoff>(expected_size)) {
            std::fprintf(stderr, "Plan size does not match header\n"); std::exit(33);
        }
        {      // the tables say which tensor is what: they must be the ones all tests were made with
            std::vector<uint8_t> all(static_cast<size_t>(expected_size)); f.seekg(0); f.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size())); uint8_t h[32]; sha256_bytes(all.data(), all.size(), h); std::string x; char c[3]; for (uint8_t b : h) { std::snprintf(c, sizeof c, "%02x", b); x += c; }
            if (!f || (x != (node == 1 ? "434d08d3f296642180f5fc6f11cbb3e52cd46ad97a9e766ebcf595042b80287a" : "0e9ccd6db46e5c1aca58fd16dc7d0bb82c9af4cdb140edc5c283f5aab33048ae") && !std::getenv("NC422_ANY_PLAN"))) { std::fprintf(stderr, "The plan file %s is not the known one (SHA-256 %s)\n", path.c_str(), x.c_str()); std::exit(33); }
        }
        f.seekg(sizeof(hdr));
        dense_info.resize(hdr.n_dense_tensors);
        f.read(reinterpret_cast<char*>(dense_info.data()), hdr.n_dense_tensors * sizeof(DenseEntryV4));
        mtp_info.resize(hdr.n_mtp_tensors);
        f.read(reinterpret_cast<char*>(mtp_info.data()), hdr.n_mtp_tensors * sizeof(MtpEntryV4));
        f.read(reinterpret_cast<char*>(mtp_ids), sizeof(mtp_ids));
        blocks.resize(hdr.n_blocks);
        f.read(reinterpret_cast<char*>(blocks.data()), hdr.n_blocks * sizeof(BlockRec));
        g012_checks.resize(hdr.n_g012_checks);
        if (hdr.n_g012_checks) f.read(reinterpret_cast<char*>(g012_checks.data()), hdr.n_g012_checks * sizeof(G012Check));
        g34_checks.resize(hdr.n_g34_checks);
        if (hdr.n_g34_checks) f.read(reinterpret_cast<char*>(g34_checks.data()), hdr.n_g34_checks * sizeof(G34Check));
        f.read(reinterpret_cast<char*>(global_ids), sizeof(global_ids));
        f.read(reinterpret_cast<char*>(layers), sizeof(layers));
        f.read(reinterpret_cast<char*>(vis_ids), sizeof(vis_ids));
        if (!f) { std::fprintf(stderr, "Incomplete plan read\n"); std::exit(33); }
        std::printf("[Node %d] V4 Plan loaded: local_dense=%.3f GB, mtp_dense=%.3f GB, blocks=%u\n",
                    node, hdr.local_dense_pool_bytes / 1e9, hdr.mtp_dense_pool_bytes / 1e9, hdr.n_blocks);
        std::fflush(stdout);
    }

    // ---------- Fast RoCE v2 RDMA Startup: Load, Rebalance (Text + MTP 50/50), SHA-256 Verify, Seal & Close FD ----------
    void load_and_verify(const std::string& shard_path) {
        double t0 = now_sec();
        int fd = ::open(shard_path.c_str(), O_RDONLY);
        if (fd < 0) { std::perror("open shard"); std::exit(34); }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != hdr.shard_size) {
            std::fprintf(stderr, "Shard size mismatch!\n"); std::exit(35);
        }

        const uint64_t raw_pool = plan_dense();
        check_cuda(cudaMalloc(&d_dense_pool, raw_pool), "d_dense_pool");
        if (node == 1) check_cuda(cudaMalloc(&d_mtp_dense_pool, hdr.mtp_dense_pool_bytes), "d_mtp_dense_pool");

        std::unordered_map<uint32_t, size_t> bi_to_g34;
        for (size_t i = 0; i < g34_checks.size(); i++) bi_to_g34[g34_checks[i].bi] = i;

        uint32_t keys_ok = 0;
        uint64_t bulk = 0; auto add_bulk = [&bulk](const uint8_t* p, uint64_t n) { uint64_t t = 0; std::memcpy(&t, p + (n - n % 8), n % 8); for (uint64_t i = n / 64 * 64; i + 8 <= n; i += 8) { uint64_t w; std::memcpy(&w, p + i, 8); t = (t ^ w) * 0x9FB21C651E98DF25ull; t ^= t >> 29; } bulk = (bulk ^ pk_hash(p, n) ^ t) * 0xD6E8FEB86659FD93ull; bulk ^= bulk >> 32; };      // of all that node 2 gets here: node 1 has compared it with the known SHA-256, node 2 must have received the same

        // --- Step A: TP=2 Text Dense (1356 tensors) via ConnectX-7 RoCE v2 RDMA (~13 GB/s!) ---
        {
            double td0 = now_sec();
            if (node == 1) {
                std::vector<std::vector<uint32_t>> dense_blocks(hdr.n_dense_tensors);
                for (uint32_t bi = 0; bi < hdr.n_blocks; bi++) if (blocks[bi].g == 0) dense_blocks[blocks[bi].k].push_back(bi);
                std::unordered_map<uint32_t, const G012Check*> g0_map;
                for (const auto& ck : g012_checks) if (ck.group == 0) g0_map[ck.k] = &ck;

                std::vector<uint8_t> full_tensor, h0_buf, h1_buf;
                for (uint32_t tid = 0; tid < hdr.n_dense_tensors; tid++) {
                    const DenseEntryV4& de = dense_info[tid];
                    const auto& bvec = dense_blocks[tid];
                    uint64_t total_n = static_cast<uint64_t>(de.rows) * de.cols * de.bpe;
                    bool stream_direct = (de.shard_mode == SHARD_N1_ONLY);
                    if (!stream_direct) full_tensor.resize(total_n);

                    SHA256_CTX tctx;
                    SHA256_Init(&tctx);
                    uint64_t expected_t = 0;
                    const size_t n_b = bvec.size();
                    std::vector<std::vector<uint8_t>> comp_sc(16), raw_sc(16);
                    for (size_t base = 0; base < n_b; base += 16) {
                        size_t cnt = std::min<size_t>(16, n_b - base);
                        for (size_t j = 0; j < cnt; j++) {
                            const BlockRec& b = blocks[bvec[base + j]];
                            comp_sc[j].resize(b.comp_z);
                            pread_all(fd, comp_sc[j].data(), b.comp_z, b.file_pos);
                        }
                        #pragma omp parallel for schedule(static)
                        for (size_t j = 0; j < cnt; j++) {
                            const BlockRec& b = blocks[bvec[base + j]];
                            uint8_t eh[32], rh[32];
                            sha256_bytes(comp_sc[j].data(), b.comp_z, eh);
                            if (!sha256_eq(eh, b.enc_sha)) { std::fprintf(stderr, "FATAL: Dense enc sha tid=%u\n", tid); _exit(36); }
                            if (b.kind == 0) {
                                if (b.raw_n != b.comp_z || !sha256_eq(eh, b.raw_sha)) _exit(36);
                            } else {
                                raw_sc[j].resize(b.raw_n);
                                int rc = decode_planes(comp_sc[j].data(), static_cast<uint32_t>(b.comp_z),
                                                       raw_sc[j].data(), static_cast<uint32_t>(b.raw_n / 2), 1);
                                sha256_bytes(raw_sc[j].data(), b.raw_n, rh);
                                if (rc != 0 || !sha256_eq(rh, b.raw_sha)) _exit(36);
                            }
                        }
                        for (size_t j = 0; j < cnt; j++) {
                            const BlockRec& b = blocks[bvec[base + j]];
                            if (b.t != expected_t) _exit(36);
                            const uint8_t* rp = (b.kind == 0) ? comp_sc[j].data() : raw_sc[j].data();
                            SHA256_Update(&tctx, rp, b.raw_n);
                            if (stream_direct) {
                                check_cuda(cudaMemcpy(d_dense_pool + raw_off[tid] + b.t, rp, b.raw_n, cudaMemcpyHostToDevice), "h2d emb");
                            } else {
                                std::memcpy(full_tensor.data() + b.t, rp, b.raw_n);
                            }
                            expected_t += b.raw_n;
                        }
                    }
                    uint8_t th[32];
                    SHA256_Final(th, &tctx);
                    const G012Check* ck = g0_map[tid];
                    if (!ck || expected_t != ck->expected_n || !sha256_eq(th, ck->key_sha)) std::exit(37);
                    keys_ok++;

                    if (!stream_direct) {
                        if (de.shard_mode == SHARD_REP) {
                            add_bulk(full_tensor.data(), total_n); rdma.send_bulk(full_tensor.data(), total_n);
                            store_dense(tid, full_tensor.data(), total_n);
                        } else if (de.shard_mode == SHARD_ROW) {
                            uint64_t half_b = total_n / 2;
                            add_bulk(full_tensor.data() + half_b, half_b); rdma.send_bulk(full_tensor.data() + half_b, half_b);
                            store_dense(tid, full_tensor.data(), half_b);
                        } else if (de.shard_mode == SHARD_COL) {
                            uint64_t row_b = static_cast<uint64_t>(de.cols) * de.bpe;
                            uint64_t hrow_b = row_b / 2;
                            h0_buf.resize(static_cast<size_t>(de.rows) * hrow_b);
                            h1_buf.resize(static_cast<size_t>(de.rows) * hrow_b);
                            for (uint32_t r = 0; r < de.rows; r++) {
                                std::memcpy(h0_buf.data() + r * hrow_b, full_tensor.data() + r * row_b, hrow_b);
                                std::memcpy(h1_buf.data() + r * hrow_b, full_tensor.data() + r * row_b + hrow_b, hrow_b);
                            }
                            add_bulk(h1_buf.data(), h1_buf.size()); rdma.send_bulk(h1_buf.data(), h1_buf.size());
                            store_dense(tid, h0_buf.data(), h0_buf.size());
                        }
                    }
                }
                posix_fadvise(fd, 0, 26000000000LL, POSIX_FADV_DONTNEED);
                std::printf("[Node 1] TP=2 Text Dense verified (1356 keys) & RDMA-distributed in %.2f s\n", now_sec() - td0);
                std::fflush(stdout);
            } else {
                std::vector<uint8_t> rbuf(64 << 20);
                for (uint32_t tid = 0; tid < hdr.n_dense_tensors; tid++) {
                    const DenseEntryV4& de = dense_info[tid];
                    if (de.local_bytes == 0) continue;
                    if (rbuf.size() < de.local_bytes) rbuf.resize(de.local_bytes);
                    rdma.recv_bulk(rbuf.data(), de.local_bytes); if (tid == 5 && std::getenv("NC422_BULK_TEST")) rbuf[100] ^= 1; add_bulk(rbuf.data(), de.local_bytes);
                    store_dense(tid, rbuf.data(), de.local_bytes);
                }
                std::printf("[Node 2] RDMA-received %.3f GB TP=2 Text Dense into cudaMalloc in %.2f s\n",
                            hdr.local_dense_pool_bytes / 1e9, now_sec() - td0);
                std::fflush(stdout);
            }
        }

        if (held_tid >= 0) std::exit(39);
        if (node == 1) RdmaPeerLink::tcp_send_all(peer_fd, &bulk, 8);
        else { uint64_t want = 0; RdmaPeerLink::tcp_recv_all(peer_fd, &want, 8); if (want != bulk) { std::fprintf(stderr, "FATAL: the weights that came from node 1 are not the ones it sent\n"); std::exit(36); } std::printf("[Node 2] the weights from node 1 are the ones it verified (sum %016llx)\n", (unsigned long long)bulk); }
        std::printf("[Node %d] 12-bit weights: %d matrices, every bit restored and compared; %.3f GB -> %.3f GB (%.4f), %.1f outliers per million, other dense %.3f GB\n",
                    node, c12.n_mat, c12.bytes16 / 1e9, c12.bytes12 / 1e9, static_cast<double>(c12.bytes12) / c12.bytes16, c12.n_out * 2e6 / c12.bytes16, raw_pool / 1e9);
        std::fflush(stdout);
        // --- Step B: Node 1 loads & SHA-256 verifies Group 2 MTP Dense (0.532 GB) ---
        if (node == 1) {
            std::vector<std::vector<uint32_t>> mtp_blocks(hdr.n_mtp_tensors);
            for (uint32_t bi = 0; bi < hdr.n_blocks; bi++) if (blocks[bi].g == 2) mtp_blocks[blocks[bi].k].push_back(bi);
            std::unordered_map<uint32_t, const G012Check*> g2_map;
            for (const auto& ck : g012_checks) if (ck.group == 2) g2_map[ck.k] = &ck;
            std::vector<uint8_t> buf(12 << 20);
            for (uint32_t tid = 0; tid < hdr.n_mtp_tensors; tid++) {
                SHA256_CTX tctx; SHA256_Init(&tctx);
                uint64_t exp_t = 0;
                for (uint32_t bi : mtp_blocks[tid]) {
                    const BlockRec& b = blocks[bi];
                    pread_all(fd, buf.data(), b.comp_z, b.file_pos);
                    uint8_t h[32]; sha256_bytes(buf.data(), b.comp_z, h);
                    if (!sha256_eq(h, b.enc_sha) || b.kind != 0 || b.raw_n != b.comp_z || !sha256_eq(h, b.raw_sha) || b.t != exp_t) std::exit(38);
                    SHA256_Update(&tctx, buf.data(), b.raw_n);
                    check_cuda(cudaMemcpy(d_mtp_dense_pool + mtp_info[tid].offset + b.t, buf.data(), b.raw_n, cudaMemcpyHostToDevice), "h2d mtp");
                    exp_t += b.raw_n;
                }
                uint8_t th[32]; SHA256_Final(th, &tctx);
                const G012Check* ck = g2_map[tid];
                if (!ck || exp_t != ck->expected_n || !sha256_eq(th, ck->key_sha)) std::exit(39);
                keys_ok++;
            }
            dr_load(&g2_map);
        } else dr_load(nullptr);

        // --- Step C: 50/50 Balanced RDMA Bidirectional Swap (Text Experts EID_SPLIT=246 + MTP Experts 256/256!) ---
        std::vector<MoveMeta> send_metas, recv_metas;
        std::vector<uint32_t> send_bis;
        std::vector<bool> is_sent(hdr.n_blocks, false);
        uint64_t send_bytes = 0, recv_bytes = 0;

        for (uint32_t bi = 0; bi < hdr.n_blocks; bi++) {
            const BlockRec& b = blocks[bi];
            bool move_out = false;
            if (b.g == 4 && text_expert_owner(b.k) != node) move_out = true;
            if (b.g == 3 && mtp_expert_owner(b.k) != node) move_out = true;
            if (move_out) {
                MoveMeta mm{};
                mm.g = b.g; mm.kind = b.kind; mm.k = b.k; mm.comp_z = b.comp_z;
                std::memcpy(mm.desc, b.desc, 16);
                std::memcpy(mm.raw_sha, b.raw_sha, 32);
                std::memcpy(mm.enc_sha, b.enc_sha, 32);
                std::memcpy(mm.sub_shas, g34_checks[bi_to_g34[bi]].shas, 128);
                send_metas.push_back(mm);
                send_bis.push_back(bi);
                send_bytes += b.comp_z;
                is_sent[bi] = true;
            }
        }
        uint32_t n_send = static_cast<uint32_t>(send_metas.size()), n_recv = 0;
        if (node == 1) {
            RdmaPeerLink::tcp_send_all(peer_fd, &n_send, 4); RdmaPeerLink::tcp_send_all(peer_fd, &send_bytes, 8);
            if (n_send) RdmaPeerLink::tcp_send_all(peer_fd, send_metas.data(), n_send * sizeof(MoveMeta));
            RdmaPeerLink::tcp_recv_all(peer_fd, &n_recv, 4); RdmaPeerLink::tcp_recv_all(peer_fd, &recv_bytes, 8);
            recv_metas.resize(n_recv);
            if (n_recv) RdmaPeerLink::tcp_recv_all(peer_fd, recv_metas.data(), n_recv * sizeof(MoveMeta));
        } else {
            RdmaPeerLink::tcp_recv_all(peer_fd, &n_recv, 4); RdmaPeerLink::tcp_recv_all(peer_fd, &recv_bytes, 8);
            recv_metas.resize(n_recv);
            if (n_recv) RdmaPeerLink::tcp_recv_all(peer_fd, recv_metas.data(), n_recv * sizeof(MoveMeta));
            RdmaPeerLink::tcp_send_all(peer_fd, &n_send, 4); RdmaPeerLink::tcp_send_all(peer_fd, &send_bytes, 8);
            if (n_send) RdmaPeerLink::tcp_send_all(peer_fd, send_metas.data(), n_send * sizeof(MoveMeta));
        }
        std::printf("[Node %d] Balanced RDMA rebalance (Text EID<%d + MTP 256/256): send %u (%.2f GB) <-> recv %u (%.2f GB)\n",
                    node, EID_SPLIT, n_send, send_bytes / 1e9, n_recv, recv_bytes / 1e9);
        std::fflush(stdout);

        struct CompPlacement {
            uint32_t g, kind, k;
            uint64_t t, raw_n, pool_off, comp_z, file_pos;
            int32_t desc[4];
            uint8_t raw_sha[32], enc_sha[32], sub_shas[4][32];
            bool has_sub_shas, from_peer;
        };

        std::vector<CompPlacement> comp_items;
        uint64_t comp_cursor = 0;
        for (uint32_t bi = 0; bi < hdr.n_blocks; bi++) {
            const BlockRec& b = blocks[bi];
            if (b.g == 0 || b.g == 2 || is_sent[bi]) continue;
            CompPlacement cp{};
            cp.g = b.g; cp.kind = b.kind; cp.k = b.k; cp.t = b.t; cp.raw_n = b.raw_n;
            cp.pool_off = comp_cursor; cp.comp_z = b.comp_z; cp.file_pos = b.file_pos;
            std::memcpy(cp.desc, b.desc, 16);
            std::memcpy(cp.raw_sha, b.raw_sha, 32);
            std::memcpy(cp.enc_sha, b.enc_sha, 32);
            auto it = bi_to_g34.find(bi);
            if (it != bi_to_g34.end()) {
                cp.has_sub_shas = true;
                std::memcpy(cp.sub_shas, g34_checks[it->second].shas, 128);
            }
            cp.from_peer = false;
            comp_items.push_back(cp);
            comp_cursor += b.comp_z;
        }
        for (const MoveMeta& mm : recv_metas) {
            CompPlacement cp{};
            cp.g = mm.g; cp.kind = mm.kind; cp.k = mm.k; cp.t = 0; cp.raw_n = ITEM_BYTES;
            cp.pool_off = comp_cursor; cp.comp_z = mm.comp_z; cp.file_pos = 0;
            std::memcpy(cp.desc, mm.desc, 16);
            std::memcpy(cp.raw_sha, mm.raw_sha, 32);
            std::memcpy(cp.enc_sha, mm.enc_sha, 32);
            cp.has_sub_shas = true;
            std::memcpy(cp.sub_shas, mm.sub_shas, 128);
            cp.from_peer = true;
            comp_items.push_back(cp);
            comp_cursor += mm.comp_z;
        }

        comp_pool_size = (comp_cursor + 4095ull) & ~4095ull;
        comp_pool = reinterpret_cast<uint8_t*>(
            mmap(nullptr, comp_pool_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (comp_pool == MAP_FAILED) { std::perror("mmap comp_pool"); std::exit(38); }
        madvise(comp_pool, comp_pool_size, MADV_HUGEPAGE);

        // Read local kept blocks FIRST (fast sequential NVMe read, 4-thread pread!)
        double t_io = now_sec();
        {
            std::vector<size_t> local_idx;
            for (size_t i = 0; i < comp_items.size(); i++) if (!comp_items[i].from_peer) local_idx.push_back(i);
            #pragma omp parallel for num_threads(4) schedule(dynamic, 16)
            for (size_t ii = 0; ii < local_idx.size(); ii++) {
                const auto& cp = comp_items[local_idx[ii]];
                pread_all(fd, comp_pool + cp.pool_off, cp.comp_z, cp.file_pos);
            }
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        // Full-duplex RoCE v2 RDMA bidirectional swap of send_bis <-> recv_metas (~26 GB/s over wire!)
        {
            const size_t CHUNK = rdma.buf_bytes;
            std::vector<uint8_t> s_stage(CHUNK), r_stage(CHUNK);
            size_t si = 0, s_off = 0;
            size_t ri = 0, r_off = 0;
            size_t recv_base = comp_items.size() - n_recv;

            uint64_t total_steps_mine = (send_bytes + CHUNK - 1) / CHUNK;
            uint64_t total_steps_peer = (recv_bytes + CHUNK - 1) / CHUNK;
            uint64_t steps = std::max(total_steps_mine, total_steps_peer);

            for (uint64_t st_i = 0; st_i < steps; st_i++) {
                size_t tx_n = 0;
                while (si < send_bis.size() && tx_n < CHUNK) {
                    const BlockRec& b = blocks[send_bis[si]];
                    size_t avail = static_cast<size_t>(b.comp_z - s_off);
                    size_t take = std::min(CHUNK - tx_n, avail);
                    pread_all(fd, s_stage.data() + tx_n, take, b.file_pos + s_off);
                    tx_n += take; s_off += take;
                    if (s_off == b.comp_z) { si++; s_off = 0; }
                }
                if ((st_i & 255u) == 255u) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                size_t rx_rem = 0;
                for (size_t k = ri; k < n_recv && rx_rem < CHUNK; k++) {
                    rx_rem += static_cast<size_t>(comp_items[recv_base + k].comp_z - (k == ri ? r_off : 0));
                }
                size_t rx_n = std::min(CHUNK, rx_rem);

                rdma.exchange_asymmetric_chunk(s_stage.data(), tx_n, r_stage.data(), rx_n);

                size_t r_pos = 0;
                while (ri < n_recv && r_pos < rx_n) {
                    auto& cp = comp_items[recv_base + ri];
                    size_t need = static_cast<size_t>(cp.comp_z - r_off);
                    size_t take = std::min(rx_n - r_pos, need);
                    std::memcpy(comp_pool + cp.pool_off + r_off, r_stage.data() + r_pos, take);
                    r_pos += take; r_off += take;
                    if (r_off == cp.comp_z) { ri++; r_off = 0; }
                }
            }
        }
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        std::printf("[Node %d] RDMA-loaded & swapped %.3f GB comp_pool in %.2f s; shard FD CLOSED!\n",
                    node, comp_pool_size / 1e9, now_sec() - t_io);
        std::fflush(stdout);

        // --- Step D: Full 16-Thread OpenMP SHA-256 Verification + Index Building ---
        double tv0 = now_sec();
        experts.resize(NUM_MOE * 512);
        mtp_experts.resize(512);
        vis_by_tensor.resize(276);
        std::vector<uint8_t> mtp_scales_host(static_cast<size_t>(256) * 2 * S_BYTES);

        std::atomic<uint32_t> g34_ok{0}, exp_ok{0}, mtp_local_cnt{0};
        std::atomic<int> fail_flag{0};

        auto tile_of = [&](size_t k, const uint8_t* meta) { auto& tl = exp_runner.nat_tile[k]; tl.back() = static_cast<uint8_t>(canon::can_tiles(reinterpret_cast<const uint32_t*>(meta), tl.data())); };
        // V7.6: every verified text expert is re-laid out (losslessly) into nat_pool and its compressed pages are released.
        const bool native = exp_runner.native; if (const char* s = std::getenv("NC422_TAU")) nat_tau = static_cast<float>(std::atof(s));
        if (native) { std::printf("[Node %d] R10 scale rule: W1 rows of unused neurons with a norm above %g are computed (negative: all)\n", node, nat_tau); std::fflush(stdout); }
        std::vector<NatRef> nref(native ? (NUM_MOE + 1) * 512 : 0);        // last 512: draft layer 
        Saver& sv = exp_runner.saver; std::vector<NatLayout> full_L(nref.size());
        if (const char* e = std::getenv("NC422_SAVE"); e && std::atoi(e) == 1 && native) { const char *d = std::getenv("NC422_PARK_DIR"), *h = std::getenv("HOME"); if (!sv.open(node, d && *d ? d : h ? h : ".", (NUM_MOE + 1) * 512)) std::exit(38); }
        if (native) {
            #pragma omp parallel for schedule(dynamic, 4)
            for (size_t i = 0; i < comp_items.size(); i++) if (comp_items[i].g == 3) {
                uint32_t mask[224]; std::vector<uint8_t> rb(ITEM_BYTES);
                if (decode_bank(comp_pool + comp_items[i].pool_off, comp_items[i].comp_z, rb.data())) { std::fprintf(stderr, "FATAL: draft expert\n"); std::exit(39); }
                nref[NUM_MOE * 512 + comp_items[i].k].L = nat_layout(nat_count_alive(rb.data() + PAIR_BYTES, mask), nat_exc1(rb.data() + W_BYTES), nat_exc2(rb.data() + PAIR_BYTES + W_BYTES));
            } else if (comp_items[i].g == 4) {
                const uint8_t* p = comp_pool + comp_items[i].pool_off; int32_t z[4]; std::memcpy(z, p, 16); std::vector<uint8_t> sb(S_BYTES);
                if (z[0] <= 0 || z[2] <= 0 || z[3] <= 0) { std::fprintf(stderr, "FATAL: unexpected raw segment in text expert\n"); std::exit(39); }
                const uint8_t* q = p + 128 + z[0]; if (z[1] < 0) std::memcpy(sb.data(), q, S_BYTES); else nat_decode_scales(q, sb.data());
                const uint32_t x1 = nat_exc1(sb.data()); q += std::abs(z[1]);
                uint32_t dead[224], n_dead = 0; std::memcpy(dead, q + 6144, 896); for (uint32_t m : dead) n_dead += __builtin_popcount(m);
                nat_decode_scales(q + z[2], sb.data());
                nref[comp_items[i].k].L = nat_layout(7168u - n_dead, x1, nat_exc2(sb.data()));
            }
            if (sv.on) {                                      // rows to keep per expert: from the list of an earlier start, or counted now
                #pragma omp parallel for schedule(dynamic, 4)
                for (size_t i = 0; i < comp_items.size(); i++) if (comp_items[i].g == 3 || comp_items[i].g == 4) {
                    const auto& cp = comp_items[i]; const int k = cp.g == 3 ? NUM_MOE * 512 + cp.k : cp.k; Saver::Plan& P = sv.plan[k];
                    if (!P.rows) {
                        std::vector<uint8_t> rb(ITEM_BYTES); const int rc = cp.g == 3 ? decode_bank(comp_pool + cp.pool_off, cp.comp_z, rb.data()) : decode_text4(comp_pool + cp.pool_off, cp.comp_z, rb.data()); if (rc) { std::fprintf(stderr, "FATAL: expert\n"); std::exit(39); }
                        uint32_t mask[224], m1[448]; nat_count_alive(rb.data() + PAIR_BYTES, mask); nat_rows(rb.data(), mask, m1); P.exc1 = nat_exc1_rows(rb.data() + W_BYTES, m1); P.rows = m1[446 + 1] + __builtin_popcount(m1[446]);
                        #pragma omp atomic write
                        sv.plan_new = true;
                    }
                }
                uint32_t id = 0; for (const auto& cp : comp_items) if (cp.g == 3 || cp.g == 4) { const int k = cp.g == 3 ? NUM_MOE * 512 + cp.k : cp.k; NatLayout& L = nref[k].L; full_L[k] = L; }
                for (const auto& cp : comp_items) if (cp.g == 3 || cp.g == 4) { const int k = cp.g == 3 ? NUM_MOE * 512 + cp.k : cp.k; NatLayout& L = nref[k].L; L = nat_layout_save(L.n_alive, sv.plan[k].rows, sv.plan[k].exc1, L.exc2); L.gid = id++; }
                sv.places(id);
            }
            for (const auto& cp : comp_items) {
                if (cp.g == 3) { NatRef& r = nref[NUM_MOE * 512 + cp.k]; r.off = nat_pool.place(r.L.total); continue; }
                if (cp.g != 4) continue;
                nref[cp.k].off = nat_pool.place(nref[cp.k].L.total);
            }
            nat_pool.c.assign(nat_pool.sz.size(), nullptr); exp_runner.nat_tile.assign((NUM_MOE + 1) * 512, {});
        }

        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf(ITEM_BYTES), nbv, nbb, whole; void *gone = nullptr, *old = nullptr; if (sv.on && (posix_memalign(&gone, 4096, SV_STRIDE) || posix_memalign(&old, 4096, SV_STRIDE))) fail_flag.store(10);
            // whole layout first, checked against the raw expert; then the one without the rows that go to the SSD, checked against raw expert, whole layout and those rows
            auto to_save = [&](int k, const uint32_t* mask, const NatLayout& L, std::vector<uint8_t>& nb) {
                const NatLayout& F = full_L[k]; whole.resize(F.total); nat_build(raw_buf.data(), mask, F, whole.data()); if (!nat_verify(raw_buf.data(), F, whole.data())) return false; const uint32_t* m1 = reinterpret_cast<const uint32_t*>(whole.data() + F.meta1_off);
                if (m1[447] + __builtin_popcount(m1[446]) != L.n_rows || nat_exc1_rows(raw_buf.data() + W_BYTES, m1) * 48u + L.p1 > L.s2_off - L.s1_off) return false;
                nb.resize(L.total); nat_build_save(raw_buf.data(), F, whole.data(), L, nb.data()); const size_t n = sv.take(L.gid, k, raw_buf.data(), m1, static_cast<uint8_t*>(gone), static_cast<uint8_t*>(old)); return nat_verify_save(raw_buf.data(), F, whole.data(), L, nb.data(), static_cast<uint8_t*>(gone), n);
            };
            #pragma omp for schedule(dynamic, 1)
            for (size_t cg = 0; cg < (comp_items.size() + 7) / 8; cg++) {
            size_t rel_lo = 0, rel_hi = 0;                  // contiguous run of converted experts to release
            auto release = [&]() {
                const size_t a = (rel_lo + 4095) & ~size_t(4095), b = rel_hi & ~size_t(4095);
                if (b > a) nat_pool.release(comp_pool + a, b - a);
                rel_lo = rel_hi = 0;
            };
            for (size_t ci = cg * 8; ci < std::min(comp_items.size(), cg * 8 + 8); ci++) {
                if (fail_flag.load(std::memory_order_relaxed)) continue;
                const auto& cp = comp_items[ci];
                const uint8_t* ptr = comp_pool + cp.pool_off;
                uint8_t eh[32], rh[32];
                sha256_bytes(ptr, cp.comp_z, eh);
                if (!sha256_eq(eh, cp.enc_sha)) { fail_flag.store(1); continue; }

                if (cp.g == 4) {
                    int rc = decode_text4(ptr, cp.comp_z, raw_buf.data());
                    sha256_bytes(raw_buf.data(), ITEM_BYTES, rh);
                    if (rc != 0 || !sha256_eq(rh, cp.raw_sha)) { fail_flag.store(2); continue; }
                    const size_t offs[4] = {0, W_BYTES, PAIR_BYTES, PAIR_BYTES + W_BYTES};
                    const size_t lens[4] = {W_BYTES, S_BYTES, W_BYTES, S_BYTES};
                    for (int j = 0; j < 4; j++) {
                        uint8_t sh[32]; sha256_bytes(raw_buf.data() + offs[j], lens[j], sh);
                        if (!sha256_eq(sh, cp.sub_shas[j])) fail_flag.store(3);
                    }
                    experts[cp.k].offset = cp.pool_off;
                    experts[cp.k].size = static_cast<uint32_t>(cp.comp_z);
                    std::memcpy(experts[cp.k].desc, cp.desc, 16);
                    experts[cp.k].present = !native;
                    if (native) {
                        int32_t z[4]; std::memcpy(z, ptr, 16);
                        uint32_t mask[224]; std::memcpy(mask, ptr + 128 + z[0] + std::abs(z[1]) + 6144, 896);
                        for (uint32_t& m : mask) m = ~m;
                        nbv.resize(nref[cp.k].L.total); if (sv.on && !to_save(static_cast<int>(cp.k), mask, nref[cp.k].L, nbv)) { fail_flag.store(8); continue; } uint8_t* nb = nbv.data();
                        if (!sv.on) nat_build(raw_buf.data(), mask, nref[cp.k].L, nb);
                        tile_of(cp.k, nb + nref[cp.k].L.meta1_off);
                        if ((!sv.on && !nat_verify(raw_buf.data(), nref[cp.k].L, nb)) || !nat_pool.put(nref[cp.k].off, nbv, nbb)) { fail_flag.store(8); continue; }
                        nref[cp.k].present = true;
                        if (rel_hi != cp.pool_off) { release(); rel_lo = cp.pool_off; }
                        rel_hi = cp.pool_off + cp.comp_z;
                    }
                    g34_ok.fetch_add(4, std::memory_order_relaxed);
                    exp_ok.fetch_add(1, std::memory_order_relaxed);
                } else if (cp.g == 3) {
                    int rc = decode_bank(ptr, cp.comp_z, raw_buf.data());
                    sha256_bytes(raw_buf.data(), ITEM_BYTES, rh);
                    if (rc != 0 || !sha256_eq(rh, cp.raw_sha)) { fail_flag.store(4); continue; }
                    const size_t offs[4] = {0, W_BYTES, PAIR_BYTES, PAIR_BYTES + W_BYTES};
                    const size_t lens[4] = {W_BYTES, S_BYTES, W_BYTES, S_BYTES};
                    for (int j = 0; j < 4; j++) {
                        uint8_t sh[32]; sha256_bytes(raw_buf.data() + offs[j], lens[j], sh);
                        if (!sha256_eq(sh, cp.sub_shas[j])) fail_flag.store(5);
                    }
                    // Exact raw MXFP4 weight offsets inside comp_pool (decode_bank: w1 at +0, w2 at +W_BYTES!)
                    uint64_t w1_off = cp.pool_off;
                    uint64_t w2_off = cp.pool_off + W_BYTES;
                    uint32_t lidx = (node == 1) ? cp.k : (cp.k - MTP_EID_SPLIT);
                    std::memcpy(mtp_scales_host.data() + static_cast<size_t>(lidx) * 2 * S_BYTES, raw_buf.data() + W_BYTES, S_BYTES);
                    std::memcpy(mtp_scales_host.data() + static_cast<size_t>(lidx) * 2 * S_BYTES + S_BYTES,
                                raw_buf.data() + PAIR_BYTES + W_BYTES, S_BYTES);
                    if (native) {
                        uint32_t mask[224]; NatRef& r = nref[NUM_MOE * 512 + cp.k];
                        if (nat_count_alive(raw_buf.data() + PAIR_BYTES, mask) != r.L.n_alive) { fail_flag.store(9); continue; }
                        nbv.resize(r.L.total); if (sv.on && !to_save(NUM_MOE * 512 + static_cast<int>(cp.k), mask, r.L, nbv)) { fail_flag.store(9); continue; } uint8_t* nb = nbv.data();
                        if (!sv.on) nat_build(raw_buf.data(), mask, r.L, nb);
                        tile_of(NUM_MOE * 512 + cp.k, nb + r.L.meta1_off);
                        if ((!sv.on && !nat_verify(raw_buf.data(), r.L, nb)) || !nat_pool.put(r.off, nbv, nbb)) { fail_flag.store(9); continue; }
                        r.present = true;
                        if (rel_hi != cp.pool_off) { release(); rel_lo = cp.pool_off; }
                        rel_hi = cp.pool_off + cp.comp_z;
                    }
                    mtp_experts[cp.k].w1_off = w1_off;
                    mtp_experts[cp.k].w2_off = w2_off;
                    mtp_experts[cp.k].local_idx = lidx;
                    mtp_experts[cp.k].present = true;
                    g34_ok.fetch_add(4, std::memory_order_relaxed);
                    mtp_local_cnt.fetch_add(1, std::memory_order_relaxed);
                } else if (cp.g == 1) {
                    if (cp.kind == 0) {
                        if (cp.raw_n != cp.comp_z || !sha256_eq(eh, cp.raw_sha)) fail_flag.store(6);
                    } else {
                        int rc = decode_planes(ptr, static_cast<uint32_t>(cp.comp_z), raw_buf.data(), static_cast<uint32_t>(cp.raw_n / 2), 1);
                        sha256_bytes(raw_buf.data(), cp.raw_n, rh);
                        if (rc != 0 || !sha256_eq(rh, cp.raw_sha)) fail_flag.store(7);
                    }
                }
            }
            if (rel_hi > rel_lo && !fail_flag.load(std::memory_order_relaxed)) release();
            }
            std::free(gone); std::free(old);
        }
        if (fail_flag.load() != 0) { if (sv.on) ::unlink(sv.path(".plan").c_str()); std::fprintf(stderr, "FATAL: Verify failed code=%d\n", fail_flag.load()); std::exit(39); }
        if (sv.on) sv.start(decltype(exp_runner)::NAT_ROWS);
        mem_log(node, "after verify");
        malloc_trim(0);
        mem_log(node, "after malloc_trim");
        if (native) {  // the per-run releases keep the 4 KiB page shared by two runs mapped, and one mapped page pins its whole 2 MiB huge page
            std::vector<std::pair<size_t, size_t>> runs;
            for (const auto& cp : comp_items) if (cp.g == 4 || cp.g == 3) runs.emplace_back(cp.pool_off, cp.pool_off + cp.comp_z);
            std::sort(runs.begin(), runs.end());
            size_t n_runs = 0, bytes = 0;
            for (size_t i = 0; i < runs.size();) {
                size_t j = i + 1, hi = runs[i].second;
                while (j < runs.size() && runs[j].first == hi) hi = runs[j++].second;
                const size_t a = (runs[i].first + 4095) & ~size_t(4095), b = hi & ~size_t(4095);
                if (b > a && madvise(comp_pool + a, b - a, MADV_DONTNEED) != 0) { std::perror("madvise final"); std::exit(38); }
                if (b > a) { n_runs++; bytes += b - a; }
                i = j;
            }
            std::printf("[Node %d] released %zu contiguous source runs, %.3f GB\n", node, n_runs, bytes / 1e9);
            mem_log(node, "after final release");
        }
        keys_ok += g34_ok.load();

        // Group 1 Vision tensor-level SHA-256 verification & indexing on Node 1
        if (node == 1) {
            for (const auto& cp : comp_items) {
                if (cp.g == 1) {
                    uint32_t idx = static_cast<uint32_t>(vision_blocks.size());
                    vision_blocks.push_back(VisBlockInfo{cp.k, cp.kind, cp.t, cp.raw_n, cp.pool_off, cp.comp_z});
                    vis_by_tensor[cp.k].push_back(idx);
                }
            }
            std::unordered_map<uint32_t, const G012Check*> g1_map;
            for (const auto& ck : g012_checks) if (ck.group == 1) g1_map[ck.k] = &ck;
            std::vector<uint8_t> tmp(12 << 20);
            for (uint32_t tid = 0; tid < 276; tid++) {
                SHA256_CTX tctx; SHA256_Init(&tctx);
                uint64_t exp_t = 0;
                for (uint32_t vbi : vis_by_tensor[tid]) {
                    const auto& vb = vision_blocks[vbi];
                    const uint8_t* ptr = comp_pool + vb.pool_off;
                    if (vb.t != exp_t) std::exit(40);
                    if (vb.kind == 0) SHA256_Update(&tctx, ptr, vb.raw_n);
                    else {
                        decode_planes(ptr, static_cast<uint32_t>(vb.comp_z), tmp.data(), static_cast<uint32_t>(vb.raw_n / 2), 1);
                        SHA256_Update(&tctx, tmp.data(), vb.raw_n);
                    }
                    exp_t += vb.raw_n;
                }
                uint8_t th[32]; SHA256_Final(th, &tctx);
                const G012Check* ck = g1_map[tid];
                if (!ck || exp_t != ck->expected_n || !sha256_eq(th, ck->key_sha)) std::exit(40);
                keys_ok++;
            }
        }

        if (native) {
            nat_pool.done(); std::printf("[Node %d] expert pool: %zu chunks, lowest MemAvail while filling %.2f GiB\n", node, nat_pool.c.size(), nat_pool.low / 1073741824.0);
            exp_runner.nat_pool = &nat_pool; exp_runner.nat = std::move(nref);
            std::printf("[Node %d] Native expert layout: %.3f GB, bit-exact round trip verified for %u experts (MemAvail=%.2f GiB)\n",
                        node, nat_pool.size / 1e9, exp_ok.load(), get_mem_avail_bytes() / 1073741824.0);
            std::fflush(stdout);
        }
        if (mprotect(comp_pool, comp_pool_size, PROT_READ) != 0) { std::perror("mprotect"); std::exit(41); }
        verified_keys = keys_ok;

        // Global verification barrier
        uint32_t my_k = verified_keys, peer_k = 0;
        uint32_t my_e = exp_ok.load(), peer_e = 0;
        rdma.exchange(&my_k, &peer_k, 4);
        rdma.exchange(&my_e, &peer_e, 4);
        if (my_k + peer_k != 77432u || my_e + peer_e != 18432u) {
            std::fprintf(stderr, "FATAL: Global verify mismatch keys=%u/77432 exp=%u/18432\n", my_k + peer_k, my_e + peer_e);
            std::exit(42);
        }
        std::printf("[Node %d] SEALED & VERIFIED in %.2f s (verify %.2f s): keys=%u (77432/77432), text_exp=%u (18432/18432), mtp_exp=%u (512/512), VmSwap=%llu B, MemAvail=%.2f GiB\n",
                    node, now_sec() - t0, now_sec() - tv0, verified_keys, my_e, mtp_local_cnt.load(),
                    static_cast<unsigned long long>(get_vm_swap_bytes()), get_mem_avail_bytes() / 1073741824.0);
        std::fflush(stdout);

        // Initialize inference buffers + upload pre-decoded MTP scales!
        init_inference_buffers(mtp_scales_host);
    }

    void init_inference_buffers(const std::vector<uint8_t>& mtp_scales_host) {
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); std::exit(21); }
        check_cuda(cudaEventCreateWithFlags(&ev_shortcut_ready, cudaEventDisableTiming), "ev_sc");
        check_cuda(cudaEventCreateWithFlags(&ev_router_ready, cudaEventDisableTiming), "ev_rr");

        const size_t B = MAX_CHUNK;
        mem_log(node, "before infer buffers");
        check_cuda(cudaMalloc(&d_tokens_b, B * sizeof(int32_t)), "d_tokens");
        check_cuda(cudaMalloc(&d_emb_b, B * D_MODEL * sizeof(__nv_bfloat16)), "d_emb");
        check_cuda(cudaMalloc(&d_wide, static_cast<size_t>(MACRO_MAX) * NUM_WIDE * D_MODEL * sizeof(__nv_bfloat16)), "d_wide");
        check_cuda(cudaMalloc(&d_x, B * D_MODEL * sizeof(__nv_bfloat16)), "d_x");
        check_cuda(cudaMalloc(&d_xb, static_cast<size_t>(MACRO_MAX) * D_MODEL * sizeof(__nv_bfloat16)), "d_xb");
        check_cuda(cudaMalloc(&d_y, B * D_MODEL * sizeof(__nv_bfloat16)), "d_y");
        check_cuda(cudaMalloc(&d_extra, B * D_MODEL * sizeof(__nv_bfloat16)), "d_ex");
        check_cuda(cudaMalloc(&d_ffn_mid, B * 11264 * sizeof(__nv_bfloat16)), "d_ffn");
        check_cuda(cudaMalloc(&d_q, B * 4096 * sizeof(__nv_bfloat16)), "d_q");
        check_cuda(cudaMalloc(&d_k, B * 7680 * sizeof(__nv_bfloat16)), "d_k");
        check_cuda(cudaMalloc(&d_v, B * 3840 * sizeof(__nv_bfloat16)), "d_v");
        check_cuda(cudaMalloc(&d_dec, B * 20 * sizeof(__nv_bfloat16)), "d_dec");
        check_cuda(cudaMalloc(&d_beta, B * 60 * sizeof(__nv_bfloat16)), "d_beta");
        check_cuda(cudaMalloc(&d_gate, B * 1280 * sizeof(__nv_bfloat16)), "d_gate");
        check_cuda(cudaMalloc(&d_attn_mid, B * 4096 * sizeof(__nv_bfloat16)), "d_amid");
        check_cuda(cudaMalloc(&d_idx_t, B * D_MODEL * sizeof(__nv_bfloat16)), "d_idx_t");
        check_cuda(cudaMalloc(&d_iq, B * 1024 * sizeof(__nv_bfloat16)), "d_iq");
        check_cuda(cudaMalloc(&d_ik, B * 128 * sizeof(__nv_bfloat16)), "d_ik");
        check_cuda(cudaMalloc(&d_ik_norm, B * 128 * sizeof(__nv_bfloat16)), "d_ikn");
        check_cuda(cudaMalloc(&d_iw, B * 8 * sizeof(__nv_bfloat16)), "d_iw");
        check_cuda(cudaMalloc(&d_router_logits, GRP * B * MOE_NUM_EXPERTS * sizeof(float)), "d_rl");
        check_cuda(cudaMalloc(&d_router_ids, GRP * B * MOE_TOPK * sizeof(int32_t)), "d_rids");
        check_cuda(cudaMalloc(&d_router_weights, GRP * B * MOE_TOPK * sizeof(float)), "d_rw");
        check_cuda(cudaMalloc(&d_latent_bf16, GRP * B * MOE_LATENT * sizeof(__nv_bfloat16)), "d_lb");
        check_cuda(cudaMalloc(&d_latent_f32, GRP * B * MOE_LATENT * sizeof(float)), "d_lf");
        check_cuda(cudaMalloc(&d_moe_sum, B * MOE_LATENT * sizeof(float)), "d_ms");
        check_cuda(cudaMalloc(&d_moe_normed, B * MOE_LATENT * sizeof(__nv_bfloat16)), "d_mn");
        check_cuda(cudaMalloc(&d_x_final, static_cast<size_t>(MACRO_MAX) * D_MODEL * sizeof(__nv_bfloat16)), "d_xf");

        check_cuda(cudaMalloc(&d_logits_batch, MAX_MULTI_T * VOCAB_LOCAL * sizeof(float)), "d_logb");
        check_cuda(cudaMalloc(&d_top5_ids, MAX_MULTI_T * 5 * sizeof(int32_t)), "d_t5i");
        check_cuda(cudaMalloc(&d_top5_vals, MAX_MULTI_T * 5 * sizeof(float)), "d_t5v");
        check_cuda(cudaMalloc(&d_samp_ids, SAMPLE_TOPK * sizeof(int32_t)), "d_si");
        check_cuda(cudaMalloc(&d_samp_vals, SAMPLE_TOPK * sizeof(float)), "d_sv");
        check_cuda(cudaMalloc(&d_samp_lse, 2 * sizeof(float)), "d_slse");
        check_cuda(cudaMalloc(&samp_scratch.hist, 4096 * sizeof(uint32_t)), "shist");
        check_cuda(cudaMalloc(&samp_scratch.blk_max, 128 * sizeof(float)), "sbmax");
        check_cuda(cudaMalloc(&samp_scratch.g_max_lse, 2 * sizeof(float)), "sgml");
        check_cuda(cudaMalloc(&samp_scratch.meta, 2 * sizeof(uint32_t)), "smeta");
        check_cuda(cudaMalloc(&samp_scratch.cand_ids, 16384 * sizeof(int32_t)), "scids");
        check_cuda(cudaMalloc(&samp_scratch.cand_vals, 16384 * sizeof(float)), "scvals");
        check_cuda(cudaMalloc(&d_hist_counts, VOCAB_LOCAL * sizeof(int32_t)), "d_hc");
        check_cuda(cudaMalloc(&d_prompt_bits, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "d_pb");
        check_cuda(cudaMalloc(&d_allowed_mask, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "d_am");
        check_cuda(cudaMemset(d_hist_counts, 0, VOCAB_LOCAL * sizeof(int32_t)), "z hc");
        check_cuda(cudaMemset(d_prompt_bits, 0, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "z pb");
        h_logits_local.resize(MAX_MULTI_T * VOCAB_LOCAL);
        if (node == 1) h_full_logits.resize(MAX_MULTI_T * VOCAB_SIZE);

        const size_t gdp_conv_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t gdp_st_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMalloc(&d_gdp_conv, gdp_conv_sz), "d_gdp_conv");
        check_cuda(cudaMalloc(&d_gdp_state, gdp_st_sz), "d_gdp_state");
        { const size_t n = static_cast<size_t>(NUM_GDP) * MAX_MULTI_T; auto a = [&](__nv_bfloat16*& p, int w) { check_cuda(cudaMalloc(&p, n * w * sizeof(__nv_bfloat16)), "journal"); };
          a(jr.q, 2560); a(jr.k, 7680); a(jr.v, 3840); a(jr.ks, 7680); a(jr.vs, 3840); check_cuda(cudaMalloc(&jr.meta, n * GDP_HEADS_LOCAL * 16 * sizeof(float)), "journal"); }
        for (int c = 0; c < MAX_PREFIX_CPS; c++) {
            (void)c;                                             // allocated when first used (cp_buf)
        }

        mem_log(node, "after main buffers");
        check_cuda(cudaMalloc(&dsa_scratch.iq_fp8, 8 * 128), "iq_fp8");
        check_cuda(cudaMalloc(&dsa_scratch.iq_scales, 8 * sizeof(float)), "iq_sc");
        check_cuda(cudaMalloc(&dsa_scratch.hist1, 4096 * sizeof(uint32_t)), "h1");
        check_cuda(cudaMalloc(&dsa_scratch.hist2, 4096 * sizeof(uint32_t)), "h2");
        check_cuda(cudaMalloc(&dsa_scratch.meta, sizeof(TopKMeta)), "tkm");
        check_cuda(cudaMalloc(&dsa_scratch.topk_ids, DSA_TOPK * sizeof(int32_t)), "tki");
        check_cuda(cudaMalloc(&dsa_scratch.eq_ids, 16384 * sizeof(int32_t)), "eqi");
        check_cuda(cudaMalloc(&dsa_scratch.split_out, DSA_Q_HEADS_FULL * 8 * 256 * sizeof(float)), "spo");
        check_cuda(cudaMalloc(&dsa_scratch.split_ml, DSA_Q_HEADS_FULL * 8 * 2 * sizeof(float)), "spml");
        dsa_scratch.idx_scores = nullptr;
        dsa_scratch.cap_tokens = 0;

        dr_init();

        h_tx_buf.resize(B * (D_MODEL + MOE_LATENT));
        h_rx_buf.resize(B * (D_MODEL + MOE_LATENT));
        check_cuda(cudaHostAlloc(&h_ids_pin, static_cast<size_t>(MACRO_MAX) * 10 * sizeof(int32_t), cudaHostAllocMapped), "pin ids");
        check_cuda(cudaHostAlloc(&h_weights_pin, static_cast<size_t>(MACRO_MAX) * 10 * sizeof(float), cudaHostAllocMapped), "pin w");

        // Register RDMA ping-pong buffers as zero-copy CUDA mapped memory (proven coherent on GB10!)
        if (rdma.rdma_ok && rdma.tx_base && rdma.rx_base) {
            cudaError_t e1 = cudaHostRegister(rdma.tx_base, RdmaPeerLink::SLOTS * rdma.buf_bytes, cudaHostRegisterMapped);
            cudaError_t e2 = cudaHostRegister(rdma.rx_base, RdmaPeerLink::SLOTS * rdma.buf_bytes, cudaHostRegisterMapped);
            if (e1 == cudaSuccess && e2 == cudaSuccess) {
                void *dtx = nullptr, *drx = nullptr;
                if (cudaHostGetDevicePointer(&dtx, rdma.tx_base, 0) == cudaSuccess &&
                    cudaHostGetDevicePointer(&drx, rdma.rx_base, 0) == cudaSuccess) {
                    rdma_tx_base_dev = static_cast<uint8_t*>(dtx);
                    rdma_rx_base_dev = static_cast<uint8_t*>(drx);
                    rdma_zc_ok = true;
                }
            }
        }
        std::printf("[Node %d] Zero-Copy CUDA-Mapped RDMA: %s\n", node, rdma_zc_ok ? "ENABLED" : "fallback");

        // Initialize Paged KV cache (start with 1 page = 8K global tokens) + Elastic Expert Cache!
        if (!rdma_zc_ok) {
            std::fprintf(stderr, "This engine requires CUDA-mapped RDMA buffers on both peers.\n");
            std::exit(34);
        }
        kv_cache.init(false, cp2_sharded);
        {
            check_cuda(cudaMalloc(&d_cp2_q_full, static_cast<size_t>(MAX_CHUNK) * 8192 * sizeof(__nv_bfloat16)), "cp2 qf");
            check_cuda(cudaMalloc(&d_cp2_head_oml, static_cast<size_t>(MAX_CHUNK) * 32 * 258 * sizeof(float)), "cp2 oml");
            check_cuda(cudaMalloc(&d_cp2_local_surv, static_cast<size_t>(MAX_CHUNK) * DSA_TOPK * sizeof(int32_t)), "cp2 lsurv");
            check_cuda(cudaMalloc(&d_nsel, MAX_CHUNK * sizeof(int32_t)), "nsel");
            canon::dsa_init(MAX_CHUNK);
            init_draft_head();
            init_rules();
            std::printf("[Node %d] attention history: %s\n", node, cp2_sharded ? "sharded (4096 rows per page on each node)" : "replicated (all 8192 rows per page on both nodes)");
            std::fflush(stdout);
        }
        if (gdp_batched && !gdp_bscratch.init(MAX_CHUNK)) { std::fprintf(stderr, "gdp scratch alloc failed\n"); std::exit(2); }
        exp_runner.init(0);
        // Runtime SHA-256 bit-exact check for rANS V3 vs V0 on 2 real local experts (<5 ms)!
        if (exp_runner.rans_opt && !exp_runner.native) {
            uint8_t *d_v0 = nullptr, *d_v3 = nullptr;
            check_cuda(cudaMalloc(&d_v0, ITEM_BYTES), "rv0");
            check_cuda(cudaMalloc(&d_v3, ITEM_BYTES), "rv3");
            int checked = 0;
            for (size_t ek = 0; ek < experts.size() && checked < 2; ek++) {
                if (!experts[ek].present) continue;
                const uint8_t* src = comp_pool + experts[ek].offset;
                int32_t sz[4]; std::memcpy(sz, src, 16);
                if (sz[0] <= 0 || sz[2] <= 0) continue;
                uint32_t off[4], cur = 128u;
                for (int j = 0; j < 4; j++) { off[j] = cur; cur += static_cast<uint32_t>(sz[j] < 0 ? -sz[j] : sz[j]); }
                RansSegDesc ss[2], ws0[2], ws3[2];
                int ns = 0;
                for (int j : {1, 3}) {
                    uint8_t* p0 = d_v0 + (j / 2) * PAIR_BYTES;
                    if (sz[j] < 0) check_cuda(cudaMemcpy(p0 + W_BYTES, src + off[j], -sz[j], cudaMemcpyHostToDevice), "rs");
                    else ss[ns++] = RansSegDesc{src + off[j], p0, static_cast<uint8_t>(j), static_cast<uint32_t>(sz[j])};
                }
                if (ns > 0) {
                    check_cuda(cudaMemcpy(exp_runner.d_s_segs, ss, ns * sizeof(RansSegDesc), cudaMemcpyHostToDevice), "ss");
                    gpu_batch_unpack_scales(exp_runner.d_s_segs, ns, 0);
                }
                check_cuda(cudaMemcpy(d_v3, d_v0, ITEM_BYTES, cudaMemcpyDeviceToDevice), "cp s");
                ws0[0] = RansSegDesc{src + off[0], d_v0, 0, static_cast<uint32_t>(sz[0])};
                ws0[1] = RansSegDesc{src + off[2], d_v0 + PAIR_BYTES, 2, static_cast<uint32_t>(sz[2])};
                ws3[0] = RansSegDesc{src + off[0], d_v3, 0, static_cast<uint32_t>(sz[0])};
                ws3[1] = RansSegDesc{src + off[2], d_v3 + PAIR_BYTES, 2, static_cast<uint32_t>(sz[2])};
                check_cuda(cudaMemcpy(exp_runner.d_w_segs, ws0, 2 * sizeof(RansSegDesc), cudaMemcpyHostToDevice), "ws0");
                gpu_batch_unpack_weights(exp_runner.d_w_segs, 2, 0);
                check_cuda(cudaMemcpy(exp_runner.d_w_segs, ws3, 2 * sizeof(RansSegDesc), cudaMemcpyHostToDevice), "ws3");
                gpu_batch_unpack_weights_v3(exp_runner.d_w_segs, 2, 0);
                check_cuda(cudaDeviceSynchronize(), "rchk");
                std::vector<uint8_t> h0(ITEM_BYTES), h3(ITEM_BYTES);
                check_cuda(cudaMemcpy(h0.data(), d_v0, ITEM_BYTES, cudaMemcpyDeviceToHost), "h0");
                check_cuda(cudaMemcpy(h3.data(), d_v3, ITEM_BYTES, cudaMemcpyDeviceToHost), "h3");
                uint8_t sha0[32], sha3[32];
                SHA256_CTX c0, c3;
                SHA256_Init(&c0); SHA256_Update(&c0, h0.data(), ITEM_BYTES); SHA256_Final(sha0, &c0);
                SHA256_Init(&c3); SHA256_Update(&c3, h3.data(), ITEM_BYTES); SHA256_Final(sha3, &c3);
                if (std::memcmp(sha0, sha3, 32) != 0) {
                    std::fprintf(stderr, "[Node %d] FATAL: rANS V3 SHA-256 mismatch on ek=%zu!\n", node, ek);
                    std::exit(79);
                }
                checked++;
            }
            cudaFree(d_v0); cudaFree(d_v3);
            std::printf("[Node %d] rANS V3 runtime SHA-256 bit-exact check (%d experts): PASS\n", node, checked);
            std::fflush(stdout);
        }
        if (exp_runner.d_mtp_scales) check_cuda(cudaMemcpy(exp_runner.d_mtp_scales, mtp_scales_host.data(), mtp_scales_host.size(), cudaMemcpyHostToDevice), "h2d mtp sc");
        if (!kv_cache.ensure_capacity(KV_PAGE_TOKENS, exp_runner, dsa_scratch)) std::exit(61);
        if (fixed_cache_slabs > 0) default_target_slabs = fixed_cache_slabs;
        exp_runner.grow_to_slabs(default_target_slabs);
        default_target_slabs = static_cast<int>(exp_runner.slabs.size());
        if (fixed_cache_slabs > 0) {
            exp_runner.lock_cache_slabs = true;
            std::printf("[Node %d] Fixed Expert Cache Mode: LOCKED at %d slabs (%d slots)\n",
                        node, default_target_slabs, exp_runner.active_slots.load());
            std::fflush(stdout);
        }

        reset_state_local();

        // Comprehensive cuBLAS warmup across ALL distinct shapes (T=1, 4, 24, 128 + LM head T=1, 4) BEFORE sealing io_read_bytes!
        check_cuda(cudaMemset(d_x, 0, B * D_MODEL * sizeof(__nv_bfloat16)), "zero w");
        check_cuda(cudaMemset(d_attn_mid, 0, B * 4096 * sizeof(__nv_bfloat16)), "zero am");
        check_cuda(cudaMemset(d_ffn_mid, 0, B * 11264 * sizeof(__nv_bfloat16)), "zero fm");
        check_cuda(cudaMemset(d_moe_normed, 0, B * MOE_LATENT * sizeof(__nv_bfloat16)), "zero mn");
        out_full(d_x, 1);
        check_cuda(cudaDeviceSynchronize(), "warmup sync");

        malloc_trim(0);
        mem_log(node, "ready");
        sealed_io_read_bytes = get_io_read_bytes();
        std::printf("[Node %d] V5 Ready! Elastic Cache=%d slots (%.2f GB) | KV=%dK | RDMA=%s | MemAvail=%.2f GiB | Swap=%llu B\n",
                    node, exp_runner.active_slots.load(), exp_runner.active_slots.load() * static_cast<double>(ITEM_BYTES) / 1e9,
                    kv_cache.capacity_tokens() / 1024, rdma.rdma_ok ? "RoCEv2" : "TCP",
                    get_mem_avail_bytes() / 1073741824.0, static_cast<unsigned long long>(get_vm_swap_bytes()));
        std::fflush(stdout);
    }

    void reset_state_local() {
        drop_gdp(0); own_pages(0, 0);
        check_cuda(cudaMemset(d_gdp_conv, 0, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "rc");
        check_cuda(cudaMemset(d_gdp_state, 0, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "rs");
        check_cuda(cudaDeviceSynchronize(), "rsync");
    }

    int slot_pages(int sid) const { return sid == 0 ? kv_cache.num_pages.load() : (extra[sid - 1].allocated ? 1 + static_cast<int>(extra[sid - 1].more_kv[0].size()) : 0); }
    bool set_slot_pages_local(int sid, int want) {           // extra slots only; false: not enough memory (pages added so far stay until the next call)
        if (sid <= 0 || sid >= MAX_CONC_SLOTS || want < 1 || want > MAX_KV_PAGES || !extra[sid - 1].allocated) return false;
        ExtraSlotState& st = extra[sid - 1]; const size_t rows = cp2_sharded ? static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) : static_cast<size_t>(KV_PAGE_TOKENS);
        while (slot_pages(sid) < want) {
            while (get_mem_avail_bytes() < (2350ull << 20) && exp_runner.shrink_one_slab()) {}
            if (get_mem_avail_bytes() < (2200ull << 20)) return false;
            const int pg = slot_pages(sid);
            for (int l = 0; l < NUM_DSA; l++) {
                uint8_t *a = nullptr, *b = nullptr;
                check_cuda(cudaMalloc(&a, rows * DSA_KV_ROW_BYTES), "sl kv pg"); check_cuda(cudaMalloc(&b, rows * DSA_IDX_ROW_BYTES), "sl idx pg");
                check_cuda(cudaMemcpy(st.d_kv_ptrs[l] + pg, &a, sizeof(a), cudaMemcpyHostToDevice), "sl kv p"); check_cuda(cudaMemcpy(st.d_idx_ptrs[l] + pg, &b, sizeof(b), cudaMemcpyHostToDevice), "sl idx p");
                if (!cp2_sharded) { put_odd_half(st.d_kv_ptrs[l], pg, a, DSA_KV_ROW_BYTES); put_odd_half(st.d_idx_ptrs[l], pg, b, DSA_IDX_ROW_BYTES); }
                st.more_idx[l].push_back(b); st.more_kv[l].push_back(a);
            }
        }
        while (slot_pages(sid) > want) {
            const int pg = slot_pages(sid) - 1; uint8_t* z = nullptr;
            for (int l = 0; l < NUM_DSA; l++) {
                check_cuda(cudaMemcpy(st.d_kv_ptrs[l] + pg, &z, sizeof(z), cudaMemcpyHostToDevice), "sl kv z"); check_cuda(cudaMemcpy(st.d_idx_ptrs[l] + pg, &z, sizeof(z), cudaMemcpyHostToDevice), "sl idx z");
                if (!cp2_sharded) { put_odd_half(st.d_kv_ptrs[l], pg, nullptr, 0); put_odd_half(st.d_idx_ptrs[l], pg, nullptr, 0); }
                pg_free(st.more_kv[l].back()); st.more_kv[l].pop_back(); pg_free(st.more_idx[l].back()); st.more_idx[l].pop_back();
            }
        }
        return true;
    }
    bool ensure_slot_local(int sid, int need_mtp_snaps) {
        if (sid <= 0 || sid >= MAX_CONC_SLOTS) return (sid == 0);
        if (need_mtp_snaps < 0) need_mtp_snaps = 0;
        if (need_mtp_snaps > MTP_DEPTH) need_mtp_snaps = MTP_DEPTH;
        ExtraSlotState& st = extra[sid - 1];
        if (!st.allocated) {
            while (get_mem_avail_bytes() < (2350ull << 20) && exp_runner.shrink_one_slab()) {
                std::printf("[Node %d] Yielded 32 cache slots for Slot %d (MemAvail=%.2f GiB)\n",
                            node, sid, get_mem_avail_bytes() / 1073741824.0);
                std::fflush(stdout);
            }
            if (get_mem_avail_bytes() < ((2150ull + 96ull) << 20)) return false;
            const size_t rows_pg = cp2_sharded ? static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) : static_cast<size_t>(KV_PAGE_TOKENS);
            for (int l = 0; l < NUM_DSA; l++) {
                check_cuda(cudaMalloc(&st.h_kv[l], rows_pg * DSA_KV_ROW_BYTES), "ex kv");
                check_cuda(cudaMalloc(&st.h_idx[l], rows_pg * DSA_IDX_ROW_BYTES), "ex idx");
                check_cuda(cudaMalloc(&st.d_kv_ptrs[l], 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "ex kvp"); check_cuda(cudaMemset(st.d_kv_ptrs[l], 0, 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "ex kvz");
                check_cuda(cudaMalloc(&st.d_idx_ptrs[l], 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "ex idxp"); check_cuda(cudaMemset(st.d_idx_ptrs[l], 0, 2 * MAX_KV_PAGES * sizeof(uint8_t*)), "ex idxz");
                check_cuda(cudaMemcpy(st.d_kv_ptrs[l], &st.h_kv[l], sizeof(uint8_t*), cudaMemcpyHostToDevice), "ex cp kvp");
                check_cuda(cudaMemcpy(st.d_idx_ptrs[l], &st.h_idx[l], sizeof(uint8_t*), cudaMemcpyHostToDevice), "ex cp idxp");
                if (!cp2_sharded) { put_odd_half(st.d_kv_ptrs[l], 0, st.h_kv[l], DSA_KV_ROW_BYTES); put_odd_half(st.d_idx_ptrs[l], 0, st.h_idx[l], DSA_IDX_ROW_BYTES); }
            }
            check_cuda(cudaMalloc(&st.d_gdp_conv, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "ex gc");
            check_cuda(cudaMalloc(&st.d_gdp_state, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "ex gs");
            check_cuda(cudaMalloc(&st.d_prompt_bits, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "ex pb");
            check_cuda(cudaMalloc(&st.d_hist_counts, VOCAB_LOCAL * sizeof(int32_t)), "ex hc");
            check_cuda(cudaMemset(st.d_prompt_bits, 0, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "ex zpb");
            check_cuda(cudaMemset(st.d_hist_counts, 0, VOCAB_LOCAL * sizeof(int32_t)), "ex zhc");
            st.allocated = true;
            std::printf("[Node %d] Allocated isolated Slot %d base (~91 MiB) | MemAvail=%.2f GiB\n",
                        node, sid, get_mem_avail_bytes() / 1073741824.0);
            std::fflush(stdout);
        }
        if (need_mtp_snaps > 0 && !st.mtp_allocated) {
            const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
            const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
            while (get_mem_avail_bytes() < (2350ull << 20) && exp_runner.shrink_one_slab()) {
                std::printf("[Node %d] Yielded 32 cache slots for Slot %d MTP(D=%d) (MemAvail=%.2f GiB)\n",
                            node, sid, need_mtp_snaps, get_mem_avail_bytes() / 1073741824.0);
                std::fflush(stdout);
            }
            if (get_mem_avail_bytes() < ((2150ull + 24ull) << 20)) return false;
            dr_slot(sid);
            st.mtp_allocated = true;
            st.mtp_snaps_allocated = need_mtp_snaps;
            std::printf("[Node %d] Allocated isolated Slot %d MTP(D=%d) | MemAvail=%.2f GiB\n",
                        node, sid, need_mtp_snaps, get_mem_avail_bytes() / 1073741824.0);
            std::fflush(stdout);
        }
        return true;
    }

    void free_extra_slots_local() {
        malloc_trim(0);
        check_cuda(cudaDeviceSynchronize(), "free slots");      // a state commit may still be running
        for (int idx = 0; idx < MAX_CONC_SLOTS - 1; idx++) {
            ExtraSlotState& st = extra[idx];
            if (st.mtp_allocated || st.mtp_snaps_allocated > 0) {
                dr_free(idx + 1);
                st.mtp_allocated = false;
                st.mtp_snaps_allocated = 0;
            }
            if (st.allocated) {
                for (int l = 0; l < NUM_DSA; l++) {
                    for (uint8_t* p : st.more_kv[l]) pg_free(p);
                    for (uint8_t* p : st.more_idx[l]) pg_free(p);
                    st.more_kv[l].clear(); st.more_idx[l].clear();
                    if (st.h_kv[l]) pg_free(st.h_kv[l]); st.h_kv[l] = nullptr;
                    if (st.h_idx[l]) pg_free(st.h_idx[l]); st.h_idx[l] = nullptr;
                    if (st.d_kv_ptrs[l]) cudaFree(st.d_kv_ptrs[l]); st.d_kv_ptrs[l] = nullptr;
                    if (st.d_idx_ptrs[l]) cudaFree(st.d_idx_ptrs[l]); st.d_idx_ptrs[l] = nullptr;
                }
                drop_gdp(idx + 1);
                if (st.d_gdp_conv) cudaFree(st.d_gdp_conv); st.d_gdp_conv = nullptr;
                if (st.d_gdp_state) cudaFree(st.d_gdp_state); st.d_gdp_state = nullptr;
                if (st.d_prompt_bits) cudaFree(st.d_prompt_bits); st.d_prompt_bits = nullptr;
                if (st.d_hist_counts) cudaFree(st.d_hist_counts); st.d_hist_counts = nullptr;
                st.allocated = false;
            }
        }
        exp_runner.grow_to_slabs(default_target_slabs);
    }

    bool any_extra_allocated() const {
        for (int i = 0; i < MAX_CONC_SLOTS - 1; i++) if (extra[i].allocated) return true;
        return false;
    }

    void reset_slot_local(int sid) {
        if (sid == 0) { reset_state_local(); return; }
        if (sid < 1 || sid >= MAX_CONC_SLOTS || !extra[sid - 1].allocated) return;
        drop_gdp(sid); own_pages(sid, 0);
        check_cuda(cudaMemset(extra[sid - 1].d_gdp_conv, 0, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "rcs");
        check_cuda(cudaMemset(extra[sid - 1].d_gdp_state, 0, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "rss");
        check_cuda(cudaDeviceSynchronize(), "rsyncs");
    }

    void restore_gdp_slot_local(int sid, int snap_idx) { keep_gdp(sid, snap_idx + 1); }      // tokens 0..snap_idx of the last pass stay
    void restore_gdp_snapshot_local(int slot) { keep_gdp(0, slot + 1); }

    void cp_buf(int c) {
        if (d_prefix_conv[c]) return;
        check_cuda(cudaMalloc(&d_prefix_conv[c], static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "cp conv"); check_cuda(cudaMalloc(&d_prefix_state[c], static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "cp state");
    }
    void keep_free_local(int c) {
        if (c < 0 || c >= MAX_PREFIX_CPS || !d_prefix_conv[c]) return;
        check_cuda(cudaDeviceSynchronize(), "cp free"); cudaFree(d_prefix_conv[c]); cudaFree(d_prefix_state[c]); d_prefix_conv[c] = nullptr; d_prefix_state[c] = nullptr;
    }
    void keep_state_local(int sid, int cp, bool save, int row = -1) {      // row: of d_x_final, the last token of the prompt
        if (cp < 0 || cp >= MAX_PREFIX_CPS || sid < 0 || sid >= MAX_CONC_SLOTS || (sid > 0 && !extra[sid - 1].allocated)) return;
        if (save && row >= 0) { if (!d_keep_h) check_cuda(cudaMalloc(&d_keep_h, static_cast<size_t>(MAX_PREFIX_CPS) * D_MODEL * 2), "keep h"); check_cuda(cudaMemcpyAsync(d_keep_h + static_cast<size_t>(cp) * D_MODEL, d_x_final + static_cast<size_t>(row) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice, mst::main_st), "keep row"); }
        cp_buf(cp); if (save) commit_gdp(); else drop_gdp(sid);
        check_cuda(cudaDeviceSynchronize(), "keep sync");
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16), s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        __nv_bfloat16* c = sid ? extra[sid - 1].d_gdp_conv : d_gdp_conv; float* g = sid ? extra[sid - 1].d_gdp_state : d_gdp_state;
        check_cuda(cudaMemcpy(save ? d_prefix_conv[cp] : c, save ? c : d_prefix_conv[cp], c_sz, cudaMemcpyDeviceToDevice), "keep c");
        check_cuda(cudaMemcpy(save ? d_prefix_state[cp] : g, save ? g : d_prefix_state[cp], s_sz, cudaMemcpyDeviceToDevice), "keep s");
        check_cuda(cudaDeviceSynchronize(), "keep done");
    }

    uint8_t*& kv_page(int sid, int l, int pg) { return sid == 0 ? kv_cache.h_kv_pages[l][pg] : pg ? extra[sid - 1].more_kv[l][pg - 1] : extra[sid - 1].h_kv[l]; }
    uint8_t*& idx_page(int sid, int l, int pg) { return sid == 0 ? kv_cache.h_idx_pages[l][pg] : pg ? extra[sid - 1].more_idx[l][pg - 1] : extra[sid - 1].h_idx[l]; }
    size_t page_rows() const { return cp2_sharded ? static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) : static_cast<size_t>(KV_PAGE_TOKENS); }
    void page_table(int sid, int l, int pg) {
        uint8_t **a = slot_kv_ptrs(sid, l), **b = slot_idx_ptrs(sid, l);
        if (uint8_t* const k = kv_page(sid, l, pg); pg_cold(k)) {      // the GPU has no address for this page: its rows come through the buffer
            const void* z = nullptr; const uint8_t* q[STAGE_PAGES]; for (int i = 0; i < STAGE_PAGES; i++) q[i] = cold.stage + static_cast<size_t>(i) * CP2_LOCAL_PAGE_TOKENS * DSA_KV_ROW_BYTES;
            check_cuda(cudaMemcpy(a + pg, &z, sizeof(z), cudaMemcpyHostToDevice), "pg c"); check_cuda(cudaMemcpy(a + MAX_KV_PAGES, q, sizeof(q), cudaMemcpyHostToDevice), "pg s");
        } else check_cuda(cudaMemcpy(a + pg, &k, sizeof(uint8_t*), cudaMemcpyHostToDevice), "pg t"); check_cuda(cudaMemcpy(b + pg, &idx_page(sid, l, pg), sizeof(uint8_t*), cudaMemcpyHostToDevice), "pg u");
        if (!cp2_sharded) { put_odd_half(a, pg, kv_page(sid, l, pg), DSA_KV_ROW_BYTES); put_odd_half(b, pg, idx_page(sid, l, pg), DSA_IDX_ROW_BYTES); }
    }
    void rows_copy(uint8_t* d, const uint8_t* p, size_t n, const char* what) {      // key/value rows of a page to another one
        if (!pg_cold(p)) { check_cuda(cudaMemcpyAsync(d, p, n, cudaMemcpyDeviceToDevice, mst::main_st), what); return; }
        pk_wait(); check_cuda(cudaStreamSynchronize(mst::main_st), what); std::memcpy(pk.buf[0], p, n); check_cuda(cudaMemcpy(d, pk.buf[0], n, cudaMemcpyHostToDevice), what);
    }
    void own_pages(int sid, int first, bool content = false) {                 // before a slot is written from page `first` on: pages that others read as well are replaced (content: the first of them keeps what it holds)
        for (int pg = first; pg < slot_pages(sid); pg++) for (int l = 0; l < NUM_DSA; l++) {
            uint8_t *&k = kv_page(sid, l, pg), *&x = idx_page(sid, l, pg); if (!pg_shared(k) && !pg_shared(x)) continue;
            uint8_t *k0 = k, *x0 = x; check_cuda(cudaMalloc(&k, page_rows() * DSA_KV_ROW_BYTES), "own kv"); check_cuda(cudaMalloc(&x, page_rows() * DSA_IDX_ROW_BYTES), "own idx");
            if (content && pg == first) { rows_copy(k, k0, page_rows() * DSA_KV_ROW_BYTES, "own copy k"); check_cuda(cudaMemcpyAsync(x, x0, page_rows() * DSA_IDX_ROW_BYTES, cudaMemcpyDeviceToDevice, mst::main_st), "own copy x"); check_cuda(cudaStreamSynchronize(mst::main_st), "own done"); }
            pg_free(k0); pg_free(x0); page_table(sid, l, pg);
        }
    }
    void keep_copy_local(int from, int to, int tokens) {                       // `to` reads the full pages of `from` as well and gets a copy of the page that is not full
        const int n = (tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS, full = tokens / KV_PAGE_TOKENS;
        if (from == to || slot_pages(from) < n || slot_pages(to) < 1) { std::fprintf(stderr, "FATAL: copy of slot %d to %d without pages\n", from, to); std::exit(57); }
        check_cuda(cudaDeviceSynchronize(), "copy sync");
        for (int pg = 0; pg < n; pg++) {
            const bool add = pg >= slot_pages(to);
            for (int l = 0; l < NUM_DSA; l++) {
                if (add) { if (to == 0) { kv_cache.h_kv_pages[l][pg] = nullptr; kv_cache.h_idx_pages[l][pg] = nullptr; } else { extra[to - 1].more_kv[l].push_back(nullptr); extra[to - 1].more_idx[l].push_back(nullptr); } }
                uint8_t *&k = kv_page(to, l, pg), *&x = idx_page(to, l, pg), *k0 = kv_page(from, l, pg), *x0 = idx_page(from, l, pg);
                if (pg < full) {
                    if (k != k0) { pg_free(k); k = k0; if (!pg_cold(k)) pg_more[k]++; }
                    if (x != x0) { pg_free(x); x = x0; pg_more[x]++; }
                } else {
                    if (!k || pg_shared(k)) { pg_free(k); check_cuda(cudaMalloc(&k, page_rows() * DSA_KV_ROW_BYTES), "copy pg k"); }
                    if (!x || pg_shared(x)) { pg_free(x); check_cuda(cudaMalloc(&x, page_rows() * DSA_IDX_ROW_BYTES), "copy pg x"); }
                    rows_copy(k, k0, page_rows() * DSA_KV_ROW_BYTES, "copy kv"); check_cuda(cudaMemcpyAsync(x, x0, page_rows() * DSA_IDX_ROW_BYTES, cudaMemcpyDeviceToDevice, mst::main_st), "copy idx");
                }
                page_table(to, l, pg);
            }
            if (add && to == 0) kv_cache.num_pages.store(pg + 1);
        }
        own_pages(to, n);
        if (dr_ring[from] && dr_ring[to]) check_cuda(cudaMemcpyAsync(dr_ring[to], dr_ring[from], static_cast<size_t>(r09::DR_RING) * 512 * 2, cudaMemcpyDeviceToDevice, mst::main_st), "copy ring");
        check_cuda(cudaStreamSynchronize(mst::main_st), "copy done");
    }

    void save_prefix_cp_local(int slot) {
        cp_buf(slot); commit_gdp();
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(d_prefix_conv[slot], d_gdp_conv, c_sz, cudaMemcpyDeviceToDevice), "spc");
        check_cuda(cudaMemcpy(d_prefix_state[slot], d_gdp_state, s_sz, cudaMemcpyDeviceToDevice), "sps");
    }

    void load_prefix_cp_local(int slot) {
        drop_gdp(0);
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(d_gdp_conv, d_prefix_conv[slot], c_sz, cudaMemcpyDeviceToDevice), "lpc");
        check_cuda(cudaMemcpy(d_gdp_state, d_prefix_state[slot], s_sz, cudaMemcpyDeviceToDevice), "lps");
    }

    // Zero-Copy ConnectX-7 RoCE v2 RDMA AllReduce + Fused Wide-Write (ZERO cudaMemcpy D2H/H2D!)
    void allreduce_and_wide_write(int layer, int T) {
        if (!rdma_zc_ok) { std::fprintf(stderr, "FATAL: the link buffers are not mapped for the GPU\n"); std::exit(56); }
        const double t0 = now_sec();
        rdma.exchange_inplace(static_cast<size_t>(T) * D_MODEL * sizeof(float));
        const double tr = now_sec() - t0; prof.rdma_s += tr;
        if (pf_prof.active) pf_prof.rdma_wait_s += tr;
        const double tw = now_sec();
        wide_next(layer, rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, T);
        if (pf_prof.active) { check_cuda(cudaStreamSynchronize(mst::main_st), "prof arww"); pf_prof.dense_shared_s += now_sec() - tw; }
    }

    static Top5Pack merge_top5(const Top5Pack& a, const Top5Pack& b) {
        int32_t ids[10]; float vals[10];
        for (int i = 0; i < 5; i++) {
            ids[i] = a.ids[i]; vals[i] = a.vals[i];
            ids[5 + i] = b.ids[i] + VOCAB_LOCAL; vals[5 + i] = b.vals[i];
        }
        Top5Pack out{}; bool used[10]{};
        for (int k = 0; k < 5; k++) {
            int best = -1;
            for (int j = 0; j < 10; j++) {
                if (used[j]) continue;
                if (best < 0 || vals[j] > vals[best] || (vals[j] == vals[best] && ids[j] < ids[best])) best = j;
            }
            used[best] = true; out.ids[k] = ids[best]; out.vals[k] = vals[best];
        }
        return out;
    }

    // Batched TP=2 LM Head for T = 1..4:
    // - Greedy (default): ultra-fast 60 B RDMA Top5Pack exchange
    // - Exact Full-Vocab Sampling or dump_full_logits: gathers ALL 262,144 FP32 logits onto Node 1
    //   via RoCE v2 RDMA (~25 us for T=1, ~85 us for T=4) -> ZERO 128/256 candidate truncation!
    void run_lm_head_batch_tp2_local(const __nv_bfloat16* d_x_batch, int T,
                                     bool use_sampling, float /*inv_temp*/,
                                     bool has_penalties, float rep_p, float pres_p, float freq_p,
                                     bool has_mask,
                                     std::vector<Top5Pack>& out_t5,
                                     std::vector<SamplePack>& /*out_s1*/,
                                     std::vector<SamplePack>& /*out_s2*/,
                                     bool dump_full_logits = false,
                                     int slot_id = 0) {
        double tl0 = now_sec();
        out_full(d_x_batch, T);
        uint32_t* pb_use = slot_prompt_bits(slot_id);
        int32_t* hc_use = slot_hist_counts(slot_id);
        if (has_penalties || has_mask) {
            for (int t = 0; t < T; t++) {
                gpu_apply_logit_penalties_v5(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL,
                                             has_penalties ? pb_use : nullptr,
                                             has_penalties ? hc_use : nullptr,
                                             rep_p, pres_p, freq_p,
                                             has_mask ? d_allowed_mask : nullptr);
            }
        }
        const bool need_full = (use_sampling || dump_full_logits);
        if (!need_full) {
            gpu_top5(d_logits_batch, VOCAB_LOCAL, T, d_top5_ids, d_top5_vals);
            Top5Pack mine[4]{}, peer[4]{};
            int32_t hi[20]; float hv[20];
            check_cuda(cudaMemcpy(hi, d_top5_ids, T * 5 * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h t5i");
            check_cuda(cudaMemcpy(hv, d_top5_vals, T * 5 * sizeof(float), cudaMemcpyDeviceToHost), "d2h t5v");
            for (int t = 0; t < T; t++) {
                std::memcpy(mine[t].ids, hi + t * 5, 20);
                std::memcpy(mine[t].vals, hv + t * 5, 20);
            }
            rdma.exchange(mine, peer, static_cast<size_t>(T) * sizeof(Top5Pack));
            out_t5.resize(T);
            for (int t = 0; t < T; t++) out_t5[t] = (node == 1) ? merge_top5(mine[t], peer[t]) : merge_top5(peer[t], mine[t]);
        } else {
            // Exact 262,144-vocab full-logits gather onto Node 1 over RoCE v2 RDMA (512 KB for T=1!)
            const size_t shard_bytes = static_cast<size_t>(T) * VOCAB_LOCAL * sizeof(float);
            if (node == 2) {
                check_cuda(cudaMemcpy(rdma.cur_tx(), d_logits_batch, shard_bytes, cudaMemcpyDeviceToHost), "d2h n2 log");
                rdma.exchange_asymmetric_chunk(nullptr, shard_bytes, nullptr, 0);
            } else {
                check_cuda(cudaMemcpy(h_logits_local.data(), d_logits_batch, shard_bytes, cudaMemcpyDeviceToHost), "d2h n1 log");
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, shard_bytes);
                const float* peer_f = reinterpret_cast<const float*>(rdma.last_rx());
                out_t5.resize(T);
                for (int t = 0; t < T; t++) {
                    float* dst = h_full_logits.data() + static_cast<size_t>(t) * VOCAB_SIZE;
                    std::memcpy(dst, h_logits_local.data() + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                    std::memcpy(dst + VOCAB_LOCAL, peer_f + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                    // Compute exact top-5 over all 262,144 logits
                    Top5Pack tp{};
                    for (int k = 0; k < 5; k++) { tp.ids[k] = 0; tp.vals[k] = -INFINITY; }
                    for (int i = 0; i < VOCAB_SIZE; i++) {
                        float v = dst[i];
                        if (v > tp.vals[4]) {
                            int pos = 4;
                            while (pos > 0 && v > tp.vals[pos - 1]) {
                                tp.vals[pos] = tp.vals[pos - 1];
                                tp.ids[pos] = tp.ids[pos - 1];
                                pos--;
                            }
                            tp.vals[pos] = v;
                            tp.ids[pos] = i;
                        }
                    }
                    out_t5[t] = tp;
                }
            }
        }
        prof.lm_head_s += (now_sec() - tl0);
    }

    DraftHead draft_head; canon::C12Store draft_store;
    struct DCand { int32_t id; float v; }; std::vector<std::vector<DCand>> dcand;       // node 1: candidates of the last draft pass, exact logits
    struct Draft { int tok = 0; float p = 0, q = 0, lead = 0; };      // lead: random choice only: how clearly it won its draw, log(second / first) of the race times, at most 8
    //           // p: the draft layer's own probability; q: that of the best other token
    // R09: the draft layer is too sure of itself. Chance that draft k is right given that all before it are, from numbers known while drafting: weights of a logistic function, fitted by study/mtp/fit_cal.py.
    // Only the length of the drafts depends on it, never an answer.
    static constexpr int CAL_F = 12; struct CalW { float w[MTP_DEPTH][CAL_F]; };
    struct CalS { float sum = 0, low = 0, lead = 8; };             // logarithms of the confidences so far: sum and smallest; smallest lead of a draw
    static float cal_conf(const CalW& c, int k, const Draft& d, CalS& s, float hit, float missed) {
        const float p = std::clamp(d.p, 1e-4f, 1.0f - 1e-6f), l = std::log(p), o = l - std::log1p(-p), r = std::log(std::clamp(d.q, 1e-6f, 1.0f) / p); const float* w = c.w[std::min(k, MTP_DEPTH - 1)];
        const float z = w[0] + w[1] * o + w[2] * s.sum + w[3] * s.low + w[4] * hit + w[5] * (k > 0 ? o : 0.0f) + w[6] * std::max(r, -14.0f) + w[7] * missed
                      + w[8] * d.lead + w[9] * std::min(d.lead, 1.0f) + w[10] * 0.1f * d.lead * o + w[11] * (k > 0 ? s.lead : 0.0f); s.lead = std::min(s.lead, d.lead); s.sum += l; s.low = std::min(s.low, l); return 1.0f / (1.0f + std::exp(-z));
    }
    // study switch /dev/shm/nc422_draft_cal: "0" plain product, "1" the table of the program, or 2 followed by MTP_DEPTH x CAL_F weights
    int cal_weights(bool sampled, CalW& out) {
        static double at = 0; static int mode = 1; static CalW f{}; if (now_sec() - at > 1.0) { at = now_sec(); mode = 1; if (FILE* h = study_open("/dev/shm/nc422_draft_cal", "r")) { if (std::fscanf(h, "%d", &mode) != 1) mode = 1; if (mode == 2) for (auto& r : f.w) for (float& x : r) if (std::fscanf(h, "%f", &x) != 1) mode = 0; std::fclose(h); } }
        if (mode == 2) out = f; else if (mode == 1) { static const CalW T[2] = {{
#include "r09_cal.inc"
        }}; out = T[sampled]; if (T[sampled].w[0][1] == 0.0f) return 0; } return mode;
    }
    FILE* dr_dump = nullptr; bool dr_dump_tried = false;           // study: one record per request and step (needs /dev/shm/nc422_dr_dump when the engine starts drafting)
    void dump_drafts(int users, bool sampled, float hit, float missed, const Draft* d, int kd, int accepted) {
        if (!dr_dump_tried) { dr_dump_tried = true; if (study_access("/dev/shm/nc422_dr_dump", F_OK) == 0) dr_dump = study_open("/dev/shm/nc422_dr.bin", "ab"); } if (!dr_dump || !kd) return;
        float r[6 + 3 * MTP_DEPTH] = {float(users), float(sampled), hit, missed, float(kd), float(accepted)}; for (int k = 0; k < kd; k++) { r[6 + k] = d[k].p; r[6 + MTP_DEPTH + k] = d[k].q; r[6 + 2 * MTP_DEPTH + k] = d[k].lead; } std::fwrite(r, sizeof(r), 1, dr_dump); std::fflush(dr_dump);
    }
    // proposal for position idx of an answer: same random numbers as the final choice will use
    // Random choice: a draft and the main model draw with the same numbers. The draft layer is only an estimate of the main model, so its own odds are too flat for the draw: raised to this power per depth
    // the two agree more often (study/bold/couple.py: +1.5 to +4 points). Drafts only, never an answer. Study switch /dev/shm/nc422_sharp: MTP_DEPTH numbers
    static float draft_sharp(int k) {
        static constexpr float S[MTP_DEPTH] = {1.5f, 2.0f, 2.25f, 2.5f, 2.5f, 2.5f}; static double at = 0; static float f[MTP_DEPTH];
        if (now_sec() - at > 1.0) { at = now_sec(); std::copy_n(S, MTP_DEPTH, f); if (FILE* h = study_open("/dev/shm/nc422_sharp", "r")) { float g[MTP_DEPTH]; int n = 0; while (n < MTP_DEPTH && std::fscanf(h, "%f", g + n) == 1) n++; if (n == MTP_DEPTH) std::copy_n(g, MTP_DEPTH, f); std::fclose(h); } }
        return f[std::min(k, MTP_DEPTH - 1)];
    }
    Draft choose_draft(int t, const std::vector<Top5Pack>& t5, const SamplerParams& sp, uint64_t seed, int64_t idx, double b) {      // b: draft_sharp
        std::vector<DCand> c;
        if (t < static_cast<int>(dcand.size())) c = dcand[t]; else for (int j = 0; j < 5; j++) if (t5[t].vals[j] > -INFINITY) c.push_back({t5[t].ids[j], t5[t].vals[j]});
        if (c.empty()) return {};
        std::sort(c.begin(), c.end(), [](const DCand& a, const DCand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); });
        const bool smp = sp.temperature > 1e-5f; const double it = smp ? 1.0 / sp.temperature : 1.0; size_t n = c.size();
        if (smp && sp.top_k > 0) n = std::min(n, static_cast<size_t>(sp.top_k));
        std::vector<float> p(n); std::vector<int32_t> id(n); double z = 0; for (size_t i = 0; i < n; i++) { p[i] = static_cast<float>(std::exp((c[i].v - c[0].v) * it)); id[i] = c[i].id; z += p[i]; }
        if (!smp) return {c[0].id, static_cast<float>(1.0 / z), n > 1 ? static_cast<float>(p[1] / z) : 0.0f};
        if (sp.min_p > 0) while (n > 1 && p[n - 1] < sp.min_p) z -= p[--n];
        if (sp.top_p > 0 && sp.top_p < 1) { double a = 0; size_t k = 0; while (k < n) { a += p[k++]; if (a >= sp.top_p * z) break; } n = k; z = a; }
        const std::vector<float> own(p.begin(), p.begin() + n); if (b != 1.0) for (size_t i = 0; i < n; i++) p[i] = static_cast<float>(std::exp((c[i].v - c[0].v) * it * b));
        const int32_t w = sample_at(id.data(), p.data(), n, seed, idx, id[0]); for (size_t i = 0; i < n; i++) if (id[i] == w) {
            double e1 = 1e300, e2 = 1e300; for (size_t j = 0; j < n; j++) { const double e = -std::log1p(-noise01(seed, idx, id[j])) / p[j]; (j == i ? e1 : e2) = j == i ? e : std::min(e2, e); }
            return {w, static_cast<float>(own[i] / z), i ? static_cast<float>(own[0] / z) : n > 1 ? static_cast<float>(own[1] / z) : 0.0f, static_cast<float>(std::clamp(std::log(e2 / std::max(e1, 1e-300)), 0.0, 8.0))}; }
        return {id[0], 0.0f};
    }
    // Least confidence (product along the draft) worth a place in the next pass. Every token costs expert reads, fewer the more tokens already share them.
    static constexpr float DRAFT_THR[4] = {0.12f, 0.24f, 0.28f, 0.28f};      // for calibrated confidences; measured with a20 (0.22, 0.40, 0.48, 0.50 without calibration)
                     // 1, 2-4, 5-8, 9-16 requests
    float draft_thr(int users) {
        static double at = 0; static float f[4] = {DRAFT_THR[0], DRAFT_THR[1], DRAFT_THR[2], DRAFT_THR[3]};
        if (now_sec() - at > 1.0) { at = now_sec(); std::copy_n(DRAFT_THR, 4, f); if (FILE* h = study_open("/dev/shm/nc422_draft_thr", "r")) { float g[4]; if (std::fscanf(h, "%f %f %f %f", g, g + 1, g + 2, g + 3) == 4) std::copy_n(g, 4, f); std::fclose(h); } }      // study switch
        return f[users <= 1 ? 0 : users <= 4 ? 1 : users <= 8 ? 2 : 3];
    }
    // price of a draft token in the next pass, of a draft pass and of each request in it, in tokens the engine could have made in that time: speed x milliseconds. Study switch /dev/shm/nc422_draft_stop: factor for the pass, 0 = off
    void draft_price(int users, float& row, float& pass, float& tok) {
        static const float P[4][3] = {{0.18f, 0.053f, 0.0036f}, {0.30f, 0.17f, 0.0082f}, {0.35f, 0.26f, 0.0115f}, {0.40f, 0.38f, 0.0148f}}; static double at = 0; static float f = 1;
        if (now_sec() - at > 1.0) { at = now_sec(); f = 1; if (FILE* h = study_open("/dev/shm/nc422_draft_stop", "r")) { if (std::fscanf(h, "%f", &f) != 1) f = 1; std::fclose(h); } }
        const float* p = P[users <= 1 ? 0 : users <= 4 ? 1 : users <= 8 ? 2 : 3]; row = p[0]; pass = p[1] * f; tok = p[2];
    }
    // Copied drafts (copy_draft.hpp). Study switch /dev/shm/nc422_copy: "0" off, or: shortest match, longest copy
    uint64_t cp_n = 0, cp_tok = 0, cp_acc = 0; int cp_min = 16, cp_max = DRAFT_MAX;
    void copy_cfg() { static double at = 0; if (now_sec() - at < 1.0) return; at = now_sec(); int a = 16, b = DRAFT_MAX; if (FILE* f = study_open("/dev/shm/nc422_copy", "r")) { const int k = std::fscanf(f, "%d %d", &a, &b); if (k < 1) a = 16; if (k < 2) b = DRAFT_MAX; std::fclose(f); } cp_min = a; cp_max = std::clamp(b, 1, DRAFT_MAX); }
    int copy_len(int m) const { return !cp_min || m < cp_min ? 0 : std::min(cp_max, m >= CopyDraft::FULL ? DRAFT_MAX : m >= 24 ? 32 : 20); }
    void count_copy(int kd, int accepted) { cp_n++; cp_tok += kd; cp_acc += accepted; if (cp_n % 100 == 0) { std::printf("[COPY] %llu copied drafts, %.1f tokens each, %.1f right\n", (unsigned long long)cp_n, double(cp_tok) / cp_n, double(cp_acc) / cp_n); std::fflush(stdout); } }
    // the draft layer has gone to its end and agrees with a shorter match: the copy goes on. Returns the new length
    int copy_on(CopyDraft& cp, int m, int p, Draft* d, int kd, int lim) {
        if (!cp_min || m < CopyDraft::G || kd < MTP_DEPTH || lim <= kd) return kd; int t[DRAFT_MAX]; const int n = cp.copy(p, std::min({lim, cp_max, 14}), t); if (n <= kd) return kd;
        for (int k = 0; k < kd; k++) if (t[k] != d[k].tok) return kd; for (int k = kd; k < n; k++) d[k] = Draft{t[k], 0.9f, -1.0f}; return n;
    }
    struct { uint64_t n[10] = {}, ok[10] = {}, steps = 0, drafts = 0, acc = 0; } dstat;
    void count_drafts(const Draft* d, int kd, int accepted) {
        float c = 1; for (int k = 0; k < kd; k++) { c *= d[k].p; const int b = std::min(9, static_cast<int>(c * 10)); dstat.n[b]++; dstat.ok[b] += k < accepted; }
        dstat.steps++; dstat.drafts += kd; dstat.acc += accepted;
        if (dstat.steps % 400 == 0) { std::printf("[DRAFTS] per step: proposed %.2f accepted %.2f | accepted share by confidence:", double(dstat.drafts) / 400, double(dstat.acc) / 400); for (int b = 0; b < 10; b++) std::printf(" .%d:%.2f(%llu)", b, dstat.n[b] ? double(dstat.ok[b]) / dstat.n[b] : 0.0, (unsigned long long)dstat.n[b]); std::printf("\n"); std::fflush(stdout); dstat = {}; }
    }
    // Output rules (rule_guard.hpp). Node 1 holds the rules and decides; node 2 only learns which rows need the values of the complete layer. Passes without such a request do nothing here.
    NcTok* rule_table = nullptr; RuleSlot* rule_of[MAX_CONC_SLOTS] = {}; int rule_next[MAX_MULTI_T] = {}, rule_pick[MAX_MULTI_T] = {}; bool rule_row[MAX_MULTI_T] = {}, rule_have = false; uint64_t rule_n = 0, rule_n_full = 0;
    static_assert(MAX_MULTI_T <= RuleSlot::ROWS && VOCAB_SIZE == RuleSlot::V, "rule rows");
    void init_rules() {
        const char* fn = std::getenv("NC422_GRAMMAR_TABLE"); if (node != 1 || !fn || !*fn) return; char err[300] = {};
        rule_table = nc_tok_open(fn, err, sizeof err); if (!rule_table) { std::fprintf(stderr, "output rules: %s\n", err); std::exit(58); }
        std::printf("[Node 1] output rules ready\n");
    }
    // {"grammar_file": staged text, "grammar_scope": "whole" | "after"}. false: the request must be refused, err says why. Options of single requests (RowOpts):
    // {"bias_ids": [...], "bias_vals": [...], "min_tokens": n, "stop_ids": [...], "think_budget": n, "logprobs": k}
    bool load_rule(const std::string& line, std::shared_ptr<RuleSlot>& out, std::string& err) {
        RowOpts o; o.min_tokens = extract_int(line, "min_tokens", 0); o.think = extract_int(line, "think_budget", -1); o.logprobs = extract_int(line, "logprobs", -1); o.stops = extract_int_array(line, "stop_ids"); o.force = extract_int_array(line, "force_tokens"); o.force_draft = std::max(0, extract_int(line, "force_draft", 15)); o.experts = extract_bool(line, "experts", false); for (int t : o.force) if (t < 0 || t >= VOCAB_SIZE) { err = "bad options"; return false; }
        const auto bi = extract_int_array(line, "bias_ids"); const auto bv = extract_num_array(line, "bias_vals"); if (bi.size() != bv.size() || o.logprobs > 100) { err = "bad options"; return false; }
        for (size_t i = 0; i < bi.size(); i++) { if (bi[i] < 0 || bi[i] >= VOCAB_SIZE || !std::isfinite(bv[i])) { err = "bad options"; return false; } o.bias.push_back({bi[i], bv[i]}); }
        o.some = line.find("\"allow_ids\"") != std::string::npos; o.allow = extract_int_array(line, "allow_ids"); o.lp_ids = extract_int_array(line, "lp_ids"); for (int t : o.lp_ids) if (t < 0 || t >= VOCAB_SIZE) { err = "bad options"; return false; }
        std::vector<int> b; for (int t : extract_int_array(line, "bad_ids")) if (t >= 0) b.push_back(t); else { if (!b.empty()) o.bad.push_back(b); b.clear(); }      // sequences, each followed by -1
        o.rep = extract_float(line, "repetition_penalty", 1.0f); o.pres = extract_float(line, "presence_penalty", 0.0f); o.freq = extract_float(line, "frequency_penalty", 0.0f); if (!(o.rep > 0) || !std::isfinite(o.rep) || !std::isfinite(o.pres) || !std::isfinite(o.freq)) { err = "bad options"; return false; }
        if (!load_grammar(line, out, err)) return false;
        if (o.any()) { if (!out) out = RuleSlot::plain(); out->options(std::move(o), load_job_tokens(line)); }
        return true;
    }
    static std::vector<float> extract_num_array(const std::string& s, const std::string& key) {
        std::vector<float> v; size_t p = s.find("\"" + key + "\""); if (p == std::string::npos || (p = s.find('[', p)) == std::string::npos) return v; const size_t e = s.find(']', p); if (e == std::string::npos) return v;
        const char *c = s.c_str() + p + 1, *end = s.c_str() + e; while (c < end) { while (c < end && (*c == ' ' || *c == ',')) c++; if (c >= end) break; char* n = nullptr; const float x = std::strtof(c, &n); if (n == c) break; v.push_back(x); c = n; } return v;
    }
    // tests ("experts": true): chosen experts of row `row` in the last pass of this kind (1 decoding, 2 long prompts, 3 short prompts): 36 x 10 numbers
    std::string xp_info(const RuleSlot* r, int kind, int row) const {
        if (!r || !r->opt.experts) return ""; std::string o = ",\"exp\":["; for (int l = 0; l < 36; l++) { const auto& v = exp_runner.xp[kind][l]; if (v.size() < static_cast<size_t>(row + 1) * 10) return ""; for (int j = 0; j < 10; j++) { if (l || j) o += ","; o += std::to_string(v[static_cast<size_t>(row) * 10 + j]); } } return o + "]";
    }
    static std::string lp_info(const RuleSlot* r) {      // of the token that was committed last
        if (!r || r->opt.logprobs < 0) return ""; auto num = [](float v) { return std::isfinite(v) ? v : -9999.0f; }; std::ostringstream o; o.precision(9); o << ",\"lp\":" << num(r->said.own) << ",\"lp_rank\":" << r->said.rank << ",\"lp_top\":["; bool first = true;
        for (const auto& [i, v] : r->said.top) { o << (first ? "[" : ",[") << i << "," << num(v) << "]"; first = false; } o << "]"; if (!r->said.raw.empty()) { o << ",\"raw\":["; for (size_t i = 0; i < r->said.raw.size(); i++) o << (i ? "," : "") << r->said.raw[i]; o << "]"; } return o.str();
    }
    bool load_grammar(const std::string& line, std::shared_ptr<RuleSlot>& out, std::string& err) {
        if (line.find("\"grammar_file\"") == std::string::npos) return true;
        const std::string fn = staged_input(line, "grammar_file"); std::ifstream f(fn, std::ios::binary); if (fn.empty() || !f) { err = "grammar_file cannot be read"; return false; }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); const bool after = extract_str(line, "grammar_scope") == "after";
        out = RuleSlot::make(rule_table, text, after, after ? load_job_tokens(line) : std::vector<int>{}, err); for (char& c : err) if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 32) c = '\'';
        return out != nullptr;
    }
    static std::string rule_info(RuleSlot* r) {
        if (r && !r->opt.force.empty()) return ",\"quick_choice\":{\"best\":" + std::to_string(r->q_best) + ",\"best_wrong\":" + std::to_string(r->q_best_bad) + ",\"drawn\":" + std::to_string(r->q_drawn) + ",\"drawn_wrong\":" + std::to_string(r->q_drawn_bad) + "}";
        if (!r || !r->grammar()) return ""; std::ostringstream o; o << ",\"grammar\":{\"applied\":" << (r->applied() ? "true" : "false") << ",\"complete\":" << (r->complete() ? "true" : "false") << ",\"rows\":" << r->n_rows << ",\"rows_full\":" << r->n_full << ",\"mask_ms\":" << r->mask_ms << ",\"mask_ms_max\":" << r->mask_ms_max << "}"; return o.str();
    }
    // Values of the complete output layer (after penalties) for rows a .. a+n-1 of the pass, all tokens to node 1. Both nodes call it.
    void rule_values(const __nv_bfloat16* x, const FwdMultiHdr& h, int a, int n) {
        out_full(x + static_cast<size_t>(a) * D_MODEL, n);
        for (int t = 0; t < n; t++) if (const int sid = h.slot_of[a + t]; h.flags_s[sid] & 8u) gpu_apply_logit_penalties_v5(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL, slot_prompt_bits(sid), slot_hist_counts(sid), h.rep_s[sid], h.pres_s[sid], h.freq_s[sid], nullptr);
        const int most = std::max(1, static_cast<int>(rdma.buf_bytes / (static_cast<size_t>(VOCAB_LOCAL) * sizeof(float))));
        for (int o = 0; o < n; o += most) {
            const int c = std::min(most, n - o); const size_t bytes = static_cast<size_t>(c) * VOCAB_LOCAL * sizeof(float); const float* mine = d_logits_batch + static_cast<size_t>(o) * VOCAB_LOCAL;
            if (node == 2) { check_cuda(cudaMemcpy(rdma.cur_tx(), mine, bytes, cudaMemcpyDeviceToHost), "rule n2"); rdma.exchange_asymmetric_chunk(nullptr, bytes, nullptr, 0); continue; }
            check_cuda(cudaMemcpy(h_logits_local.data(), mine, bytes, cudaMemcpyDeviceToHost), "rule n1"); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, bytes); const float* peer = reinterpret_cast<const float*>(rdma.last_rx());
            for (int t = 0; t < c; t++) { float* d = h_full_logits.data() + static_cast<size_t>(a + o + t) * VOCAB_SIZE; std::memcpy(d, h_logits_local.data() + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float)); std::memcpy(d + VOCAB_LOCAL, peer + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float)); }
        }
    }
    void rule_pass(const __nv_bfloat16* x, const FwdMultiHdr& h, bool need_full, const std::vector<Top5Pack>& t5) {
        rule_have = false; const int T = h.T; bool any = false; for (int t = 0; t < T; t++) any |= (h.flags_s[h.slot_of[t]] & RULE_FLAG) != 0;
        if (!any) return;
        const bool quick = pick_ok && h.quick == 1, there = need_full && !quick;      // there: the pass has collected all values on node 1 already. The same on both nodes, like pick_ok
        RowSet want; static_assert(std::is_trivially_copyable_v<RowSet> && MAX_MULTI_T <= RuleSlot::ROWS); RuleRow q[MAX_MULTI_T]; int top[MAX_MULTI_T];
        if (node == 1) {
            for (int t = 0, first = 0; t < T; t++) {
                const int sid = h.slot_of[t]; if (t && h.slot_of[t - 1] != sid) first = t; const bool rnd = (h.flags_s[sid] & 2u) != 0; rule_row[t] = (h.flags_s[sid] & RULE_FLAG) != 0;
                top[t] = t5[t].ids[0]; rule_pick[t] = !rnd ? top[t] : quick ? pick_tok[t] : -1;      // -1: not chosen yet, counts as not allowed
                if (rule_row[t]) q[t] = RuleRow{rule_of[sid], t - first, rule_next[t], rnd, h.sp_s[sid], h.seed_s[sid], h.idx_s[sid] + (t - first)};
            }
            want = rule_first(q, T, top, rule_pick); rule_n += T; rule_n_full += want.count();
        }
        if (!there) {
            if (node == 1) { std::memcpy(rdma.cur_tx(), &want, sizeof want); rdma.exchange_asymmetric_chunk(nullptr, sizeof want, nullptr, 0); } else { rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, sizeof want); std::memcpy(&want, rdma.last_rx(), sizeof want); }
            for (int a = 0; a < T;) { if (!want[static_cast<size_t>(a)]) { a++; continue; } int n = 1; while (a + n < T && want[static_cast<size_t>(a + n)]) n++; rule_values(x, h, a, n); a += n; }
        }
        if (node == 1) { rule_second(q, T, want, [&](int t) { return h_full_logits.data() + static_cast<size_t>(t) * VOCAB_SIZE; }, rule_pick); rule_have = true; }
    }
    void rule_apply(int T, int* out) const { if (rule_have) for (int t = 0; t < T; t++) if (rule_row[t]) out[t] = rule_pick[t]; }      // may be negative: RuleSlot::FAIL

    // Final choices of every row of a verification pass
    void choose_rows(int T, const std::vector<Top5Pack>& t5, const SamplerParams* sp, const uint64_t* seed, const int64_t* idx, const bool* smp, int* out) {
        if (pick_ok && pick_quick == 1) { for (int t = 0; t < T; t++) out[t] = smp[t] ? pick_tok[t] : t5[t].ids[0]; rule_apply(T, out); return; }
        int ns = 0; for (int t = 0; t < T; t++) ns += smp[t];             // R09: waking the threads takes up to 1 ms, so only when there is work for them
        #pragma omp parallel for schedule(dynamic) if (ns > 1) num_threads(std::clamp(ns, 1, 16))
        for (int t = 0; t < T; t++) out[t] = smp[t] ? sample_at(build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(t) * VOCAB_SIZE, VOCAB_SIZE, sp[t]), seed[t], idx[t]) : t5[t].ids[0];
        if (pick_have) for (int t = 0; t < T; t++) if (smp[t] && pick_tok[t] >= 0) pick_cmp++, pick_bad += pick_tok[t] != out[t];      // whenever the complete method runs, it also checks the quick choices of that pass
        if (pick_have) for (int t = 0; t < T; t++) if (smp[t] && pick_tok[t] >= 0 && pick_tok[t] != out[t]) { std::fprintf(stderr, "[PICK] WRONG row %d: %d, complete method %d\n", t, pick_tok[t], out[t]); }
        rule_apply(T, out);
    }
    int pick_quick = 1;
    int pick_mode() { static double at = 0; if (now_sec() - at > 1.0) { at = now_sec(); int v = 1; if (FILE* f = study_open("/dev/shm/nc422_pick", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 1; std::fclose(f); } pick_quick = v; } return pick_quick; }      // study switch
    // file: "NCDH0001", int32 k, int32 0, then BF16 A [k][5632] and B [k][5632]
    void init_draft_head() {
        const char* fn = std::getenv("NC422_DRAFT_HEAD"); FILE* f = fn && *fn ? std::fopen(fn, "rb") : nullptr; char mg[8]; int32_t h[2] = {0, 0};
        if (!f) { std::printf("[Node %d] quick draft output layer: no file, complete layer used\n", node); return; }
        if (std::fread(mg, 1, 8, f) != 8 || std::memcmp(mg, "NCDH0001", 8) || std::fread(h, 4, 2, f) != 2 || h[0] < 64 || h[0] > 1024 || h[0] % 64) { std::fprintf(stderr, "bad draft head file\n"); std::exit(56); }
        const int k = h[0]; std::vector<uint16_t> a(static_cast<size_t>(k) * D_MODEL), b(a.size()), wa(static_cast<size_t>(VOCAB_LOCAL) * k);
        if (std::fread(a.data(), 2, a.size(), f) != a.size() || std::fread(b.data(), 2, b.size(), f) != b.size()) { std::fprintf(stderr, "short draft head file\n"); std::exit(56); }
        std::fclose(f);
        static_assert(VOCAB_LOCAL == DH_ROWS, "vocab"); std::vector<float> y(static_cast<size_t>(64) * VOCAB_LOCAL);
        for (int i = 0; i < k; i += 64) {
            check_cuda(cudaMemcpy(d_x, a.data() + static_cast<size_t>(i) * D_MODEL, 64 * D_MODEL * 2, cudaMemcpyHostToDevice), "dh a");
            out_full(d_x, 64);
            check_cuda(cudaMemcpy(y.data(), d_logits_batch, y.size() * 4, cudaMemcpyDeviceToHost), "dh y");
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < VOCAB_LOCAL; r++) for (int j = 0; j < 64; j++) { uint32_t u; std::memcpy(&u, &y[static_cast<size_t>(j) * VOCAB_LOCAL + r], 4); wa[static_cast<size_t>(r) * k + i + j] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
        }
        draft_store.slab = 0; if (draft_head.half = canon::head_mat() != nullptr) draft_head.A = canon::rough_load(wa.data(), VOCAB_LOCAL, k); else draft_head.A = draft_store.add(wa.data(), VOCAB_LOCAL, k, false); draft_head.B = draft_store.add(b.data(), k, D_MODEL, false); draft_head.alloc(k, MAX_MULTI_T);
        std::printf("[Node %d] quick draft output layer: rank %d, %.1f MB\n", node, k, draft_store.bytes12 / 1e6);
    }

    // Batched TP=2 LM Head for Multi-Slot Concurrent Decode / MTP Verify (T = 1..16, independent per-slot penalties & sampling!)
    // R09: random choices of all rows from the values of both nodes (after penalties). false: some row cannot be decided this way, the complete method follows
    PickRow* d_pick_row = nullptr; PickHead* d_pick = nullptr; bool pick_ok = false, pick_have = false; int pick_tok[MAX_MULTI_T] = {}; uint64_t pick_n = 0, pick_open = 0, pick_rows_n = 0, pick_rows_open = 0, pick_cmp = 0, pick_bad = 0;      // passes, passes with an undecided row; rows with random choice, undecided ones, quick choices compared with the complete method, wrong ones
    bool pick_rows(const FwdMultiHdr& h, const std::vector<Top5Pack>& t5) {
        const int T = h.T; PickRow r[MAX_MULTI_T]; int64_t ix[MAX_MULTI_T]; int nl = 0, first = 0;
        for (int t = 0; t < T; t++) {
            const int sid = h.slot_of[t]; if (t && h.slot_of[t - 1] != sid) first = t; ix[t] = h.idx_s[sid] + (t - first);
            if (h.flags_s[sid] & 2u) r[t] = pick_row(h.sp_s[sid], h.seed_s[sid], ix[t], VOCAB_SIZE, nl); else { r[t] = PickRow{}; r[t].li = -1; }
        }
        // heads of T rows, then the lists of the rows that need one
        if (!d_pick) { check_cuda(cudaMalloc(&d_pick_row, MAX_MULTI_T * sizeof(PickRow)), "pick"); check_cuda(cudaMalloc(&d_pick, MAX_MULTI_T * (sizeof(PickHead) + PICK_CAP * sizeof(PickCand))), "pick"); }
        PickCand* dl = reinterpret_cast<PickCand*>(d_pick + T); const size_t bytes = T * sizeof(PickHead) + static_cast<size_t>(nl) * PICK_CAP * sizeof(PickCand);
        check_cuda(cudaMemcpy(d_pick_row, r, T * sizeof(PickRow), cudaMemcpyHostToDevice), "pick h2d");
        pick_kernel<<<T, 1024, 0, mst::main_st>>>(d_logits_batch, d_top5_vals, d_pick_row, VOCAB_LOCAL, node == 1 ? 0 : VOCAB_LOCAL, d_pick, dl);
        if (node == 2) {
            check_cuda(cudaMemcpy(rdma.cur_tx(), d_pick, bytes, cudaMemcpyDeviceToHost), "pick n2"); rdma.exchange_asymmetric_chunk(nullptr, bytes, nullptr, 0);
            rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, 4); int32_t ok; std::memcpy(&ok, rdma.last_rx(), 4); return ok != 0;
        }
        static std::vector<uint8_t> mine(MAX_MULTI_T * (sizeof(PickHead) + PICK_CAP * sizeof(PickCand))); check_cuda(cudaMemcpy(mine.data(), d_pick, bytes, cudaMemcpyDeviceToHost), "pick n1");
        rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, bytes); const uint8_t* b[2] = {mine.data(), rdma.last_rx()}; int32_t ok = 1;
        for (int t = 0; t < T; t++) {
            const int sid = h.slot_of[t]; if (!(h.flags_s[sid] & 2u)) { pick_tok[t] = t5[t].ids[0]; continue; }
            const PickHead* H[2]; const PickCand* L[2]; for (int n = 0; n < 2; n++) { H[n] = reinterpret_cast<const PickHead*>(b[n]) + t; L[n] = reinterpret_cast<const PickCand*>(b[n] + T * sizeof(PickHead)) + static_cast<size_t>(std::max(0, r[t].li)) * PICK_CAP; }
            pick_tok[t] = pick_decide(h.sp_s[sid], h.seed_s[sid], ix[t], VOCAB_SIZE, t5[t].ids[0], t5[t].vals[0], t5[t].vals[1] == t5[t].vals[0], H, L); pick_rows_n++; if (pick_tok[t] < 0) { ok = 0; pick_rows_open++; }
        }
        std::memcpy(rdma.cur_tx(), &ok, 4); rdma.exchange_asymmetric_chunk(nullptr, 4, nullptr, 0);
        pick_have = true; pick_n++; pick_open += !ok; if (pick_n % 1000 == 0) { std::printf("[PICK] %llu passes, %llu needed the complete method | %llu random rows: %llu decided quickly, %llu undecided | %llu quick choices compared with the complete method, %llu wrong\n", (unsigned long long)pick_n, (unsigned long long)pick_open, (unsigned long long)pick_rows_n, (unsigned long long)(pick_rows_n - pick_rows_open), (unsigned long long)pick_rows_open, (unsigned long long)pick_cmp, (unsigned long long)pick_bad); std::fflush(stdout); }
        return ok != 0;
    }

    // R09: random choice in two passes over parts of the weights (r09_head.cuh, r09_pick.hpp): temperature and min_p, no other limits, no penalties. The same decision on both nodes. false: the complete product must decide
    uint64_t dw_n = 0, dw_open = 0, dw_rows = 0, dw_look = 0;
    bool head_draw(const __nv_bfloat16* x, const FwdMultiHdr& h, std::vector<Top5Pack>& out) {
        const int T = h.T; const uint32_t base = node == 1 ? 0 : VOCAB_LOCAL; canon::HeadAsk a[MAX_MULTI_T]; int64_t ix[MAX_MULTI_T]; int first = 0;
        for (int t = 0; t < T; t++) {
            const int sid = h.slot_of[t]; if (t && h.slot_of[t - 1] != sid) first = t; ix[t] = h.idx_s[sid] + (t - first); const SamplerParams& sp = h.sp_s[sid]; const bool on = (h.flags_s[sid] & 2u) && sp.temperature > 1e-5f;
            if (on && !draw_ok(sp, VOCAB_SIZE)) return false;
            a[t] = canon::HeadAsk{pick_mix(pick_mix(h.seed_s[sid]) ^ static_cast<uint64_t>(ix[t])), on ? sp.temperature : 0.0f, !on ? 0.0f : sp.min_p > 0 ? static_cast<float>(-std::log(static_cast<double>(sp.min_p))) : INFINITY, on, 0};
        }
        canon::head_draw_first(x, T, d_logits_batch); check_cuda(cudaStreamSynchronize(mst::main_st), "draw 1");
        const int M = canon::HEAD_DRAW_MSG, C = canon::HEAD_DRAW_CAP, use = head_mode() != 0; float mine[MAX_MULTI_T * canon::HEAD_DRAW_MSG], need[MAX_MULTI_T]; canon::head_draw_offer(a, base, mine);
        int32_t* tx = reinterpret_cast<int32_t*>(rdma.cur_tx()); tx[0] = use; std::memcpy(tx + 4, mine, T * M * 4); rdma.exchange_inplace(16 + T * M * 4); const int32_t* rx = reinterpret_cast<const int32_t*>(rdma.last_rx()); if (!use || !rx[0]) return false;
        float peer[MAX_MULTI_T * canon::HEAD_DRAW_MSG]; std::memcpy(peer, rx + 4, T * M * 4); canon::HeadCand c[MAX_MULTI_T * canon::HEAD_DRAW_CAP], q[MAX_MULTI_T * canon::HEAD_DRAW_CAP]; int n[MAX_MULTI_T] = {}, m[MAX_MULTI_T]; uint32_t looked = 0; std::memset(c, 0, sizeof c);
        const int ok = canon::head_draw_list(x, a, base, node == 1 ? mine : peer, node == 1 ? peer : mine, d_logits_batch, need, c, n, looked); const size_t nb = T * sizeof(int), cb = static_cast<size_t>(T) * C * sizeof(canon::HeadCand);
        tx = reinterpret_cast<int32_t*>(rdma.cur_tx()); tx[0] = ok; std::memcpy(tx + 4, n, nb); std::memcpy(reinterpret_cast<uint8_t*>(tx + 4) + nb, c, cb); rdma.exchange_inplace(16 + nb + cb); rx = reinterpret_cast<const int32_t*>(rdma.last_rx()); std::memcpy(m, rx + 4, nb); std::memcpy(q, reinterpret_cast<const uint8_t*>(rx + 4) + nb, cb);
        bool sure = ok && rx[0]; out.assign(T, Top5Pack{}); int tok[MAX_MULTI_T];
        for (int t = 0; t < T && sure; t++) {
            PickCand l[2 * canon::HEAD_DRAW_CAP]; int k = 0; for (int i = 0; i < n[t]; i++) l[k++] = PickCand{static_cast<int32_t>(c[t * C + i].row + base), c[t * C + i].v}; for (int i = 0; i < m[t]; i++) l[k++] = PickCand{static_cast<int32_t>(q[t * C + i].row + (VOCAB_LOCAL - base)), q[t * C + i].v};
            const int sid = h.slot_of[t]; int32_t id; float v; tok[t] = draw_decide(h.sp_s[sid], a[t].on, h.seed_s[sid], ix[t], l, k, need[t], canon::HEAD_DRAW_D, id, v); sure = tok[t] >= 0;
            for (int j = 0; j < 5; j++) { out[t].ids[j] = 0; out[t].vals[j] = -INFINITY; } out[t].ids[0] = id; out[t].vals[0] = v;
        }
        dw_n++; dw_open += !sure; dw_rows += T; dw_look += looked; if (dw_n % 1000 == 0) { std::printf("[DRAW] %llu passes with random choices in two steps, %llu needed the complete product | %.1f of the %d local rows looked at per token | %llu choices compared, %llu wrong\n", (unsigned long long)dw_n, (unsigned long long)dw_open, double(dw_look) / dw_rows, VOCAB_LOCAL, (unsigned long long)pick_cmp, (unsigned long long)pick_bad); std::fflush(stdout); }
        if (sure) { std::copy_n(tok, T, pick_tok); pick_ok = pick_have = true; } return sure;
    }

    void run_lm_head_multi_local(const __nv_bfloat16* d_x_batch, int T, bool need_full,
                                 const uint8_t* slot_of, const uint32_t* flags_s,
                                 const float* rep_s, const float* pres_s, const float* freq_s,
                                 std::vector<Top5Pack>& out_t5, bool quick = false, const FwdMultiHdr* fs = nullptr) {
        double tl0 = now_sec(); pick_ok = pick_have = false;
        if (quick && !need_full && draft_head.on()) {              // drafts only: see draft_head.cuh
            int32_t id[MAX_MULTI_T]; float v[MAX_MULTI_T];
            draft_head.run(mat(global_ids[3]), d_x_batch, T, d_logits_batch, id, v);
            if (study_access("/dev/shm/nc422_dh_check", F_OK) == 0) {    // study switch: compare with the complete layer
                out_full(d_x_batch, T); gpu_top5(d_logits_batch, VOCAB_LOCAL, T, d_top5_ids, d_top5_vals);
                int32_t hi[MAX_MULTI_T * 5]; float hv[MAX_MULTI_T * 5]; check_cuda(cudaMemcpy(hi, d_top5_ids, T * 20, cudaMemcpyDeviceToHost), "dhc"); check_cuda(cudaMemcpy(hv, d_top5_vals, T * 20, cudaMemcpyDeviceToHost), "dhc");
                static uint64_t n = 0, same = 0; static double dv = 0; for (int t = 0; t < T; t++) { n++; same += hi[t * 5] == id[t]; if (hi[t * 5] == id[t]) dv = std::max(dv, static_cast<double>(std::fabs(hv[t * 5] - v[t]))); if (n % 500 == 0) { std::printf("[DRAFTHEAD] rows %llu, same local best %llu, largest logit difference %.4f\n", (unsigned long long)n, (unsigned long long)same, dv); std::fflush(stdout); } }
            }
            const size_t nc = static_cast<size_t>(T) * DH_CAP; std::vector<float> a(nc * 2), b(nc * 2);
            std::memcpy(a.data(), draft_head.h_cand, nc * 4); std::memcpy(a.data() + nc, draft_head.h_val, nc * 4);
            rdma.exchange(a.data(), b.data(), nc * 8);
            out_t5.assign(T, Top5Pack{}); dcand.assign(T, {});
            if (node == 1) for (int t = 0; t < T; t++) for (int w = 0; w < 2; w++) for (int c = 0; c < DH_CAP; c++) {
                const float* q = w ? b.data() : a.data(); int32_t r; std::memcpy(&r, q + t * DH_CAP + c, 4); const float x = q[nc + t * DH_CAP + c];
                if (x > -INFINITY) dcand[t].push_back({r + (w ? VOCAB_LOCAL : 0), x});
            }
            prof.lm_head_s += (now_sec() - tl0);
            return;
        }
        std::vector<Top5Pack> two;                                  // R09: greedy tokens without penalties: two passes over parts of the weights
        if (!need_full && fs && canon::head_mat()) {
            bool plain = true; for (int t = 0; t < T; t++) plain &= !(flags_s[slot_of[t]] & 8u);
            if (plain && head_greedy(d_x_batch, T, two)) { if (hg_use != 2) { out_t5 = two; prof.lm_head_s += (now_sec() - tl0); return; } } else two.clear();
        }
        bool drawn = false;
        if (need_full && fs && fs->quick && canon::head_mat()) {
            bool plain = true; for (int t = 0; t < T; t++) plain &= !(flags_s[slot_of[t]] & 8u);
            if (plain && head_draw(d_x_batch, *fs, two)) { if (fs->quick == 1) { out_t5 = two; prof.lm_head_s += (now_sec() - tl0); return; } drawn = true; } else two.clear();
        }
        out_full(d_x_batch, T);
        for (int t = 0; t < T; t++) {
            int sid = slot_of[t];
            if ((flags_s[sid] & 8u) != 0) {
                gpu_apply_logit_penalties_v5(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL,
                                             slot_prompt_bits(sid), slot_hist_counts(sid),
                                             rep_s[sid], pres_s[sid], freq_s[sid], nullptr);
            }
        }
        const bool pick = need_full && fs && fs->quick;                      // R09: exchange the few tokens that can win instead of all values
        if (!need_full || pick) {
            gpu_top5(d_logits_batch, VOCAB_LOCAL, T, d_top5_ids, d_top5_vals);
            Top5Pack mine[MAX_MULTI_T]{}, peer[MAX_MULTI_T]{};
            int32_t hi[MAX_MULTI_T * 5]; float hv[MAX_MULTI_T * 5];
            check_cuda(cudaMemcpy(hi, d_top5_ids, T * 5 * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m t5i");
            check_cuda(cudaMemcpy(hv, d_top5_vals, T * 5 * sizeof(float), cudaMemcpyDeviceToHost), "d2h m t5v");
            for (int t = 0; t < T; t++) {
                std::memcpy(mine[t].ids, hi + t * 5, 20);
                std::memcpy(mine[t].vals, hv + t * 5, 20);
            }
            rdma.exchange(mine, peer, static_cast<size_t>(T) * sizeof(Top5Pack));
            out_t5.resize(T);
            for (int t = 0; t < T; t++) out_t5[t] = (node == 1) ? merge_top5(mine[t], peer[t]) : merge_top5(peer[t], mine[t]);
            for (size_t t = 0; t < two.size(); t++) { hg_cmp++; if (two[t].ids[0] != out_t5[t].ids[0]) { hg_bad++; std::fprintf(stderr, "[HEAD] WRONG: %d, complete product %d\n", two[t].ids[0], out_t5[t].ids[0]); } }
            if (pick && !drawn) pick_ok = pick_rows(*fs, out_t5);
        }
        if (need_full && !(pick_ok && fs->quick == 1)) {
            const int max_chunk_t = std::max(1, static_cast<int>(rdma.buf_bytes / (static_cast<size_t>(VOCAB_LOCAL) * sizeof(float))));
            if (node == 1) out_t5.resize(T);
            for (int t_off = 0; t_off < T; t_off += max_chunk_t) {
                const int tc = std::min(max_chunk_t, T - t_off);
                const size_t shard_bytes = static_cast<size_t>(tc) * VOCAB_LOCAL * sizeof(float);
                if (node == 2) {
                    check_cuda(cudaMemcpy(rdma.cur_tx(), d_logits_batch + static_cast<size_t>(t_off) * VOCAB_LOCAL, shard_bytes, cudaMemcpyDeviceToHost), "d2h m n2");
                    rdma.exchange_asymmetric_chunk(nullptr, shard_bytes, nullptr, 0);
                } else {
                    check_cuda(cudaMemcpy(h_logits_local.data() + static_cast<size_t>(t_off) * VOCAB_LOCAL,
                                          d_logits_batch + static_cast<size_t>(t_off) * VOCAB_LOCAL, shard_bytes, cudaMemcpyDeviceToHost), "d2h m n1");
                    rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, shard_bytes);
                    const float* peer_f = reinterpret_cast<const float*>(rdma.last_rx());
                    for (int k = 0; k < tc; k++) {
                        int t = t_off + k;
                        float* dst = h_full_logits.data() + static_cast<size_t>(t) * VOCAB_SIZE;
                        std::memcpy(dst, h_logits_local.data() + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                        std::memcpy(dst + VOCAB_LOCAL, peer_f + static_cast<size_t>(k) * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                        Top5Pack tp{};
                        for (int j = 0; j < 5; j++) { tp.ids[j] = 0; tp.vals[j] = -INFINITY; }
                        for (int i = 0; i < VOCAB_SIZE; i++) {
                            float v = dst[i];
                            if (v > tp.vals[4]) {
                                int pos = 4;
                                while (pos > 0 && v > tp.vals[pos - 1]) {
                                    tp.vals[pos] = tp.vals[pos - 1];
                                    tp.ids[pos] = tp.ids[pos - 1];
                                    pos--;
                                }
                                tp.vals[pos] = v;
                                tp.ids[pos] = i;
                            }
                        }
                        out_t5[t] = tp;
                    }
                }
            }
        }
        prof.lm_head_s += (now_sec() - tl0);
    }

    // ================= R08: one forward pass for prefill, decode, MTP verification and many users =================
    // Tokens of one call are split into groups (runs of consecutive tokens of one request). All operations are per token or per group and come
    // from canon.cu, so a token's result cannot depend on the rest of the call.
    static constexpr int N_CTX = MACRO_MAX / MAX_CHUNK;
    struct CtxBlob { canon::GdpGrp g[MAX_CONC_SLOTS]; canon::DsaGrp d[NUM_DSA][MAX_CONC_SLOTS]; int32_t pos[MAX_CHUNK], row[MAX_CHUNK]; uint8_t of[MAX_CHUNK]; canon::DsaGrp d2[NUM_DSA][MAX_CONC_SLOTS]; };      // d2: odd half, replicated only
    struct FwdCtx { bool defer = false; int T = 0, n_g = 0, n_row = 0; CtxBlob *h = nullptr, *d = nullptr; };
    CtxBlob *h_ctx = nullptr, *d_ctx = nullptr; int ctx_base = 0;
    struct GrpIn { int sid, n, pos0, n_snap; };          // n_snap: snapshots 0..n_snap-1 after the first tokens (MTP rollback)
    FwdCtx make_ctx(int k, const std::vector<GrpIn>& gs, bool late = false) {      // late: the pass calls cm_need before every GDP layer
        if (late) cm_arm(); if (!late || !cm_lazy) commit_gdp();
        if (!h_ctx) { check_cuda(cudaMallocHost(&h_ctx, N_CTX * sizeof(CtxBlob)), "h ctx"); check_cuda(cudaMalloc(&d_ctx, N_CTX * sizeof(CtxBlob)), "d ctx"); }
        FwdCtx c; k += ctx_base; c.h = h_ctx + k; c.d = d_ctx + k; c.n_g = static_cast<int>(gs.size());
        for (int g = 0; g < c.n_g; g++) {
            const GrpIn& G = gs[g]; canon::GdpGrp& q = c.h->g[g]; q = canon::GdpGrp{};
            q.t0 = c.T; q.n = G.n; q.win = slot_gdp_conv(G.sid); q.state = slot_gdp_state(G.sid);
            if (G.n_snap > 0) { q.defer = 1; c.defer = true; jc_sid[jc.n_g] = G.sid; jc.g[jc.n_g++] = canon::GdpKeep{c.T, G.n, q.win, q.state}; }
            for (int l = 0; l < NUM_DSA; l++) c.h->d[l][g] = canon::DsaGrp{c.T, G.n, G.pos0, G.sid, slot_kv_ptrs(G.sid, l), slot_idx_ptrs(G.sid, l)};
            if (!cp2_sharded) for (int l = 0; l < NUM_DSA; l++) c.h->d2[l][g] = canon::DsaGrp{c.T, G.n, G.pos0, 0, slot_kv_ptrs(G.sid, l) + MAX_KV_PAGES, slot_idx_ptrs(G.sid, l) + MAX_KV_PAGES};
            for (int i = 0; i < G.n; i++, c.T++) { c.h->of[c.T] = static_cast<uint8_t>(g); c.h->pos[c.T] = G.pos0 + i; c.h->row[c.T] = G.pos0 + i + 1 > DSA_TOPK ? c.n_row++ : -1; }
        }
        check_cuda(cudaMemcpyAsync(c.d, c.h, cp2_sharded ? offsetof(CtxBlob, d2) : sizeof(CtxBlob), cudaMemcpyHostToDevice, mst::main_st), "ctx h2d");
        return c;
    }

    // Exclusive times for a profiled prefill (profile_prefill): the device is drained at every mark, so nothing overlaps and the sum is larger than a normal run.
    double pmark = 0;
    void pm(double PrefillProf::*c) { if (!pf_prof.active) return; check_cuda(cudaStreamSynchronize(mst::main_st), "pm"); const double n = now_sec(); pf_prof.*c += n - pmark; pmark = n; }
    // d_x -> partial output of this node in y (FP32), GDP layer
    void r8_gdp(const LayerSpec& L, const FwdCtx& c, int layer, float* y) {
        const int T = c.T;
        if (c.defer && T > MAX_MULTI_T) { std::fprintf(stderr, "FATAL: verification pass too long\n"); std::exit(55); }
        cm_need(layer);
        const size_t jo = static_cast<size_t>(layer) * MAX_MULTI_T; const bool J = c.defer;
        __nv_bfloat16 *const pq = J ? jr.q + jo * 2560 : d_q, *const pk = J ? jr.k + jo * 7680 : d_k, *const pv = J ? jr.v + jo * 3840 : d_v, *const pks = J ? jr.ks + jo * 7680 : d_ffn_mid, *const pvs = J ? jr.vs + jo * 3840 : d_y;
        canon::cgemm({{&mat(L.tids[4]), pq, false}, {&mat(L.tids[5]), pk, false}, {&mat(L.tids[6]), pv, false}, {&mat(L.tids[7]), d_dec, false}, {&mat(L.tids[8]), d_beta, false}, {&mat(L.tids[9]), d_gate, false}}, xin, T);
        pm(&PrefillProf::gdp_proj_s);
        canon::gdp(canon::GdpIO{pq, pk, pv, d_dec, d_beta, d_gate, d_idx_t, pks, pvs, J ? jr.meta + jo * GDP_HEADS_LOCAL * 16 : gdp_bscratch.meta, gdp_bscratch.raw, d_attn_mid},
                   canon::GdpW{dense_bf16(L.tids[10]), dense_bf16(L.tids[11]), dense_bf16(L.tids[12]), dense_bf16(L.tids[13]), dense_bf16(L.tids[14]), dense_bf16(L.tids[15])},
                   c.d->g, c.n_g, c.d->of, layer, T);
        pm(&PrefillProf::gdp_loop_s);
        canon::cgemm({{&mat(L.tids[16]), y, true}}, d_attn_mid, T);
        pm(&PrefillProf::gdp_proj_s);
    }
    struct GdpSet { __nv_bfloat16 *q, *k, *v, *dec, *beta, *gate, *mid; cudaEvent_t ready, done; };
    GdpSet gs2[2]{}; cudaStream_t st_gdp = nullptr;
    void gdp_sets() {
        if (st_gdp) return;
        check_cuda(cudaStreamCreateWithPriority(&st_gdp, cudaStreamNonBlocking, -5), "gdp stream");
        gs2[0] = GdpSet{d_q, d_k, d_v, d_dec, d_beta, d_gate, d_attn_mid, nullptr, nullptr};
        const size_t C = static_cast<size_t>(MAX_CHUNK) * 2; __nv_bfloat16** p[7] = {&gs2[1].q, &gs2[1].k, &gs2[1].v, &gs2[1].dec, &gs2[1].beta, &gs2[1].gate, &gs2[1].mid}; const int w[7] = {2560, 7680, 3840, 20, 60, 1280, 1280};
        for (int i = 0; i < 7; i++) check_cuda(cudaMalloc(p[i], C * w[i]), "gdp set");
        for (auto& s : gs2) { check_cuda(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming), "gdp ev"); check_cuda(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "gdp ev"); }
    }
    // One exchange whose data is being computed (or waits for the link) while other work goes on. Everything that uses the link runs in the same order on both nodes.
    // R09: residual updates of a long prompt on their own stream (wide_side: number of blocks, 0 = off; study switch /dev/shm/nc422_wide)
    cudaStream_t st_wide = nullptr; cudaEvent_t wide_ev[N_CTX]{}, ev_extra = nullptr; bool wide_on[N_CTX]{}, slot_wide[RdmaPeerLink::SLOTS]{}; int wide_side = 0, wide_nc = 0; __nv_bfloat16* d_extra2 = nullptr;
    void wide_begin(int nc) {
        static const int dflt = 4; int g = dflt; if (FILE* f = study_open("/dev/shm/nc422_wide", "r")) { if (std::fscanf(f, "%d", &g) != 1) g = dflt; std::fclose(f); }
        wide_side = nc >= 3 ? std::max(0, g) : 0; wide_nc = nc; if (!wide_side || st_wide) return;
        check_cuda(cudaStreamCreateWithPriority(&st_wide, cudaStreamNonBlocking, -4), "wide stream"); check_cuda(cudaEventCreateWithFlags(&ev_extra, cudaEventDisableTiming), "wide ev");
        for (auto& e : wide_ev) check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "wide ev");
        check_cuda(cudaMalloc(&d_extra2, static_cast<size_t>(MAX_CHUNK) * D_MODEL * sizeof(__nv_bfloat16)), "d_ex2");
    }
    void need_wide(int k, int n = 1) { for (int j = k; j < k + n && j < N_CTX; j++) if (wide_on[j]) { check_cuda(cudaStreamWaitEvent(mst::main_st, wide_ev[j], 0), "wide wait"); wide_on[j] = false; } }      // before the main stream reads the inputs of these chunks
    struct Pending { bool on = false; cudaEvent_t ready = nullptr; size_t bytes = 0; std::function<void()> finish; } pend;
    cudaEvent_t mev[8]{}, rx_done[RdmaPeerLink::SLOTS]{}; bool rx_busy[RdmaPeerLink::SLOTS]{}; int mev_i = 0;
    cudaEvent_t mark() { cudaEvent_t& e = mev[mev_i++ & 7]; if (!e) check_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "mark"); check_cuda(cudaEventRecord(e, mst::main_st), "mark rec"); return e; }
    // The peer may already write exchange seq + 1 when it has our message seq: the GPU must have finished with the older data in that slot.
    void link_exchange(cudaEvent_t ready, size_t bytes) {
        check_cuda(cudaEventSynchronize(ready), "link ready");
        const uint32_t q = (rdma.seq_id + 1u) % RdmaPeerLink::SLOTS; if (rx_busy[q]) { check_cuda(cudaEventSynchronize(rx_done[q]), "link slot"); rx_busy[q] = false; }
        const double t0 = now_sec(); rdma.exchange_inplace(bytes); prof.rdma_s += now_sec() - t0;
    }
    void link_consumed(uint32_t back = 1, bool elsewhere = false, cudaStream_t by = nullptr) {      // elsewhere: read by kernels on stream `by`, not by the main stream                    // the kernels queued so far have read the data of the exchange `back` ago
        const uint32_t q = (rdma.seq_id - back) % RdmaPeerLink::SLOTS; if (!rx_done[q]) check_cuda(cudaEventCreateWithFlags(&rx_done[q], cudaEventDisableTiming), "rx ev");
        check_cuda(cudaEventRecord(rx_done[q], elsewhere ? by : mst::main_st), "rx rec"); rx_busy[q] = true; slot_wide[q] = elsewhere;
    }
    void settle() { if (!pend.on) return; link_exchange(pend.ready, pend.bytes); pend.finish(); link_consumed(1, wide_side > 0, st_wide); pend.on = false; }
    float* tx_ahead(uint32_t n) { const uint32_t q = (rdma.seq_id + n) % RdmaPeerLink::SLOTS; if (slot_wide[q]) { check_cuda(cudaStreamWaitEvent(mst::main_st, rx_done[q], 0), "slot wait"); slot_wide[q] = false; } return rdma_tx_slot_dev(rdma.seq_id + n); }      // the residual update may still read what was sent from this slot
    // chunk by chunk: compute into a slot, then finish the exchange of the chunk before; the last exchange stays pending for the next layer to overlap
    template <class C, class F> void pipe_chunks(int nc, C compute, F finish) {
        for (int k = 0; k < nc; k++) {
            const size_t bytes = compute(k, tx_ahead(pend.on ? 1u : 0u)); cudaEvent_t ready = mark();
            settle();
            pend.on = true; pend.ready = ready; pend.bytes = bytes; pend.finish = [finish, k] { finish(k); };
        }
    }
    // R10: the state after sub-chunk k of a long pass goes to checkpoint buffer cp on the way (one layer at a time, 0.7 MB each), so a prompt whose end is changed later need not be read again from its beginning
    struct Snap { int32_t sid, k, cp; }; std::vector<Snap> snaps;
    void snap_gdp(int k, int layer) {
        for (const Snap& q : snaps) if (q.k == k) {
            const size_t c = static_cast<size_t>(GDP_CONV_CH_LOCAL) * 3, g = static_cast<size_t>(GDP_HEADS_LOCAL) * GDP_V_DIM * GDP_K_DIM;
            check_cuda(cudaMemcpyAsync(d_prefix_conv[q.cp] + c * layer, slot_gdp_conv(q.sid) + c * layer, c * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st_gdp), "snap c");
            check_cuda(cudaMemcpyAsync(d_prefix_state[q.cp] + g * layer, slot_gdp_state(q.sid) + g * layer, g * sizeof(float), cudaMemcpyDeviceToDevice, st_gdp), "snap s");
        }
    }
    void driver_snaps(const std::vector<Snap>& v) {
        const uint32_t c[2] = {SPMD_SNAPS, static_cast<uint32_t>(v.size())}; RdmaPeerLink::tcp_send_all(peer_fd, c, 8); RdmaPeerLink::tcp_send_all(peer_fd, v.data(), v.size() * sizeof(Snap));
        for (const Snap& q : v) { cp_buf(q.cp); cp_head &= ~(1u << q.cp); } snaps = v;
    }
    void macro_gdp_layer(int i, int layer, const FwdCtx* ctx, int nc, bool states = false) {      // states: only the recurrent states, no output
        const LayerSpec& L = layers[i];
        auto start = [&](int k) {
            if (k >= nc) return;
            GdpSet& s = gs2[k & 1]; const int T = ctx[k].T; const __nv_bfloat16* x = d_x_final + static_cast<size_t>(k) * MAX_CHUNK * D_MODEL;
            if (nc == 1) settle();                               // the only chunk is still pending from the layer before
            need_wide(k);
            canon::cgemm({{&mat(L.tids[4]), s.q, false}, {&mat(L.tids[5]), s.k, false}, {&mat(L.tids[6]), s.v, false}, {&mat(L.tids[7]), s.dec, false}, {&mat(L.tids[8]), s.beta, false}, {&mat(L.tids[9]), s.gate, false}}, x, T);
            check_cuda(cudaEventRecord(s.ready, mst::main_st), "gdp ready"); check_cuda(cudaStreamWaitEvent(st_gdp, s.ready, 0), "gdp wait");
            canon::gdp(canon::GdpIO{s.q, s.k, s.v, s.dec, s.beta, s.gate, d_idx_t, d_ffn_mid, d_y, gdp_bscratch.meta, gdp_bscratch.raw, s.mid},
                       canon::GdpW{dense_bf16(L.tids[10]), dense_bf16(L.tids[11]), dense_bf16(L.tids[12]), dense_bf16(L.tids[13]), dense_bf16(L.tids[14]), dense_bf16(L.tids[15])},
                       ctx[k].d->g, ctx[k].n_g, ctx[k].d->of, layer, T, st_gdp);
            if (!snaps.empty()) snap_gdp(k, layer);
            check_cuda(cudaEventRecord(s.done, st_gdp), "gdp done");
        };
        start(0); settle();
        if (states) { for (int k = 0; k < nc; k++) { start(k + 1); check_cuda(cudaStreamWaitEvent(mst::main_st, gs2[k & 1].done, 0), "gdp states"); } return; }
        pipe_chunks(nc, [&](int k, float* tx) -> size_t {
            start(k + 1);                                        // next to the recurrence of chunk k
            GdpSet& s = gs2[k & 1]; check_cuda(cudaStreamWaitEvent(mst::main_st, s.done, 0), "gdp out");
            canon::cgemm({{&mat(L.tids[16]), tx, true}}, s.mid, ctx[k].T);
            return static_cast<size_t>(ctx[k].T) * D_MODEL * sizeof(float);
        }, [this, i, ctx](int k) { wide_next(i, rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, ctx[k].T, k * MAX_CHUNK); });
    }
#include "r10_cold.inc"
    // Attention layer. Order on the link: queries and candidates of chunk k, output of chunk k - 1, partial attention of chunk k.
    void macro_dsa_layer(int i, int layer, const FwdCtx* ctx, int nc) {
        const LayerSpec& L = layers[i]; const int rank = node - 1; cudaEvent_t ev_q = nullptr, ev_c = nullptr;
        if (!cp2_sharded) {
            pipe_chunks(nc, [&](int k, float* tx) -> size_t {
                if (nc == 1) settle();
                need_wide(k); const int T = ctx[k].T; xin = d_x_final + static_cast<size_t>(k) * MAX_CHUNK * D_MODEL;
                r8_dsa_project(L, T, d_q); dsa_local(ctx[k], layer);
                canon::cgemm({{&mat(L.tids[14]), tx, true}}, d_attn_mid, T); return static_cast<size_t>(T) * D_MODEL * sizeof(float);
            }, [this, i, ctx](int k) { wide_next(i, rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, ctx[k].T, k * MAX_CHUNK); });
            return;
        }
        auto qb = [&](int k) { return static_cast<size_t>(ctx[k].T) * 4096 * 2; };
        auto prep = [&](int k, uint32_t ahead) {                 // projections, KV rows, candidates of this node; queries go to slot `ahead`, candidates to the one after it
            need_wide(k); const int T = ctx[k].T; const FwdCtx& c = ctx[k]; xin = d_x_final + static_cast<size_t>(k) * MAX_CHUNK * D_MODEL;
            r8_dsa_project(L, T, reinterpret_cast<__nv_bfloat16*>(tx_ahead(ahead)), &ev_q);
            canon::dsa_quant(d_k, d_v, d_iq, d_ik_norm, c.d->d[layer], c.d->of, T, rank);
            int32_t row[MAX_CHUNK]; const int nr = canon::dsa_select(d_iw, c.h->d[layer], c.n_g, T, rank, tx_ahead(ahead + 1u), row);
            if (nr != c.n_row || std::memcmp(row, c.h->row, T * sizeof(int32_t))) { std::fprintf(stderr, "FATAL: candidate row plan mismatch\n"); std::exit(51); }
            ev_c = mark();
        };
        if (nc == 1) settle();
        prep(0, pend.on ? 1u : 0u); settle();
        for (int k = 0; k < nc; k++) {
            const FwdCtx& c = ctx[k]; const int T = c.T, nr = c.n_row; const cudaEvent_t eq = ev_q; cudaEvent_t ec = ev_c;
            link_exchange(eq, qb(k));                            // the GPU still works on the output of chunk k - 1
            const __nv_bfloat16* hq[2]; hq[rank] = reinterpret_cast<const __nv_bfloat16*>(rdma_tx_last_dev()); hq[1 - rank] = reinterpret_cast<const __nv_bfloat16*>(rdma_rx_last_dev());      // read where they are
            const void *mine = nullptr, *peer = nullptr;
            if (nr) {
                check_cuda(cudaEventSynchronize(ec), "md pick");
                if (canon::dsa_select_failed()) { int32_t row[MAX_CHUNK]; canon::dsa_select(d_iw, c.h->d[layer], c.n_g, T, rank, tx_ahead(0), row, mst::main_st, true); ec = mark(); }      // the inputs of this chunk are still there: the next one is prepared further down
                link_exchange(ec, static_cast<size_t>(nr) * DSA_TOPK * sizeof(Cp2ScorePos)); mine = rdma_tx_last_dev(); peer = rdma_rx_last_dev(); }
            canon::dsa_merge(mine, peer, c.d->pos, c.d->row, rank, d_cp2_local_surv, d_nsel, T); if (nr) link_consumed();
            const uint32_t o = pend.on ? 1u : 0u; float* ho[2]; ho[rank] = d_cp2_head_oml; ho[1 - rank] = tx_ahead(o);      // the other node's heads go straight into the link buffer
            dsa_attend(c, layer, hq[0], hq[1], ho[0], ho[1]); link_consumed(nr ? 2 : 1); const cudaEvent_t ep = mark();
            if (k + 1 < nc) prep(k + 1, o + 1u);
            settle();                                            // output of chunk k - 1
            link_exchange(ep, static_cast<size_t>(T) * 16 * 258 * sizeof(float));
            cp2_merge_peer_oml_batched_kernel<16><<<dim3(T, 16), 256, 0, mst::main_st>>>(d_cp2_head_oml, rdma_rx_last_dev(), d_attn_mid, T, 0); link_consumed();
            canon::cgemm({{&mat(L.tids[14]), tx_ahead(k + 1 < nc ? 1u + (ctx[k + 1].n_row ? 1u : 0u) : 0u), true}}, d_attn_mid, T);
            pend.on = true; pend.ready = mark(); pend.bytes = static_cast<size_t>(T) * D_MODEL * sizeof(float);
            pend.finish = [this, i, T, k] { wide_next(i, rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, T, k * MAX_CHUNK); };
        }
    }
    void r8_dsa_project(const LayerSpec& L, int T, __nv_bfloat16* q, cudaEvent_t* qev = nullptr) {      // qev: set to an event behind the queries
        canon::cgemm({{&mat(L.tids[4]), q, false}, {&mat(L.tids[5]), d_k, false}, {&mat(L.tids[6]), d_v, false}, {&mat(L.tids[10]), d_ik, false}, {&mat(L.tids[11]), d_iw, false}}, xin, T);
        if (qev) *qev = mark();
        gpu_layernorm_bf16(xin, dense_bf16(L.tids[7]), dense_bf16(L.tids[8]), d_idx_t, D_MODEL, 1e-6f, T);
        canon::cgemm({{&mat(L.tids[9]), d_iq, false}}, d_idx_t, T);
        gpu_layernorm_bf16(d_ik, dense_bf16(L.tids[12]), dense_bf16(L.tids[13]), d_ik_norm, 128, 1e-6f, T);
        pm(&PrefillProf::dsa_proj_s);
    }
    cudaEvent_t ev_qtx = nullptr, ev_ids = nullptr;
    // Replicated history: projections -> d_attn_mid on this node alone. Uses link slots seq + 2 and seq + 3 as scratch.
    cudaEvent_t ev_sel = nullptr;
    void dsa_local(const FwdCtx& c, int layer) {
        const int T = c.T, me = node - 1; uint8_t* tk = reinterpret_cast<uint8_t*>(tx_ahead(2)); float* part = tx_ahead(3); const size_t tb = static_cast<size_t>(T) * DSA_TOPK * sizeof(Cp2ScorePos);
        if (2 * tb > rdma.buf_bytes) { std::fprintf(stderr, "FATAL: link slot too small for the candidates\n"); std::exit(59); }
        auto dg = [&](int r) { return r ? c.d->d2[layer] : c.d->d[layer]; }; auto hg = [&](int r) { return r ? c.h->d2[layer] : c.h->d[layer]; };
        int32_t row[MAX_CHUNK]; int nr = 0;
        for (int r = 0; r < 2; r++) {
            canon::dsa_quant(d_k, d_v, d_iq, d_ik_norm, dg(r), c.d->of, T, r);
            if (ev_sel) check_cuda(cudaEventSynchronize(ev_sel), "sel"); else check_cuda(cudaEventCreateWithFlags(&ev_sel, cudaEventDisableTiming), "ev sel");      // host-side lists are reused
            nr = canon::dsa_select(d_iw, hg(r), c.n_g, T, r, tk + r * tb, row, mst::main_st, true);
            check_cuda(cudaEventRecord(ev_sel, mst::main_st), "sel rec");
            if (nr != c.n_row || std::memcmp(row, c.h->row, T * sizeof(int32_t))) { std::fprintf(stderr, "FATAL: candidate row plan mismatch\n"); std::exit(51); }
        }
        cp2_assemble_q_full_kernel<<<T, 256, 0, mst::main_st>>>(d_q, d_q, d_cp2_q_full, T, me);                   // only this node's 16 heads are used below
        for (int r : {1 - me, me}) {                                                              // as in sharded mode: this node's half is the first operand of the merge
            canon::dsa_merge(nr ? tk + r * tb : nullptr, nr ? tk + (1 - r) * tb : nullptr, c.d->pos, c.d->row, r, d_cp2_local_surv, d_nsel, T);
            canon::dsa_mqa(d_cp2_q_full, dg(r), c.d->of, d_cp2_local_surv, d_nsel, d_cp2_head_oml, T);
            if (r != me) cp2_pack_peer_oml_batched_kernel<<<dim3(T, 16), 256, 0, mst::main_st>>>(d_cp2_head_oml, part, T, me * 16);
        }
        cp2_merge_peer_oml_batched_kernel<><<<dim3(T, 16), 256, 0, mst::main_st>>>(d_cp2_head_oml, part, d_attn_mid, T, me * 16);
    }
    // projections -> attention result d_attn_mid [T][16][256]; three exchanges: queries, candidates, partial attention
    // meanwhile(seq) runs once the first kernels are queued; seq = number of the exchange after the layer output (experts write into that slot)
    template <class F> void r8_dsa_core(const FwdCtx& c, int layer, F meanwhile) {
        if (!cp2_sharded) { dsa_local(c, layer); meanwhile(rdma.seq_id + 1u); pm(&PrefillProf::dsa_core_s); return; }
        const int rank = node - 1, T = c.T;
        if (!ev_qtx) check_cuda(cudaEventCreateWithFlags(&ev_qtx, cudaEventDisableTiming), "ev qtx");
        const size_t qb = static_cast<size_t>(T) * 4096 * 2;
        check_cuda(cudaEventRecord(ev_qtx, mst::main_st), "r8 qe");      // the queries are in the link buffer already
        float* tk_tx = rdma_tx_slot_dev(rdma.seq_id + 1u);         // free: the previous exchange on it has been consumed
        canon::dsa_quant(d_k, d_v, d_iq, d_ik_norm, c.d->d[layer], c.d->of, T, rank);
        int32_t row[MAX_CHUNK];
        const int nr = canon::dsa_select(d_iw, c.h->d[layer], c.n_g, T, rank, tk_tx, row);
        if (nr != c.n_row || std::memcmp(row, c.h->row, T * sizeof(int32_t))) { std::fprintf(stderr, "FATAL: candidate row plan mismatch\n"); std::exit(51); }
        pm(&PrefillProf::dsa_attn_s);
        meanwhile(rdma.seq_id + 3u + (nr ? 1u : 0u));
        check_cuda(cudaEventSynchronize(ev_qtx), "r8 qs");
        rdma.exchange_inplace(qb);
        const __nv_bfloat16* hq[2]; hq[rank] = reinterpret_cast<const __nv_bfloat16*>(rdma_tx_last_dev()); hq[1 - rank] = reinterpret_cast<const __nv_bfloat16*>(rdma_rx_last_dev());
        const void *mine = nullptr, *peer = nullptr;
        if (nr) {
            check_cuda(cudaStreamSynchronize(mst::main_st), "r8 tk");
            if (canon::dsa_select_failed()) { canon::dsa_select(d_iw, c.h->d[layer], c.n_g, T, rank, tk_tx, row, mst::main_st, true); check_cuda(cudaStreamSynchronize(mst::main_st), "r8 tk2"); }
            rdma.exchange_inplace(static_cast<size_t>(nr) * DSA_TOPK * sizeof(Cp2ScorePos));
            mine = rdma_tx_last_dev(); peer = rdma_rx_last_dev();
        }
        pm(&PrefillProf::dsa_cp2_rdma_s);
        canon::dsa_merge(mine, peer, c.d->pos, c.d->row, rank, d_cp2_local_surv, d_nsel, T);
        float* ho[2]; ho[rank] = d_cp2_head_oml; ho[1 - rank] = rdma_tx_cur_dev(); dsa_attend(c, layer, hq[0], hq[1], ho[0], ho[1]);
        pm(&PrefillProf::dsa_core_s);
        check_cuda(cudaStreamSynchronize(mst::main_st), "r8 oml");
        rdma.exchange_inplace(static_cast<size_t>(T) * 16 * 258 * sizeof(float));
        cp2_merge_peer_oml_batched_kernel<16><<<dim3(T, 16), 256, 0, mst::main_st>>>(d_cp2_head_oml, rdma_rx_last_dev(), d_attn_mid, T, 0);
        pm(&PrefillProf::dsa_cp2_rdma_s);
    }
    void r8_ffn(const LayerSpec& L, int up, int down, int T, float* y) {
        const canon::C12Mat& u = mat(L.tids[up]);
        canon::cgemm({{&u, d_ffn_mid, false, 0, 1}}, xin, T);
        canon::cgemm({{&mat(L.tids[down]), y, true}}, d_ffn_mid, T);
        pm(&PrefillProf::dense_shared_s);
    }
    void r8_moe_in(const LayerSpec& LE, int T, int off, cudaEvent_t ev_ids, bool quantize = false) {      // quantize: straight into the input of the experts, whose previous run must be over
        canon::cgemm({{&mat(LE.tids[6]), d_router_logits, true}, {&mat(LE.tids[8]), d_latent_bf16, false}}, d_xb + static_cast<size_t>(off) * D_MODEL, T);
        gpu_router_topk(d_router_logits, dense_f32(LE.tids[7]), d_router_ids, d_router_weights, T);
        check_cuda(cudaMemcpyAsync(h_ids_pin + off * 10, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, mst::main_st), "r8 ids");
        check_cuda(cudaMemcpyAsync(h_weights_pin + off * 10, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, mst::main_st), "r8 w");
        if (ev_ids) check_cuda(cudaEventRecord(ev_ids, mst::main_st), "r8 ev ids");
        if (static_cast<size_t>(T) > static_cast<size_t>(GRP) * MAX_CHUNK || (off && !quantize)) { std::fprintf(stderr, "FATAL: expert inputs of %d tokens at %d\n", T, off); std::exit(58); }
        gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);
        if (quantize) gpu_mxfp8_quant_dual(d_latent_f32, nullptr, exp_runner.d_latents_e4m3 + static_cast<size_t>(off) * MOE_LATENT, exp_runner.d_latents_sf + static_cast<size_t>(off) * (MOE_LATENT / 32), T, MOE_LATENT, mst::main_st);
        pm(&PrefillProf::moe_group_cpu_s);
    }
    // R09, few tokens: router and latent matrices are on both nodes in full. Each node computes half of the rows; the halves are exchanged while the GPU already works on the products of the layer next to the experts.
    // Joining them, the choice of the experts and everything after it run on the stream of the experts. Same rows, same bits.
    std::vector<std::array<canon::C12Mat, 2>> half_in; cudaEvent_t ev_half = nullptr; int half_on = 1, half_next = 1; double half_at = 0;
    int half_mode() { return half_on; }                         // 0: both nodes compute all rows, 2: without sending the shared part ahead
    void half_poll() { if (now_sec() - half_at < 1.0) return; half_at = now_sec(); int v = 1; if (FILE* f = study_open("/dev/shm/nc422_half", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 1; std::fclose(f); } half_next = v; }
    static canon::C12Mat rows_of(const canon::C12Mat& m, int r0, int n) {
        const int tr = r0 / 16, nq = m.K / 64; if (r0 % 16 || r0 + n > m.M) { std::fprintf(stderr, "FATAL: rows %d + %d of a matrix\n", r0, n); std::exit(39); }
        canon::C12Mat v = m; v.M = n; v.q += static_cast<size_t>(tr) * m.stride_w; v.base += static_cast<size_t>(tr) * nq; v.ooff += r0; if (v.rsc) v.rsc += r0; if (v.h) { v.h += static_cast<size_t>(tr) * (nq + 1); v.xo += tr; } return v;
    }
    const std::array<canon::C12Mat, 2>& half_of(int mi, const LayerSpec& LE) {
        if (half_in.empty()) half_in.resize(NUM_MOE); auto& h = half_in[mi]; if (!h[0].q) { h[0] = rows_of(mat(LE.tids[6]), (node - 1) * 256, 256); h[1] = rows_of(mat(LE.tids[8]), (node - 1) * 768, 768); } return h;
    }
    void half_start(const LayerSpec& LE, int mi, int T) {
        if (!ev_half) check_cuda(cudaEventCreateWithFlags(&ev_half, cudaEventDisableTiming), "half ev");
        const auto& h = half_of(mi, LE); float* tx = rdma_tx_cur_dev();
        canon::cgemm({{&h[0], tx, true}, {&h[1], tx + static_cast<size_t>(T) * 256, false}}, d_xb, T); check_cuda(cudaEventRecord(ev_half, mst::main_st), "half rec");
    }
    // The same for a group of chunks of a long prompt: this node's half of the logits and of the latents (as FP8) go to tx
    size_t half_long(const LayerSpec& LE, int mi, int T, int off, float* tx) {
        const auto& h = half_of(mi, LE); const size_t n = static_cast<size_t>(T); uint8_t* q = reinterpret_cast<uint8_t*>(tx + n * 256);
        canon::cgemm({{&h[0], tx, true}, {&h[1], d_latent_bf16, false}}, d_xb + static_cast<size_t>(off) * D_MODEL, T); gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * 768);
        gpu_mxfp8_quant_dual(d_latent_f32, nullptr, q, q + n * 768, T, 768, mst::main_st); return n * (1024 + 768 + 24);
    }
    void join_long(const LayerSpec& LE, int T, int off) {      // on the stream of the residual updates
        const cudaStream_t s = st_wide; const float *me = rdma_tx_last_dev(), *pe = rdma_rx_last_dev();
        nc422::pf_join_kernel<<<T, 256, 0, s>>>(node == 1 ? me : pe, node == 1 ? pe : me, d_router_logits, exp_runner.d_latents_e4m3 + static_cast<size_t>(off) * MOE_LATENT, exp_runner.d_latents_sf + static_cast<size_t>(off) * (MOE_LATENT / 32));
        gpu_router_topk(d_router_logits, dense_f32(LE.tids[7]), d_router_ids, d_router_weights, T, s);
        check_cuda(cudaMemcpyAsync(h_ids_pin + off * 10, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "hl ids"); check_cuda(cudaMemcpyAsync(h_weights_pin + off * 10, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, s), "hl w");
    }
    void half_finish(const LayerSpec& LE, int T) {              // afterwards ev_router_ready and ev_shortcut_ready stand for the expert numbers and the latents
        const cudaStream_t s = mst::main_st ? st_side : exp_runner.stream; check_cuda(cudaEventSynchronize(ev_half), "half sync");
        auto* idle = rdma.idle; rdma.idle = nullptr; rdma.exchange_inplace(static_cast<size_t>(T) * (256 * 4 + 768 * 2)); rdma.idle = idle;      // the GPU is busy: no commits in between
        const float *me = rdma_tx_last_dev(), *pe = rdma_rx_last_dev(); nc422::moe_join_kernel<<<T, 256, 0, s>>>(node == 1 ? me : pe, node == 1 ? pe : me, d_router_logits, d_latent_f32);
        gpu_router_topk(d_router_logits, dense_f32(LE.tids[7]), d_router_ids, d_router_weights, T, s);
        check_cuda(cudaMemcpyAsync(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "half ids"); check_cuda(cudaMemcpyAsync(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, s), "half w");
        check_cuda(cudaEventRecord(ev_router_ready, s), "half ev ids"); check_cuda(cudaEventRecord(ev_shortcut_ready, s), "half sc");
    }
    // shared-expert outputs + expert sums of both nodes are in the last exchange (y_n floats, then latent sums)
    void r8_moe_out(int layer, int T, int off) {
        const LayerSpec& L = layers[layer];
        const size_t yn = static_cast<size_t>(T) * D_MODEL;
        gpu_combine_rmsnorm_add(rdma_tx_last_dev() + yn, rdma_rx_last_dev() + yn, dense_bf16(L.tids[9]), d_moe_normed, T);
        __nv_bfloat16* ex = d_extra;
        if (wide_side) { const int k = off / MAX_CHUNK; if (k & 1) ex = d_extra2; if (k >= 2) check_cuda(cudaStreamWaitEvent(mst::main_st, wide_ev[k - 2], 0), "wide ex2"); }      // two buffers in turn
        canon::cgemm({{&mat(L.tids[10]), ex, false}}, d_moe_normed, T);
        wide_next(layer, rdma_tx_last_dev(), rdma_rx_last_dev(), ex, T, off);
        pm(&PrefillProf::moe_group_cpu_s);
    }

    // d_emb_b [T] -> d_x_final [T]
    bool ids_dump = false;
    std::vector<float> wait_us;
    // R09: 1: everything on the critical path has priority over the experts (main_stream.hpp); st_side: the choice of the experts, next to the layer before them. Per node, results do not depend on it.
    cudaStream_t st_main = nullptr, st_side = nullptr; double st_at = -10;
    int st_on = 1;
    void main_poll(bool few) {                                  // few: a decoding step; long prompts gain nothing
        if (now_sec() - st_at >= 1.0) { st_at = now_sec(); int v = 1; if (FILE* f = study_open("/dev/shm/nc422_prio", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 1; std::fclose(f); } st_on = v; }
        if (!st_main) { check_cuda(cudaStreamCreateWithPriority(&st_main, cudaStreamNonBlocking, -5), "main stream"); check_cuda(cudaStreamCreateWithPriority(&st_side, cudaStreamNonBlocking, -5), "side stream"); }
        const cudaStream_t w = st_on == 2 || (st_on && few) ? st_main : nullptr; if (w != mst::main_st) { check_cuda(cudaDeviceSynchronize(), "main stream"); mst::main_st = w; }
    }
    // R09: during the exchange after layer i the GPU reads the first columns of the matrix that comes next into the L2 cache. Own stream, starts when the layer's last kernel ends, writes nothing.
    cudaStream_t st_pf = nullptr; cudaEvent_t ev_pf = nullptr; double pf_at = 0; int pf_mb[2] = {8, 4};      // MB to read: up to 16 tokens, more tokens
    void read_ahead(int i, int T, bool experts_too) {
        if (now_sec() - pf_at > 1.0) { pf_at = now_sec(); pf_mb[0] = 8; pf_mb[1] = 4; if (FILE* h = study_open("/dev/shm/nc422_pf_mb", "r")) { int a, b; if (std::fscanf(h, "%d %d", &a, &b) == 2) { pf_mb[0] = std::clamp(a, 0, 20); pf_mb[1] = std::clamp(b, 0, 20); } std::fclose(h); } }      // study switch
        const size_t bytes = static_cast<size_t>(pf_mb[T > 16]) << 20; if (!bytes) return;
        if (!st_pf) { check_cuda(cudaStreamCreateWithFlags(&st_pf, cudaStreamNonBlocking), "pf stream"); check_cuda(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming), "pf ev"); }
        check_cuda(cudaEventRecord(ev_pf, mst::main_st), "pf rec"); check_cuda(cudaStreamWaitEvent(st_pf, ev_pf, 0), "pf wait");
        if (experts_too) check_cuda(cudaStreamWaitEvent(st_pf, exp_runner.ev_done, 0), "pf wait2");
        const auto op = [&](int k) { return k < NUM_LAYERS ? static_cast<char>(layers[k].op) : 0; }; const canon::C12Mat* m[3]; int n = 0; auto add = [&](int layer, int id) { m[n++] = &mat(layers[layer].tids[id]); };
        if (op(i) == 'E') add(i, 10); else if (i + 1 == NUM_LAYERS) m[n++] = &mat(global_ids[3]); else if (op(i + 1) == 'E') add(i + 1, 11); else if (op(i + 1) == '-') add(i + 1, 4);
        else if (op(i + 2) == 'E') { if (half_mode()) { const auto& h = half_of(NUM_MOE - 1 - static_cast<int>(std::count_if(layers + i + 3, layers + NUM_LAYERS, [](const LayerSpec& l) { return static_cast<char>(l.op) == 'E'; })), layers[i + 2]); m[n++] = &h[0]; m[n++] = &h[1]; } else { add(i + 2, 6); add(i + 2, 8); } } else { add(i + 1, 4); add(i + 1, 5); add(i + 1, 6); }
        nc422::gpu_pre(m, n, bytes, st_pf, 1); check_cuda(cudaGetLastError(), "pf launch");
    }
    // R09, study: a fingerprint of every row of the residual after every layer (row 0: the embeddings), one record per decoding pass in /dev/shm/nc422_rows.bin. The same request at the same place must always
    // give the same bits, whoever shares the pass: scripts/rowcmp.py names the first layer and row that differ. Switch /dev/shm/nc422_rowhash
    uint64_t *d_rh = nullptr, *h_rh = nullptr; bool rh_on = false; double rh_at = 0;
    void rh_begin(int T) {
        if (now_sec() - rh_at > 1.0) { rh_at = now_sec(); rh_on = study_access("/dev/shm/nc422_rowhash", F_OK) == 0; } if (!rh_on || T > MAX_MULTI_T) return;
        if (!d_rh) { const size_t n = static_cast<size_t>(NUM_LAYERS + 1) * MAX_MULTI_T * 8; check_cuda(cudaMalloc(&d_rh, n), "rh"); check_cuda(cudaMallocHost(&h_rh, n), "rh h"); }
    }
    void rh_row(int k, int T) { if (rh_on && T <= MAX_MULTI_T) nc422::row_hash_kernel<<<T, 256, 0, mst::main_st>>>(d_wide, d_rh + static_cast<size_t>(k) * T); }
    void rh_write(const FwdMultiHdr& h) {
        if (!rh_on || !d_rh) return; const int T = h.T; const size_t n = static_cast<size_t>(NUM_LAYERS + 1) * T; check_cuda(cudaMemcpy(h_rh, d_rh, n * 8, cudaMemcpyDeviceToHost), "rh copy");
        static FILE* f = study_open("/dev/shm/nc422_rows.bin", "wb"); if (!f) return; const int32_t a[2] = {T, NUM_LAYERS + 1}; std::fwrite(a, 4, 2, f);
        for (int t = 0; t < T; t++) { const int s = h.slot_of[t]; const int64_t r[3] = {s, static_cast<int64_t>(h.seed_s[s]), h.pos_of[t]}; std::fwrite(r, 8, 3, f); } std::fwrite(h_rh, 8, n, f); std::fflush(f);
    }
    // R09, study (node 1, one request): material for drafting experiments, study/bold/. Switch /dev/shm/nc422_mid: 1: final hidden states, tokens and candidates of every pass, 2: also the residual after some layers.
    static constexpr int MID_N = 11; static constexpr int MID_AT[MID_N] = {12, 24, 34, 42, 50, 56, 62, 68, 74, 80, 86};
    int mid_on = 0; double mid_at = 0; FILE* mid_f = nullptr; __nv_bfloat16* h_mid = nullptr; std::vector<std::vector<std::pair<int32_t, float>>> mid_c;
    void mid_poll() {
        if (node != 1 || now_sec() - mid_at < 1.0) return; mid_at = now_sec(); int v = 0; if (FILE* f = study_open("/dev/shm/nc422_mid", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 0; std::fclose(f); }
        if (v && !mid_f) { mid_f = std::fopen("/dev/shm/nc422_study_inner_layer.bin", "wb"); check_cuda(cudaMallocHost(&h_mid, static_cast<size_t>(MID_N + 1) * MAX_MULTI_T * NUM_WIDE * D_MODEL * 2), "mid"); }
        if (!v && mid_f) { std::fclose(mid_f); mid_f = nullptr; cudaFreeHost(h_mid); h_mid = nullptr; } mid_on = v;
    }
    void mid_layer(int k, int T) {
        if (mid_on < 2 || T > MAX_MULTI_T) return; for (int j = 0; j < MID_N; j++) if (MID_AT[j] == k) { const size_t n = static_cast<size_t>(T) * NUM_WIDE * D_MODEL; check_cuda(cudaMemcpyAsync(h_mid + j * n, d_wide, n * 2, cudaMemcpyDeviceToHost, mst::main_st), "mid"); }
    }
    void mid_head(int kind, int a, int b, int c) { const int32_t h[5] = {0x4d494431, kind, a, b, c}; std::fwrite(h, 4, 5, mid_f); }
    void mid_pass(int T) {                                     // record 1: T rows: residuals (mode 2) and final hidden states
        if (!mid_on || T > MAX_MULTI_T) return; const size_t n = static_cast<size_t>(T) * NUM_WIDE * D_MODEL; std::vector<__nv_bfloat16> x(static_cast<size_t>(T) * D_MODEL); check_cuda(cudaStreamSynchronize(mst::main_st), "mid s"); check_cuda(cudaMemcpy(x.data(), d_x_final, x.size() * 2, cudaMemcpyDeviceToHost), "mid x");
        const int nl = mid_on > 1 ? MID_N : 0; mid_head(1, T, nl, 0); std::fwrite(x.data(), 2, x.size(), mid_f); if (nl) std::fwrite(h_mid, 2, n * nl, mid_f);
    }
    void mid_prompt(const std::vector<int>& p, int last_row, uint64_t seed) {      // record 2: a new request: prompt and its final hidden states (as far as they are still there)
        mid_poll(); if (!mid_on) return; const int n = static_cast<int>(p.size()), m = std::min(n, last_row + 1); std::vector<__nv_bfloat16> x(static_cast<size_t>(m) * D_MODEL); check_cuda(cudaMemcpy(x.data(), d_x_final + static_cast<size_t>(last_row + 1 - m) * D_MODEL, x.size() * 2, cudaMemcpyDeviceToHost), "mid p");
        mid_head(2, n, m, static_cast<int>(seed)); std::fwrite(p.data(), 4, n, mid_f); std::fwrite(x.data(), 2, x.size(), mid_f);
    }
    // record 3: what the pass of record 1 was asked and what it said: tokens in, tokens out, five best of every row, 16 best candidates of every draft
    template <class T5> void mid_said(int kd, int accepted, int pos, const int* v, const int* x, const T5& t5) {
        if (!mid_on) return; mid_head(3, kd, accepted, pos); std::fwrite(v, 4, kd + 1, mid_f); std::fwrite(x, 4, kd + 1, mid_f); for (int k = 0; k <= kd; k++) { std::fwrite(t5[k].ids, 4, 5, mid_f); std::fwrite(t5[k].vals, 4, 5, mid_f); }
        for (int k = 0; k < kd; k++) { int32_t id[16]; float w[16]; for (int j = 0; j < 16; j++) { const bool in = k < static_cast<int>(mid_c.size()) && j < static_cast<int>(mid_c[k].size()); id[j] = in ? mid_c[k][j].first : -1; w[j] = in ? mid_c[k][j].second : -1e30f; } std::fwrite(id, 4, 16, mid_f); std::fwrite(w, 4, 16, mid_f); }
    }
    void r8_layers(const FwdCtx& c, bool do_trace) {
        const int T = c.T; main_poll(T <= MAX_MULTI_T);
        const size_t yn = static_cast<size_t>(T) * D_MODEL, mn = static_cast<size_t>(T) * MOE_LATENT;
        gpu_expand_emb_to_wide(d_emb_b, T, d_wide); rh_begin(T); rh_row(0, T); wide_next(-1, nullptr, nullptr, nullptr, T); xin = d_x_final;
        rdma.wait_log = nullptr;
        if (!wait_us.empty()) { if (FILE* f = study_open("/dev/shm/nc422_wait.bin", "ab")) { const int32_t n = static_cast<int32_t>(wait_us.size()); std::fwrite(&n, 4, 1, f); std::fwrite(wait_us.data(), 4, wait_us.size(), f); std::fclose(f); } wait_us.clear(); }
        if (T <= MAX_MULTI_T && study_access("/dev/shm/nc422_wait_log", F_OK) == 0) { wait_us.push_back(static_cast<float>(T)); rdma.wait_log = &wait_us; }
        int gi = 0, si = 0, mi = 0;
        for (int i = 0; i < NUM_LAYERS; i++) {
            const LayerSpec& L = layers[i]; const char op = static_cast<char>(L.op);
            const double t0 = now_sec();
            if (op == 'M' || op == '*') {
                const bool moe = i + 1 < NUM_LAYERS && static_cast<char>(layers[i + 1].op) == 'E';
                const bool half = moe && T <= MAX_MULTI_T && half_mode();
                if (half) half_start(layers[i + 1], mi, T); else if (moe) { r8_moe_in(layers[i + 1], T, 0, ev_router_ready); check_cuda(cudaEventRecord(ev_shortcut_ready, mst::main_st), "r8 sc"); }
                auto launch = [&](uint32_t seq) {                    // expert sums go behind the shared-expert part of exchange seq; earlier exchanges on that slot are shorter
                    if (!moe) return;
                    check_cuda(cudaEventSynchronize(ev_router_ready), "r8 rr");
                    exp_runner.launch_local_gpu_async(comp_pool, experts, static_cast<uint32_t>(mi), T, h_ids_pin, h_weights_pin, d_latent_f32, rdma_tx_slot_dev(seq) + yn, false, ev_shortcut_ready, 0, true, exp_runner.xp_kind);
                };
                if (op == 'M') { r8_gdp(L, c, gi++, rdma_tx_slot_dev(rdma.seq_id + half)); if (half) half_finish(layers[i + 1], T); launch(rdma.seq_id + 1u); }
                else { r8_dsa_project(L, T, cp2_sharded ? reinterpret_cast<__nv_bfloat16*>(rdma_tx_slot_dev(rdma.seq_id + half)) : d_q); if (half) half_finish(layers[i + 1], T); r8_dsa_core(c, si++, launch); canon::cgemm({{&mat(L.tids[14]), rdma_tx_cur_dev(), true}}, d_attn_mid, T); }
                if (T <= MAX_MULTI_T) read_ahead(i, T, false);
                check_cuda(cudaStreamSynchronize(mst::main_st), "r8 att");
                prof.dense_attn_s += now_sec() - t0;
                allreduce_and_wide_write(i, T);
                pm(&PrefillProf::cpu_sync_s);
            } else if (op == '-') {
                r8_ffn(L, 4, 5, T, rdma_tx_cur_dev());
                if (T <= MAX_MULTI_T) read_ahead(i, T, false);
                check_cuda(cudaStreamSynchronize(mst::main_st), "r8 ffn");
                prof.dense_attn_s += now_sec() - t0;
                allreduce_and_wide_write(i, T);
                pm(&PrefillProf::cpu_sync_s);
            } else {
                r8_ffn(L, 11, 12, T, rdma_tx_cur_dev());
                if (T <= MAX_MULTI_T) read_ahead(i, T, true);
                check_cuda(cudaStreamSynchronize(mst::main_st), "r8 sh");
                const double t1 = now_sec(); prof.dense_attn_s += t1 - t0;
                if (T <= MAX_MULTI_T && T >= 8 && half_mode() == 1 && cudaEventQuery(exp_runner.ev_done) != cudaSuccess) rdma.push(yn * sizeof(float));      // the experts are still running: send the shared part ahead
                check_cuda(cudaEventSynchronize(exp_runner.ev_done), "r8 moe");
                exp_runner.check_native();
                const double t2 = now_sec(); prof.moe_wait_s += t2 - t1;
                pm(&PrefillProf::expert_gemm_s);
                rdma.exchange_inplace((yn + mn) * sizeof(float));
                prof.rdma_s += now_sec() - t2;
                if (pf_prof.active) pf_prof.rdma_wait_s += now_sec() - t2;
                pm(&PrefillProf::cpu_sync_s);
                r8_moe_out(i, T, 0);
                if (mi == 0) ids_dump = node == 1 && T <= MAX_MULTI_T && study_access("/dev/shm/nc422_dump_ids", F_OK) == 0;
                if (ids_dump) { if (FILE* f = study_open("/dev/shm/nc422_ids.bin", "ab")) { const int32_t q[2] = {T, mi}; std::fwrite(q, 4, 2, f); std::fwrite(h_ids_pin, 40, T, f); std::fclose(f); } }
                mi++;
            }
            rh_row(i + 1, T); mid_layer(i + 1, T);
            if (do_trace) {
                check_cuda(cudaStreamSynchronize(mst::main_st), "trace sync");
                LayerTraceRec rec{}; rec.layer = i; rec.op = op;
                std::vector<__nv_bfloat16> wb(NUM_WIDE * D_MODEL);
                check_cuda(cudaMemcpy(wb.data(), d_wide + static_cast<size_t>(T - 1) * NUM_WIDE * D_MODEL, NUM_WIDE * D_MODEL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "tr d2h");
                rec.wide_last.resize(NUM_WIDE * D_MODEL);
                for (size_t k = 0; k < rec.wide_last.size(); k++) rec.wide_last[k] = __bfloat162float(wb[k]);
                if (op == 'E') { rec.has_router = true; std::memcpy(rec.router_ids, h_ids_pin + (T - 1) * 10, 10 * sizeof(int32_t)); std::memcpy(rec.router_weights, h_weights_pin + (T - 1) * 10, 10 * sizeof(float)); }
                layer_traces.push_back(std::move(rec));
            }
        }
        rdma.wait_log = nullptr;
    }

    void forward_batch_spmd(int T, int start_pos, int need_logits_count, uint32_t flags,
                            float inv_temp, float rep_p, float pres_p, float freq_p,
                            std::vector<Top5Pack>& out_t5,
                            std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2,
                            int slot_id = 0) {
        const bool do_trace = (node == 1) && ((flags & 512u) != 0);
        if (do_trace) layer_traces.clear();
        const FwdCtx c = make_ctx(0, {GrpIn{slot_id, T, start_pos, (flags & 1u) ? MTP_DEPTH : 0}});
        exp_runner.xp_kind = 3; r8_layers(c, do_trace); exp_runner.xp_kind = 0;
        out_t5.clear(); out_s1.clear(); out_s2.clear();
        const int nl = need_logits_count == 1 ? 1 : (need_logits_count == T && T <= 4) ? T : 0;
        if (nl) run_lm_head_batch_tp2_local(d_x_final + static_cast<size_t>(T - nl) * D_MODEL, nl, (flags & 2u) != 0, inv_temp, (flags & 8u) != 0, rep_p, pres_p, freq_p, (flags & 16u) != 0,
                                            out_t5, out_s1, out_s2, (flags & 32u) != 0, slot_id);
    }

    // Prefill pieces of several requests in one pass. toks: the pieces back to back in group order. out: one entry per group with last != 0.
    struct FwdGroupsHdr {
        uint32_t cmd; int32_t T, n_g; struct G { int32_t sid, n, pos0, last; } g[MAX_CONC_SLOTS];
        uint32_t flags_s[MAX_CONC_SLOTS]; float rep_s[MAX_CONC_SLOTS], pres_s[MAX_CONC_SLOTS], freq_s[MAX_CONC_SLOTS];
    };
    static constexpr uint32_t PF_STATES = 1u << 20, PF_STOPS = 1u << 21, RULE_FLAG = 1u << 22;      // RULE_FLAG: the request has an output rule (rule_guard.hpp)
    // R09: a long prompt is read in passes of seconds. With PF_STOPS the pass can be left between two layers, on both nodes at the same places: node 1 lets the requests that are writing take a step, admits new requests
    // and reads short prompts (pf_between), node 2 obeys commands until SPMD_PF_GO. The long pass keeps its rows in the first PF_LONG places of the three buffers that live from layer to layer, the passes in between use
    // the last MAX_CHUNK. Nothing else survives a layer: all queues are empty here. A token's result does not depend on who shares its pass, nor on when it is computed.
    static constexpr int PF_LONG = MACRO_MAX - MAX_CHUNK; std::function<int()> pf_between; bool pf_go = false; uint32_t pf_skip = 0; static constexpr uint32_t PF_DROP = 0xffffffffu; bool pf_dropped = false;      // PF_DROP: everybody whose prompt is read here has gone; pf_skip: stops left out, chosen by node 1 when nobody waits
    static int stop_every(int T) { return std::clamp(static_cast<int>(std::lround(0.19 / ((0.43 + 0.41 * T / 1024) / 37))), 1, 12); }      // pairs of layers between stops, about .2 s
    void pf_stop() {
        settle(); check_cuda(cudaDeviceSynchronize(), "pf stop"); std::fill(std::begin(wide_on), std::end(wide_on), false); std::fill(std::begin(slot_wide), std::end(slot_wide), false);
        __nv_bfloat16 *const w = d_wide, *const x = d_x_final, *const b = d_xb; const __nv_bfloat16* const in = xin; const int side = wide_side, half = half_on; const size_t o = static_cast<size_t>(PF_LONG) * D_MODEL;
        d_wide += o * NUM_WIDE; d_x_final += o; d_xb += o; ctx_base = PF_LONG / MAX_CHUNK; wide_side = 0;
        if (node == 1) {
            pf_skip = pf_between ? static_cast<uint32_t>(pf_between()) : 0u;
            const uint32_t c[2] = {SPMD_PF_GO, pf_skip}; if (rdma.rdma_ok) { std::memcpy(rdma.cur_tx() + 32, c, 8); rdma.send_boxed(8); } else RdmaPeerLink::tcp_send_all(peer_fd, c, 8);
        } else serve(true);
        check_cuda(cudaDeviceSynchronize(), "pf go"); d_wide = w; d_x_final = x; d_xb = b; xin = in; ctx_base = 0; wide_side = side; half_on = half; main_poll(false);
    }
    // study switch /dev/shm/nc422_tail, read by node 1 only: 0 = compute everything
    static uint32_t states_flag(int end, int n_prompt) { if (end > n_prompt - 1 - r09::DR_WMAX) return 0; int on = 1; if (FILE* f = study_open("/dev/shm/nc422_tail", "r")) { if (std::fscanf(f, "%d", &on) != 1) on = 1; std::fclose(f); } return on ? PF_STATES : 0; }
    // Prefill of up to MACRO_MAX tokens: dense and attention walk MAX_CHUNK sub-chunks, the experts run once over all tokens. Same operations as r8_layers.
    void forward_macro_spmd(const int* toks, int T, int start_pos, int need_logits_count, uint32_t flags,
                            float inv_temp, float rep_p, float pres_p, float freq_p,
                            std::vector<Top5Pack>& out_t5, std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2,
                            int slot_id, const FwdGroupsHdr* gh = nullptr) {      // gh: pieces of several prompts, back to back
        const size_t WS = static_cast<size_t>(NUM_WIDE) * D_MODEL; main_poll(false);
        const int nc = (T + MAX_CHUNK - 1) / MAX_CHUNK;
        FwdCtx ctx[N_CTX]; pmark = now_sec();
        if (gh) {
            int g = 0, done = 0;                                 // piece g, tokens of it already placed
            for (int k = 0; k < nc; k++) {
                std::vector<GrpIn> gs; int room = std::min(MAX_CHUNK, T - k * MAX_CHUNK);
                while (room > 0) { const auto& G = gh->g[g]; const int n = std::min(room, G.n - done); gs.push_back(GrpIn{G.sid, n, G.pos0 + done, 0}); room -= n; done += n; if (done == G.n) { g++; done = 0; } }
                ctx[k] = make_ctx(k, gs);
            }
        } else
        for (int k = 0; k < nc; k++) ctx[k] = make_ctx(k, {GrpIn{slot_id, std::min(MAX_CHUNK, T - k * MAX_CHUNK), start_pos + k * MAX_CHUNK, 0}});
        for (int k = 0; k < nc; k++) {
            const int off = k * MAX_CHUNK, n = ctx[k].T;
            const size_t eb = static_cast<size_t>(n) * D_MODEL * 2;
            if (node == 1) {
                upload_tokens(toks + off, n);
                check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, eb, cudaMemcpyDeviceToHost), "mc emb");
                rdma.exchange_asymmetric_chunk(nullptr, eb, nullptr, 0);
            } else {
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, eb);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), eb, cudaMemcpyHostToDevice), "mc emb2");
            }
            gpu_expand_emb_to_wide(d_emb_b, n, d_wide + off * WS); wide_next(-1, nullptr, nullptr, nullptr, n, off);
        }
        int gi = 0, si = 0, mi = 0; const int every = flags & PF_STOPS ? stop_every(T) : 0; int seg = 0; pf_skip = 0; pf_dropped = false; if (every && T > PF_LONG) { std::fprintf(stderr, "FATAL: pass too long for stops\n"); std::exit(59); }
        std::thread moe_th; gdp_sets(); wide_begin(nc);
        // R09: positions whose final hidden state nobody reads (all but the end of a prompt) only have to leave their states behind: nothing after the last layer with a state is computed for them
        int tail = -1; if (flags & PF_STATES) { tail = NUM_LAYERS - 1; while (tail >= 0 && static_cast<char>(layers[tail].op) != 'M' && static_cast<char>(layers[tail].op) != '*') tail--; if (tail >= 0 && static_cast<char>(layers[tail].op) != 'M') tail = -1; }
        for (int i = 0; i < NUM_LAYERS; i++) {
            const LayerSpec& L = layers[i]; const char op = static_cast<char>(L.op);
            auto read = [&](int k) { xin = d_x_final + static_cast<size_t>(k) * MAX_CHUNK * D_MODEL; };
            if (op != 'E') canon::long_layer();
            if (tail == i) { macro_gdp_layer(i, gi++, ctx, nc, true); break; }
            if (op == 'M' || op == '*') {
                if (i + 1 < NUM_LAYERS && static_cast<char>(layers[i + 1].op) == 'E') {       // the experts of the next layer run next to this one
                    if (wide_side && half_mode()) {                 // R09: each node computes half of the rows; the last exchange stays pending while the layer next to the experts starts
                        const LayerSpec& LE = layers[i + 1]; const int ng = (nc + GRP - 1) / GRP; const uint32_t m = static_cast<uint32_t>(mi);
                        pipe_chunks(ng, [&](int g, float* tx) -> size_t { if (ng == 1) settle(); need_wide(g * GRP, GRP); return half_long(LE, mi, std::min(GRP * MAX_CHUNK, T - g * GRP * MAX_CHUNK), g * GRP * MAX_CHUNK, tx); },
                            [this, &LE, &moe_th, ng, m, T](int g) {
                                join_long(LE, std::min(GRP * MAX_CHUNK, T - g * GRP * MAX_CHUNK), g * GRP * MAX_CHUNK); if (g + 1 < ng) return;
                                if (!ev_ids) check_cuda(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming), "ev ids"); check_cuda(cudaEventRecord(ev_ids, st_wide), "ids rec");
                                moe_th = std::thread([this, m, T] { check_cuda(cudaEventSynchronize(ev_ids), "mc router"); exp_runner.launch_local_gpu_async(comp_pool, experts, m, T, h_ids_pin, h_weights_pin, nullptr, nullptr, false, nullptr, 0, true, 2); });
                            });
                    } else {
                    for (int k = 0; k < nc; k += GRP) { if (k + GRP >= nc) settle(); need_wide(k, GRP); r8_moe_in(layers[i + 1], std::min(GRP * MAX_CHUNK, T - k * MAX_CHUNK), k * MAX_CHUNK, nullptr, true); }
                    if (!ev_ids) check_cuda(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming), "ev ids");
                    check_cuda(cudaEventRecord(ev_ids, mst::main_st), "ids rec"); const uint32_t m = static_cast<uint32_t>(mi);
                    moe_th = std::thread([this, m, T] { check_cuda(cudaEventSynchronize(ev_ids), "mc router"); exp_runner.launch_local_gpu_async(comp_pool, experts, m, T, h_ids_pin, h_weights_pin, nullptr, nullptr, false, nullptr, 0, true, 2); }); }
                }
                if (op == 'M') macro_gdp_layer(i, gi++, ctx, nc); else macro_dsa_layer(i, si++, ctx, nc);
            } else if (op == '-') {
                pipe_chunks(nc, [&](int k, float* tx) -> size_t { if (nc == 1) settle(); need_wide(k); read(k); r8_ffn(L, 4, 5, ctx[k].T, tx); return static_cast<size_t>(ctx[k].T) * D_MODEL * sizeof(float); },
                            [this, i, &ctx](int k) { wide_next(i, rdma_tx_last_dev(), rdma_rx_last_dev(), nullptr, ctx[k].T, k * MAX_CHUNK); });
            } else {
                pipe_chunks(nc, [&](int k, float* tx) -> size_t {
                    const int n = ctx[k].T; const size_t yn = static_cast<size_t>(n) * D_MODEL, mn = static_cast<size_t>(n) * MOE_LATENT;
                    const canon::C12Mat& u = mat(L.tids[11]); const int g = k % GRP;
                    if (static_cast<size_t>(u.M) * GRP > 11264) { std::fprintf(stderr, "FATAL: expert-layer FFN too wide\n"); std::exit(58); }
                    if (g == 0) {
                        if (nc <= GRP) settle();
                        const int m = std::min(GRP * MAX_CHUNK, T - k * MAX_CHUNK);
                        need_wide(k, GRP); read(k); canon::cgemm({{&u, d_ffn_mid, false, 0, 1}}, xin, m);
                    }
                    canon::cgemm({{&mat(L.tids[12]), tx, true}}, d_ffn_mid + static_cast<size_t>(g) * MAX_CHUNK * u.M, n);
                    if (k == 0) { settle(); if (moe_th.joinable()) moe_th.join(); check_cuda(cudaEventSynchronize(exp_runner.ev_done), "mc moe"); exp_runner.check_native(); }
                    check_cuda(cudaMemcpyAsync(tx + yn, exp_runner.d_partial_batch + static_cast<size_t>(k) * MAX_CHUNK * MOE_LATENT, mn * sizeof(float), cudaMemcpyDeviceToDevice, mst::main_st), "mc part");
                    return (yn + mn) * sizeof(float);
                }, [this, i, &ctx](int k) { r8_moe_out(i, ctx[k].T, k * MAX_CHUNK); });
                mi++;
            }
            seg++; if (every && seg >= 2 * every && i + 1 < NUM_LAYERS && static_cast<char>(layers[i + 1].op) != 'E') { seg = 0; if (pf_skip) pf_skip--; else pf_stop(); }      // the experts of the next layer would already be running
            if (pf_skip == PF_DROP) {                            // both nodes, at the same place; the slots' states are half advanced and worthless, the driver resets them
                pf_skip = 0; pf_dropped = true; snaps.clear(); settle(); check_cuda(cudaDeviceSynchronize(), "pf drop"); wide_side = 0; std::fill(std::begin(wide_on), std::end(wide_on), false); std::fill(std::begin(slot_wide), std::end(slot_wide), false);
                out_t5.clear(); out_s1.clear(); out_s2.clear(); return;
            }
        }
        snaps.clear();
        settle(); if (wide_side) { need_wide(0, N_CTX); check_cuda(cudaStreamSynchronize(st_wide), "wide fin"); wide_side = 0; std::fill(std::begin(slot_wide), std::end(slot_wide), false); }
        out_t5.clear(); out_s1.clear(); out_s2.clear();
        if (gh) { group_heads(*gh, out_t5); return; }
        if (need_logits_count == 1)
            run_lm_head_batch_tp2_local(d_x_final + static_cast<size_t>(T - 1) * D_MODEL, 1, (flags & 2u) != 0, inv_temp,
                                        (flags & 8u) != 0, rep_p, pres_p, freq_p, (flags & 16u) != 0,
                                        out_t5, out_s1, out_s2, (flags & 32u) != 0, slot_id);
        check_cuda(cudaStreamSynchronize(mst::main_st), "mc fin");
    }

    void driver_forward_macro(int slot_id, const int* toks, int T, int start_pos, int need_logits_count, uint32_t flags,
                              float inv_temp, float rep_p, float pres_p, float freq_p,
                              std::vector<Top5Pack>& t5, std::vector<SamplePack>& s1, std::vector<SamplePack>& s2) {
        long_seen = true;
        uint32_t hdr[2] = {SPMD_FORWARD_MACRO, static_cast<uint32_t>(slot_id)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr, 8);
        FwdCmdHdr ch{SPMD_FORWARD, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p};
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        forward_macro_spmd(toks, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, t5, s1, s2, slot_id);
    }

    uint64_t sp_n = 0;
    void group_heads(const FwdGroupsHdr& h, std::vector<Top5Pack>& out) {      // logits after the last token of every prompt that ends in this pass
        out.clear();
        uint8_t so[MAX_MULTI_T]{}; int n = 0, at = 0; bool need_full = false;
        for (int i = 0; i < h.n_g; i++) {
            at += h.g[i].n;
            if (!h.g[i].last) continue;
            check_cuda(cudaMemcpyAsync(d_x + static_cast<size_t>(n) * D_MODEL, d_x_final + static_cast<size_t>(at - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice, mst::main_st), "grp h");
            so[n++] = static_cast<uint8_t>(h.g[i].sid); need_full |= (h.flags_s[h.g[i].sid] & 2u) != 0;
        }
        if (n) run_lm_head_multi_local(d_x, n, need_full, so, h.flags_s, h.rep_s, h.pres_s, h.freq_s, out);
        check_cuda(cudaStreamSynchronize(mst::main_st), "grp fin");
    }
    void forward_groups_spmd(const FwdGroupsHdr& h, std::vector<Top5Pack>& out) {
        std::vector<GrpIn> gs; int T = 0;
        for (int i = 0; i < h.n_g; i++) { gs.push_back(GrpIn{h.g[i].sid, h.g[i].n, h.g[i].pos0, 0}); T += h.g[i].n; }
        if (T != h.T || T > MAX_CHUNK) { std::fprintf(stderr, "FATAL: group prefill layout\n"); std::exit(53); }
        exp_runner.xp_kind = 3; r8_layers(make_ctx(0, gs), false); exp_runner.xp_kind = 0;
        group_heads(h, out);
    }
    void driver_forward_mgroups(const int* toks, FwdGroupsHdr h, uint32_t flags, std::vector<Top5Pack>& out) {      // more than MAX_CHUNK tokens
        long_seen = true;
        h.cmd = SPMD_FORWARD_MGROUPS; RdmaPeerLink::tcp_send_all(peer_fd, &h, sizeof(h)); RdmaPeerLink::tcp_send_all(peer_fd, &flags, 4);
        std::vector<SamplePack> a, b; forward_macro_spmd(toks, h.T, 0, 0, flags, 1.0f, 1.0f, 0.0f, 0.0f, out, a, b, 0, &h);
    }
    void driver_forward_groups(const int* toks, FwdGroupsHdr h, std::vector<Top5Pack>& out) {
        h.cmd = SPMD_FORWARD_GROUPS;
        upload_tokens(toks, h.T);
        RdmaPeerLink::tcp_send_all(peer_fd, &h, sizeof(h));
        const size_t eb = static_cast<size_t>(h.T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, eb, cudaMemcpyDeviceToHost), "d2h g emb");
        rdma.exchange_asymmetric_chunk(nullptr, eb, nullptr, 0);
        forward_groups_spmd(h, out);
    }

    struct StepStat { uint64_t n = 0, toks = 0; double fwd = 0, gap = 0, head = 0, last_end = 0, d0 = 0, m0 = 0, r0 = 0, mtp = 0, mtp_head = 0; int mtp_n = 0, mtp_t = 0; } mstat;
    void forward_batch_spmd_multi(const FwdMultiHdr& h, std::vector<Top5Pack>& out_t5) {
        const int T = h.T; half_on = h.pad;
        const double ms_t0 = now_sec();
        { static double at = 0; if (ms_t0 - at > 1.0) { at = ms_t0; int v = 0; if (FILE* f = study_open("/dev/shm/nc422_cg_mode", "r")) { if (std::fscanf(f, "%d", &v) != 1) v = 0; std::fclose(f); } canon::dense_plan_mode = v; } }      // study switch
        if (mstat.last_end > 0 && ms_t0 - mstat.last_end < 1.0) mstat.gap += ms_t0 - mstat.last_end;
        bool need_full = false; std::vector<GrpIn> gs; uint32_t seen = 0;
        for (int t = 0; t < T; t++) {
            const int sid = h.slot_of[t], sn = h.snap_of[t];
            if (h.flags_s[sid] & 2u) need_full = true;
            const bool cont = t > 0 && h.slot_of[t - 1] == sid;
            if (!cont) { if (seen & (1u << sid)) { std::fprintf(stderr, "FATAL: tokens of a request are not contiguous\n"); std::exit(52); } seen |= 1u << sid; gs.push_back(GrpIn{sid, 0, h.pos_of[t], 0}); }
            GrpIn& g = gs.back();
            if (h.pos_of[t] != g.pos0 + g.n || (sn >= 0 && sn != g.n)) { std::fprintf(stderr, "FATAL: unexpected token layout in a shared step\n"); std::exit(53); }
            if (sn >= 0) g.n_snap = sn + 1;
            g.n++;
        }
        const bool sp = node == 1 && !pf_prof.active && ++sp_n % 10 == 0 && study_access("/dev/shm/nc422_step_profile", F_OK) == 0;      // study switch: exclusive times of every 10th step
        const PrefillProf sp_keep = pf_prof;
        if (sp) { check_cuda(cudaStreamSynchronize(mst::main_st), "sp"); pf_prof = PrefillProf{}; pf_prof.active = true; pmark = now_sec(); }
        const double sp0 = now_sec();
        const FwdCtx c = make_ctx(0, gs, true);
        exp_runner.xp_kind = 1; r8_layers(c, false); exp_runner.xp_kind = 0;
        out_t5.clear();
        const double ms_t1 = now_sec(); rh_write(h); mid_pass(T);
        run_lm_head_multi_local(d_x_final, T, need_full, h.slot_of, h.flags_s, h.rep_s, h.pres_s, h.freq_s, out_t5, false, &h);
        rule_pass(d_x_final, h, need_full, out_t5);
        if (sp) {
            pm(&PrefillProf::mtp_prefill_s); const PrefillProf q = pf_prof; pf_prof = sp_keep;
            std::printf("[STEPPROF] T=%d users=%d total %.1f ms: GDP matrices %.1f, GDP recurrence %.1f, DSA matrices %.1f, DSA quant+select %.1f, DSA exchange+merge %.1f, DSA attention %.1f, router+latent+out %.1f, FFN+shared %.1f, expert wait %.1f, exchange+write %.1f (network %.1f), head %.1f\n",
                        T, static_cast<int>(gs.size()), (now_sec() - sp0) * 1e3, q.gdp_proj_s * 1e3, q.gdp_loop_s * 1e3, q.dsa_proj_s * 1e3, q.dsa_attn_s * 1e3, q.dsa_cp2_rdma_s * 1e3, q.dsa_core_s * 1e3, q.moe_group_cpu_s * 1e3, q.dense_shared_s * 1e3, q.expert_gemm_s * 1e3, q.cpu_sync_s * 1e3, q.rdma_wait_s * 1e3, q.mtp_prefill_s * 1e3);
            std::fflush(stdout);
        }
        mstat.last_end = now_sec();
        mstat.head += mstat.last_end - ms_t1; mstat.fwd += mstat.last_end - ms_t0; mstat.n++; mstat.toks += T;
        if (mstat.n == 100) {
            std::printf("[MSTEP] T=%.1f fwd=%.1fms (dense+attn %.1f, moe_wait %.1f, rdma %.1f, head %.1f) gap=%.1fms (drafts %.1f, draft head %.1f, passes %.1f, tokens %.1f), states advanced in pauses %.0f%%\n", mstat.toks / 100.0, mstat.fwd * 10,
                        (prof.dense_attn_s - mstat.d0) * 10, (prof.moe_wait_s - mstat.m0) * 10, (prof.rdma_s - mstat.r0) * 10, mstat.head * 10, mstat.gap * 10, mstat.mtp * 10, mstat.mtp_head * 10, mstat.mtp_n / 100.0, mstat.mtp_t / 100.0, 100.0 * cm_n[0] / std::max<uint64_t>(1, cm_n[0] + cm_n[1])); cm_n[0] = cm_n[1] = 0;
            std::fflush(stdout);
            mstat = StepStat{}; mstat.last_end = now_sec(); mstat.d0 = prof.dense_attn_s; mstat.m0 = prof.moe_wait_s; mstat.r0 = prof.rdma_s;
        }
    }

    // ---------- Exact Global Sampling & Probability Computation across 262,144 Vocab ----------
    struct GlobalDist {
        std::vector<int32_t> ids;
        std::vector<float> probs;
        int32_t top1_id = 0;
    };

    static GlobalDist build_global_dist(const SamplePack& s1, const SamplePack& s2,
                                        float temperature, int top_k, float top_p, float min_p) {
        const float inv_t = 1.0f / std::max(1e-6f, temperature);
        float g_max = std::max(s1.max_s, s2.max_s);
        double g_sum = static_cast<double>(s1.sum_e) * std::exp(static_cast<double>(s1.max_s - g_max)) +
                       static_cast<double>(s2.sum_e) * std::exp(static_cast<double>(s2.max_s - g_max));

        struct Cand { int32_t id; float logit; float prob; };
        std::vector<Cand> cands;
        cands.reserve(2 * SAMPLE_TOPK);
        for (int i = 0; i < SAMPLE_TOPK; i++) {
            if (s1.vals[i] > -1e30f) {
                float p = static_cast<float>(std::exp(static_cast<double>(s1.vals[i] * inv_t - g_max)) / g_sum);
                cands.push_back({s1.ids[i], s1.vals[i], p});
            }
            if (s2.vals[i] > -1e30f) {
                float p = static_cast<float>(std::exp(static_cast<double>(s2.vals[i] * inv_t - g_max)) / g_sum);
                cands.push_back({s2.ids[i] + VOCAB_LOCAL, s2.vals[i], p});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
        });
        if (top_k > 0 && static_cast<int>(cands.size()) > top_k) cands.resize(top_k);
        if (min_p > 0.0f && !cands.empty()) {
            float cut = cands[0].prob * min_p;
            while (cands.size() > 1 && cands.back().prob < cut) cands.pop_back();
        }
        if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < cands.size(); keep++) {
                cum += cands[keep].prob;
                if (cum >= top_p) { keep++; break; }
            }
            if (keep < 1) keep = 1;
            if (keep < cands.size()) cands.resize(keep);
        }
        double z = 0.0;
        for (const auto& c : cands) z += c.prob;
        GlobalDist gd;
        gd.top1_id = cands.empty() ? 0 : cands[0].id;
        gd.ids.reserve(cands.size());
        gd.probs.reserve(cands.size());
        for (const auto& c : cands) {
            gd.ids.push_back(c.id);
            gd.probs.push_back(static_cast<float>(c.prob / std::max(1e-30, z)));
        }
        return gd;
    }

    static int32_t sample_from_dist(const GlobalDist& gd, std::mt19937_64& rng, float* out_prob = nullptr) {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng), acc = 0.0;
        for (size_t i = 0; i < gd.ids.size(); i++) {
            acc += gd.probs[i];
            if (r <= acc || i + 1 == gd.ids.size()) {
                if (out_prob) *out_prob = gd.probs[i];
                return gd.ids[i];
            }
        }
        return gd.top1_id;
    }

    static float prob_of(const GlobalDist& gd, int32_t tok) {
        for (size_t i = 0; i < gd.ids.size(); i++) if (gd.ids[i] == tok) return gd.probs[i];
        return 0.0f;
    }

    static int32_t sample_residual(const GlobalDist& p, const GlobalDist& q, std::mt19937_64& rng) {
        std::vector<float> res(p.ids.size());
        double z = 0.0;
        for (size_t i = 0; i < p.ids.size(); i++) {
            float r = std::max(0.0f, p.probs[i] - prob_of(q, p.ids[i]));
            res[i] = r; z += r;
        }
        if (z <= 1e-12) return sample_from_dist(p, rng);
        std::uniform_real_distribution<double> u(0.0, z);
        double r = u(rng), acc = 0.0;
        for (size_t i = 0; i < p.ids.size(); i++) {
            acc += res[i];
            if (r <= acc || i + 1 == p.ids.size()) return p.ids[i];
        }
        return p.top1_id;
    }

    // ---------- Node 1 Driver Helpers ----------
    void driver_reset() {
        uint32_t cmd = SPMD_RESET;
        RdmaPeerLink::tcp_send_all(peer_fd, &cmd, 4);
        reset_state_local();
    }

    bool driver_ensure_cap(int need_tokens, bool allow_free_extra = true) {
        if (allow_free_extra && need_tokens > 16384 && any_extra_allocated()) driver_free_extra_slots();
        const int was = kv_cache.num_pages.load(); uint32_t hdr_c[2] = {SPMD_ENSURE_CAP, static_cast<uint32_t>(need_tokens)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr_c, 8);
        bool ok1 = kv_cache.ensure_capacity(need_tokens, exp_runner, dsa_scratch);
        uint32_t ok2 = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ok2, 4);
        if (ok1 && ok2 != 0) return true;
        driver_shrink_cap(std::max(1, was)); return false;      // g4: as in driver_slot_pages
    }

    bool driver_ensure_slot(int sid, int need_mtp_snaps) {
        if (sid == 0) return true;
        uint32_t msg[3] = {SPMD_ENSURE_SLOT, static_cast<uint32_t>(sid), static_cast<uint32_t>(std::max(0, std::min(MTP_DEPTH, need_mtp_snaps)))};
        RdmaPeerLink::tcp_send_all(peer_fd, msg, 12);
        bool ok1 = ensure_slot_local(sid, need_mtp_snaps);
        uint32_t ok2 = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ok2, 4);
        return ok1 && (ok2 != 0);
    }

    bool driver_slot_pages(int sid, int want) {
        auto both = [&](int n) {
            uint32_t msg[3] = {SPMD_SLOT_PAGES, static_cast<uint32_t>(sid), static_cast<uint32_t>(n)}; RdmaPeerLink::tcp_send_all(peer_fd, msg, 12);
            const bool ok1 = set_slot_pages_local(sid, n); uint32_t ok2 = 0; RdmaPeerLink::tcp_recv_all(peer_fd, &ok2, 4); return ok1 && ok2 != 0;
        };
        const int was = slot_pages(sid); if (both(want)) return true;
        if (want > was) both(std::max(1, was)); return false;      // g4: a node without room: both go back to what they had. Up to g3 the scheduler, which looks at the pages of node 1, went on with pages that node 2 did not have
    }

    void driver_free_extra_slots() {
        uint32_t cmd = SPMD_FREE_EXTRA_SLOTS;
        RdmaPeerLink::tcp_send_all(peer_fd, &cmd, 4);
        free_extra_slots_local();
        uint32_t ack = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ack, 4);
    }

    // R10: tokens from this position on are generated, not read. A function of the request alone, so that an answer does not depend on how its prompt was divided or whether it was read again after a pause
    void driver_dec_from(int sid, int pos) {
        if (!(canon::calc_mode & canon::CM_SCORE)) return; canon::dsa_dec_from[sid] = pos; uint32_t m[3] = {SPMD_DEC_FROM, static_cast<uint32_t>(sid), static_cast<uint32_t>(pos)}; RdmaPeerLink::tcp_send_all(peer_fd, m, 12);
    }
    void driver_reset_slot(int sid) {
        if (sid == 0) { driver_reset(); return; }
        uint32_t msg[2] = {SPMD_RESET_SLOT, static_cast<uint32_t>(sid)};
        RdmaPeerLink::tcp_send_all(peer_fd, msg, 8);
        reset_slot_local(sid);
    }

    void driver_restore_gdp_slot(int sid, int snap_idx) {
        if (sid == 0) { driver_restore_gdp(snap_idx); return; }
        uint32_t msg[3] = {SPMD_RESTORE_GDP_SLOT, static_cast<uint32_t>(sid), static_cast<uint32_t>(snap_idx)};
        if (rdma.rdma_ok) { std::memcpy(rdma.cur_tx() + 32, msg, 12); rdma.send_boxed(12); } else RdmaPeerLink::tcp_send_all(peer_fd, msg, 12);
        restore_gdp_slot_local(sid, snap_idx);
    }

    void driver_set_pen_prompt_slot(int sid, const std::vector<int>& prompt) {
        if (sid == 0) { driver_set_pen_prompt(prompt); return; }
        std::vector<uint32_t> pb1(VOCAB_LOCAL / 32, 0u), pb2(VOCAB_LOCAL / 32, 0u);
        for (int tid : prompt) {
            tid = real_tok(tid);      // as for slot 0: every token of an image counts as the image token
            if (tid >= 0 && tid < VOCAB_LOCAL) pb1[tid >> 5] |= (1u << (tid & 31));
            else if (tid >= VOCAB_LOCAL && tid < VOCAB_SIZE) { int lid = tid - VOCAB_LOCAL; pb2[lid >> 5] |= (1u << (lid & 31)); }
        }
        check_cuda(cudaMemcpy(slot_prompt_bits(sid), pb1.data(), pb1.size() * 4, cudaMemcpyHostToDevice), "h2d sl pb1");
        check_cuda(cudaMemset(slot_hist_counts(sid), 0, VOCAB_LOCAL * sizeof(int32_t)), "z sl gc1");
        uint32_t msg[2] = {SPMD_SET_PEN_PROMPT_SLOT, static_cast<uint32_t>(sid)};
        RdmaPeerLink::tcp_send_all(peer_fd, msg, 8);
        RdmaPeerLink::tcp_send_all(peer_fd, pb2.data(), pb2.size() * 4);
    }

    void driver_inc_pen_gen_slot(int sid, int32_t tid) {
        if (sid == 0) { driver_inc_pen_gen(tid); return; }
        if (tid >= 0 && tid < VOCAB_LOCAL) {
            gpu_inc_gen_count(slot_hist_counts(sid), tid);
        } else if (tid >= VOCAB_LOCAL && tid < VOCAB_SIZE) {
            uint32_t msg[3] = {SPMD_INC_PEN_GEN_SLOT, static_cast<uint32_t>(sid), static_cast<uint32_t>(tid - VOCAB_LOCAL)};
            RdmaPeerLink::tcp_send_all(peer_fd, msg, 12);
        }
    }

    void driver_shrink_cap(int keep_pages) {
        uint32_t hdr_c[2] = {SPMD_SHRINK_CAP, static_cast<uint32_t>(keep_pages)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr_c, 8);
        kv_cache.shrink_to_pages(keep_pages, exp_runner, default_target_slabs);
        uint32_t ack = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ack, 4);
    }

    void driver_restore_gdp(int slot) {
        uint32_t c[2] = {SPMD_RESTORE_GDP, static_cast<uint32_t>(slot)};
        if (rdma.rdma_ok) { std::memcpy(rdma.cur_tx() + 32, c, 8); rdma.send_boxed(8); } else RdmaPeerLink::tcp_send_all(peer_fd, c, 8);
        restore_gdp_snapshot_local(slot);
    }

    void keep_head_local(const FwdGroupsHdr& h, int cp, std::vector<Top5Pack>& out) {
        check_cuda(cudaMemcpyAsync(d_x_final, d_keep_h + static_cast<size_t>(cp) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice, mst::main_st), "head row"); group_heads(h, out);
    }
    void driver_keep_head(FwdGroupsHdr h, int cp, std::vector<Top5Pack>& out) {
        h.cmd = SPMD_KEEP_HEAD; const uint32_t c = static_cast<uint32_t>(cp); RdmaPeerLink::tcp_send_all(peer_fd, &h, sizeof(h)); RdmaPeerLink::tcp_send_all(peer_fd, &c, 4); keep_head_local(h, cp, out);
    }
    void driver_keep_own(int sid, int pos) {
        uint32_t c[3] = {SPMD_KEEP_OWN, static_cast<uint32_t>(sid), static_cast<uint32_t>(pos)}; RdmaPeerLink::tcp_send_all(peer_fd, c, 12); check_cuda(cudaDeviceSynchronize(), "own sync"); own_pages(sid, pos / KV_PAGE_TOKENS, true);
    }
    void driver_keep_state(int sid, int cp, bool save, int row = -1) {
        uint32_t c[4] = {save ? SPMD_KEEP_SAVE : SPMD_KEEP_LOAD, static_cast<uint32_t>(sid), static_cast<uint32_t>(cp), static_cast<uint32_t>(row + 1)};
        if (save) cp_head = row >= 0 ? cp_head | 1u << cp : cp_head & ~(1u << cp);
        RdmaPeerLink::tcp_send_all(peer_fd, c, 16); keep_state_local(sid, cp, save, row);
    }
    void driver_keep_copy(int from, int to, int tokens) {
        uint32_t c[4] = {SPMD_KEEP_COPY, static_cast<uint32_t>(from), static_cast<uint32_t>(to), static_cast<uint32_t>(tokens)};
        RdmaPeerLink::tcp_send_all(peer_fd, c, 16); keep_copy_local(from, to, tokens);
    }
    static int common(const std::vector<int>& a, const std::vector<int>& b) { const size_t m = std::min(a.size(), b.size()); return static_cast<int>(std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(m), b.begin()).first - a.begin()); }
    static int keep_pages(size_t tokens) { return static_cast<int>((tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS); }
    double keep_worth(const Kept& k) const { return (k.shared ? 2.0 : 1.0) * (1.0 + (static_cast<double>(k.tok.size()) - k.base) / 1024.0) / (60.0 + now_sec() - k.used); }      // time saved by it, less for one that waits long
    void keep_drop(int sid) {
        if (kept[sid].cp >= 0) park_flush(sid);
        Kept& k = kept[sid]; if (k.cp < 0) return; pf_free(k.fr);
        cp_busy &= ~(1u << k.cp); if (k.cp2 >= 0) cp_busy &= ~(1u << k.cp2); k = Kept{};
        if (sid == 0) { if (kv_cache.num_pages.load() > 2) driver_shrink_cap(2); } else if (slot_pages(sid) > 1) driver_slot_pages(sid, 1);
    }
    bool keep_drop_one(uint32_t stay, double below = 1e30) {
        int w = -1; for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!(stay >> i & 1u) && kept[i].cp >= 0 && keep_worth(kept[i]) < below && (w < 0 || keep_worth(kept[i]) < keep_worth(kept[w]))) w = i;
        if (w < 0) return false;
        keep_drop(w); return true;
    }
    void keep_drop_all() { while (keep_drop_one(0)) {} }
    // Memory that new requests may count on. MemAvailable alone deceives: a burst of requests pushes pages of other programs to swap, and they come back half a minute later. So: what was free (on the node with less)
    // while nobody was at work, minus what requests hold now, and never more than MemAvailable says.
    size_t mem_base = 0, idle_mem[4] = {0, 0, 0, 0}; int idle_n = 0; bool long_seen = false; static constexpr size_t FIRST_LONG = 450ull << 20;      // FIRST_LONG: the driver takes it at the first long prompt and keeps it
    size_t raw_avail() { return std::min<size_t>(get_mem_avail_bytes(), query_peer_stats().mem_avail_bytes); }
    size_t req_bytes() {                                                       // pages (shared ones once), slots and states of requests and kept conversations, on each node; measured: 33 MiB, 37 MiB, 30 MiB
        std::unordered_set<const uint8_t*> seen, cool; size_t slots = 0, cps = 0;      // cool: only the index rows of a cold page are in memory
        for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) { slots += sid > 0 && extra[sid - 1].allocated; for (int pg = 0; pg < slot_pages(sid); pg++) (pg_cold(kv_page(sid, 0, pg)) ? cool : seen).insert(kv_page(sid, 0, pg)); }
        for (int c = 0; c < MAX_PREFIX_CPS; c++) cps += d_prefix_conv[c] != nullptr;
        return seen.size() * (page_rows() * (DSA_KV_ROW_BYTES + DSA_IDX_ROW_BYTES) * NUM_DSA / 100 * 107) + cool.size() * (page_rows() * DSA_IDX_ROW_BYTES * NUM_DSA / 100 * 107) + (cold.stage ? size_t(64) << 20 : 0) + slots * (37ull << 20) + cps * (30ull << 20) + vis_bytes();
    }
    void mem_idle(bool start = false) {                                        // every 5 s while nobody is at work; counts after 20 s
        const size_t m = raw_avail() + req_bytes() - (long_seen ? 0 : FIRST_LONG); if (start) { mem_base = m; return; }
        idle_mem[idle_n++ % 4] = m; if (idle_n >= 4) mem_base = *std::max_element(idle_mem, idle_mem + 4);
    }
    size_t both_avail() { const size_t r = raw_avail(), u = req_bytes(); return mem_base ? std::min(r, mem_base > u ? mem_base - u : 0) : r; }
    void save_cp2(int i) { if (kept[i].cp >= 0 && kept[i].cp2 >= 0 && !kept[i].disk && kept[i].pos2 >= 4096) park_flush(i); }      // R10: reading so much again takes seconds, writing it a fraction of one
    bool keep_trim(uint32_t stay) {                                            // buffers that hold nothing, or the turn before the last
        bool any = false; for (int i = 0; i < MAX_CONC_SLOTS; i++) if (Kept& k = kept[i]; k.cp2 >= 0 && !(stay >> i & 1u)) { save_cp2(i); cp_busy &= ~(1u << k.cp2); k.cp2 = -1; }
        return free_cps(0) || any;
    }
    bool free_cps(int first) {                                                 // buffers from number `first` on that nobody uses; the exclusive path must not go on from them either
        bool any = false; for (int c = first; c < MAX_PREFIX_CPS; c++) if (d_prefix_conv[c] && !(cp_busy >> c & 1u)) {
            uint32_t m[2] = {SPMD_KEEP_FREE, static_cast<uint32_t>(c)}; RdmaPeerLink::tcp_send_all(peer_fd, m, 8); keep_free_local(c); any = true;
            prefix_cps.erase(std::remove_if(prefix_cps.begin(), prefix_cps.end(), [&](const PrefixCp& q) { return q.slot == c; }), prefix_cps.end());
        }
        return any;
    }
    void keep_room(int pages, uint32_t stay, size_t least = KEEP_MIN) {        // before pages are added: kept conversations must not push the free memory down
        for (;;) {
            bool any = false; for (int c = 0; c < MAX_PREFIX_CPS; c++) any |= d_prefix_conv[c] && !(cp_busy >> c & 1u);
            for (int i = 0; i < MAX_CONC_SLOTS; i++) any |= !(stay >> i & 1u) && (kept[i].cp >= 0 || kept[i].cp2 >= 0);
            if (!any || both_avail() >= least + std::max(0, pages) * KEEP_PAGE) return;
            if (!keep_trim(stay) && !keep_drop_one(stay)) return;
        }
    }
    // how many tokens of prompt p slot sid can take over (0: none), and from which buffer. All of p only if the final hidden state of its last token is there
    int keep_match(int sid, const std::vector<int>& p, int* buf = nullptr) const {
        const Kept& k = kept[sid]; if (k.cp < 0) return 0;
        const int c = common(k.tok, p), n = static_cast<int>(p.size()); auto fits = [&](int pos, int b) { return pos > 0 && pos <= c && (pos < n || (cp_head >> b & 1u)) && cp_fits(b, pos); };
        if (fits(static_cast<int>(k.tok.size()), k.cp)) { if (buf) *buf = k.cp; return static_cast<int>(k.tok.size()); }
        if (k.cp2 >= 0 && fits(k.pos2, k.cp2)) { if (buf) *buf = k.cp2; return k.pos2; }
        return 0;
    }
#include "r10_park.inc"
    static int keep_on() { int on = 2; if (FILE* f = study_open("/dev/shm/nc422_keep", "r")) { if (std::fscanf(f, "%d", &on) != 1) on = 2; std::fclose(f); } return on; }      // 0: off, 1: conversations only, 2: also shared beginnings

    void driver_save_prefix_cp(int slot) {
        uint32_t c[2] = {SPMD_SAVE_PREFIX_CP, static_cast<uint32_t>(slot)};
        RdmaPeerLink::tcp_send_all(peer_fd, c, 8);
        save_prefix_cp_local(slot);
    }

    void driver_load_prefix_cp(int slot) {
        uint32_t c[2] = {SPMD_LOAD_PREFIX_CP, static_cast<uint32_t>(slot)};
        RdmaPeerLink::tcp_send_all(peer_fd, c, 8);
        load_prefix_cp_local(slot);
    }

    void driver_clear_cache() {
        uint32_t c = SPMD_CLEAR_CACHE;
        RdmaPeerLink::tcp_send_all(peer_fd, &c, 4);
        exp_runner.clear_cache();
        uint32_t ack = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ack, 4);
    }

    void driver_set_pen_prompt(const std::vector<int>& prompt) {
        std::vector<uint32_t> pb1(VOCAB_LOCAL / 32, 0u), pb2(VOCAB_LOCAL / 32, 0u);
        for (int tid : prompt) {
            tid = real_tok(tid);
            if (tid >= 0 && tid < VOCAB_LOCAL) {
                pb1[tid >> 5] |= (1u << (tid & 31));
            } else if (tid >= VOCAB_LOCAL && tid < VOCAB_SIZE) {
                int lid = tid - VOCAB_LOCAL;
                pb2[lid >> 5] |= (1u << (lid & 31));
            }
        }
        check_cuda(cudaMemcpy(d_prompt_bits, pb1.data(), pb1.size() * 4, cudaMemcpyHostToDevice), "h2d pb1");
        check_cuda(cudaMemset(d_hist_counts, 0, VOCAB_LOCAL * sizeof(int32_t)), "z gc1");
        uint32_t cmd = SPMD_SET_PEN_PROMPT;
        RdmaPeerLink::tcp_send_all(peer_fd, &cmd, 4);
        RdmaPeerLink::tcp_send_all(peer_fd, pb2.data(), pb2.size() * 4);
    }

    void driver_inc_pen_gen(int32_t tid) {
        if (tid >= 0 && tid < VOCAB_LOCAL) {
            gpu_inc_gen_count(d_hist_counts, tid);
        } else if (tid >= VOCAB_LOCAL && tid < VOCAB_SIZE) {
            uint32_t msg[2] = {SPMD_INC_PEN_GEN, static_cast<uint32_t>(tid - VOCAB_LOCAL)};
            RdmaPeerLink::tcp_send_all(peer_fd, msg, 8);
        }
    }

    void driver_forward_embeds_on_gpu(int T, int start_pos, int need_logits_count, uint32_t flags,
                                      float inv_temp, float rep_p, float pres_p, float freq_p,
                                      std::vector<Top5Pack>& out_t5,
                                      std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2) {
        double t0 = pf_prof.active ? now_sec() : 0.0;
        FwdCmdHdr ch{SPMD_FORWARD, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p};
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        size_t emb_b = static_cast<size_t>(T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, emb_b, cudaMemcpyDeviceToHost), "d2h emb");
        if (pf_prof.active) { pf_prof.cpu_sync_s += (now_sec() - t0); t0 = now_sec(); }
        rdma.exchange_asymmetric_chunk(nullptr, emb_b, nullptr, 0);
        if (pf_prof.active) pf_prof.rdma_wait_s += (now_sec() - t0);
        forward_batch_spmd(T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, out_t5, out_s1, out_s2);
    }

    void driver_forward_tokens(const int* toks, int T, int start_pos, int need_logits_count, uint32_t flags,
                               float inv_temp, float rep_p, float pres_p, float freq_p,
                               std::vector<Top5Pack>& out_t5,
                               std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2) {
        double t0 = pf_prof.active ? now_sec() : 0.0;
        upload_tokens(toks, T);
        if (pf_prof.active) { check_cuda(cudaStreamSynchronize(mst::main_st), "prof emb"); pf_prof.dense_shared_s += (now_sec() - t0); }
        driver_forward_embeds_on_gpu(T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, out_t5, out_s1, out_s2);
    }

    void driver_forward_tokens_slot(int slot_id, const int* toks, int T, int start_pos, int need_logits_count, uint32_t flags,
                                    float inv_temp, float rep_p, float pres_p, float freq_p,
                                    std::vector<Top5Pack>& out_t5,
                                    std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2) {
        if (slot_id == 0) {
            driver_forward_tokens(toks, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, out_t5, out_s1, out_s2);
            return;
        }
        upload_tokens(toks, T);
        uint32_t hdr_p[2] = {SPMD_FORWARD_SLOT, static_cast<uint32_t>(slot_id)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr_p, 8);
        FwdCmdHdr ch{SPMD_FORWARD, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p};
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        size_t emb_b = static_cast<size_t>(T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, emb_b, cudaMemcpyDeviceToHost), "d2h sl emb");
        rdma.exchange_asymmetric_chunk(nullptr, emb_b, nullptr, 0);
        forward_batch_spmd(T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, out_t5, out_s1, out_s2, slot_id);
    }

    void driver_forward_multi(const int* toks, const FwdMultiHdr& hdr_in, std::vector<Top5Pack>& out_t5) {
        FwdMultiHdr ch = hdr_in;
        ch.cmd = SPMD_FORWARD_MULTI; half_poll(); ch.pad = half_next;      // the switch travels with the step: both nodes change at the same time
        check_cuda(cudaMemcpy(d_tokens_b, toks, ch.T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d m tok");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, ch.T, d_emb_b);
        if (rdma.rdma_ok) {
            std::memcpy(rdma.cur_tx() + 32, &ch, sizeof(ch)); const size_t eb = static_cast<size_t>(ch.T) * D_MODEL * 2;
            check_cuda(cudaMemcpy(rdma.cur_tx() + BOX_EMB, d_emb_b, eb, cudaMemcpyDeviceToHost), "d2h m emb"); rdma.send_boxed(BOX_EMB - 32 + eb);
            forward_batch_spmd_multi(ch, out_t5); return;
        }
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, emb_b, cudaMemcpyDeviceToHost), "d2h m emb");
        rdma.exchange_asymmetric_chunk(nullptr, emb_b, nullptr, 0);
        forward_batch_spmd_multi(ch, out_t5);
    }

    // Batched Multi-Slot MTP Forward (T <= 16 across slots 0..3; runs 1 MTP layer + 1 TP=2 LM head for selected output indices!)
    static constexpr int N_DP = 12; double dp_acc[N_DP] = {}, dp_last = 0; bool dp_on = false; int dp_n = 0;
    void dp(int k) { if (!dp_on) return; check_cuda(cudaDeviceSynchronize(), "dp"); const double n = now_sec(); if (k >= 0) dp_acc[k] += n - dp_last; dp_last = n; }
    void dp_step() {
        if (++dp_n % 100 == 0) {
            if (dp_on) { static const char* nm[N_DP] = {"draft embed+KV", "draft attention", "draft router", "draft experts+shared", "draft wait peer", "draft out", "draft head", "choose", "rollback", "stream", "draft copies+choice", "scheduler"};
                std::printf("[GAP] ms per step:"); for (int k = 0; k < N_DP; k++) { std::printf(" %s %.2f,", nm[k], dp_acc[k] * 10); dp_acc[k] = 0; } std::printf("\n"); std::fflush(stdout); }
            dp_on = study_access("/dev/shm/nc422_gap_profile", F_OK) == 0; if (dp_on) dp_last = now_sec();
        }
    }
#include "r09_draft.inc"

    // ---------- Native CUDA Pixtral 30-Layer Vision Encoder (Node 1, Zero /dev/shm, Zero SSD!) ----------
    bool encode_vision_native_gpu(const std::string& chw_f32_path, int H, int W, bool append,
                                  int& out_n_img_tokens, std::string& err_out) {
        if (H <= 0 || W <= 0 || (H % 28) != 0 || (W % 28) != 0 || H > 1540 || W > 1540) {
            err_out = "invalid H/W (must be multiple of 28, <= 1540)";
            return false;
        }
        std::ifstream f(chw_f32_path, std::ios::binary);
        if (!f) { err_out = "cannot open image binary"; return false; }
        size_t img_bytes = static_cast<size_t>(3) * H * W * sizeof(float);
        std::vector<float> h_img(3 * H * W);
        f.read(reinterpret_cast<char*>(h_img.data()), img_bytes);
        if (!f) { err_out = "short read image binary"; return false; }

        // Helper to decode any single Vision tensor tid (0..275) directly from comp_pool into host tmp -> GPU scratch!
        std::vector<uint8_t> h_w(64 << 20);  // max Vision tensor is w_out (63.4 MB)
        __nv_bfloat16* d_w_tmp = nullptr;
        check_cuda(cudaMalloc(&d_w_tmp, 64 << 20), "vis_w");

        auto load_vis_w = [&](int canonical_idx) -> const __nv_bfloat16* {
            uint32_t tid = static_cast<uint32_t>(vis_ids[canonical_idx]);
            size_t total = 0;
            for (uint32_t vbi : vis_by_tensor[tid]) {
                const auto& vb = vision_blocks[vbi];
                const uint8_t* ptr = comp_pool + vb.pool_off;
                if (vb.kind == 0) std::memcpy(h_w.data() + vb.t, ptr, vb.raw_n);
                else decode_planes(ptr, static_cast<uint32_t>(vb.comp_z), h_w.data() + vb.t, static_cast<uint32_t>(vb.raw_n / 2), 1);
                total += vb.raw_n;
            }
            check_cuda(cudaMemcpy(d_w_tmp, h_w.data(), total, cudaMemcpyHostToDevice), "h2d vis_w");
            return d_w_tmp;
        };

        const int gh = H / 14, gw = W / 14;
        const int N = gh * gw;
        const int N_merged = (gh / 2) * (gw / 2);

        float* d_img = nullptr;
        __nv_bfloat16 *d_vx = nullptr, *d_vh = nullptr, *d_vq = nullptr, *d_vk = nullptr, *d_vv = nullptr;
        __nv_bfloat16 *d_va = nullptr, *d_vf1 = nullptr, *d_vf3 = nullptr, *d_vm = nullptr, *d_vout = nullptr;
        check_cuda(cudaMalloc(&d_img, img_bytes), "vimg");
        check_cuda(cudaMemcpy(d_img, h_img.data(), img_bytes, cudaMemcpyHostToDevice), "cp vimg");
        check_cuda(cudaMalloc(&d_vx, static_cast<size_t>(N) * 2048 * 2), "vx");
        check_cuda(cudaMalloc(&d_vh, static_cast<size_t>(N) * 2048 * 2), "vh");
        check_cuda(cudaMalloc(&d_vq, static_cast<size_t>(N) * 2048 * 2), "vq");
        check_cuda(cudaMalloc(&d_vk, static_cast<size_t>(N) * 2048 * 2), "vk");
        check_cuda(cudaMalloc(&d_vv, static_cast<size_t>(N) * 2048 * 2), "vv");
        check_cuda(cudaMalloc(&d_va, static_cast<size_t>(N) * 2048 * 2), "va");
        check_cuda(cudaMalloc(&d_vf1, static_cast<size_t>(N) * 6144 * 2), "vf1");
        check_cuda(cudaMalloc(&d_vf3, static_cast<size_t>(N) * 6144 * 2), "vf3");
        check_cuda(cudaMalloc(&d_vm, static_cast<size_t>(N_merged) * 8192 * 2), "vm");
        check_cuda(cudaMalloc(&d_vout, static_cast<size_t>(N_merged) * D_MODEL * 2), "vout");

        // 1. patch_conv + ln_pre
        gpu_vision_patch_conv(d_img, H, W, load_vis_w(0), d_vx);
        gpu_rmsnorm_bf16(d_vx, load_vis_w(1), d_vx, 2048, 1e-5f, N);

        // 2. 30 Pixtral Transformer Layers (109 MB decoded on-the-fly per layer, zero extra RAM!)
        for (int l = 0; l < 30; l++) {
            int base = 6 + l * 9;
            gpu_rmsnorm_bf16(d_vx, load_vis_w(base + 0), d_vh, 2048, 1e-5f, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 1), d_vh, d_vq, 2048, 2048, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 2), d_vh, d_vk, 2048, 2048, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 3), d_vh, d_vv, 2048, 2048, N);
            gpu_vision_rope_2d(d_vq, d_vk, gh, gw);
            gpu_vision_bidir_attn(d_vq, d_vk, d_vv, N, d_va);
            row_parallel(load_vis_w(base + 4), d_va, d_vh, d_vq, 2048, N);
            gpu_add_bf16(d_vx, d_vh, d_vx, N * 2048);

            gpu_rmsnorm_bf16(d_vx, load_vis_w(base + 5), d_vh, 2048, 1e-5f, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 6), d_vh, d_vf1, 6144, 2048, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 8), d_vh, d_vf3, 6144, 2048, N);
            gpu_vision_silu_mul(d_vf1, d_vf3, d_vf1, N * 6144, mst::main_st, canon::calc_mode & canon::CM_SILU);
            row_parallel(load_vis_w(base + 7), d_vf1, d_vh, d_vf3, 6144, N);
            gpu_add_bf16(d_vx, d_vh, d_vx, N * 2048);
        }

        // 3. pre_mm_projector_norm + PatchMerger(2x2) + VisionLanguageAdapter (GELU tanh)
        gpu_rmsnorm_bf16(d_vx, load_vis_w(2), d_vx, 2048, 1e-5f, N);
        gpu_vision_patch_merge_unfold(d_vx, gh, gw, d_vm);
        gpu_linear_bf16_batch(cublas, load_vis_w(3), d_vm, d_vh, 2048, 8192, N_merged);
        gpu_linear_bf16_batch(cublas, load_vis_w(4), d_vh, d_vout, D_MODEL, 2048, N_merged);
        gpu_vision_gelu_tanh(d_vout, N_merged * D_MODEL);
        // Reuse d_vm (size >= N_merged * 5632 * 2) as final out!
        gpu_linear_bf16_batch(cublas, load_vis_w(5), d_vout, d_vm, D_MODEL, D_MODEL, N_merged);
        check_cuda(cudaDeviceSynchronize(), "vis sync");

        out_n_img_tokens = N_merged;
        size_t add_elems = static_cast<size_t>(N_merged) * D_MODEL;
        if (!append) {
            cached_vision_embeds.resize(add_elems);
            check_cuda(cudaMemcpy(cached_vision_embeds.data(), d_vm, add_elems * 2, cudaMemcpyDeviceToHost), "d2h vis");
        } else {
            size_t old_elems = cached_vision_embeds.size();
            cached_vision_embeds.resize(old_elems + add_elems);
            check_cuda(cudaMemcpy(cached_vision_embeds.data() + old_elems, d_vm, add_elems * 2, cudaMemcpyDeviceToHost), "d2h vis app");
        }

        cudaFree(d_w_tmp); cudaFree(d_img); cudaFree(d_vx); cudaFree(d_vh);
        cudaFree(d_vq); cudaFree(d_vk); cudaFree(d_vv); cudaFree(d_va);
        cudaFree(d_vf1); cudaFree(d_vf3); cudaFree(d_vm); cudaFree(d_vout);
        return true;
    }

    NodeStats local_stats() const {
        NodeStats st{};
        st.io_read_bytes = get_io_read_bytes();
        st.sealed_io_read_bytes = sealed_io_read_bytes;
        st.vm_swap_bytes = get_vm_swap_bytes();
        st.mem_avail_bytes = get_mem_avail_bytes();
        st.resident_bytes = comp_pool_size + hdr.local_dense_pool_bytes + (node == 1 ? hdr.mtp_dense_pool_bytes : 0);
        st.cache_hits = exp_runner.hits.load(std::memory_order_relaxed);
        st.cache_misses = exp_runner.misses.load(std::memory_order_relaxed);
        st.bypass_count = exp_runner.bypasses.load(std::memory_order_relaxed);
        st.verified_keys = verified_keys;
        st.active_cache_slots = static_cast<uint32_t>(exp_runner.active_slots.load(std::memory_order_relaxed));
        st.active_kv_pages = static_cast<uint32_t>(kv_cache.num_pages.load(std::memory_order_relaxed));
        return st;
    }

    NodeStats query_peer_stats() {
        uint32_t cmd = SPMD_STATS;
        RdmaPeerLink::tcp_send_all(peer_fd, &cmd, 4);
        NodeStats st{};
        RdmaPeerLink::tcp_recv_all(peer_fd, &st, sizeof(st));
        return st;
    }

    // ---------- R09: the commands of every decoding step, sent as an exchange (RdmaPeerLink::CmdBox) ----------
    static constexpr size_t BOX_EMB = 8192;                               // embeddings of a pass start here in the message
    static_assert(sizeof(FwdMultiHdr) + 32 <= BOX_EMB, "command box");
    void boxed_command(const uint8_t* p, std::vector<Top5Pack>& dt5) {
        uint32_t cmd; std::memcpy(&cmd, p, 4);
        if (cmd == SPMD_FORWARD_MULTI) {
            FwdMultiHdr ch; std::memcpy(&ch, p, sizeof(ch)); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, BOX_EMB);
            check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx() + BOX_EMB, static_cast<size_t>(ch.T) * D_MODEL * 2, cudaMemcpyHostToDevice), "h2d n2 m emb");
            forward_batch_spmd_multi(ch, dt5);
        } else if (cmd == SPMD_DR_STAGE) {
            DrCmd c; std::memcpy(&c, p, sizeof(c)); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, sizeof(c));
            Draft o[MAX_CONC_SLOTS][DRAFT_MAX]; int n[MAX_CONC_SLOTS]; dr_stage(c, o, n);
        } else if (cmd == SPMD_RESTORE_GDP_SLOT) {
            uint32_t a[3]; std::memcpy(a, p, 12); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, 12); restore_gdp_slot_local(static_cast<int>(a[1]), static_cast<int>(a[2]));
        } else if (cmd == SPMD_RESTORE_GDP) {
            uint32_t a[2]; std::memcpy(a, p, 8); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, 8); restore_gdp_snapshot_local(static_cast<int>(a[1]));
        } else if (cmd == SPMD_PF_GO) {
            std::memcpy(&pf_skip, p + 4, 4); rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, 8); pf_go = true;
        } else { std::fprintf(stderr, "FATAL: unknown command %u in an exchange\n", cmd); std::exit(57); }
    }

    // ---------- Node 2 SPMD Worker Loop ----------
    void run_worker() {
        std::printf("[Node 2] Entering V4 SPMD TP=2 + RoCE v2 RDMA + Elastic LRU + Ultra-Long DSA + MTP Worker Loop...\n");
        std::fflush(stdout); serve(false);
    }
    void serve(bool nested) {                             // nested: in the middle of a long pass, until SPMD_PF_GO
        std::vector<Top5Pack> dt5;
        std::vector<SamplePack> ds1, ds2;
        struct Leave { bool on; ~Leave() { if (on) { std::fprintf(stderr, "[Node 2] link closed in the middle of a pass\n"); std::_Exit(0); } } } leave{nested};
        while (true) {
            uint32_t cmd = 0;
            // R09: during an answer the next command comes within milliseconds, and being woken up takes hundreds of us
            watch.rest(); const bool boxed = rdma.wait_command(peer_fd, 0.020); if (boxed) watch.beat();      // waiting for work is no standstill, here and in the recv below: node 1 looks after itself
            if (boxed) { boxed_command(rdma.boxed(), dt5); if (nested && pf_go) { pf_go = false; leave.on = false; return; } continue; }
            ssize_t r = ::recv(peer_fd, &cmd, 4, MSG_WAITALL); if (r > 0) RdmaPeerLink::tcp_rx += static_cast<uint64_t>(r);
            if (r <= 0) break;
            watch.beat();
            if (cmd == SPMD_RESET) {
                reset_state_local();
            } else if (cmd == SPMD_PF_GO && nested) {
                RdmaPeerLink::tcp_recv_all(peer_fd, &pf_skip, 4); leave.on = false; return;
            } else if (cmd == SPMD_SNAPS) {
                uint32_t n = 0; RdmaPeerLink::tcp_recv_all(peer_fd, &n, 4); if (n > static_cast<uint32_t>(MAX_CONC_SLOTS)) { std::fprintf(stderr, "FATAL: snapshots\n"); std::exit(60); }
                snaps.resize(n); RdmaPeerLink::tcp_recv_all(peer_fd, snaps.data(), n * sizeof(Snap)); for (const Snap& q : snaps) cp_buf(q.cp);
            } else if (cmd == SPMD_ENSURE_CAP) {
                uint32_t need = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &need, 4);
                uint32_t ok = kv_cache.ensure_capacity(static_cast<int>(need), exp_runner, dsa_scratch) ? 1u : 0u;
                RdmaPeerLink::tcp_send_all(peer_fd, &ok, 4);
            } else if (cmd == SPMD_SHRINK_CAP) {
                uint32_t keep_pg = 1;
                RdmaPeerLink::tcp_recv_all(peer_fd, &keep_pg, 4);
                kv_cache.shrink_to_pages(static_cast<int>(keep_pg), exp_runner, default_target_slabs);
                uint32_t ack = 1;
                RdmaPeerLink::tcp_send_all(peer_fd, &ack, 4);
            } else if (cmd == SPMD_FORWARD) {
                FwdCmdHdr ch{}; ch.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&ch) + 4, sizeof(ch) - 4);
                size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, emb_b);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), emb_b, cudaMemcpyHostToDevice), "h2d n2 emb");
                forward_batch_spmd(ch.T, ch.start_pos, ch.need_logits_count, ch.flags,
                                   ch.inv_temp, ch.rep_pen, ch.pres_pen, ch.freq_pen, dt5, ds1, ds2);
            } else if (cmd == SPMD_RESTORE_GDP) {
                uint32_t slot = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &slot, 4);
                restore_gdp_snapshot_local(static_cast<int>(slot));
            } else if (cmd == SPMD_KEEP_SAVE || cmd == SPMD_KEEP_LOAD) {
                uint32_t a[3]{}; RdmaPeerLink::tcp_recv_all(peer_fd, a, 12);
                keep_state_local(static_cast<int>(a[0]), static_cast<int>(a[1]), cmd == SPMD_KEEP_SAVE, static_cast<int>(a[2]) - 1);
            } else if (cmd == SPMD_KEEP_OWN) {
                uint32_t a[2]{}; RdmaPeerLink::tcp_recv_all(peer_fd, a, 8); check_cuda(cudaDeviceSynchronize(), "own sync"); own_pages(static_cast<int>(a[0]), static_cast<int>(a[1]) / KV_PAGE_TOKENS, true);
            } else if (cmd == SPMD_KEEP_HEAD) {
                FwdGroupsHdr gh{}; gh.cmd = cmd; uint32_t cp = 0; RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&gh) + 4, sizeof(gh) - 4); RdmaPeerLink::tcp_recv_all(peer_fd, &cp, 4);
                std::vector<Top5Pack> t5; keep_head_local(gh, static_cast<int>(cp), t5);
            } else if (cmd == SPMD_DEC_FROM) { uint32_t a[2]{}; RdmaPeerLink::tcp_recv_all(peer_fd, a, 8); canon::dsa_dec_from[a[0]] = static_cast<int32_t>(a[1]);
            } else if (cmd == SPMD_PARK) { park_serve(cmd);
            } else if (cmd == SPMD_KEEP_FREE) {
                uint32_t c = 0; RdmaPeerLink::tcp_recv_all(peer_fd, &c, 4); keep_free_local(static_cast<int>(c));
            } else if (cmd == SPMD_KEEP_COPY) {
                uint32_t a[3]{}; RdmaPeerLink::tcp_recv_all(peer_fd, a, 12);
                keep_copy_local(static_cast<int>(a[0]), static_cast<int>(a[1]), static_cast<int>(a[2]));
            } else if (cmd == SPMD_SAVE_PREFIX_CP) {
                uint32_t slot = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &slot, 4);
                save_prefix_cp_local(static_cast<int>(slot));
            } else if (cmd == SPMD_LOAD_PREFIX_CP) {
                uint32_t slot = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &slot, 4);
                load_prefix_cp_local(static_cast<int>(slot));
            } else if (cmd == SPMD_DR_FILL) {
                DrFill f{}; f.cmd = cmd; RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&f) + 4, sizeof(f) - 4); dr_fill_local(f, nullptr);
            } else if (cmd == SPMD_DR_STAGE) {
                DrCmd c{}; c.cmd = cmd; RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&c) + 4, sizeof(c) - 4); Draft o[MAX_CONC_SLOTS][DRAFT_MAX]; int n[MAX_CONC_SLOTS]; dr_stage(c, o, n);
            } else if (cmd == SPMD_LM_HEAD_TP2 || cmd == SPMD_LM_HEAD_SAMPLE) {
                struct LmTail { uint32_t flags; float inv_t, rp, pp, fp; } lt{};
                RdmaPeerLink::tcp_recv_all(peer_fd, &lt, sizeof(lt));
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, D_MODEL * 2);
                check_cuda(cudaMemcpy(d_x_final, rdma.last_rx(), D_MODEL * 2, cudaMemcpyHostToDevice), "h2d n2 lm");
                run_lm_head_batch_tp2_local(d_x_final, 1, cmd == SPMD_LM_HEAD_SAMPLE, lt.inv_t,
                                            (lt.flags & 8u) != 0, lt.rp, lt.pp, lt.fp, false, dt5, ds1, ds2);
            } else if (cmd == SPMD_SET_PEN_HIST) {
                std::vector<int32_t> hc2(VOCAB_LOCAL, 0);
                uint32_t n_pairs = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &n_pairs, 4);
                if (n_pairs > 0) {
                    std::vector<int32_t> kv(n_pairs * 2);
                    RdmaPeerLink::tcp_recv_all(peer_fd, kv.data(), kv.size() * 4);
                    for (uint32_t i = 0; i < n_pairs; i++) {
                        int32_t lid = kv[2 * i];
                        if (lid >= 0 && lid < VOCAB_LOCAL) hc2[lid] = kv[2 * i + 1];
                    }
                }
                check_cuda(cudaMemcpy(d_hist_counts, hc2.data(), VOCAB_LOCAL * 4, cudaMemcpyHostToDevice), "hc2");
            } else if (cmd == SPMD_SET_PEN_PROMPT) {
                std::vector<uint32_t> pb2(VOCAB_LOCAL / 32, 0u);
                RdmaPeerLink::tcp_recv_all(peer_fd, pb2.data(), pb2.size() * 4);
                check_cuda(cudaMemcpy(d_prompt_bits, pb2.data(), pb2.size() * 4, cudaMemcpyHostToDevice), "h2d pb2");
                check_cuda(cudaMemset(d_hist_counts, 0, VOCAB_LOCAL * sizeof(int32_t)), "z gc2");
            } else if (cmd == SPMD_INC_PEN_GEN) {
                uint32_t lid = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &lid, 4);
                gpu_inc_gen_count(d_hist_counts, static_cast<int32_t>(lid));
            } else if (cmd == SPMD_CLEAR_CACHE) {
                exp_runner.clear_cache();
                uint32_t ack = 1;
                RdmaPeerLink::tcp_send_all(peer_fd, &ack, 4);
            } else if (cmd == SPMD_SLOT_PAGES) {
                uint32_t args[2]{};
                RdmaPeerLink::tcp_recv_all(peer_fd, args, 8);
                uint32_t ok = set_slot_pages_local(static_cast<int>(args[0]), static_cast<int>(args[1])) ? 1u : 0u;
                RdmaPeerLink::tcp_send_all(peer_fd, &ok, 4);
            } else if (cmd == SPMD_ENSURE_SLOT) {
                uint32_t args[2]{};
                RdmaPeerLink::tcp_recv_all(peer_fd, args, 8);
                uint32_t ok = ensure_slot_local(static_cast<int>(args[0]), static_cast<int>(args[1])) ? 1u : 0u;
                RdmaPeerLink::tcp_send_all(peer_fd, &ok, 4);
            } else if (cmd == SPMD_FREE_EXTRA_SLOTS) {
                free_extra_slots_local();
                uint32_t ack = 1;
                RdmaPeerLink::tcp_send_all(peer_fd, &ack, 4);
            } else if (cmd == SPMD_RESET_SLOT) {
                uint32_t sid = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &sid, 4);
                reset_slot_local(static_cast<int>(sid));
            } else if (cmd == SPMD_RESTORE_GDP_SLOT) {
                uint32_t args[2]{};
                RdmaPeerLink::tcp_recv_all(peer_fd, args, 8);
                restore_gdp_slot_local(static_cast<int>(args[0]), static_cast<int>(args[1]));
            } else if (cmd == SPMD_SET_PEN_PROMPT_SLOT) {
                uint32_t sid = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &sid, 4);
                std::vector<uint32_t> pb2(VOCAB_LOCAL / 32, 0u);
                RdmaPeerLink::tcp_recv_all(peer_fd, pb2.data(), pb2.size() * 4);
                check_cuda(cudaMemcpy(slot_prompt_bits(static_cast<int>(sid)), pb2.data(), pb2.size() * 4, cudaMemcpyHostToDevice), "h2d sl pb2");
                check_cuda(cudaMemset(slot_hist_counts(static_cast<int>(sid)), 0, VOCAB_LOCAL * sizeof(int32_t)), "z sl gc2");
            } else if (cmd == SPMD_INC_PEN_GEN_SLOT) {
                uint32_t args[2]{};
                RdmaPeerLink::tcp_recv_all(peer_fd, args, 8);
                gpu_inc_gen_count(slot_hist_counts(static_cast<int>(args[0])), static_cast<int32_t>(args[1]));
            } else if (cmd == SPMD_FORWARD_SLOT) {
                uint32_t sid = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &sid, 4);
                FwdCmdHdr ch{};
                RdmaPeerLink::tcp_recv_all(peer_fd, &ch, sizeof(ch));
                size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, emb_b);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), emb_b, cudaMemcpyHostToDevice), "h2d n2 sl emb");
                forward_batch_spmd(ch.T, ch.start_pos, ch.need_logits_count, ch.flags,
                                   ch.inv_temp, ch.rep_pen, ch.pres_pen, ch.freq_pen, dt5, ds1, ds2, static_cast<int>(sid));
            } else if (cmd == SPMD_FORWARD_MACRO) {
                uint32_t sid = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &sid, 4);
                FwdCmdHdr ch{};
                RdmaPeerLink::tcp_recv_all(peer_fd, &ch, sizeof(ch));
                forward_macro_spmd(nullptr, ch.T, ch.start_pos, ch.need_logits_count, ch.flags, ch.inv_temp, ch.rep_pen, ch.pres_pen,
                                   ch.freq_pen, dt5, ds1, ds2, static_cast<int>(sid));
            } else if (cmd == SPMD_FORWARD_MULTI) {
                FwdMultiHdr ch{}; ch.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&ch) + 4, sizeof(ch) - 4);
                size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, emb_b);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), emb_b, cudaMemcpyHostToDevice), "h2d n2 m emb");
                forward_batch_spmd_multi(ch, dt5);
            } else if (cmd == SPMD_FORWARD_GROUPS) {
                FwdGroupsHdr gh{}; gh.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&gh) + 4, sizeof(gh) - 4);
                const size_t emb_b = static_cast<size_t>(gh.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, emb_b);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), emb_b, cudaMemcpyHostToDevice), "h2d n2 g emb");
                forward_groups_spmd(gh, dt5);
            } else if (cmd == SPMD_FORWARD_MGROUPS) {
                FwdGroupsHdr gh{}; gh.cmd = cmd; uint32_t fl = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&gh) + 4, sizeof(gh) - 4); RdmaPeerLink::tcp_recv_all(peer_fd, &fl, 4);
                forward_macro_spmd(nullptr, gh.T, 0, 0, fl, 1.0f, 1.0f, 0.0f, 0.0f, dt5, ds1, ds2, 0, &gh);
            } else if (cmd == SPMD_LM_HEAD_MULTI) {
                LmMultiHdr lh{}; lh.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&lh) + 4, sizeof(lh) - 4);
                size_t hb = static_cast<size_t>(lh.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, hb);
                check_cuda(cudaMemcpy(d_x_final, rdma.last_rx(), hb, cudaMemcpyHostToDevice), "h2d n2 lm m");
                run_lm_head_multi_local(d_x_final, lh.T, lh.need_full == 1, lh.slot_of, lh.flags_s, lh.rep_s, lh.pres_s, lh.freq_s, dt5, lh.need_full == 2);
            } else if (cmd == SPMD_STATS) {
                NodeStats st = local_stats();
                RdmaPeerLink::tcp_send_all(peer_fd, &st, sizeof(st));
            } else if (cmd == SPMD_QUIT) {
                std::printf("[Node 2] Received SPMD_QUIT. Clean exit.\n");
                break;
            } else {
                std::fprintf(stderr, "[Node 2] Unknown cmd=%u\n", cmd);
                break;
            }
        }
    }

    // ---------- JSON Parsing Helpers ----------
    // Shared-memory inputs are staged by the local adapter under the engine user.
    static std::string staged_input(const std::string& line, const std::string& key) { return staged_path(extract_str(line, key)); }
    static std::string staged_path(const std::string& file) {
        constexpr const char* prefix = "/dev/shm/nc422_";
        struct stat st{};
        if (file.rfind(prefix, 0) != 0 || file.find('/', std::strlen(prefix)) != std::string::npos ||
            ::lstat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
            (st.st_mode & 0077) != 0) return {};
        return file;
    }

    static std::string extract_str(const std::string& s, const std::string& key) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return "";
        p = s.find(':', p + pat.size()); if (p == std::string::npos) return "";
        p = s.find('"', p + 1); if (p == std::string::npos) return "";
        size_t e = s.find('"', p + 1);
        return (e == std::string::npos) ? "" : s.substr(p + 1, e - p - 1);
    }
    static int extract_int(const std::string& s, const std::string& key, int defval) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return defval;
        p = s.find(':', p + pat.size()); if (p == std::string::npos) return defval;
        return std::atoi(s.c_str() + p + 1);
    }
    static uint64_t extract_u64(const std::string& s, const std::string& key, uint64_t defval) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return defval;
        p = s.find(':', p + pat.size()); if (p == std::string::npos) return defval;
        return std::strtoull(s.c_str() + p + 1, nullptr, 10);
    }
    static float extract_float(const std::string& s, const std::string& key, float defval) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return defval;
        p = s.find(':', p + pat.size()); if (p == std::string::npos) return defval;
        return static_cast<float>(std::atof(s.c_str() + p + 1));
    }
    static bool extract_bool(const std::string& s, const std::string& key, bool defval) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return defval;
        p = s.find(':', p + pat.size()); if (p == std::string::npos) return defval;
        size_t t = s.find("true", p), f = s.find("false", p);
        if (t != std::string::npos && (f == std::string::npos || t < f) && t - p < 10) return true;
        if (f != std::string::npos && f - p < 10) return false;
        return defval;
    }
    static std::vector<int> extract_int_array(const std::string& s, const std::string& key) {
        std::vector<int> out;
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat); if (p == std::string::npos) return out;
        p = s.find('[', p + pat.size()); if (p == std::string::npos) return out;
        size_t e = s.find(']', p + 1); if (e == std::string::npos) return out;
        const char* cur = s.c_str() + p + 1;
        const char* end = s.c_str() + e;
        while (cur < end) {
            while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\t')) cur++;
            if (cur >= end) break;
            char* nxt = nullptr;
            long v = std::strtol(cur, &nxt, 10);
            if (nxt == cur) break;
            out.push_back(static_cast<int>(v));
            cur = nxt;
        }
        return out;
    }

    void save_layer_traces_to_disk(const std::string& base_path) const {
        if (base_path.empty() || layer_traces.empty()) return;
        std::ofstream bf(base_path + ".wide.f32", std::ios::binary);
        std::ofstream mf(base_path + ".meta.json");
        mf << "[\n";
        for (size_t idx = 0; idx < layer_traces.size(); idx++) {
            const auto& r = layer_traces[idx];
            bf.write(reinterpret_cast<const char*>(r.wide_last.data()), r.wide_last.size() * sizeof(float));
            mf << "  {\"layer\":" << r.layer << ",\"op\":\"" << r.op << "\",\"has_router\":" << (r.has_router ? "true" : "false");
            if (r.has_router) {
                mf << ",\"router_ids\":[";
                for (int j = 0; j < 10; j++) mf << (j ? "," : "") << r.router_ids[j];
                mf << "],\"router_weights\":[";
                for (int j = 0; j < 10; j++) mf << (j ? "," : "") << r.router_weights[j];
                mf << "]";
            }
            mf << "}" << (idx + 1 < layer_traces.size() ? ",\n" : "\n");
        }
        mf << "]\n";
    }

    static int parse_moe_mode(const std::string& s) {
        if (s == "e2m1_only") return 1;
        if (s == "fused_only") return 2;
        if (s == "canonical_e2m1") return 3;
        return 0;
    }

    void update_snap_phase(const std::string& ph, int pf_done, int pf_tot, int gen_cnt) {
        std::lock_guard<std::mutex> lk(snap_mu);
        snap.phase = ph;
        snap.prefill_done = pf_done;
        snap.prefill_total = pf_tot;
        snap.generated = gen_cnt;
        snap.last_heartbeat_ms = now_epoch_ms();
    }

    void write_status_response(int cli) {
        NodeStats s1 = local_stats();
        NodeStats s2{};
        bool busy = false;
        std::string phase = "idle";
        int pf_done = 0, pf_tot = 0, gen_cnt = 0;
        uint64_t now_ms = now_epoch_ms();
        uint64_t hb_ms = now_ms;
        uint64_t peer_age_ms = 0;

        if (!worker_busy.load(std::memory_order_acquire) && work_mu.try_lock()) {
            s2 = query_peer_stats();
            work_mu.unlock();
            std::lock_guard<std::mutex> lk(snap_mu);
            snap.last_s2 = s2;
            snap.has_s2 = true;
            snap.last_peer_stats_ms = now_ms;
            snap.last_heartbeat_ms = now_ms;
            hb_ms = now_ms;
            peer_age_ms = 0;
        } else {
            busy = true;
            std::lock_guard<std::mutex> lk(snap_mu);
            phase = snap.phase;
            pf_done = snap.prefill_done;
            pf_tot = snap.prefill_total;
            gen_cnt = snap.generated;
            hb_ms = snap.last_heartbeat_ms ? snap.last_heartbeat_ms : now_ms;
            if (snap.has_s2) {
                s2 = snap.last_s2;
                peer_age_ms = (now_ms >= snap.last_peer_stats_ms) ? (now_ms - snap.last_peer_stats_ms) : 0;
            }
        }
        double hr1 = (s1.cache_hits + s1.cache_misses) ? (100.0 * s1.cache_hits / (s1.cache_hits + s1.cache_misses)) : 0.0;
        double hr2 = (s2.cache_hits + s2.cache_misses) ? (100.0 * s2.cache_hits / (s2.cache_hits + s2.cache_misses)) : 0.0;
        std::ostringstream os;
        const int64_t quiet = watch.quiet();      // R10: not ready while nothing goes on in the middle of work
        os << "{\"ready\":" << (watch.armed.load() && quiet < 20000 ? "true" : "false") << ",\"engine\":\"r10-tp2-1m-32\"" << ",\"stalled_ms\":" << quiet << ",\"longest_step_ms\":" << watch.longest.load() << ",\"study\":" << (study_on() ? "true" : "false")
           << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
           << ",\"dsa_batched\":" << (dsa_batched ? "true" : "false")
           << ",\"calc_mode\":\"" << mode_name() << "\"" << ",\"output_layer\":\"" << (hg_full ? "complete" : "two steps") << "\""
           << ",\"grammar\":" << (rule_table ? "true" : "false")
           << ",\"images\":{\"to_ssd\":" << vis_say[0].load() << ",\"from_ssd\":" << vis_say[1].load() << ",\"lost\":" << vis_say[2].load() << ",\"told_to_wait\":" << vis_say[3].load() << "}"
           << ",\"gave_way\":{\"stored\":" << gave_way[0].load() << ",\"read_again\":" << gave_way[1].load() << ",\"cut_off\":" << gave_way[2].load() << "}"      // requests that made room for others since the start; cut_off: ended with an error because nothing else was left
           << ",\"parking\":{\"on\":" << (pf_say[0].load() ? "true" : "false") << ",\"state\":\"" << pf_why << "\",\"limit_GB\":" << pf_gb(pf_say[1].load()) << ",\"used_GB\":" << pf_gb(pf_say[2].load()) << ",\"entries\":" << pf_say[3].load() << ",\"of_waiting_requests\":" << pf_say[4].load() << ",\"written_GB\":" << static_cast<double>(pf_say_w.load()) / 1e9 << "}"
           << "," << exp_runner.saver.status()
           << ",\"decomp_overlap\":" << (exp_runner.decomp_overlap ? "true" : "false")
           << ",\"rans_opt\":" << (exp_runner.rans_opt ? "true" : "false")
           << ",\"max_chunk\":" << MAX_CHUNK
           << ",\"macro_chunk\":" << macro_cap()
           << ",\"max_prefill_chunk\":" << max_prefill_chunk
           << ",\"interleave_long\":" << (interleave_long ? "true" : "false")
           << ",\"interleave_decode_steps\":" << interleave_decode_steps
           << ",\"multi_image\":true,\"image_batch\":true"
           << ",\"concurrent_2way\":true"
           << ",\"max_concurrent\":" << MAX_CONC_SLOTS
           << ",\"active_slots\":" << active_2way_slots.load(std::memory_order_relaxed)
           << ",\"busy\":" << (busy ? "true" : "false")
           << ",\"phase\":\"" << phase << "\""
           << ",\"prefill_done\":" << pf_done
           << ",\"prefill_total\":" << pf_tot
           << ",\"generated\":" << gen_cnt
           << ",\"last_heartbeat_ms\":" << hb_ms
           << ",\"heartbeat_age_ms\":" << ((now_ms >= hb_ms) ? (now_ms - hb_ms) : 0)
           << ",\"peer_stats_age_ms\":" << peer_age_ms
           << ",\"rdma\":\"" << (rdma.rdma_ok ? "rocev2" : "tcp") << "\""
           << ",\"verified_keys\":" << (s1.verified_keys + s2.verified_keys)
           << ",\"kv_capacity_tokens\":" << (s1.active_kv_pages * KV_PAGE_TOKENS)
           << ",\"mtp_capacity_tokens\":" << kv_cache.mtp_capacity_tokens()
           << ",\"prefix_cached_tokens\":" << cached_tokens_len.load(std::memory_order_relaxed)
           << ",\"node1\":{\"resident_B\":" << s1.resident_bytes << ",\"avail_B\":" << s1.mem_avail_bytes
           << ",\"ssd_delta_B\":" << (s1.io_read_bytes - s1.sealed_io_read_bytes) << ",\"swap_B\":" << s1.vm_swap_bytes
           << ",\"cache_slots\":" << s1.active_cache_slots << ",\"cache_hit_pct\":" << hr1
           << ",\"hits\":" << s1.cache_hits << ",\"misses\":" << s1.cache_misses << ",\"bypasses\":" << s1.bypass_count << "}"
           << ",\"node2\":{\"resident_B\":" << s2.resident_bytes << ",\"avail_B\":" << s2.mem_avail_bytes
           << ",\"ssd_delta_B\":" << (s2.io_read_bytes - s2.sealed_io_read_bytes) << ",\"swap_B\":" << s2.vm_swap_bytes
           << ",\"cache_slots\":" << s2.active_cache_slots << ",\"cache_hit_pct\":" << hr2
           << ",\"hits\":" << s2.cache_hits << ",\"misses\":" << s2.cache_misses << ",\"bypasses\":" << s2.bypass_count << "}"
           << "}\n";
        std::string resp = os.str();
        try_send_all(cli, resp.data(), resp.size());
    }

    void handle_work_job(int cli, const std::string& op, const std::string& line, int srv_fd, std::shared_ptr<RuleSlot> rule = nullptr) {
        bool rule_bad = false;
        std::lock_guard<std::mutex> wlk(work_mu);
        worker_busy.store(true, std::memory_order_release);
        keep_drop_all(); free_cps(PREFIX_RING);                  // the exclusive path uses slot 0 and the first checkpoint buffers

        if (op == "clear_cache") {
            update_snap_phase("clear_cache", 0, 0, 0);
            driver_clear_cache();
            std::string ok = "{\"ok\":true}\n";
            try_send_all(cli, ok.data(), ok.size());
        } else if (op == "free_extra_slots") {
            update_snap_phase("free_extra_slots", 0, 0, 0);
            driver_free_extra_slots();
            std::string ok = "{\"ok\":true}\n";
            try_send_all(cli, ok.data(), ok.size());
        } else if (op == "encode_vision") {
            update_snap_phase("vision", 0, 0, 0);
            std::string path = staged_input(line, "chw_f32_path");
            int H = extract_int(line, "height", 0);
            int W = extract_int(line, "width", 0);
            bool append = extract_bool(line, "append", false);
            double tv0 = now_sec();
            int n_this = 0;
            std::string err;
            bool ok = encode_vision_native_gpu(path, H, W, append, n_this, err);
            std::ostringstream os;
            if (ok) {
                os << "{\"ok\":true,\"n_img_tokens\":" << n_this
                   << ",\"total_img_tokens\":" << (cached_vision_embeds.size() / D_MODEL)
                   << ",\"elapsed_ms\":" << ((now_sec() - tv0) * 1000.0);
                if (const std::string id = extract_str(line, "compare_id"); !id.empty()) {      // study: values that differ from the same image encoded on the shared path (-1: not there)
                    std::lock_guard<std::mutex> vlk(vis_mu); const auto f = vis_uid.find(id); const auto g = f == vis_uid.end() ? vis_store.end() : vis_store.find(f->second); long d = -1;
                    if (g != vis_store.end() && g->second->e.size() == cached_vision_embeds.size()) { d = 0; for (size_t i = 0; i < cached_vision_embeds.size(); i++) d += cached_vision_embeds[i] != g->second->e[i]; }
                    os << ",\"different\":" << d;
                }
                os << "}\n";
            } else {
                os << "{\"ok\":false,\"error\":\"" << err << "\"}\n";
            }
            std::string resp = os.str();
            try_send_all(cli, resp.data(), resp.size());
        } else if (op == "generate") {
            std::vector<int> prompt = extract_int_array(line, "tokens");
            std::string tok_file = staged_input(line, "tokens_file");
            if (prompt.empty() && !tok_file.empty()) {
                std::ifstream tf(tok_file, std::ios::binary | std::ios::ate);
                if (tf) {
                    size_t fsz = static_cast<size_t>(tf.tellg());
                    tf.seekg(0);
                    prompt.resize(fsz / sizeof(int32_t));
                    tf.read(reinterpret_cast<char*>(prompt.data()), fsz);
                }
            }
            int max_tokens = extract_int(line, "max_tokens", 128);
            const int requested_depth = std::clamp(extract_int(line, "mtp_depth", MTP_DEPTH), 0, MTP_DEPTH);
            const bool mtp_requested = extract_bool(line, "mtp", true);
            bool use_mtp = mtp_requested && requested_depth > 0;
            bool use_prefix_cache = extract_bool(line, "prefix_cache", false);
            bool use_cached_vision = extract_bool(line, "use_vision", false);
            float temperature = extract_float(line, "temperature", 0.0f);
            float top_p = extract_float(line, "top_p", 1.0f);
            int top_k = extract_int(line, "top_k", 0);
            float min_p = extract_float(line, "min_p", 0.0f);
            float rep_pen = extract_float(line, "repetition_penalty", 1.0f);
            float pres_pen = extract_float(line, "presence_penalty", 0.0f);
            float freq_pen = extract_float(line, "frequency_penalty", 0.0f);
            if (rule && rule->opt.pen()) { rep_pen = 1.0f; pres_pen = freq_pen = 0.0f; }      // R10: the rule applies them
            uint64_t seed = extract_u64(line, "seed", 42ull);

            // R05 Diagnostic & Testing Controls (default OFF -> 0 overhead!)
            int mtp_kv_limit_req = extract_int(line, "mtp_kv_limit", 0);
            int force_chunk = extract_int(line, "force_chunk", 0);
            bool profile_prefill = extract_bool(line, "profile_prefill", false);
            bool disable_cache = extract_bool(line, "disable_cache", false);
            bool ignore_eos = extract_bool(line, "ignore_eos", false);
            int moe_mode = parse_moe_mode(extract_str(line, "moe_path"));
            const std::string dump_logits_path;  // Diagnostic file export disabled in the research package.
            const std::string trace_layers_path;  // Diagnostic file export disabled in the research package.
            std::vector<int> tf_tokens = extract_int_array(line, "teacher_force_tokens");
            std::vector<int> force_mtp_drafts = extract_int_array(line, "force_mtp_drafts");

            if (prompt.empty() || max_tokens < 1) {
                std::string err = "{\"error\":\"empty prompt or max_tokens\"}\n";
                try_send_all(cli, err.data(), err.size());
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }
            int n_prompt = static_cast<int>(prompt.size());
            int need_total = n_prompt + std::max(max_tokens, static_cast<int>(tf_tokens.size())) + 8;

            update_snap_phase("prefill", 0, n_prompt, 0);

            if (!driver_ensure_cap(need_total)) {
                std::string err = "{\"error\":\"insufficient RAM for requested context length\"}\n";
                try_send_all(cli, err.data(), err.size());
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }

            std::string mtp_disabled_reason;
            if (use_cached_vision) {
                use_mtp = false;
                mtp_disabled_reason = "vision_prompt";
            }

            const bool use_sampling = (temperature > 1e-5f);
            const float inv_temp = use_sampling ? (1.0f / temperature) : 1.0f;
            const bool has_pen = penalties_active(rep_pen, pres_pen, freq_pen);
            if (use_mtp && has_pen) mtp_disabled_reason = "penalties_active";
            use_mtp = draft_allowed(use_mtp, requested_depth, has_pen);
            const bool want_dump_logits = !dump_logits_path.empty();
            const SamplerParams sp{temperature, top_k, top_p, min_p};

            // Prefix Cache Lookup!
            int prefill_start = 0;
            int loaded_cp_slot = -1;
            if (use_prefix_cache && !use_cached_vision && !cached_has_vision && !cached_tokens.empty()) {
                int lcp = 0;
                int lim = std::min(n_prompt - 1, static_cast<int>(cached_tokens.size()));
                while (lcp < lim && cached_tokens[lcp] == prompt[lcp]) lcp++;
                int best_pos = 0, best_slot = -1;
                for (const auto& cp : prefix_cps) {
                    if (cp.pos > best_pos && cp.pos <= lcp) { best_pos = cp.pos; best_slot = cp.slot; }
                }
                if (best_slot >= 0 && best_pos > 0) {
                    driver_load_prefix_cp(best_slot);
                    prefill_start = best_pos;
                    loaded_cp_slot = best_slot;
                    prefix_cps.erase(
                        std::remove_if(prefix_cps.begin(), prefix_cps.end(), [&](const PrefixCp& c) { return c.pos > best_pos; }),
                        prefix_cps.end());
                    cached_tokens.resize(best_pos);
                    cached_tokens_len.store(cached_tokens.size(), std::memory_order_relaxed);
                }
            }
            driver_dec_from(0, static_cast<int>(prompt.size()));
            if (prefill_start == 0) {
                driver_reset();
                cached_tokens.clear();
                cached_tokens_len.store(0, std::memory_order_relaxed);
                prefix_cps.clear();
                next_cp_slot = 0;
                cached_has_vision = use_cached_vision;
                cached_mtp_valid = false;
                if (kv_cache.num_pages.load() > 2 && need_total <= 2 * KV_PAGE_TOKENS) {
                    driver_shrink_cap(2);
                }
            }

            if (has_pen) {
                driver_set_pen_prompt(prompt);
            }

            const int mtp_kv_limit = MAX_KV_PAGES * KV_PAGE_TOKENS;      // reported only: the draft cache is a ring and has no limit of its own
            (void)mtp_kv_limit_req;

            prof.reset();
            pf_prof.reset();
            if (profile_prefill) {
                pf_prof.active = true;
                exp_runner.pf_prof = &pf_prof;
            } else {
                exp_runner.pf_prof = nullptr;
            }
            double t_req0 = now_sec();
            std::vector<Top5Pack> t5s;
            std::vector<SamplePack> s1s, s2s;

            int64_t dr_lo = std::max(0, n_prompt - r09::DR_WMAX);
            if (use_mtp && prefill_start > 0) dr_lo = std::max(dr_lo, cached_mtp_valid ? std::min<int64_t>(prefill_start, std::max(dr_lo0, dr_hi0 - r09::DR_RING + 1)) : static_cast<int64_t>(prefill_start));
            int last_row = 0;

            const uint32_t base_admit_flag = disable_cache ? 0u : 4u;
            const uint32_t moe_mode_bits = (static_cast<uint32_t>(moe_mode & 7) << 6);

            bool client_ok = true;
            bool cancelled_in_prefill = false;
            size_t img_cursor = 0;
            int last_saved_cp_pos = prefill_start;

            for (int off = prefill_start; off < n_prompt; ) {
                if (!client_socket_alive(cli)) {
                    client_ok = false;
                    cancelled_in_prefill = true;
                    break;
                }
                const bool has_waiter = (queued_jobs.load(std::memory_order_relaxed) > 0);
                const bool plain_path = (use_cached_vision && !cached_vision_embeds.empty()) || !trace_layers_path.empty();
                const int chunk_sz = std::min(plain_path ? MAX_CHUNK : MACRO_MAX, pick_chunk(force_chunk, has_waiter));
                int chunk = std::min(chunk_sz, n_prompt - off);
                if (use_prefix_cache && !use_cached_vision && off + chunk == n_prompt) {   // leave a checkpoint on the last 1024 boundary
                    const int al = (n_prompt - 1) / 1024 * 1024 - off;
                    if (al > 0) chunk = al;
                }
                bool is_last = (off + chunk == n_prompt);
                bool trace_this = is_last && tf_tokens.empty() && !trace_layers_path.empty();
                uint32_t pflags = base_admit_flag | (use_sampling || rule ? 2u : 0u) | (has_pen ? 8u : 0u)
                                | (want_dump_logits && is_last ? 32u : 0u)
                                | moe_mode_bits | (trace_this ? 512u : 0u);

                if (use_cached_vision && !cached_vision_embeds.empty()) {
                    check_cuda(cudaMemcpy(d_tokens_b, prompt.data() + off, chunk * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");
                    gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, chunk, d_emb_b);
                    for (int j = 0; j < chunk; j++) {
                        if (prompt[off + j] == 10 && (img_cursor + 1) * D_MODEL <= cached_vision_embeds.size()) {
                            check_cuda(cudaMemcpy(d_emb_b + static_cast<size_t>(j) * D_MODEL,
                                                  cached_vision_embeds.data() + img_cursor * D_MODEL,
                                                  D_MODEL * 2, cudaMemcpyHostToDevice), "h2d vis");
                            img_cursor++;
                        }
                    }
                    driver_forward_embeds_on_gpu(chunk, off, is_last ? 1 : 0, pflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                } else if (chunk > MAX_CHUNK) {
                    driver_forward_macro(0, prompt.data() + off, chunk, off, is_last ? 1 : 0, pflags | states_flag(off + chunk, n_prompt), inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                } else {
                    driver_forward_tokens(prompt.data() + off, chunk, off, is_last ? 1 : 0, pflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                }
                if (trace_this) save_layer_traces_to_disk(trace_layers_path);

                if (use_mtp) { const double t_mtp0 = now_sec(); dr_prompt_chunk(0, prompt, off, chunk, 0); if (pf_prof.active) pf_prof.mtp_prefill_s += now_sec() - t_mtp0; }
                last_row = chunk - 1;

                // Periodic Prefix-Cache GDP Checkpoints
                int end_pos = off + chunk;
                if (use_prefix_cache && !use_cached_vision && (is_last || (end_pos % 1024 == 0))) {
                    int slot = next_cp_slot % PREFIX_RING;
                    next_cp_slot++;
                    driver_save_prefix_cp(slot);
                    prefix_cps.erase(
                        std::remove_if(prefix_cps.begin(), prefix_cps.end(), [&](const PrefixCp& c) { return c.slot == slot; }),
                        prefix_cps.end());
                    prefix_cps.push_back({end_pos, slot});
                    last_saved_cp_pos = end_pos;
                }

                update_snap_phase("prefill", end_pos, n_prompt, 0);
                if (!is_last) {
                    std::ostringstream os;
                    os << "{\"event\":\"prefill_progress\",\"done\":" << end_pos << ",\"total\":" << n_prompt << "}\n";
                    std::string pmsg = os.str();
                    if (!try_send_all(cli, pmsg.data(), pmsg.size()) || !client_socket_alive(cli)) {
                        client_ok = false;
                        cancelled_in_prefill = true;
                        break;
                    }
                }
                off += chunk;
            }

            if (cancelled_in_prefill) {
                pf_prof.active = false;
                exp_runner.pf_prof = nullptr;
                // Keep prefix cache strictly consistent with last completed checkpoint!
                if (use_prefix_cache && !use_cached_vision) {
                    if (last_saved_cp_pos > 0) {
                        cached_tokens.assign(prompt.begin(), prompt.begin() + last_saved_cp_pos);
                    } else {
                        cached_tokens.clear();
                        prefix_cps.clear();
                    }
                    cached_tokens_len.store(cached_tokens.size(), std::memory_order_relaxed);
                    cached_mtp_valid = false;
                }
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }

            if (use_prefix_cache && !use_cached_vision) {
                cached_tokens = prompt;
                cached_tokens_len.store(cached_tokens.size(), std::memory_order_relaxed);
                cached_mtp_valid = use_mtp;
            }

            // Optional full-logits dump file (262,144 FP32 floats per step!)
            std::ofstream dump_f;
            if (want_dump_logits) {
                dump_f.open(dump_logits_path, std::ios::binary | std::ios::trunc);
                dump_f.write(reinterpret_cast<const char*>(h_full_logits.data()), VOCAB_SIZE * sizeof(float));
            }

            double ttft_ms = (now_sec() - t_req0) * 1000.0;
            if (pf_prof.active) {
                pf_prof.wall_s = ttft_ms / 1000.0;
                pf_prof.active = false;
                exp_runner.pf_prof = nullptr;
            }
            int cur_tok = 0;
            Top5Pack first_t5 = t5s[0];
            if (rule && tf_tokens.empty()) {
                rule->begin(nullptr, 0); cur_tok = rule->full(0, h_full_logits.data(), use_sampling, sp, seed, 0); if (cur_tok >= 0) rule->commit(&cur_tok, 1); rule_bad = cur_tok < 0 || rule->failed;
            } else if (!use_sampling) {
                cur_tok = first_t5.ids[0];
            } else {
                FullVocabDist gd = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                cur_tok = sample_at(gd, seed, 0);
            }

            const bool active_mtp = use_mtp && !has_pen && tf_tokens.empty();

            {
                std::ostringstream os; os.precision(9);
                os << "{\"event\":\"prefill_done\",\"prompt_len\":" << n_prompt
                   << ",\"prefix_reused\":" << prefill_start
                   << ",\"ttft_ms\":" << ttft_ms
                   << ",\"mtp\":" << (active_mtp ? "true" : "false");
                if (!mtp_disabled_reason.empty()) {
                    os << ",\"mtp_disabled_reason\":\"" << mtp_disabled_reason << "\"";
                }
                os << ",\"mtp_kv_limit\":" << mtp_kv_limit
                   << ",\"top5_ids\":[" << first_t5.ids[0] << "," << first_t5.ids[1]
                   << "," << first_t5.ids[2] << "," << first_t5.ids[3] << "," << first_t5.ids[4] << "]"
                   << ",\"top5_vals\":[" << first_t5.vals[0] << "," << first_t5.vals[1]
                   << "," << first_t5.vals[2] << "," << first_t5.vals[3] << "," << first_t5.vals[4] << "]";
                if (profile_prefill) {
                    double acc_s = pf_prof.expert_decomp_s + pf_prof.expert_gemm_s + pf_prof.dsa_attn_s
                                 + pf_prof.gdp_s + pf_prof.dense_shared_s + pf_prof.rdma_wait_s
                                 + pf_prof.cpu_sync_s + pf_prof.mtp_prefill_s;
                    double expl_pct = (pf_prof.wall_s > 0.0) ? (100.0 * acc_s / pf_prof.wall_s) : 0.0;
                    os << ",\"prefill_profile\":{\"wall_s\":" << pf_prof.wall_s
                       << ",\"expert_decomp_s\":" << pf_prof.expert_decomp_s
                       << ",\"expert_gemm_s\":" << pf_prof.expert_gemm_s
                       << ",\"dsa_attn_s\":" << pf_prof.dsa_attn_s
                       << ",\"gdp_s\":" << pf_prof.gdp_s
                       << ",\"dense_shared_s\":" << pf_prof.dense_shared_s
                       << ",\"rdma_wait_s\":" << pf_prof.rdma_wait_s
                       << ",\"cpu_sync_s\":" << pf_prof.cpu_sync_s
                       << ",\"mtp_prefill_s\":" << pf_prof.mtp_prefill_s
                       << ",\"accounted_s\":" << acc_s
                       << ",\"explained_pct\":" << expl_pct
                       << ",\"sub\":{\"gdp_proj_s\":" << pf_prof.gdp_proj_s
                       << ",\"gdp_loop_s\":" << pf_prof.gdp_loop_s
                       << ",\"dsa_proj_s\":" << pf_prof.dsa_proj_s
                       << ",\"dsa_core_s\":" << pf_prof.dsa_core_s
                       << ",\"dsa_cp2_rdma_s\":" << pf_prof.dsa_cp2_rdma_s
                       << ",\"dsa_cp2_omp_s\":" << pf_prof.dsa_cp2_omp_s
                       << ",\"moe_group_cpu_s\":" << pf_prof.moe_group_cpu_s
                       << ",\"moe_bypass_cpu_s\":" << pf_prof.moe_bypass_cpu_s
                       << ",\"n_cache_hits\":" << pf_prof.n_cache_hits
                       << ",\"n_admit_misses\":" << pf_prof.n_admit_misses
                       << ",\"n_bypass_eks\":" << pf_prof.n_bypass_eks
                       << ",\"n_bypass_subbatches\":" << pf_prof.n_bypass_subbatches
                       << ",\"n_gemm_launches\":" << pf_prof.n_gemm_launches
                       << ",\"n_chunks\":" << pf_prof.n_chunks << "}}";
                }
                os << "}\n";
                std::string msg = os.str();
                client_ok = try_send_all(cli, msg.data(), msg.size());
            }

            // Optional Teacher-Forcing mode for exact same-history divergence & KL analysis!
            if (!tf_tokens.empty()) {
                int cur_pos = n_prompt;
                for (size_t k = 0; k < tf_tokens.size() && client_ok; k++) {
                    int tid = tf_tokens[k];
                    bool is_tf_last = (k + 1 == tf_tokens.size());
                    bool trace_this = is_tf_last && !trace_layers_path.empty();
                    uint32_t dflags = base_admit_flag | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u)
                                    | (want_dump_logits ? 32u : 0u) | moe_mode_bits | (trace_this ? 512u : 0u);
                    driver_forward_tokens(&tid, 1, cur_pos, 1, dflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                    if (trace_this) save_layer_traces_to_disk(trace_layers_path);
                    if (want_dump_logits) {
                        dump_f.write(reinterpret_cast<const char*>(h_full_logits.data()), VOCAB_SIZE * sizeof(float));
                    }
                    std::ostringstream os; os.precision(9);
                    os << "{\"event\":\"tf_step\",\"step\":" << k << ",\"pos\":" << cur_pos << ",\"in_id\":" << tid
                       << ",\"top5_ids\":[" << t5s[0].ids[0] << "," << t5s[0].ids[1]
                       << "," << t5s[0].ids[2] << "," << t5s[0].ids[3] << "," << t5s[0].ids[4] << "]"
                       << ",\"top5_vals\":[" << t5s[0].vals[0] << "," << t5s[0].vals[1]
                       << "," << t5s[0].vals[2] << "," << t5s[0].vals[3] << "," << t5s[0].vals[4] << "]}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                    cur_pos++;
                }
                std::string dmsg = "{\"event\":\"done\",\"generated\":0,\"finish_reason\":\"teacher_force\",\"mtp\":false}\n";
                try_send_all(cli, dmsg.data(), dmsg.size());
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }

            // Record generated token #0 into incremental penalty history!
            if (has_pen && !rule_bad) driver_inc_pen_gen(cur_tok);

            if (client_ok && !rule_bad) {
                std::ostringstream os;
                os << "{\"event\":\"token\",\"idx\":0,\"id\":" << cur_tok << ",\"ms\":" << ttft_ms << lp_info(rule.get()) << "}\n";
                std::string msg = os.str();
                client_ok = try_send_all(cli, msg.data(), msg.size());
            }

            int generated = rule_bad ? 0 : 1;
            int cur_pos = n_prompt;
            const bool eos_ends = !ignore_eos || (rule && rule->grammar()); auto ends = [&](int t) { return (eos_ends && t == 2) || (rule && rule->stops(t)); };
            bool hit_eos = ends(cur_tok);
            int mtp_cycles = 0, mtp_accepted_drafts = 0, mtp_total_drafts = 0;
            bool mtp_did_fallback = false;
            int main_decode_steps = 0;

            update_snap_phase("decode", n_prompt, n_prompt, generated);
            prof.reset();
            double t_dec0 = now_sec();

            // --- Phase 1: decode with drafts ---
            if (active_mtp && client_ok && !rule_bad && generated < max_tokens && !hit_eos) {
                static CopyDraft cp; cp.clear(); Draft dr[1][DRAFT_MAX]; int kd = 0; const bool force1 = !force_mtp_drafts.empty(); float hit1 = 0.7f, miss1 = 0.0f;
                auto stage = [&](int first, int n, const int* toks, int64_t pos, bool all) {      // positions pos .. pos+n-1 enter the draft cache, the last one starts the drafts of the next pass
                    DrCmd c{}; c.n = 1; c.room = MTP_DEPTH; c.thr = all ? 0.0f : draft_thr(1); DrSlot& q = c.s[0];
                    q.sid = 0; q.first = first; q.n_row = n; q.kmax = std::max(0, std::min(requested_depth, max_tokens - generated - 1)); q.pos = pos; q.lo = dr_lo; q.gen = generated; q.seed = seed; q.sp = sp; std::copy_n(toks, n, q.tok);
                    q.hit = hit1; q.miss = miss1; c.cal = all ? 0 : cal_weights(use_sampling, c.w); if (!all) draft_price(1, c.row, c.pass, c.tok);
                    int ct[DRAFT_MAX], at = -1, m = 0, cn = 0; const int lim = std::max(0, std::min(DRAFT_MAX, max_tokens - generated - 1)); copy_cfg();
                    if (cp_min && !all && requested_depth > 0) { if (cp.h.empty()) cp.push(prompt.data(), n_prompt); cp.push(toks, n); m = cp.find(at); cn = cp.copy(at, std::min(lim, copy_len(m)), ct); if (cn) q.kmax = 0; }
                    driver_dr_stage(c, dr, &kd);
                    if (cn) { kd = cn; for (int k = 0; k < cn; k++) dr[0][k] = Draft{ct[k], 0.97f, -1.0f}; } else if (m) kd = copy_on(cp, m, at, dr[0], kd, lim);
                };
                mid_prompt(prompt, last_row, seed); mid_c.clear(); stage(last_row, 1, &cur_tok, n_prompt - 1, force1);
                while (client_ok && !rule_bad && generated < max_tokens && !hit_eos) {
                    if (!client_socket_alive(cli)) { client_ok = false; break; }
                    const double tc0 = now_sec(); const bool forced = mtp_cycles == 0 && force1;
                    if (forced) for (int k = 0; k < kd && k < static_cast<int>(force_mtp_drafts.size()); k++) dr[0][k].tok = force_mtp_drafts[k];
                    if (rule) { int d[DRAFT_MAX]; for (int k = 0; k < kd; k++) d[k] = dr[0][k].tok; kd = rule->begin(d, kd); rule_of[0] = rule.get(); for (int k = 0; k <= kd; k++) rule_next[k] = k < kd ? d[k] : -1; }
                    FwdMultiHdr fh{}; int v[MAX_MULTI_T] = {cur_tok}; for (int q = 0; q < MAX_CONC_SLOTS; q++) fh.rep_s[q] = 1.0f;
                    fh.flags_s[0] = (use_sampling ? 2u : 0u) | (rule ? RULE_FLAG : 0u); fh.T = kd + 1; fh.quick = pick_mode(); fh.seed_s[0] = seed; fh.idx_s[0] = generated; fh.sp_s[0] = sp;
                    for (int k = 0; k <= kd; k++) { if (k) v[k] = dr[0][k - 1].tok; fh.pos_of[k] = cur_pos + k; fh.snap_of[k] = k < kd ? static_cast<int8_t>(k) : -1; }
                    driver_forward_multi(v, fh, t5s);
                    SamplerParams rs[DRAFT_MAX + 1]; uint64_t rd[DRAFT_MAX + 1]; int64_t rx[DRAFT_MAX + 1]; bool rb[DRAFT_MAX + 1]; int x[DRAFT_MAX + 1];
                    for (int k = 0; k <= kd; k++) { rs[k] = sp; rd[k] = seed; rx[k] = generated + k; rb[k] = use_sampling; }
                    choose_rows(kd + 1, t5s, rs, rd, rx, rb, x);
                    int accepted = 0; while (accepted < kd && x[accepted] == dr[0][accepted].tok) accepted++;
                    const bool copied = kd && dr[0][0].q < 0; if (kd <= MTP_DEPTH) mid_said(kd, accepted, cur_pos, v, x, t5s); if (kd && dr[0][kd - 1].q < 0) count_copy(kd, accepted);
                    if (!forced && !copied) { const int accepted_ = accepted, kd_ = kd, accepted = std::min(accepted_, MTP_DEPTH), kd = std::min(kd_, MTP_DEPTH); count_drafts(dr[0], kd, accepted); dump_drafts(1, use_sampling, hit1, miss1, dr[0], kd, accepted); for (int k = 0; k < std::min(kd, accepted + 1); k++) hit1 += 0.15f * ((k < accepted) - hit1); miss1 = accepted < kd; }
                    mtp_cycles++; mtp_accepted_drafts += accepted; mtp_total_drafts += kd;
                    const int n_emit = accepted + 1, pos0 = cur_pos;
                    if (accepted < kd) driver_restore_gdp(accepted);
                    cur_pos += n_emit; cur_tok = x[accepted];
                    const double cycle_ms = (now_sec() - tc0) * 1000.0;
                    for (int e = 0; e < n_emit && generated < max_tokens && client_ok; e++) {
                        if (rule) { if (x[e] >= 0) rule->commit(&x[e], 1); if (x[e] < 0 || rule->failed) { rule_bad = true; break; } }
                        std::ostringstream os; os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << x[e] << ",\"ms\":" << (cycle_ms / n_emit) << ",\"mtp_acc\":" << accepted << lp_info(rule.get()) << "}\n";
                        const std::string msg = os.str(); client_ok = try_send_all(cli, msg.data(), msg.size()); generated++;
                        if (ends(x[e])) { hit_eos = true; break; }
                    }
                    update_snap_phase("decode", n_prompt, n_prompt, generated);
                    if (!hit_eos && !rule_bad && generated < max_tokens && client_ok) stage(0, n_emit, x, pos0, false);
                }
            }

            // --- Phase 2: Standard Main-Model T=1 Decode (used when MTP OFF OR after seamless MTP boundary fallback!) ---
            if ((!active_mtp || mtp_did_fallback) && client_ok && !rule_bad && generated < max_tokens && !hit_eos) {
                uint32_t dflags = base_admit_flag | (use_sampling || rule ? 2u : 0u) | (has_pen ? 8u : 0u)
                                | (want_dump_logits ? 32u : 0u) | moe_mode_bits;
                while (client_ok && generated < max_tokens && !hit_eos) {
                    if (!client_socket_alive(cli)) { client_ok = false; break; }
                    double ts0 = now_sec();
                    driver_forward_tokens(&cur_tok, 1, cur_pos, 1, dflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                    if (want_dump_logits) {
                        dump_f.write(reinterpret_cast<const char*>(h_full_logits.data()), VOCAB_SIZE * sizeof(float));
                    }
                    if (rule) { rule->begin(nullptr, 0); cur_tok = rule->full(0, h_full_logits.data(), use_sampling, sp, seed, generated); if (cur_tok >= 0) rule->commit(&cur_tok, 1); if (cur_tok < 0 || rule->failed) { rule_bad = true; break; } }
                    else if (!use_sampling) cur_tok = t5s[0].ids[0];
                    else cur_tok = sample_at(build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp), seed, generated);
                    if (has_pen) driver_inc_pen_gen(cur_tok);
                    cur_pos++;
                    main_decode_steps++;
                    double ms = (now_sec() - ts0) * 1000.0;
                    std::ostringstream os;
                    os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << cur_tok << ",\"ms\":" << ms << lp_info(rule.get()) << "}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                    generated++;
                    update_snap_phase("decode", n_prompt, n_prompt, generated);
                    if (ends(cur_tok)) hit_eos = true;
                }
            }

            rule_of[0] = nullptr; dr_lo0 = dr_lo; dr_hi0 = cur_pos + MTP_DEPTH; if (!active_mtp) cached_mtp_valid = false;

            if (client_ok) {
                double dec_s = now_sec() - t_dec0;
                NodeStats s1 = local_stats();
                NodeStats s2 = query_peer_stats();
                {
                    std::lock_guard<std::mutex> lk(snap_mu);
                    snap.last_s2 = s2;
                    snap.has_s2 = true;
                    snap.last_peer_stats_ms = now_epoch_ms();
                }
                double hr1 = (s1.cache_hits + s1.cache_misses) ? (100.0 * s1.cache_hits / (s1.cache_hits + s1.cache_misses)) : 0.0;
                double hr2 = (s2.cache_hits + s2.cache_misses) ? (100.0 * s2.cache_hits / (s2.cache_hits + s2.cache_misses)) : 0.0;
                int dec_steps = std::max(1, mtp_cycles + main_decode_steps);
                std::ostringstream os;
                os << "{\"event\":\"done\",\"generated\":" << generated
                   << ",\"finish_reason\":\"" << (rule_bad ? "grammar_error" : hit_eos ? "stop" : "length") << "\"" << rule_info(rule.get())
                   << ",\"decode_tok_s\":" << ((generated > 1 && dec_s > 0) ? ((generated - 1) / dec_s) : 0.0)
                   << ",\"mtp\":" << (active_mtp && !mtp_did_fallback ? "true" : "false")
                   << ",\"mtp_requested\":" << (mtp_requested ? "true" : "false")
                   << ",\"mtp_depth\":" << (active_mtp && !mtp_did_fallback ? requested_depth : 0)
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":false"
                   << ",\"max_batch_seen\":1"
                   << ",\"paired_2way_steps\":0"
                   << ",\"solo_steps\":" << (mtp_cycles + main_decode_steps)
                   << ",\"mtp_fallback\":" << (mtp_did_fallback ? "true" : "false")
                   << ",\"mtp_cycles\":" << mtp_cycles
                   << ",\"main_decode_steps\":" << main_decode_steps
                   << ",\"mtp_avg_accept\":" << (mtp_cycles ? (1.0 + static_cast<double>(mtp_accepted_drafts) / mtp_cycles) : 1.0)
                   << ",\"mtp_accept_rate\":" << (mtp_total_drafts ? (static_cast<double>(mtp_accepted_drafts) / mtp_total_drafts) : 0.0)
                   << ",\"prefix_reused\":" << prefill_start
                   << ",\"cache_slots\":[" << s1.active_cache_slots << "," << s2.active_cache_slots << "]"
                   << ",\"cache_hit_pct\":[" << hr1 << "," << hr2 << "]"
                   << ",\"kv_pages\":[" << s1.active_kv_pages << "," << s2.active_kv_pages << "]"
                   << ",\"prof_ms_per_step\":{\"dense_attn\":" << (prof.dense_attn_s * 1000.0 / dec_steps)
                   << ",\"moe_wait\":" << (prof.moe_wait_s * 1000.0 / dec_steps)
                   << ",\"rdma\":" << (prof.rdma_s * 1000.0 / dec_steps)
                   << ",\"lm_head\":" << (prof.lm_head_s * 1000.0 / dec_steps)
                   << ",\"mtp\":" << (prof.mtp_s * 1000.0 / dec_steps) << "}"
                   << ",\"ssd_delta_B\":" << ((s1.io_read_bytes - s1.sealed_io_read_bytes) + (s2.io_read_bytes - s2.sealed_io_read_bytes))
                   << ",\"swap_B\":" << (s1.vm_swap_bytes + s2.vm_swap_bytes)
                   << ",\"avail_GiB\":[" << (s1.mem_avail_bytes / 1073741824.0) << "," << (s2.mem_avail_bytes / 1073741824.0) << "]"
                   << "}\n";
                std::string msg = os.str();
                try_send_all(cli, msg.data(), msg.size());
            }
        } else if (op == "shutdown") {
            std::string ok = "{\"ok\":true}\n";
            try_send_all(cli, ok.data(), ok.size());
            uint32_t qcmd = SPMD_QUIT;
            RdmaPeerLink::tcp_send_all(peer_fd, &qcmd, 4);
            running.store(false);
            if (srv_fd >= 0) ::shutdown(srv_fd, SHUT_RDWR);
        }

        update_snap_phase("idle", 0, 0, 0);
        worker_busy.store(false, std::memory_order_release);
        ::close(cli);
    }

    // ---------- R05 V5.2 Track A: Unified Multi-Slot Continuous-Batching Scheduler (Batch 2 & 4, MTP OFF & ON!) ----------
    struct VisEmb {      // an image. e: embeddings, in memory, or (fe) in a file on the SSD with checksum sum; fp: the client's file with the BF16 pixels until they are encoded
        int uid = 0, rows = 0, H = 0, W = 0, fp = -1, fe = -1; uint64_t sum = 0; std::vector<uint16_t> e; double used = 0; bool ready = false, failed = false, tasked = false;
        VisEmb() = default; VisEmb(const VisEmb&) = delete; VisEmb& operator=(const VisEmb&) = delete; static void shut(int& f) { if (f >= 0) ::close(f); f = -1; } ~VisEmb() { shut(fp); shut(fe); }
        size_t px() const { return fp < 0 ? 0 : static_cast<size_t>(6) * H * W; }
    };
     using VisPtr = std::shared_ptr<VisEmb>;
    // R10: a request that gave its memory to others in the middle of its work and goes on later. back: answer tokens at the end of the prompt of the new job (0: the prompt itself was not read to its end)
    struct GoOn { int back = 0, seq = 0, reused = 0, mtp_cycles = 0, mtp_accepted = 0, mtp_total = 0, paired = 0, solo = 0, inter = 0, seen = 1, park = -1; double t_req0 = 0, t_dec0 = 0; float hit = 0.7f, miss = 0.0f; bool client_ok = true; };
    struct PendingJob { int cli; std::string op; std::string line; std::shared_ptr<std::vector<int>> tok{}; int vis = 0; std::vector<VisPtr> imgs{}; std::shared_ptr<RuleSlot> rule{}; std::shared_ptr<GoOn> on{}; };      // tok: read when the job is first looked at; vis 1: has images that were not looked at yet, 2: all are encoded
#include "r10_vision.inc"

    int requested_batch_limit(const std::string& line) const {
        int cb = extract_int(line, "concurrent_batch", 0);
        if (cb >= 1) return std::min(MAX_CONC_SLOTS, cb);
        if (extract_bool(line, "concurrent_2way", false)) return 2;
        return std::min(MAX_CONC_SLOTS, std::max(enable_2way_default ? 2 : 1, max_concurrent_default));
    }

    static std::vector<int> load_job_tokens(const std::string& line) {
        std::vector<int> p = extract_int_array(line, "tokens");
        if (p.empty()) {
            std::string tok_file = staged_input(line, "tokens_file");
            if (!tok_file.empty()) {
                std::ifstream tf(tok_file, std::ios::binary | std::ios::ate);
                if (tf) {
                    size_t fsz = static_cast<size_t>(tf.tellg());
                    tf.seekg(0);
                    p.resize(fsz / sizeof(int32_t));
                    tf.read(reinterpret_cast<char*>(p.data()), fsz);
                }
            }
        }
        return p;
    }

    static int peek_job_token_count(const std::string& line) {
        std::vector<int> p = extract_int_array(line, "tokens");
        if (!p.empty()) return static_cast<int>(p.size());
        std::string tok_file = staged_input(line, "tokens_file");
        if (!tok_file.empty()) {
            struct stat st_f{};
            if (::stat(tok_file.c_str(), &st_f) == 0 && st_f.st_size > 0) {
                return static_cast<int>(static_cast<size_t>(st_f.st_size) / sizeof(int32_t));
            }
        }
        return 0;
    }

    bool is_short_multi_eligible(const PendingJob& job) const {
        if (job.op != "generate") return false;
        if (extract_bool(job.line, "use_vision", false)) return false;
        if (extract_bool(job.line, "prefix_cache", false) && !keep_on()) return false;
        if (!extract_str(job.line, "dump_logits_path").empty()) return false;
        if (!extract_str(job.line, "trace_layers_path").empty()) return false;
        if (!extract_int_array(job.line, "teacher_force_tokens").empty()) return false;
        int n_p = peek_job_token_count(job.line);
        int max_t = extract_int(job.line, "max_tokens", 128);
        if (n_p < 1 || max_t < 1 || n_p + max_t + 8 > KV_PAGE_TOKENS) return false;
        return true;
    }

    bool is_long_slot0_eligible(const PendingJob& job) const {
        if (!interleave_long) return false;
        if (job.op != "generate") return false;
        if (extract_bool(job.line, "use_vision", false)) return false;
        if (extract_bool(job.line, "prefix_cache", false) && !keep_on()) return false;
        if (!extract_str(job.line, "dump_logits_path").empty()) return false;
        if (!extract_str(job.line, "trace_layers_path").empty()) return false;
        if (!extract_int_array(job.line, "teacher_force_tokens").empty()) return false;
        int n_p = peek_job_token_count(job.line);
        int max_t = extract_int(job.line, "max_tokens", 128);
        int need = n_p + max_t + 8;
        if (n_p < 1 || max_t < 1 || need <= KV_PAGE_TOKENS || need > MAX_KV_PAGES * KV_PAGE_TOKENS) return false;
        return true;
    }

    bool is_multi_eligible(const PendingJob& job) const {
        if (job.on) return true;
        return !extract_bool(job.line, "profile_prefill", false) && (is_short_multi_eligible(job) || is_long_slot0_eligible(job));      // prefill timings exist on the single path only
    }

    static constexpr int COLD_KEEP = 3, LAZY = 24;      // pages at the end of a context that stay in memory; pages a prompt gets at once, the others follow while it is read
    static constexpr int PARK0 = 1000, PARK_GAIN = 512, GROW = 1024 + DRAFT_MAX; int req_seq = 0, cool_bad = 0; double evict_at = -1e9, cool_t = 0;      // sources from PARK0 on: entries on the SSDs; GROW: tokens after the prompt that get memory at once
    void handle_multi_session(PendingJob first_job, std::mutex& q_mu, std::deque<PendingJob>& job_q) {
        std::lock_guard<std::mutex> wlk(work_mu);
        worker_busy.store(true, std::memory_order_release);

        // Invalidate single-stream prefix cache cleanly so concurrent slots have independent state.
        cached_tokens.clear();
        cached_tokens_len.store(0, std::memory_order_relaxed);
        cached_has_vision = false;
        cached_mtp_valid = false;
        prefix_cps.clear();

        struct ActiveSlot {
            bool active = false;
            int slot_id = 0;
            int cli = -1;
            int batch_cap = 2;
            std::vector<int> prompt;
            int n_prompt = 0, max_tokens = 128, prefill_off = 0, cur_pos = 0, cur_tok = 0, generated = 0;
            bool prefill_done = false, hit_eos = false, client_ok = true;
            bool use_sampling = false, has_pen = false, disable_cache = false;
            bool want_mtp = false, mtp_active = false, mtp_did_fallback = false;
            int mtp_depth = MTP_DEPTH;
            std::string xp0;                                                    // tests: experts of the first token
            int64_t dr_lo = 0; int n_next = 0; CopyDraft cp; Draft next[DRAFT_MAX]{};       // drafts for the next pass
            float dr_hit = 0.7f, dr_miss = 0.0f;                                // running share of right drafts; 1: the last pass ended with a wrong one
            uint64_t seed = 0; bool ignore_eos = false; std::shared_ptr<RuleSlot> rule; bool rule_bad = false, no_mem = false;      // rule_bad: the rule allowed no token; no_mem: cut off because memory ran out
            bool ends(int t) const { return (t == 2 && !ignore_eos) || (rule && rule->stops(t)); }
            int mtp_cycles = 0, mtp_accepted_drafts = 0, mtp_total_drafts = 0;
            int moe_mode = 0;
            int force_chunk = 0;
            float inv_temp = 1.0f, rep_pen = 1.0f, pres_pen = 0.0f, freq_pen = 0.0f;
            SamplerParams sp{};
            int branch = 0, piece_end = 0; int64_t ring_lo = 0;      // end of the piece being read; draft cache rows from here on are filled
                                     // the pass ends here and the state is stored for others
            std::vector<VisPtr> imgs;                                 // kept in the store until the prompt is read
            std::string line; std::vector<int> out, fr; int back = 0, seq = 0; double stall = 0;      // R10: the job; tokens written since it was admitted; frames on the SSD that hold its first pages; answer tokens in the prompt (GoOn); order of arrival
            int total() const { return n_prompt - back + max_tokens + 8; }
            int snap_cp = -1, snap_pos = 0, snap_next = 0;            // buffer for a state inside the prompt; its place; the place that the running pass stores
            int cp_at = -1, cp2 = -1, pos2 = 0, reused = 0, base = 0; bool keep = true;                       // checkpoint buffer; tokens of the prompt taken over from the turn before
            int to_go() const { return (branch > prefill_off ? branch : n_prompt) - prefill_off; }
            bool is_long() const { return n_prompt - reused > KV_PAGE_TOKENS; }
            double t_req0 = 0.0, t_dec0 = 0.0;
            int paired_steps = 0, solo_steps = 0, max_batch_seen = 1, interleaved_steps = 0;
            uint32_t dflags() const {
                return ((disable_cache ? 0u : 4u) | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u)
                     | (static_cast<uint32_t>(moe_mode & 7) << 6)) | (rule ? RULE_FLAG : 0u);
            }
            uint32_t pflags() const { return dflags() | (rule ? 2u : 0u); }      // the first token under a rule is chosen from all values
        };

        ActiveSlot slots[MAX_CONC_SLOTS];
        for (int i = 0; i < MAX_CONC_SLOTS; i++) slots[i].slot_id = i;
        std::vector<Top5Pack> t5s;
        std::vector<SamplePack> s1s, s2s;

        uint32_t pf_mask = 0;                                    // slots whose prompts the running long pass reads
        // takes over what slot `from` holds: the same slot goes on, or a copy
        auto take_over = [&](ActiveSlot& st, int from) {
            const int sid = st.slot_id; Kept& k = kept[from]; const bool move = from == sid; int b = -1; const int n = keep_match(from, st.prompt, &b);
            if (move) {      // g4: pages after n that lie on the SSD would all come back into memory at once, only to be written over: they go first, new ones are added as they are needed (grow_to)
                const int stay = std::max(keep_pages(static_cast<size_t>(n)), sid ? 1 : 2); bool any = false; for (size_t i = static_cast<size_t>(stay); i < k.fr.size(); i++) any |= k.fr[i] >= 0 && pf_cold[k.fr[i]];
                if (any && slot_pages(sid) > stay) { if (sid) driver_slot_pages(sid, stay); else driver_shrink_cap(stay); }
                driver_keep_own(sid, n);
            }
            driver_keep_state(sid, b, false);
            st.reused = st.prefill_off = n;
            if (move) { st.fr = std::move(k.fr); pf_free(st.fr, static_cast<size_t>(n / KV_PAGE_TOKENS)); } else st.fr = pf_share(k.fr, static_cast<size_t>(n / KV_PAGE_TOKENS));
            std::printf("[KEEP] slot %d goes on after %d of %d prompt tokens%s\n", sid, st.reused, st.n_prompt, move ? n < static_cast<int>(k.tok.size()) ? " (turn before)" : "" : " (copy)"); std::fflush(stdout);
            st.ring_lo = std::min<int64_t>(st.n_prompt - 1, k.dr ? std::min<int64_t>(st.reused, std::max(k.dlo, k.dhi - r09::DR_RING + 1)) : static_cast<int64_t>(st.reused));
            if (st.mtp_active) st.dr_lo = std::max<int64_t>(std::max(0, st.n_prompt - r09::DR_WMAX), st.ring_lo);
            st.base = move ? std::min(k.base, n) : n;
            if (move) {
                st.cp_at = b; if (b == k.cp) { st.cp2 = k.cp2; st.pos2 = k.pos2; } else cp_busy &= ~(1u << k.cp);
                k = Kept{};
            } else k.used = now_sec();
        };
        // Prompts with the same beginning. true: another request is reading it now and stores it on the way; the job stays in the queue until then. have: tokens that are stored already
        auto must_wait = [&](const std::vector<int>& p, int have) -> bool {
            int w = -1, lw = 0;
            for (int i = 0; i < MAX_CONC_SLOTS; i++) if (slots[i].active && slots[i].keep && slots[i].force_chunk == 0) { 
                const ActiveSlot& o = slots[i]; const int c = std::min(common(o.prompt, p), static_cast<int>(p.size()) - 1), at = pf_mask >> i & 1u ? std::min(o.piece_end, o.prefill_off + PF_LONG) : o.prefill_off;      // read when the running pass is over
                if (o.prefill_off < c && at <= c && c > lw) { lw = c; w = i; }
            }
            if (w < 0 || lw - have < SHARE_LEAST) return false;
            ActiveSlot& o = slots[w]; const int was = o.branch > o.prefill_off ? o.branch : 0;
            if (!was || (lw < was && lw * 4 > was * 3)) o.branch = std::min(lw, o.n_prompt - 1);
            return o.branch <= lw && o.branch - have >= SHARE_LEAST;
        };
        auto plan_branch = [&](ActiveSlot& st) {                               // the same beginning was read before, but no state was kept there: this time it is stored on the way
            if (!st.keep || st.force_chunk != 0 || keep_on() < 2) return;
            int l = 0;
            for (int i = 0; i < MAX_CONC_SLOTS; i++) if (i != st.slot_id) { if (slots[i].active && slots[i].keep) l = std::max(l, common(slots[i].prompt, st.prompt)); else if (kept[i].cp >= 0) l = std::max(l, common(kept[i].tok, st.prompt)); }
            l = std::min(l, st.n_prompt - 1); if (l - st.reused >= SHARE_LEAST) st.branch = l;
        };
        // R10: a full page of slot sid goes cold (r10_cold.inc), for all slots that read it; each of them owns the frame
        static constexpr int LONG_CTX = 65536;
        auto fr_of = [&](int k) -> std::vector<int>* { return slots[k].active ? &slots[k].fr : kept[k].cp >= 0 ? &kept[k].fr : nullptr; };
        auto in_pass = [&](int sid, int pg) { const uint8_t* p = kv_page(sid, 0, pg); for (int k = 0; k < MAX_CONC_SLOTS; k++) if ((pf_mask >> k & 1u) && pg < slot_pages(k) && kv_page(k, 0, pg) == p) return true; return false; };
        auto go_cold = [&](int sid, int pg, int f) -> bool {
            const uint8_t* p = kv_page(sid, 0, pg); if (pg_cold(p)) return true; if (in_pass(sid, pg)) return false;
            for (int k = 0; k < MAX_CONC_SLOTS; k++) if (k != sid && pg < slot_pages(k) && kv_page(k, 0, pg) == p) if (std::vector<int>* v = fr_of(k)) { if (static_cast<int>(v->size()) <= pg) v->resize(static_cast<size_t>(pg) + 1, -1); if ((*v)[pg] != f) { pf_own[f]++; pf_free((*v)[pg]); (*v)[pg] = f; } }
            pf_cold[f] = 1; return driver_park(3, 0, sid, pg, static_cast<uint32_t>(f));      // pf_cold: from now on a page of one node or of both may be this frame, whatever the answer is
        };
        // the oldest page of the slot with the most pages in memory. rest: also of long conversations that are only kept; only_long: not of short ones
        auto cool = [&](bool rest = false, bool only_long = false) -> bool {
            if (cool_bad >= 3 && now_sec() - cool_t > 600) cool_bad = 2; if (cool_bad >= 3 || !cp2_sharded || !park_on()) return false; pf_check(); int w = -1, wp = -1, most = 0;
            for (int k = 0; k < MAX_CONC_SLOTS; k++) {
                const ActiveSlot& st = slots[k]; if ((pf_mask >> k & 1u) || !(st.active || (rest && kept[k].cp >= 0 && static_cast<int>(kept[k].tok.size()) >= LONG_CTX))) continue;
                const int have = !st.active ? static_cast<int>(kept[k].tok.size()) : st.prefill_done ? st.cur_pos : st.prefill_off, full = have / KV_PAGE_TOKENS - COLD_KEEP; int n = 0, first = -1; if (only_long && have < LONG_CTX) continue;
                for (int pg = 0; pg < full; pg++) if (!pg_cold(kv_page(k, 0, pg)) && !in_pass(k, pg)) { n++; if (first < 0) first = pg; }
                if (n > most) { most = n; w = k; wp = first; }
            }
            if (w < 0) return false; std::vector<int>& fr = *fr_of(w); if (static_cast<int>(fr.size()) <= wp) fr.resize(static_cast<size_t>(wp) + 1, -1);
            if (fr[wp] < 0) { const int f = page_out(w, wp); (*fr_of(w))[wp] = f; } const int f = (*fr_of(w))[wp]; if (f < 0) return false;
            if (go_cold(w, wp, f)) return true; cool_bad++; cool_t = now_sec(); return false;
        };
        // room for one more state buffer: for a long prompt pages go cold for it
        auto cp_room = [&](int tokens, int spare) -> bool {
            if (both_avail() >= KEEP_MIN + static_cast<size_t>(spare) * KEEP_PAGE) return true; if (tokens < LONG_CTX) return false;
            for (int i = 0; i < 8 && both_avail() < page_floor() + static_cast<size_t>(spare + 1) * KEEP_PAGE; i++) if (!cool()) break;
            return both_avail() >= page_floor() + static_cast<size_t>(spare) * KEEP_PAGE;
        };
        // state after the prompt, for the next turn
        auto free_cp = [&](int tokens, bool shared) -> int {                              // a checkpoint buffer for a prompt of that length, or -1
                int c = 0; while (c < MAX_PREFIX_CPS && ((cp_busy >> c & 1u) || !d_prefix_conv[c])) c++;
                if (c == MAX_PREFIX_CPS && cp_room(tokens, 1)) { c = 0; while (c < MAX_PREFIX_CPS && (cp_busy >> c & 1u)) c++; }      // one that is not allocated yet
                if (c == MAX_PREFIX_CPS) {                       // the states of the turns before the last go first
                    Kept* o = nullptr; for (Kept& k : kept) if (k.cp2 >= 0 && (!o || k.used < o->used)) o = &k;
                    if (o) { save_cp2(static_cast<int>(o - kept)); c = o->cp2; o->cp2 = -1; }
                    if (c == MAX_PREFIX_CPS) for (ActiveSlot& a : slots) if (a.active && a.cp2 >= 0) { c = a.cp2; a.cp2 = -1; break; }
                }
                if (c == MAX_PREFIX_CPS && keep_drop_one(0, (shared ? 2.0 : 1.0) * (1.0 + tokens / 1024.0) / 60.0)) { c = 0; while (c < MAX_PREFIX_CPS && ((cp_busy >> c & 1u) || !d_prefix_conv[c])) c++; }
                if (c == MAX_PREFIX_CPS) {                       // all belong to requests at work: take that of the shortest prompt
                    int w = -1; for (int i = 0; i < MAX_CONC_SLOTS; i++) if (slots[i].active && slots[i].cp_at >= 0 && (slots[i].prefill_done || slots[i].reused < slots[i].n_prompt) && slots[i].n_prompt - slots[i].base < tokens && (w < 0 || slots[i].n_prompt - slots[i].base < slots[w].n_prompt - slots[w].base)) w = i;
                    if (w < 0) return -1;
                    c = slots[w].cp_at; slots[w].cp_at = -1;
                }
                cp_busy |= 1u << c; return c;
        };
        auto give_back = [&](size_t lack) -> bool {                     // states that requests at work hold for their next turns, if that is enough
            constexpr size_t one = static_cast<size_t>(NUM_GDP) * (GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16) + static_cast<size_t>(GDP_HEADS_LOCAL) * GDP_V_DIM * GDP_K_DIM * sizeof(float));
            auto may = [](const ActiveSlot& o) { return o.active && o.cp_at >= 0 && (o.prefill_done || o.reused < o.n_prompt); };      // a repeated prompt still needs its state
            int n = 0, w = -1; bool any = false;
            for (int k = 0; k < MAX_CONC_SLOTS; k++) { const ActiveSlot& o = slots[k]; n += (o.active && o.cp2 >= 0) + may(o); if (may(o) && (w < 0 || o.n_prompt - o.base < slots[w].n_prompt - slots[w].base)) w = k; }
            if (lack == 0 || n * one < lack) return false;
            for (ActiveSlot& o : slots) if (o.active && o.cp2 >= 0) { cp_busy &= ~(1u << o.cp2); o.cp2 = -1; any = true; }
            if (!any && w >= 0) { cp_busy &= ~(1u << slots[w].cp_at); slots[w].cp_at = -1; any = true; }
            return any;
        };
        // R10: goes on from what the SSDs hold. 0: nothing there (any more), -1: no memory for it now
        auto unpark = [&](ActiveSlot& st, int id) -> int {
            Parked* e = park_find(id); if (!e) return 0; bool full = false; const int sid = st.slot_id, n = st.n_prompt, cm = common(e->tok, st.prompt); const ParkSt* b = nullptr;
            for (const ParkSt& q : e->st) if (q.pos <= cm && (q.pos < n || q.head) && (!b || q.pos > b->pos)) b = &q;
            if (!b) return 0; const ParkSt w = *b; const double t = now_sec(); const bool job = !e->wait.expired(); e->busy = true;      // must not be given up while it is read
            const int c = job || !st.keep ? -1 : free_cp(w.pos, false); e = park_find(id); if (c < 0 && w.pos == n) { e->busy = false; return 0; }
            driver_reset_slot(sid); bool ok = true; const int np = keep_pages(static_cast<size_t>(w.pos)); const std::vector<int> f = e->pg; int next_cold = 0;      // g4: every page is read from the SSD, none is borrowed from another slot. Up to g3 the slot read pages of others before it was entered anywhere (fr_of): when such a page went cold for its owner meanwhile, nobody wrote down that this slot reads the new frame, and it could be given to somebody else
            for (int pg = 0; pg < np && ok; pg++) {
                while (ok && slot_pages(sid) <= pg) {                    // a long context: more pages as they come, the oldest go cold when memory is short
                    if (both_avail() >= page_floor() + 2 * KEEP_PAGE && (sid ? driver_slot_pages(sid, pg + 1) : driver_ensure_cap((pg + 1) * KV_PAGE_TOKENS, false))) continue;
                    if (keep_trim(1u << sid) || keep_drop_one(1u << sid)) continue;
                    while (next_cold < pg - COLD_KEEP && (pg_cold(kv_page(sid, 0, next_cold)) || in_pass(sid, next_cold))) next_cold++;
                    if (next_cold < pg - COLD_KEEP) { ok = go_cold(sid, next_cold, f[next_cold]); next_cold++; } else if (!cool()) { ok = false; full = true; }
                }
                if (ok) ok = driver_park(2, 0, sid, pg, static_cast<uint32_t>(f[pg]));
            }
            e = park_find(id); e->busy = false;
            if (ok) ok = driver_park(2, c < 0 ? 2 : 1, sid, std::max(c, 0), static_cast<uint32_t>(w.frame));
            if (!ok) { if (c >= 0) cp_busy &= ~(1u << c); if (full) return -1; for (size_t i = 0; i < parked.size(); i++) if (parked[i].id == id) { park_erase(i); break; } return 0; }
            if (c >= 0) { cp_len[c] = w.pos; cp_head = w.head ? cp_head | 1u << c : cp_head & ~(1u << c); driver_keep_state(sid, c, false); }
            st.reused = st.prefill_off = w.pos; st.cp_at = c; st.base = std::min(e->base, w.pos); st.fr = pf_share(e->pg, static_cast<size_t>(w.pos / KV_PAGE_TOKENS)); e->used = now_sec();
            st.ring_lo = std::min<int64_t>(n - 1, w.dr ? std::min<int64_t>(w.pos, std::max(w.dlo, w.dhi - r09::DR_RING + 1)) : static_cast<int64_t>(w.pos));
            if (st.mtp_active) st.dr_lo = std::max<int64_t>(std::max(0, n - r09::DR_WMAX), st.ring_lo);
            park_in_n++; park_in_tok += static_cast<uint64_t>(w.pos); std::printf("[PARK] slot %d goes on after %d of %d tokens from the SSD (%.0f ms)\n", sid, w.pos, n, (now_sec() - t) * 1e3); std::fflush(stdout); return 1;
        };
        auto admit_to_slot = [&](ActiveSlot& st, int sid, const PendingJob& job, int from) -> bool {
            const GoOn* go = job.on.get(); const int pid = from >= PARK0 ? from - PARK0 : -1; if (pid >= 0) from = -1;
            st = ActiveSlot{};
            st.slot_id = sid; st.line = job.line; st.back = go ? go->back : 0; st.seq = go ? go->seq : ++req_seq;
            st.cli = job.cli;
            st.batch_cap = requested_batch_limit(job.line);
            st.prompt = job.tok ? *job.tok : load_job_tokens(job.line); st.imgs = job.imgs;
            st.n_prompt = static_cast<int>(st.prompt.size());
            if (st.n_prompt < 1) return false;
            st.max_tokens = extract_int(job.line, "max_tokens", 128);
            st.want_mtp = extract_bool(job.line, "mtp", false);
            st.mtp_depth = std::max(0, std::min(MTP_DEPTH, extract_int(job.line, "mtp_depth", MTP_DEPTH)));
            if (st.mtp_depth == 0) st.want_mtp = false;
            float temperature = extract_float(job.line, "temperature", 0.0f);
            float top_p = extract_float(job.line, "top_p", 1.0f);
            int top_k = extract_int(job.line, "top_k", 0);
            float min_p = extract_float(job.line, "min_p", 0.0f);
            st.rep_pen = extract_float(job.line, "repetition_penalty", 1.0f);
            st.pres_pen = extract_float(job.line, "presence_penalty", 0.0f);
            st.freq_pen = extract_float(job.line, "frequency_penalty", 0.0f);
            if (job.rule && job.rule->opt.pen()) { st.rep_pen = 1.0f; st.pres_pen = st.freq_pen = 0.0f; }      // R10: the rule applies them, in the order of the official server and also for drafts
            uint64_t seed = extract_u64(job.line, "seed", 42ull);
            st.disable_cache = extract_bool(job.line, "disable_cache", false);
            st.moe_mode = parse_moe_mode(extract_str(job.line, "moe_path"));
            st.force_chunk = extract_int(job.line, "force_chunk", 0);
            st.use_sampling = (temperature > 1e-5f);
            st.inv_temp = st.use_sampling ? (1.0f / temperature) : 1.0f;
            st.has_pen = penalties_active(st.rep_pen, st.pres_pen, st.freq_pen);
            st.mtp_active = draft_allowed(st.want_mtp, st.mtp_depth, st.has_pen);
            st.sp = SamplerParams{temperature, top_k, top_p, min_p};
            st.seed = seed; st.ignore_eos = extract_bool(job.line, "ignore_eos", false) && !(job.rule && job.rule->grammar()); st.rule = job.rule;

            st.keep = extract_bool(job.line, "keep", true) && keep_on();
            bool hit = st.keep && from >= 0 && keep_match(from, st.prompt) > 0; const bool move = hit && from == sid; if (!move) keep_drop(sid);
            uint32_t stay = 1u << sid | (hit ? 1u << from : 0u);
            const int at0 = hit ? keep_match(from, st.prompt) : 0;
            const int first = std::min({st.total(), st.n_prompt + GROW, park_on() && cp2_sharded ? at0 + LAZY * KV_PAGE_TOKENS : INT_MAX}), want = keep_pages(static_cast<size_t>(first)); int had = hit ? keep_match(from, st.prompt) : 0, need = want - (move ? slot_pages(sid) : had / KV_PAGE_TOKENS);      // pages to allocate
            keep_room(need, stay); bool copied = false; size_t lack = 0;      // bytes that are missing for the pages
            auto room = [&]() -> bool {
                lack = 0; int act = 0; for (int k = 0; k < MAX_CONC_SLOTS; k++) act += k != sid && slots[k].active; const bool others = act > 0; const int spare = !others ? 0 : go ? act + 1 : (act + 1) / 2;      // spare: pages that those at work will want soon
                int both = 0; for (int pg = move ? had / KV_PAGE_TOKENS : 0; pg < slot_pages(sid); pg++) both += pg_shared(kv_page(sid, 0, pg));      // pages that are replaced at the start
                const int add = both + std::max(0, copied || !hit || move ? want - slot_pages(sid) : need) + (sid > 0 && slot_pages(sid) == 0 ? 1 : 0);
                const bool tight = others && now_sec() - evict_at < 30.0;      // someone had to give way a moment ago: nobody comes in without room to spare, or they would take turns and get nothing done
                if (tight || (add > 0 && (others || (hit && !move && !copied)))) if (const size_t have = both_avail(), least = page_floor() + (std::max(add, tight ? 1 : 0) + spare) * KEEP_PAGE; have < least) { lack = least - have; return false; }
                if (hit && !move && !copied) {
                    if (!driver_ensure_slot(sid, st.mtp_active ? st.mtp_depth : 0)) return false;
                    driver_keep_copy(from, sid, had); copied = true;
                }
                if (sid == 0) {
                    bool extra_used = false; for (int k = 1; k < MAX_CONC_SLOTS; k++) extra_used |= slots[k].active || kept[k].cp >= 0;
                    return driver_ensure_cap(first, !extra_used);
                }
                return driver_ensure_slot(sid, st.mtp_active ? st.mtp_depth : 0) && (want == slot_pages(sid) || driver_slot_pages(sid, want));
            };
            while (!room()) {
                if (keep_trim(stay) || keep_drop_one(stay) || cool(false, true) || give_back(lack) || cool()) continue;
                if (hit && !move && !copied) { hit = false; stay = 1u << sid; had = 0; need = want; continue; }      // no room for a copy: then what it would be copied from may go as well
                if (kept[sid].cp >= 0) keep_drop(sid); else if (sid == 0) { if (kv_cache.num_pages.load() > 2) driver_shrink_cap(2); } else if (slot_pages(sid) > 1) driver_slot_pages(sid, 1);
                return false;                                                // stays queued until others finish
            }
            const int up = !hit && pid >= 0 ? unpark(st, pid) : 0; const bool loaded = up > 0;
            if (!hit && pid >= 0 && !loaded) {      // g4: also when it is read again now: the pages that had gone cold on the way would all come back into memory at once (own_pages), more than there is; grow_to adds them one by one
                if (sid == 0) { if (kv_cache.num_pages.load() > 2) driver_shrink_cap(2); } else if (slot_pages(sid) > 1) driver_slot_pages(sid, 1);
                if (up < 0 && std::any_of(slots, slots + MAX_CONC_SLOTS, [](const ActiveSlot& o) { return o.active; })) return false;      // it waits until others finish
            }
            if (hit) take_over(st, from); else if (!loaded) driver_reset_slot(sid);
            driver_dec_from(sid, st.n_prompt - st.back);
            if (st.has_pen) { driver_set_pen_prompt_slot(sid, st.back ? std::vector<int>(st.prompt.begin(), st.prompt.end() - st.back) : st.prompt); for (int i = st.n_prompt - st.back; i < st.n_prompt; i++) driver_inc_pen_gen_slot(sid, st.prompt[i]); }

            if (st.mtp_active && !hit && !loaded) st.dr_lo = std::max(0, st.n_prompt - r09::DR_WMAX);
            if (!go) plan_branch(st);
            st.t_req0 = now_sec();
            if (go) { st.t_req0 = go->t_req0; st.t_dec0 = go->t_dec0; st.mtp_cycles = go->mtp_cycles; st.mtp_accepted_drafts = go->mtp_accepted; st.mtp_total_drafts = go->mtp_total; st.paired_steps = go->paired; st.solo_steps = go->solo; st.interleaved_steps = go->inter; st.max_batch_seen = go->seen; st.dr_hit = go->hit; st.dr_miss = go->miss; }
            st.active = true; if (go) for (Parked& e : parked) if (e.wait.lock() == job.on) e.wait.reset();      // it goes on: what lies on the disks for it is an entry like any other now
            if (go && st.imgs.empty() && !vis_again(std::vector<int>(st.prompt.begin() + std::min(st.n_prompt, st.prefill_off), st.prompt.end()), st.imgs)) {      // g4: also when its beginning came from the SSD: an entry may end before the images
                const std::string m = "{\"error\":\"the images of a paused request are gone\"}\n"; try_send_all(st.cli, m.data(), m.size()); st.client_ok = false; ::shutdown(st.cli, SHUT_RDWR); }
            return true;
        };

        auto finish_slot = [&](ActiveSlot& st) {
            if (!st.active) return;
            if (st.client_ok) {
                double dec_s = (st.t_dec0 > 0.0) ? (now_sec() - st.t_dec0) : 0.0;
                NodeStats ns1 = local_stats();
                NodeStats ns2 = query_peer_stats();
                {
                    std::lock_guard<std::mutex> lk(snap_mu);
                    snap.last_s2 = ns2;
                    snap.has_s2 = true;
                    snap.last_peer_stats_ms = now_epoch_ms();
                }
                double hr1 = (ns1.cache_hits + ns1.cache_misses) ? (100.0 * ns1.cache_hits / (ns1.cache_hits + ns1.cache_misses)) : 0.0;
                double hr2 = (ns2.cache_hits + ns2.cache_misses) ? (100.0 * ns2.cache_hits / (ns2.cache_hits + ns2.cache_misses)) : 0.0;
                std::ostringstream os;
                os << "{\"event\":\"done\",\"generated\":" << st.generated
                   << ",\"finish_reason\":\"" << (st.rule_bad ? "grammar_error" : st.no_mem ? "no_memory" : st.hit_eos ? "stop" : "length") << "\"" << rule_info(st.rule.get())
                   << ",\"decode_tok_s\":" << ((st.generated > 1 && dec_s > 0.0) ? ((st.generated - 1) / dec_s) : 0.0)
                   << ",\"mtp\":" << (st.mtp_active ? "true" : "false")
                   << ",\"mtp_requested\":" << (st.want_mtp ? "true" : "false")
                   << ",\"mtp_disabled_reason\":" << (st.want_mtp && st.has_pen ? "\"penalties_active\"" : "null")
                   << ",\"mtp_depth\":" << (st.mtp_active ? st.mtp_depth : 0)
                   << ",\"mtp_fallback\":" << (st.mtp_did_fallback ? "true" : "false")
                   << ",\"mtp_cycles\":" << st.mtp_cycles
                   << ",\"main_decode_steps\":" << (st.paired_steps + st.solo_steps)
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":" << ((st.max_batch_seen >= 2 || st.paired_steps > 0) ? "true" : "false")
                   << ",\"slot_id\":" << st.slot_id
                   << ",\"max_batch_seen\":" << st.max_batch_seen
                   << ",\"paired_2way_steps\":" << st.paired_steps
                   << ",\"solo_steps\":" << st.solo_steps
                   << ",\"interleaved_steps\":" << st.interleaved_steps
                   << ",\"mtp_avg_accept\":" << (st.mtp_cycles ? (1.0 + static_cast<double>(st.mtp_accepted_drafts) / st.mtp_cycles) : 1.0)
                   << ",\"mtp_accept_rate\":" << (st.mtp_total_drafts ? (static_cast<double>(st.mtp_accepted_drafts) / st.mtp_total_drafts) : 0.0)
                   << ",\"prefix_reused\":" << st.reused
                   << ",\"cache_slots\":[" << ns1.active_cache_slots << "," << ns2.active_cache_slots << "]"
                   << ",\"cache_hit_pct\":[" << hr1 << "," << hr2 << "]"
                   << ",\"kv_pages\":[" << ns1.active_kv_pages << "," << ns2.active_kv_pages << "]"
                   << ",\"ssd_delta_B\":" << ((ns1.io_read_bytes - ns1.sealed_io_read_bytes) + (ns2.io_read_bytes - ns2.sealed_io_read_bytes))
                   << ",\"swap_B\":" << (ns1.vm_swap_bytes + ns2.vm_swap_bytes)
                   << ",\"avail_GiB\":[" << (ns1.mem_avail_bytes / 1073741824.0) << "," << (ns2.mem_avail_bytes / 1073741824.0) << "]"
                   << "}\n";
                std::string msg = os.str();
                try_send_all(st.cli, msg.data(), msg.size());
            }
            ::close(st.cli);
            st.cli = -1;
            st.active = false; rule_of[st.slot_id] = nullptr; st.rule.reset();
            if (st.snap_cp >= 0) cp_busy &= ~(1u << st.snap_cp); st.snap_cp = -1;
            int left = 1;                                        // pages that stay
            if (!st.keep && st.cp_at >= 0) { cp_busy &= ~(1u << st.cp_at); st.cp_at = -1; }      // g4: shares nothing, so nothing of it may stay for others (no way is known in which it has a buffer here)
            if (st.cp_at >= 0) {                                 // an answer cut off while its prompt was read: what was taken over is still valid
                Kept& k = kept[st.slot_id]; k.cp = st.cp_at; k.cp2 = st.cp2; k.pos2 = st.pos2; st.cp2 = -1; k.base = st.base; k.used = now_sec(); k.dr = st.prefill_done && st.mtp_active && st.generated > 1; k.dlo = st.dr_lo; k.dhi = st.cur_pos + MTP_DEPTH;
                k.tok = std::move(st.prompt); k.tok.resize(static_cast<size_t>(cp_len[st.cp_at])); st.cp_at = -1; left = keep_pages(k.tok.size()); k.fr = std::move(st.fr); st.fr.clear(); k.disk = false;
            } else if (st.cp2 >= 0) { cp_busy &= ~(1u << st.cp2); st.cp2 = -1; }
            pf_free(st.fr);
            if (st.slot_id == 0) { if (kv_cache.num_pages.load() > std::max(2, left)) driver_shrink_cap(std::max(2, left)); }
            else if (slot_pages(st.slot_id) > left) driver_slot_pages(st.slot_id, left);
            pf_free(kept[st.slot_id].fr, static_cast<size_t>(left));      // frames of pages that do not stay
            if (st.keep == false) park_forget(st.seq);
            if (kept[st.slot_id].cp >= 0 && static_cast<int>(kept[st.slot_id].tok.size()) >= LONG_CTX) while (both_avail() < KEEP_MIN + KEEP_PAGE && cool(true)) {}      // a long conversation stays, its oldest pages on the SSD
            keep_room(0, 0);
        };

        auto current_batch_cap = [&]() -> int {
            int cap = MAX_CONC_SLOTS;
            for (int i = 0; i < MAX_CONC_SLOTS; i++) if (slots[i].active) cap = std::min(cap, slots[i].batch_cap);
            return cap;
        };

        // (slot, source): the slot that holds the turn before goes on; a shared beginning is copied to a free slot; else a free slot with nothing kept; else the one whose loss costs least
        auto best_kept = [&](const std::vector<int>& p, int cap) { int best = -1, m = 0; for (int i = 0; i < MAX_CONC_SLOTS; i++) if (!slots[i].active && kept[i].cp >= 0 && (i < cap || kept[i].shared)) if (const int c = keep_match(i, p); c > m) { m = c; best = i; } return best; };
        auto slot_for = [&](const PendingJob& job, int cap) -> std::pair<int, int> {
            cap = std::min(cap, requested_batch_limit(job.line)); int plain = -1, worst = -1; const int best = extract_bool(job.line, "keep", true) && keep_on() ? best_kept(*job.tok, cap) : -1;
            if (park_mode > 0 && (job.on || (extract_bool(job.line, "keep", true) && keep_on()))) {
                int id = -1, at = -1; const int m = best_parked(*job.tok, id, at, extract_bool(job.line, "keep", true) ? 0 : job.on ? job.on->seq : -1), have = best >= 0 ? keep_match(best, *job.tok) : 0;
                if (m > 0 && m >= have + (job.on ? 1 : PARK_GAIN)) {
                    for (int i = 0; i < cap; i++) if (!slots[i].active) { if (kept[i].cp < 0) { if (plain < 0) plain = i; } else if (worst < 0 || keep_worth(kept[i]) < keep_worth(kept[worst])) worst = i; }
                    if (plain >= 0 || worst >= 0) return {plain >= 0 ? plain : worst, PARK0 + id};
                }
            }
            if (best >= 0 && !kept[best].shared) return {best, best};
            for (int i = 0; i < cap; i++) {
                if (slots[i].active || i == best) continue;
                if (kept[i].cp < 0) { if (plain < 0) plain = i; continue; }
                if (worst < 0 || keep_worth(kept[i]) < keep_worth(kept[worst])) worst = i;
            }
            const int sid = plain >= 0 ? plain : worst >= 0 ? worst : best;       // best: only its own slot is free
            return {std::max(0, sid), best};
        };
        // R10: one more state is stored inside a long prompt, on the last border of sub-chunks that is SNAP_TAIL tokens or more before its end. A prompt that begins the same and ends differently goes on from there.
        static constexpr int SNAP_TAIL = 256, SNAP_LEAST = 2048, SNAP_OVER = 8192;      // SNAP_OVER: from so many new tokens on it is worth more than the state that this turn began with
        auto plan_snaps = [&](const std::vector<GrpIn>& gs) {
            std::vector<Snap> v; int at = 0; static double t = 0; static int on = 1; if (now_sec() - t > 1.0) { t = now_sec(); on = 1; if (FILE* f = study_open("/dev/shm/nc422_snap", "r")) { if (std::fscanf(f, "%d", &on) != 1) on = 1; std::fclose(f); } }
            for (const GrpIn& G : gs) {
                ActiveSlot& st = slots[G.sid]; const int a = at; at += G.n; if (!on || !st.keep || st.force_chunk != 0 || st.n_prompt - st.reused < (st.reused ? SNAP_OVER : SNAP_LEAST)) continue;
                const int end = std::min(at, a + st.n_prompt - SNAP_TAIL - G.pos0), k = end / MAX_CHUNK - 1; if (k < 0) continue;
                const int pos = G.pos0 + (k + 1) * MAX_CHUNK - a; if ((k + 1) * MAX_CHUNK <= a || pos - st.reused < SNAP_LEAST / 2) continue;
                if (st.snap_cp < 0) {
                    int c = 0; while (c < MAX_PREFIX_CPS && ((cp_busy >> c & 1u) || !d_prefix_conv[c])) c++;
                    if (c == MAX_PREFIX_CPS && cp_room(st.n_prompt, 2)) { c = 0; while (c < MAX_PREFIX_CPS && (cp_busy >> c & 1u)) c++; }
                    if (c == MAX_PREFIX_CPS) continue;
                    cp_busy |= 1u << c; st.snap_cp = c;
                }
                st.snap_pos = 0; st.snap_next = pos; v.push_back(Snap{G.sid, k, st.snap_cp});
            }
            if (!v.empty()) driver_snaps(v);
        };
        auto snaps_done = [&](ActiveSlot& st) { if (st.snap_next) { st.snap_pos = st.snap_next; st.snap_next = 0; if (st.snap_cp >= 0) cp_len[st.snap_cp] = st.snap_pos; } };
        auto drop_snap = [&](ActiveSlot& st) { if (st.snap_cp >= 0) cp_busy &= ~(1u << st.snap_cp); st.snap_cp = -1; st.snap_pos = st.snap_next = 0; };
        auto keep_prompt_state = [&](ActiveSlot& st, int row) {
            if (!st.keep || st.n_prompt < KEEP_LEAST || (st.cp_at >= 0 && st.reused == st.n_prompt)) return;
            if (st.cp_at >= 0) {                                 // the state that this turn began with stays as well if a buffer is free
                int c = st.cp2; if (c < 0) { c = 0; while (c < MAX_PREFIX_CPS && ((cp_busy >> c & 1u) || !d_prefix_conv[c])) c++; if (c == MAX_PREFIX_CPS && both_avail() >= KEEP_MIN + 2 * KEEP_PAGE) { c = 0; while (c < MAX_PREFIX_CPS && (cp_busy >> c & 1u)) c++; } }
                if (c < MAX_PREFIX_CPS) { cp_busy |= 1u << c; st.cp2 = st.cp_at; st.pos2 = cp_len[st.cp_at]; st.cp_at = c; }
            } else if ((st.cp_at = free_cp(st.n_prompt - st.base, false)) < 0) return;
            cp_store(st.slot_id, st.cp_at, st.n_prompt, row);
        };
        auto keep_prompt = [&](ActiveSlot& st, int row) {
            keep_prompt_state(st, row);
            if (st.snap_cp >= 0 && st.snap_pos > 0 && st.cp_at >= 0) { if (st.cp2 >= 0) cp_busy &= ~(1u << st.cp2); st.cp2 = st.snap_cp; st.pos2 = st.snap_pos; st.snap_cp = -1; }
            drop_snap(st);
        };
        // the first st.branch tokens of this prompt are read: they go to a free slot, from which others take a copy
        auto store_branch = [&](ActiveSlot& st, int n) {
            int h = -1, o = -1;
            for (int i = MAX_CONC_SLOTS - 1; i > 0; i--) if (!slots[i].active) { if (kept[i].cp < 0) { if (h < 0) h = i; } else if (o < 0 || keep_worth(kept[i]) < keep_worth(kept[o])) o = i; }
            if (h < 0) h = o;
            if (h < 0) return;
            keep_drop(h); keep_room(2, 1u << h);                 // full pages are shared, only the last one is copied
            if (n >= LONG_CTX) while (both_avail() < page_floor() + 3 * KEEP_PAGE && cool()) {}
            if (both_avail() < page_floor() + 3 * KEEP_PAGE) return;
            if (!driver_ensure_slot(h, st.mtp_active ? st.mtp_depth : 0)) return;
            const int c = free_cp(n, true); if (c < 0) return;
            cp_store(st.slot_id, c, n); driver_keep_copy(st.slot_id, h, n);
            Kept& k = kept[h]; k.tok.assign(st.prompt.begin(), st.prompt.begin() + n); k.cp = c; k.used = now_sec(); k.dr = st.mtp_active; k.dlo = std::max(st.ring_lo, static_cast<int64_t>(n - r09::DR_WMAX)); k.dhi = n; k.shared = true; pf_free(k.fr); k.fr = pf_share(st.fr, static_cast<size_t>(n / KV_PAGE_TOKENS)); k.disk = false;
            std::printf("[KEEP] slot %d holds the first %d tokens of slot %d for others\n", h, n, st.slot_id); std::fflush(stdout);
        };
        auto try_fill_free_slots = [&]() {
            for (int round = 0; round < MAX_CONC_SLOTS; round++) {
                const int cap = current_batch_cap(); int sid = 0; while (sid < cap && slots[sid].active) sid++;
                if (sid >= cap) break;
                PendingJob next_job{-1, "", ""};
                bool has_one = false;
                size_t picked_idx = 0;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    for (size_t idx = 0; idx < job_q.size(); idx++) {
                        const PendingJob& cand = job_q[idx];
                        if (vis_short && now_sec() - vis_short > 5 && !cand.on && cand.vis != 2) continue;      // an image has waited for memory for a while: nobody new until it has some
                        if (!is_multi_eligible(cand)) break;  // Do not starve non-multi jobs (vision / prefix_cache / solo)
                        if (!job_q[idx].tok) job_q[idx].tok = std::make_shared<std::vector<int>>(load_job_tokens(cand.line));
                        if (sid < requested_batch_limit(cand.line)) {
                            if (!cand.on && keep_on() > 1 && extract_int(cand.line, "force_chunk", 0) == 0 && extract_bool(cand.line, "keep", true)) { const int b = best_kept(*cand.tok, cap); int id, at; if (must_wait(*cand.tok, std::max(park_mode > 0 ? best_parked(*cand.tok, id, at) : 0, b < 0 ? 0 : keep_match(b, *cand.tok)))) continue; }
                            next_job = std::move(job_q[idx]);
                            job_q.erase(job_q.begin() + static_cast<std::ptrdiff_t>(idx));
                            queued_jobs.store(static_cast<int>(job_q.size()), std::memory_order_relaxed);
                            picked_idx = idx;
                            has_one = true;
                            break;
                        }
                    }
                }
                if (!has_one) break;
                const auto [to, from] = slot_for(next_job, cap);
                if (!admit_to_slot(slots[to], to, next_job, from)) {
                    std::lock_guard<std::mutex> lk(q_mu);
                    size_t ins = std::min(picked_idx, job_q.size());
                    job_q.insert(job_q.begin() + static_cast<std::ptrdiff_t>(ins), std::move(next_job));
                    queued_jobs.store(static_cast<int>(job_q.size()), std::memory_order_relaxed);
                    break;
                }
            }
        };

        // drafts for the next pass of several requests at once. first: row of the last forward pass with the hidden state of position pos; tok: the tokens after these positions
        struct DrReq { int sid, first, n; int64_t pos; const int* tok; };
        auto draft_stage = [&](const std::vector<DrReq>& rq, int users) {
            if (rq.empty()) return;
            DrCmd c{}; c.n = static_cast<int>(rq.size()); c.room = std::max(0, MAX_MULTI_T - users); c.thr = draft_thr(users);
            for (int i = 0; i < c.n; i++) {
                const ActiveSlot& st = slots[rq[i].sid]; DrSlot& q = c.s[i]; q.sid = rq[i].sid; q.first = rq[i].first; q.n_row = rq[i].n; q.pos = rq[i].pos; std::copy_n(rq[i].tok, rq[i].n, q.tok);
                q.kmax = std::max(0, std::min(st.mtp_depth, st.max_tokens - st.generated - 1)); q.lo = st.dr_lo; q.gen = st.generated; q.seed = st.seed; q.sp = st.sp; q.hit = st.dr_hit; q.miss = st.dr_miss;
            }
            draft_price(users, c.row, c.pass, c.tok); c.cal = cal_weights(std::any_of(c.s, c.s + c.n, [](const DrSlot& s) { return s.sp.temperature > 1e-5f; }), c.w);
            int m[MAX_CONC_SLOTS] = {}, at[MAX_CONC_SLOTS], cn[MAX_CONC_SLOTS] = {}, ncp = 0, left = c.room; static int ct[MAX_CONC_SLOTS][DRAFT_MAX]; copy_cfg();
            for (int i = 0, rest = c.n; i < c.n; i++, rest--) if (const ActiveSlot& st = slots[rq[i].sid]; st.rule && !st.rule->opt.force.empty()) {      // tests: a given text is its own draft
                const auto& f = st.rule->opt.force; const int l = std::max(0, std::min({st.rule->opt.force_draft, left / rest, static_cast<int>(f.size()) - st.generated, st.max_tokens - st.generated - 1})); if (st.mtp_active) { cn[i] = l; std::copy_n(f.begin() + st.generated, l, ct[i]); left -= l; } c.s[i].kmax = 0; c.room = left;
            }
            if (cp_min) {
                for (int i = 0; i < c.n; i++) if (c.s[i].kmax > 0) { ActiveSlot& st = slots[rq[i].sid]; if (st.cp.h.empty()) st.cp.push(st.prompt.data(), st.n_prompt); st.cp.push(rq[i].tok, rq[i].n); m[i] = st.cp.find(at[i]); ncp += copy_len(m[i]) > 0; }
                const int per = ncp ? std::max(0, left - 3 * (users - ncp)) / ncp : 0;      // the others keep three places each
                for (int i = 0; i < c.n; i++) if (const int l = copy_len(m[i])) { ActiveSlot& st = slots[rq[i].sid]; cn[i] = st.cp.copy(at[i], std::max(0, std::min({l, per, st.max_tokens - st.generated - 1})), ct[i]); if (cn[i]) { c.s[i].kmax = 0; left -= cn[i]; } }
                c.room = left;
            }
            Draft o[MAX_CONC_SLOTS][DRAFT_MAX]; int n[MAX_CONC_SLOTS]; driver_dr_stage(c, o, n); for (int i = 0; i < c.n; i++) left -= n[i];
            for (int i = 0; i < c.n; i++) {
                ActiveSlot& st = slots[rq[i].sid]; if (cn[i]) { n[i] = cn[i]; for (int k = 0; k < cn[i]; k++) o[i][k] = Draft{ct[i][k], 0.97f, -1.0f}; }
                else if (m[i] && left > 0) { const int was = n[i]; n[i] = copy_on(st.cp, m[i], at[i], o[i], was, std::min({was + left, DRAFT_MAX, st.max_tokens - st.generated - 1})); left -= n[i] - was; }
                st.n_next = n[i]; std::copy_n(o[i], n[i], st.next); }
        };
        std::vector<DrReq> primes;                                       // prompts that just ended
        // sharing between a long prompt and the others, per second of the long pass: decoding passes (as before: 8 for every 2048 tokens) and passes for short prompts. Study switch /dev/shm/nc422_stops: 0 = off, or: decoding passes
        double pf_t = 0, pf_owed = 0, pf_credit = 2; float pf_rate = 6.3f; const float pf_short = 1.6f;
        auto run_primes = [&] { int u = 0; for (int k = 0; k < MAX_CONC_SLOTS; k++) u += slots[k].active && slots[k].prefill_done; draft_stage(primes, u); primes.clear(); };
        auto rule_token = [&](ActiveSlot& st, const float* x) { st.rule->begin(nullptr, 0); return st.rule->full(0, x, st.use_sampling, st.sp, st.seed, st.back); };      // first token of an answer with a rule
        // R10: a request gives its slot and memory to others and goes on later from exactly the same place. Its pages and state go to the SSDs; without them it is read again (same tokens either way).
        auto evict = [&](ActiveSlot& st) {
            const int sid = st.slot_id; const bool mid = st.prefill_done; const double t = now_sec(); evict_at = t; std::vector<int> f(st.prompt.begin(), st.prompt.begin() + (mid ? st.n_prompt : st.prefill_off)); if (mid) f.insert(f.end(), st.out.begin(), st.out.end() - 1);
            PendingJob j{st.cli, "generate", std::move(st.line)}; j.tok = std::make_shared<std::vector<int>>(mid ? f : st.prompt); if (mid) j.tok->push_back(st.cur_tok); j.rule = st.rule; j.imgs = st.imgs; j.vis = st.imgs.empty() ? 0 : 2;
            auto g = std::make_shared<GoOn>(); g->back = mid ? st.generated : st.back; g->seq = st.seq; g->t_req0 = st.t_req0; g->t_dec0 = st.t_dec0; g->mtp_cycles = st.mtp_cycles; g->mtp_accepted = st.mtp_accepted_drafts; g->mtp_total = st.mtp_total_drafts;
            g->paired = st.paired_steps; g->solo = st.solo_steps; g->inter = st.interleaved_steps; g->seen = st.max_batch_seen; g->hit = st.dr_hit; g->miss = st.dr_miss; j.on = g; const int n = static_cast<int>(f.size()); bool ok = n > 0 && park_on(); if (ok) pf_check();
            if (ok) {
                Parked e; e.owner = st.keep ? 0 : st.seq; e.tok = f; e.pg = pf_share(st.fr, static_cast<size_t>(n / KV_PAGE_TOKENS)); e.pg.resize(static_cast<size_t>(keep_pages(f.size())), -1); e.wait = g; e.used = now_sec(); e.base = std::min(st.base, n);
                const bool dr = st.mtp_active; const int64_t lo = mid ? st.dr_lo : std::max(st.ring_lo, static_cast<int64_t>(n - r09::DR_WMAX)), hi = mid ? st.cur_pos + MTP_DEPTH : n;
                auto state = [&](int what, int idx, int pos, bool head) { const int q = pf_new(); if (q < 0) return false; driver_park(1, what, sid, idx, static_cast<uint32_t>(q)); e.st.push_back(ParkSt{pos, q, head, dr, lo, hi}); return true; };
                ok = state(2, 0, n, false); for (int pg = 0; pg < static_cast<int>(e.pg.size()) && ok; pg++) if (e.pg[pg] < 0) ok = (e.pg[pg] = page_out(sid, pg)) >= 0;
                if (ok && st.cp_at >= 0) state(1, st.cp_at, cp_len[st.cp_at], (cp_head >> st.cp_at & 1u) != 0); if (ok && st.cp2 >= 0) state(1, st.cp2, cp_len[st.cp2], (cp_head >> st.cp2 & 1u) != 0);
                if (ok) park_add(std::move(e)); else { pf_free(e.pg); for (const ParkSt& s : e.st) pf_free(s.frame); }      // park_add: what an earlier give-way of the same request left behind is merged into it
            }
            gave_way[ok ? 0 : 1]++; std::printf("[PARK] slot %d gives way after %d tokens (%d of them written), %s, %.0f ms\n", sid, n, g->back, ok ? "stored" : "will be read again", (now_sec() - t) * 1e3); std::fflush(stdout);
            rule_of[sid] = nullptr; st.rule.reset(); st.imgs.clear(); drop_snap(st); if (st.cp_at >= 0) cp_busy &= ~(1u << st.cp_at); if (st.cp2 >= 0) cp_busy &= ~(1u << st.cp2); st.cp_at = st.cp2 = -1; pf_free(st.fr); st.active = false; st.cli = -1;
            if (sid == 0) { if (kv_cache.num_pages.load() > 2) driver_shrink_cap(2); } else if (slot_pages(sid) > 1) driver_slot_pages(sid, 1);
            std::lock_guard<std::mutex> lk(q_mu); size_t at = 0; while (at < job_q.size() && job_q[at].on && job_q[at].on->seq < g->seq) at++; job_q.insert(job_q.begin() + static_cast<std::ptrdiff_t>(at), std::move(j)); queued_jobs.store(static_cast<int>(job_q.size()), std::memory_order_relaxed);
        };
        // room for the next pass of a request, up to token `upto`. Pages are added as it goes on; when memory is short the kept conversations go first, then the oldest pages of long contexts, then the request that came last. false: not in this pass
        auto grow_to = [&](ActiveSlot& st, int upto) -> bool {
            const int sid = st.slot_id, need = std::min(st.total(), upto);
            if (!st.prefill_done && !st.imgs.empty() && !vis_load(st.prompt, st.prefill_off, std::min(st.n_prompt, upto))) { const std::string m = "{\"error\":\"an image of this request could not be read back from the SSD\"}\n"; try_send_all(st.cli, m.data(), m.size()); st.client_ok = false; finish_slot(st); return false; }
            while (slot_pages(sid) * KV_PAGE_TOKENS < need) {
                if (both_avail() >= page_floor() + KEEP_PAGE && (sid ? driver_slot_pages(sid, slot_pages(sid) + 1) : driver_ensure_cap((slot_pages(0) + 1) * KV_PAGE_TOKENS, false))) { st.stall = 0; continue; }
                if (keep_trim(0) || keep_drop_one(0) || cool(false, true) || give_back(KEEP_PAGE) || cool()) continue;
                int w = -1, n = 0; for (int k = 0; k < MAX_CONC_SLOTS; k++) if (slots[k].active && !(pf_mask >> k & 1u)) { n++; if (w < 0 || slots[k].seq > slots[w].seq) w = k; }
                if (n >= 2) { evict(slots[w]); if (w == sid) return false; continue; }
                if (!pf_mask) {
                    if (!st.stall) st.stall = now_sec();
                    if (now_sec() - st.stall > 60.0) {
                        std::printf("[PARK] slot %d: no memory for more than %d tokens, the answer ends here\n", sid, slot_pages(sid) * KV_PAGE_TOKENS); std::fflush(stdout);
                        if (st.prefill_done) { st.max_tokens = st.generated; st.no_mem = true; gave_way[2]++; } else { const std::string m = "{\"error\":\"not enough memory for this prompt\"}\n"; try_send_all(st.cli, m.data(), m.size()); st.client_ok = false; }
                        finish_slot(st);
                    } else ::usleep(20000);
                }
                return false;
            }
            return true;
        };
        auto grow = [&](ActiveSlot& st) { return grow_to(st, st.cur_pos + DRAFT_MAX + 2); };
        struct PreFwd { int chunk = 0; const __nv_bfloat16* xf = nullptr; Top5Pack t5{}; int first = 0; };       // forward pass already done together with other requests
        auto want_experts = [&] { exp_runner.xp_on = std::any_of(slots, slots + MAX_CONC_SLOTS, [](const ActiveSlot& q) { return q.active && q.rule && q.rule->opt.experts; }); };
        auto run_prefill_chunk = [&](ActiveSlot& st, const PreFwd* pre = nullptr) {
            if (!client_socket_alive(st.cli)) { st.client_ok = false; finish_slot(st); return; }
            int off = st.prefill_off;
            int n_act_now = 0;
            for (int k = 0; k < MAX_CONC_SLOTS; k++) if (slots[k].active) n_act_now++;
            const bool non_exclusive = (n_act_now > 1) || (queued_jobs.load(std::memory_order_relaxed) > 0);
            // R09: with stops inside the pass others need not wait for its end, so it can be as long as the buffers allow (short pieces read all experts for few tokens)
            const bool stops = !pre && pf_rate > 0 && st.force_chunk == 0 && st.batch_cap > 1 && macro_cap() >= PF_LONG;
            int csz = stops ? PF_LONG : pick_chunk(st.force_chunk, non_exclusive);
            int chunk = pre ? pre->chunk : std::min(csz, st.to_go());
            if (!pre && !grow_to(st, off + chunk)) return;
            if (!pre) st.piece_end = off + st.to_go();
            bool is_last = (off + chunk == st.n_prompt);
            if (!pre && chunk > MAX_CHUNK) plan_snaps({GrpIn{st.slot_id, chunk, off, 0}});
            if (stops) { pf_mask = 1u << st.slot_id; pf_t = now_sec(); }
            if (!pre) want_experts();
            if (pre) t5s.assign(1, pre->t5);
            else if (chunk > MAX_CHUNK)
                driver_forward_macro(st.slot_id, st.prompt.data() + off, chunk, off,
                                     is_last ? 1 : 0, st.pflags() | states_flag(off + chunk, st.piece_end) | (stops ? PF_STOPS : 0u), st.inv_temp, st.rep_pen, st.pres_pen, st.freq_pen, t5s, s1s, s2s);
            else driver_forward_tokens_slot(st.slot_id, st.prompt.data() + off, chunk, off,
                                       is_last ? 1 : 0, st.pflags(), st.inv_temp, st.rep_pen, st.pres_pen, st.freq_pen,
                                       t5s, s1s, s2s);
            if (stops) pf_mask = 0;
            if (!pre && chunk > MAX_CHUNK) { if (pf_dropped) { pf_dropped = false; std::printf("[DROP] slot %d: nobody waits for this prompt any more, the pass was given up\n", st.slot_id); std::fflush(stdout); st.client_ok = false; finish_slot(st); return; } snaps_done(st); }
            if (!pre && is_last) st.xp0 = xp_info(st.rule.get(), chunk > MAX_CHUNK ? 2 : 3, chunk - 1);
            const int xf_row = pre ? static_cast<int>((pre->xf - d_x_final) / D_MODEL) : 0;
            if (st.mtp_active) { dr_prompt_chunk(st.slot_id, st.prompt, off, chunk, xf_row, st.piece_end); const int a = std::max(off, st.piece_end - r09::DR_WMAX); if (a > off) st.ring_lo = std::min(a, off + chunk); }
            st.prefill_off += chunk; if (!is_last && st.prefill_off == st.piece_end) store_branch(st, st.piece_end);
            if (!is_last && st.back) return;
            if (!is_last) {
                std::ostringstream pg;
                pg << "{\"event\":\"prefill_progress\",\"done\":" << st.prefill_off << ",\"total\":" << st.n_prompt << "}\n";
                std::string pg_s = pg.str();
                if (!try_send_all(st.cli, pg_s.data(), pg_s.size())) { st.client_ok = false; finish_slot(st); }
                return;
            }
            st.prefill_done = true; if (park_on()) st.imgs.clear();      // without the SSD a request that gives way is read again, with its images
            st.cur_pos = st.n_prompt; if (st.back) drop_snap(st); else keep_prompt(st, xf_row + chunk - 1);
            if (pre) st.cur_tok = pre->first;
            else if (st.rule) st.cur_tok = rule_token(st, h_full_logits.data());
            else if (!st.use_sampling) st.cur_tok = t5s[0].ids[0];
            else st.cur_tok = sample_at(build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, st.sp), st.seed, st.back);
            if (st.rule) { if (st.cur_tok >= 0) st.rule->commit(&st.cur_tok, 1); if (st.cur_tok < 0 || st.rule->failed) { st.rule_bad = true; finish_slot(st); return; } }
            if (st.has_pen) driver_inc_pen_gen_slot(st.slot_id, st.cur_tok);
            double ttft_ms = (now_sec() - st.t_req0) * 1000.0;
            if (!st.back) {
                std::ostringstream os;
                os << "{\"event\":\"prefill_done\",\"prompt_tokens\":" << st.n_prompt
                   << ",\"prefix_reused\":" << st.reused << ",\"ttft_ms\":" << ttft_ms
                   << ",\"top1_id\":" << t5s[0].ids[0] << ",\"top1_logit\":" << t5s[0].vals[0]
                   << ",\"mtp\":" << (st.mtp_active ? "true" : "false")
                   << (st.want_mtp && st.has_pen ? ",\"mtp_disabled_reason\":\"penalties_active\"" : "")
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":true,\"slot_id\":" << st.slot_id << "}\n";
                std::string msg = os.str();
                st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
            }
            if (st.client_ok) {
                std::ostringstream os;
                os << "{\"event\":\"token\",\"idx\":" << st.back << ",\"id\":" << st.cur_tok << ",\"ms\":" << ttft_ms << lp_info(st.rule.get()) << st.xp0 << "}\n";
                std::string msg = os.str();
                st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
            }
            st.generated = st.back + 1; st.out.assign(1, st.cur_tok);
            if (!st.back) st.t_dec0 = now_sec();
            if (st.ends(st.cur_tok)) st.hit_eos = true;
            if (!st.client_ok || st.hit_eos || st.generated >= st.max_tokens) { finish_slot(st); return; }

            if (st.mtp_active) { primes.push_back(DrReq{st.slot_id, xf_row + chunk - 1, 1, st.n_prompt - 1, &st.cur_tok}); if (!pre) run_primes(); }
        };

        // One pass over the prompts (or the next piece of them) of several requests; a request's result does not depend on who shares the pass.
        auto run_prefill_group = [&](const std::vector<int>& sids, int cap = MAX_CHUNK) {      // cap > MAX_CHUNK: a long pass with stops
            FwdGroupsHdr h{}; std::vector<int> toks, used;
            for (int s = 0; s < MAX_CONC_SLOTS; s++) h.rep_s[s] = 1.0f;
            for (int sid : sids) if (ActiveSlot& st = slots[sid]; st.active) grow_to(st, st.prefill_off + std::min(cap, st.to_go()));      // may make others give way
            for (int sid : sids) {
                ActiveSlot& st = slots[sid]; if (!st.active) continue;
                if (!client_socket_alive(st.cli)) { st.client_ok = false; finish_slot(st); continue; }
                const int n = std::min(cap - h.T, st.to_go()); if (slot_pages(sid) * KV_PAGE_TOKENS < st.prefill_off + n) continue;
                if (n <= 0) continue;
                st.piece_end = st.prefill_off + st.to_go();
                auto& G = h.g[h.n_g++]; G.sid = sid; G.n = n; G.pos0 = st.prefill_off; G.last = st.prefill_off + n == st.n_prompt ? 1 : 0;
                h.flags_s[sid] = st.pflags(); h.rep_s[sid] = st.rep_pen; h.pres_s[sid] = st.pres_pen; h.freq_s[sid] = st.freq_pen;
                toks.insert(toks.end(), st.prompt.begin() + st.prefill_off, st.prompt.begin() + st.prefill_off + n); h.T += n; used.push_back(sid);
            }
            if (!h.n_g) return;
            want_experts(); std::vector<Top5Pack> gt5;
            if (h.T > MAX_CHUNK) {
                std::vector<GrpIn> gs; for (int i = 0; i < h.n_g; i++) gs.push_back(GrpIn{h.g[i].sid, h.g[i].n, h.g[i].pos0, 0}); plan_snaps(gs);
                for (int sid : used) pf_mask |= 1u << sid; pf_t = now_sec(); driver_forward_mgroups(toks.data(), h, PF_STOPS, gt5); pf_mask = 0;
                if (pf_dropped) { pf_dropped = false; std::printf("[DROP] nobody waits for these %d prompts any more, the pass was given up\n", h.n_g); std::fflush(stdout); for (int sid : used) { slots[sid].client_ok = false; finish_slot(slots[sid]); } return; }
                for (int sid : used) snaps_done(slots[sid]);
            } else driver_forward_groups(toks.data(), h, gt5);
            std::vector<PreFwd> pre(h.n_g); int at = 0, j = 0;                    // first tokens before anything reuses the logits buffer
            for (int i = 0; i < h.n_g; i++) {
                ActiveSlot& st = slots[used[i]];
                pre[i].chunk = h.g[i].n; pre[i].xf = d_x_final + static_cast<size_t>(at) * D_MODEL; at += h.g[i].n;
                if (!h.g[i].last) continue;
                st.xp0 = xp_info(st.rule.get(), h.T > MAX_CHUNK ? 2 : 3, at - 1);
                if (static_cast<size_t>(j) < gt5.size()) pre[i].t5 = gt5[j];
                pre[i].first = st.rule ? rule_token(st, h_full_logits.data() + static_cast<size_t>(j) * VOCAB_SIZE) : !st.use_sampling ? pre[i].t5.ids[0] : sample_at(build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(j) * VOCAB_SIZE, VOCAB_SIZE, st.sp), st.seed, st.back);
                j++;
            }
            for (int i = 0; i < h.n_g; i++) run_prefill_chunk(slots[used[i]], &pre[i]);
            run_primes();
        };

        auto run_repeats = [&] {
            for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                ActiveSlot& st = slots[sid]; if (!st.active || st.prefill_done || st.reused != st.n_prompt) continue;
                if (st.cp_at < 0) { std::fprintf(stderr, "FATAL: repeated prompt without its state\n"); std::exit(57); }
                st.piece_end = st.n_prompt;
                FwdGroupsHdr h{}; for (int i = 0; i < MAX_CONC_SLOTS; i++) h.rep_s[i] = 1.0f;
                h.T = h.n_g = 1; h.g[0].sid = sid; h.g[0].n = 1; h.g[0].pos0 = st.n_prompt - 1; h.g[0].last = 1; h.flags_s[sid] = st.pflags(); h.rep_s[sid] = st.rep_pen; h.pres_s[sid] = st.pres_pen; h.freq_s[sid] = st.freq_pen;
                std::vector<Top5Pack> t; driver_keep_head(h, st.cp_at, t); PreFwd pre; pre.xf = d_x_final + D_MODEL; pre.t5 = t[0];
                pre.first = st.rule ? rule_token(st, h_full_logits.data()) : !st.use_sampling ? t[0].ids[0] : sample_at(build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, st.sp), st.seed, st.back);
                run_prefill_chunk(st, &pre); run_primes();
            }
        };

        auto run_batched_decode_step = [&](const std::vector<int>& all_sids, bool keep_pf_scratch = false) {
            std::vector<int> dec_sids = all_sids; auto fits = [&](int k) { return slots[k].active && slots[k].prefill_done && slot_pages(k) * KV_PAGE_TOKENS >= std::min(slots[k].total(), slots[k].cur_pos + DRAFT_MAX + 2); };
            if (!std::all_of(dec_sids.begin(), dec_sids.end(), fits)) {
                std::stable_sort(dec_sids.begin(), dec_sids.end(), [&](int a, int b) { return slots[a].seq < slots[b].seq; }); for (int k : dec_sids) if (slots[k].active && slots[k].prefill_done) grow(slots[k]);
                dec_sids.clear(); for (int k : all_sids) if (fits(k)) dec_sids.push_back(k);
            }
            const int B = static_cast<int>(dec_sids.size());
            if (B == 0) return;

            dp(11);
            // Prepare per-slot draft arrays & check MTP boundary guards
            int k_draft[MAX_CONC_SLOTS]{};
            Draft drafts[MAX_CONC_SLOTS][DRAFT_MAX]{}; int planned = B;
            uint32_t flags_s[MAX_CONC_SLOTS]{};
            float rep_s[MAX_CONC_SLOTS], pres_s[MAX_CONC_SLOTS]{}, freq_s[MAX_CONC_SLOTS]{};
            std::fill_n(rep_s, MAX_CONC_SLOTS, 1.0f);

            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                flags_s[sid] = st.dflags() | (keep_pf_scratch ? 1024u : 0u);
                if (keep_pf_scratch) st.interleaved_steps++;
                rep_s[sid] = st.rep_pen; pres_s[sid] = st.pres_pen; freq_s[sid] = st.freq_pen;
                if (st.mtp_active) for (int k = 0; k < std::min(st.n_next, st.max_tokens - st.generated - 1) && planned < MAX_MULTI_T; k++) { drafts[sid][k] = st.next[k]; k_draft[sid]++; planned++; }
                st.n_next = 0; rule_of[sid] = st.rule.get();
                if (st.rule) { int d[DRAFT_MAX]; for (int k = 0; k < k_draft[sid]; k++) d[k] = drafts[sid][k].tok; const int use = st.rule->begin(d, k_draft[sid]); planned -= k_draft[sid] - use; k_draft[sid] = use; }      // drafts the rule forbids are not checked; the masks are made while the GPUs run
            }

            // Build unified FwdMultiHdr for ONE SINGLE 92-layer forward/verify pass (T <= 16)!
            FwdMultiHdr fh{};
            int v_toks[MAX_MULTI_T]{};
            int base_t[MAX_CONC_SLOTS]{};
            for (int s = 0; s < MAX_CONC_SLOTS; s++) {
                fh.flags_s[s] = flags_s[s];
                fh.rep_s[s] = rep_s[s]; fh.pres_s[s] = pres_s[s]; fh.freq_s[s] = freq_s[s];
            }
            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                fh.quick = pick_mode(); fh.seed_s[sid] = st.seed; fh.idx_s[sid] = st.generated; fh.sp_s[sid] = st.sp;
                base_t[sid] = fh.T;
                int kd = k_draft[sid];
                v_toks[fh.T] = st.cur_tok; rule_next[fh.T] = kd > 0 ? drafts[sid][0].tok : -1;
                fh.slot_of[fh.T] = static_cast<uint8_t>(sid);
                fh.pos_of[fh.T] = st.cur_pos;
                fh.snap_of[fh.T] = (kd > 0) ? 0 : -1;
                fh.T++;
                for (int k = 1; k <= kd; k++) {
                    v_toks[fh.T] = drafts[sid][k - 1].tok; rule_next[fh.T] = k < kd ? drafts[sid][k].tok : -1;
                    fh.slot_of[fh.T] = static_cast<uint8_t>(sid);
                    fh.pos_of[fh.T] = st.cur_pos + k;
                    fh.snap_of[fh.T] = (k < kd) ? static_cast<int8_t>(k) : -1;
                    fh.T++;
                }
            }
            SamplerParams r_sp[MAX_MULTI_T]; uint64_t r_seed[MAX_MULTI_T]; int64_t r_ix[MAX_MULTI_T]; bool r_smp[MAX_MULTI_T]; int r_tok[MAX_MULTI_T];
            for (int sid : dec_sids) for (int k = 0; k <= k_draft[sid]; k++) { const int r = base_t[sid] + k; const ActiveSlot& st = slots[sid]; r_sp[r] = st.sp; r_seed[r] = st.seed; r_ix[r] = st.generated + k; r_smp[r] = st.use_sampling; }

            double ts0 = now_sec(); dp(10); dp_step(); want_experts();
            driver_forward_multi(v_toks, fh, t5s); dp(-1);
            choose_rows(fh.T, t5s, r_sp, r_seed, r_ix, r_smp, r_tok);
            double step_ms = (now_sec() - ts0) * 1000.0; dp(7);
            // Independent per-slot verify, GDP rollback, penalty update, token streaming!
            int emit_toks[MAX_CONC_SLOTS][DRAFT_MAX + 1]{};
            int n_emit_s[MAX_CONC_SLOTS]{}; int64_t pos_was[MAX_CONC_SLOTS]{};
            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                int bt = base_t[sid];
                int kd = k_draft[sid];
                if (B > st.max_batch_seen) st.max_batch_seen = B;
                if (B >= 2) st.paired_steps++; else st.solo_steps++;

                if (kd == 0 && !st.mtp_active) {
                    const int nt = r_tok[bt];
                    if (st.rule) { if (nt >= 0) st.rule->commit(&nt, 1); if (nt < 0 || st.rule->failed) { st.rule_bad = true; finish_slot(st); continue; } }
                    if (st.has_pen) driver_inc_pen_gen_slot(sid, nt);
                    st.cur_tok = nt; st.out.push_back(nt);
                    st.cur_pos++;
                    std::ostringstream os;
                    os << "{\"event\":\"token\",\"idx\":" << st.generated << ",\"id\":" << nt
                       << ",\"ms\":" << step_ms << ",\"batch\":" << B << lp_info(st.rule.get()) << xp_info(st.rule.get(), 1, bt) << "}\n";
                    std::string msg = os.str();
                    st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
                    st.generated++;
                    if (st.ends(nt)) st.hit_eos = true;
                    if (!st.client_ok || st.hit_eos || st.generated >= st.max_tokens) finish_slot(st);
                } else {
                    int accepted = 0; while (accepted < kd && r_tok[bt + accepted] == drafts[sid][accepted].tok) accepted++;
                    const int bonus = r_tok[bt + accepted]; if (kd && drafts[sid][kd - 1].q < 0) count_copy(kd, accepted);
                    if (!(kd && drafts[sid][0].q < 0)) { const int km = std::min(kd, MTP_DEPTH), ac = std::min(accepted, MTP_DEPTH); count_drafts(drafts[sid], km, ac); dump_drafts(B, st.use_sampling, st.dr_hit, st.dr_miss, drafts[sid], km, ac);
                    for (int k = 0; k < std::min(km, ac + 1); k++) st.dr_hit += 0.15f * ((k < ac) - st.dr_hit); st.dr_miss = ac < km; }
                    st.mtp_cycles++;
                    st.mtp_accepted_drafts += accepted;
                    st.mtp_total_drafts += kd;
                    int ne = 0;
                    for (int k = 0; k < accepted; k++) emit_toks[sid][ne++] = drafts[sid][k].tok;
                    emit_toks[sid][ne++] = bonus;
                    n_emit_s[sid] = ne;

                    dp(9); if (accepted < kd) driver_restore_gdp_slot(sid, accepted); dp(8); pos_was[sid] = st.cur_pos;
                    st.cur_pos += ne; st.out.insert(st.out.end(), emit_toks[sid], emit_toks[sid] + ne);
                    st.cur_tok = bonus;

                    for (int e = 0; e < ne && st.generated < st.max_tokens && st.client_ok; e++) {
                        int tid = emit_toks[sid][e];
                        if (st.rule) { if (tid >= 0) st.rule->commit(&tid, 1); if (tid < 0 || st.rule->failed) { st.rule_bad = true; break; } }
                        if (st.has_pen) driver_inc_pen_gen_slot(sid, tid);
                        std::ostringstream os;
                        os << "{\"event\":\"token\",\"idx\":" << st.generated << ",\"id\":" << tid
                           << ",\"ms\":" << (step_ms / ne) << ",\"batch\":" << B << ",\"mtp_acc\":" << accepted << lp_info(st.rule.get()) << xp_info(st.rule.get(), 1, bt + e) << "}\n";
                        std::string msg = os.str();
                        st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
                        st.generated++;
                        if (st.ends(tid)) { st.hit_eos = true; break; }
                    }
                    if (!st.client_ok || st.hit_eos || st.rule_bad || st.generated >= st.max_tokens) {
                        n_emit_s[sid] = 0;
                        finish_slot(st);
                    }
                }
            }

            dp(9);
            std::vector<DrReq> rq; int users = 0;
            for (int k = 0; k < MAX_CONC_SLOTS; k++) users += slots[k].active && slots[k].prefill_done;
            for (int sid : dec_sids) if (slots[sid].active && slots[sid].mtp_active && n_emit_s[sid] > 0) rq.push_back(DrReq{sid, base_t[sid], n_emit_s[sid], pos_was[sid], emit_toks[sid]});
            draft_stage(rq, users);
            dp(10);
        };

        // Admit initial job into Slot 0
        if (!first_job.tok) first_job.tok = std::make_shared<std::vector<int>>(load_job_tokens(first_job.line));
        if (const auto [s0, from0] = slot_for(first_job, MAX_CONC_SLOTS); !admit_to_slot(slots[s0], s0, first_job, from0)) {
            std::string err = "{\"error\":\"insufficient RAM for multi slot 0\"}\n";
            try_send_all(first_job.cli, err.data(), err.size());
            ::close(first_job.cli); if (first_job.on) { const int q = first_job.on->seq; first_job.on.reset(); park_forget(q); }
            update_snap_phase("idle", 0, 0, 0);
            worker_busy.store(false, std::memory_order_release);
            return;
        }

        int prefill_rr = 0;
        int long_pf_deferred = 0;
        struct Between { std::function<int()>& f; ~Between() { f = nullptr; } } between_guard{pf_between};
        pf_between = [&]() -> int {
            const double d = now_sec() - pf_t; pf_owed += d * pf_rate; pf_credit = std::min(2.0, pf_credit + d * pf_short);
            for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) if (!(pf_mask >> sid & 1u) && slots[sid].active && !client_socket_alive(slots[sid].cli)) { slots[sid].client_ok = false; finish_slot(slots[sid]); }
            if (queued_jobs.load(std::memory_order_relaxed) > 0 || !vis_waits.empty() || !vis_holds.empty()) { vis_take(q_mu, job_q); if (!vis_tasks.empty()) { vis_tick(0.1, false); vis_take(q_mu, job_q); } try_fill_free_slots(); run_repeats(); }
            std::vector<int> grp; for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) if (!(pf_mask >> sid & 1u) && slots[sid].active && !slots[sid].prefill_done && slots[sid].force_chunk == 0 && !slots[sid].is_long()) grp.push_back(sid);
            if (!grp.empty() && pf_credit >= 1) {
                std::stable_sort(grp.begin(), grp.end(), [&](int a, int b) { return slots[a].n_prompt - slots[a].prefill_off < slots[b].n_prompt - slots[b].prefill_off; });
                int sum = 0; size_t q = 0; while (q < grp.size() && sum + slots[grp[q]].n_prompt - slots[grp[q]].prefill_off <= 2 * MAX_CHUNK) { sum += slots[grp[q]].n_prompt - slots[grp[q]].prefill_off; q++; }
                grp.resize(q); if (q) { pf_credit -= 1; run_prefill_group(grp); }      // what is longer waits for the next long pass: there its share of reading all experts is smaller
            }
            int k = std::min(4, static_cast<int>(pf_owed)); pf_owed -= k;
            for (; k > 0; k--) {
                std::vector<int> dec; for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) if (slots[sid].active && slots[sid].prefill_done) dec.push_back(sid);
                if (dec.empty()) { pf_owed = 0; break; }
                run_batched_decode_step(dec, true);
            }
            bool gone = pf_mask != 0; for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) if (pf_mask >> sid & 1u) gone &= !client_socket_alive(slots[sid].cli);
            if (gone) return static_cast<int>(PF_DROP);
            pf_t = now_sec(); int others = 0; for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) others += !(pf_mask >> sid & 1u) && slots[sid].active && (slots[sid].prefill_done || !slots[sid].is_long());
            return others || queued_jobs.load(std::memory_order_relaxed) > 0 || !vis_tasks.empty() ? 0 : 2;      // a stop costs some 4 ms: the long pass loses its overlap from layer to layer
        };
        while (true) {
            { static double at = 0; if (now_sec() - at > 1.0) { at = now_sec(); pf_rate = 6.3f; if (FILE* f = study_open("/dev/shm/nc422_stops", "r")) { if (std::fscanf(f, "%f", &pf_rate) != 1) pf_rate = 6.3f; std::fclose(f); } } }
            watch.beat(); vis_take(q_mu, job_q); if (!vis_tasks.empty()) { vis_tick(0.08, false); vis_take(q_mu, job_q); }
            park_tick();
            try_fill_free_slots();
            for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                if (slots[sid].active && !client_socket_alive(slots[sid].cli)) {
                    slots[sid].client_ok = false;
                    finish_slot(slots[sid]);
                }
            }
            try_fill_free_slots(); run_repeats();

            std::vector<int> pf_sids, dec_sids;
            int tot_gen = 0;
            for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                if (!slots[sid].active) continue;
                tot_gen += slots[sid].generated;
                if (!slots[sid].prefill_done) pf_sids.push_back(sid);
                else dec_sids.push_back(sid);
            }
            int n_act = static_cast<int>(pf_sids.size() + dec_sids.size());
            active_2way_slots.store(n_act, std::memory_order_relaxed);
            if (n_act == 0) break;

            if (!pf_sids.empty()) {
                int pick = -1;
                if (interleave_long && pf_sids.size() >= 2) {
                    int best_short = -1, best_short_rem = INT32_MAX;
                    int long_sid = -1;
                    for (int sid : pf_sids) {
                        int rem = slots[sid].n_prompt - slots[sid].prefill_off;
                        if (slots[sid].is_long()) {
                            long_sid = sid;
                        } else if (rem < best_short_rem) {
                            best_short_rem = rem;
                            best_short = sid;
                        }
                    }
                    if (best_short >= 0 && long_sid >= 0) {
                        if (long_pf_deferred < 2) {
                            pick = best_short;
                            long_pf_deferred++;
                        } else {
                            pick = long_sid;
                            long_pf_deferred = 0;
                        }
                    }
                }
                if (pick < 0) {
                    pick = pf_sids[prefill_rr % pf_sids.size()];
                    prefill_rr++;
                    if (slots[pick].is_long()) long_pf_deferred = 0;
                }
                update_snap_phase(n_act >= 2 ? "prefill_multi" : "prefill", slots[pick].prefill_off, slots[pick].n_prompt, tot_gen);
                auto groupable = [&](int sid) { return slots[sid].force_chunk == 0 && !slots[sid].is_long(); };
                std::vector<int> grp;
                if (pf_sids.size() >= 2 && groupable(pick)) {
                    for (int sid : pf_sids) if (sid != pick && groupable(sid)) grp.push_back(sid);
                    std::stable_sort(grp.begin(), grp.end(), [&](int a, int b) { return slots[a].n_prompt - slots[a].prefill_off < slots[b].n_prompt - slots[b].prefill_off; });
                    grp.insert(grp.begin(), pick);
                }
                // R09: several prompts of some thousand tokens share one long pass (all experts are read once per pass); what is short enough goes ahead in a pass of its own
                int cap = MAX_CHUNK;
                if (grp.size() >= 2 && pf_rate > 0 && macro_cap() >= PF_LONG && slots[pick].batch_cap > 1) {
                    auto left = [&](int sid) { return slots[sid].n_prompt - slots[sid].prefill_off; }; std::stable_sort(grp.begin(), grp.end(), [&](int a, int b) { return left(a) < left(b); });
                    int sum = 0; size_t q = 0; while (q < grp.size() && sum + left(grp[q]) <= MAX_CHUNK) sum += left(grp[q++]);
                    if (q) grp.resize(q); else cap = PF_LONG;
                }
                if (!grp.empty()) run_prefill_group(grp, cap); else run_prefill_chunk(slots[pick]);

                // Re-check if any prefill remains and run bounded interleaved decode burst ONLY when a >8K long prompt is prefilling!
                bool any_pf_left = false;
                bool any_long_pf_left = false;
                for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                    if (slots[sid].active && !slots[sid].prefill_done) {
                        any_pf_left = true;
                        if (slots[sid].is_long()) any_long_pf_left = true;
                    }
                }
                int max_dec_burst = interleave_long && any_long_pf_left && !(cap > MAX_CHUNK || (pf_rate > 0 && slots[pick].is_long())) ? interleave_decode_steps : 1;      // with stops they had their steps inside the pass
                for (int ds = 0; ds < max_dec_burst; ds++) {
                    std::vector<int> alive_dec;
                    for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                        if (slots[sid].active && slots[sid].prefill_done) {
                            if (!client_socket_alive(slots[sid].cli)) {
                                slots[sid].client_ok = false;
                                finish_slot(slots[sid]);
                            } else {
                                alive_dec.push_back(sid);
                            }
                        }
                    }
                    if (alive_dec.empty()) break;
                    update_snap_phase("decode_interleaved",
                                      (slots[0].active && !slots[0].prefill_done) ? slots[0].prefill_off : 0,
                                      (slots[0].active && !slots[0].prefill_done) ? slots[0].n_prompt : 0,
                                      tot_gen);
                    run_batched_decode_step(alive_dec, any_pf_left);
                }
            } else {
                update_snap_phase(n_act >= 2 ? "decode_multi" : "decode", 0, 0, tot_gen);
                run_batched_decode_step(dec_sids, false);
            }
        }
        if (kept[0].cp < 0 && kv_cache.num_pages.load() > 2) driver_shrink_cap(2);

        active_2way_slots.store(0, std::memory_order_relaxed);
        update_snap_phase("idle", 0, 0, 0);
        worker_busy.store(false, std::memory_order_release);
    }

    // ---------- Node 1 Non-Blocking Control Server (Status <2 ms even during 256K prefill!) ----------
    void run_server() {
        // Prime initial peer stats snapshot before serving
        {
            NodeStats s2 = query_peer_stats();
            std::lock_guard<std::mutex> lk(snap_mu);
            snap.last_s2 = s2;
            snap.has_s2 = true;
            snap.last_peer_stats_ms = now_epoch_ms();
            snap.last_heartbeat_ms = snap.last_peer_stats_ms;
        }

        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(API_PORT);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind API"); std::exit(60); }
        ::listen(srv, 32);
        std::printf("[Node 1] READY! R05 TP=2 + RoCEv2 + Elastic-LRU + Ultra-Long-DSA + MTP-3(Guarded) + Full262K-Sample + Multi-Vision + Multi-slot(%s) on 127.0.0.1:%d\n",
                    enable_2way_default ? "ON" : "OPT-IN", API_PORT);
        std::fflush(stdout);

        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<PendingJob> job_q;

        { std::lock_guard<std::mutex> wlk(work_mu); park_on(); mem_idle(true); }
        std::thread worker([&]() {
            while (true) {
                watch.beat();
                {                                                // R10: images are encoded at full speed while nobody else is at work
                    std::lock_guard<std::mutex> wlk(work_mu); vis_take(q_mu, job_q); bool go = !vis_tasks.empty(); if (go) { std::lock_guard<std::mutex> lk(q_mu); go = job_q.empty(); }
                    if (go) { worker_busy.store(true, std::memory_order_release); update_snap_phase("vision", 0, 0, 0); vis_tick(0.1, true); vis_take(q_mu, job_q); idle_n = 0; if (vis_tasks.empty()) { update_snap_phase("idle", 0, 0, 0); worker_busy.store(false, std::memory_order_release); } if (!running.load()) break; continue; }
                }
                if (park_mode > 0) { bool go; { std::lock_guard<std::mutex> lk(q_mu); go = job_q.empty(); } if (go) { std::lock_guard<std::mutex> wlk(work_mu); go = park_tick(); } if (go && running.load()) continue; }      // R10: kept conversations go to the SSDs
                PendingJob job{-1, "", ""};
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    watch.rest();
                    while (!q_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return !job_q.empty() || !running.load(); })) {      // idle: kept conversations give way when other programs need the memory
                        lk.unlock(); { std::lock_guard<std::mutex> wlk(work_mu); watch.beat(); vis_take(q_mu, job_q); mem_idle(); keep_room(0, 0, 2600ull << 20); watch.rest(); } lk.lock();
                    }
                    watch.beat();
                    if (job_q.empty() && !running.load()) break;
                    if (job_q.front().vis == 1) continue;        // its images first
                    job = std::move(job_q.front()); idle_n = 0;
                    job_q.pop_front();
                    queued_jobs.store(static_cast<int>(job_q.size()), std::memory_order_relaxed);
                }
                if (is_multi_eligible(job)) {
                    handle_multi_session(std::move(job), q_mu, job_q);
                } else if (job.vis) vis_refuse(job, "requests with images need the shared path (keep on, no dumps)");
                else {
                    handle_work_job(job.cli, job.op, job.line, srv, job.rule);
                }
                if (!running.load()) break;
            }
        });

        while (running.load()) {
            int cli = ::accept(srv, nullptr, nullptr);
            if (cli < 0) {
                if (!running.load()) break;
                continue;
            }
            // Read request JSON line with a short receive timeout so stalled clients can't block /health!
            timeval tv{10, 0};
            setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            std::string line;
            char buf[65536];
            while (true) {
                ssize_t r = ::recv(cli, buf, sizeof(buf), 0);
                if (r <= 0) break;
                const char* nl = static_cast<const char*>(std::memchr(buf, '\n', static_cast<size_t>(r)));
                if (nl) { line.append(buf, static_cast<size_t>(nl - buf)); break; }
                line.append(buf, static_cast<size_t>(r));
                if (line.size() > (64ull << 20)) break;
            }
            if (line.empty()) { ::close(cli); continue; }
            std::string op = extract_str(line, "op");
            if (op == "status") {
                write_status_response(cli);
                ::close(cli);
                continue;
            }
            // anything else would wait in the queue as work that runs alone, and nobody new would be let in before it had its turn
            if (static const std::set<std::string> known{"generate", "images", "clear_cache", "free_extra_slots", "encode_vision", "shutdown"}; !known.count(op)) { const char m[] = "{\"error\":\"unknown request\"}\n"; try_send_all(cli, m, sizeof m - 1); ::close(cli); continue; }
            std::shared_ptr<RuleSlot> rule;
            if (std::string why; op == "generate" && !load_rule(line, rule, why)) { const std::string e = "{\"error\":\"grammar: " + why + "\"}\n"; try_send_all(cli, e.data(), e.size()); ::close(cli); continue; }
            // Clear recv timeout before handing socket to worker thread
            timeval tv0{0, 0};
            setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));
            const bool vis = (op == "generate" || op == "images") && line.find("\"image_ids\"") != std::string::npos; PendingJob j{cli, std::move(op), std::move(line)}; j.vis = vis; j.rule = std::move(rule);
            if (vis && !vis_prepare(j)) continue;                // R10: answered already
            {
                std::lock_guard<std::mutex> lk(q_mu); job_q.push_back(std::move(j));
                queued_jobs.store(static_cast<int>(job_q.size()), std::memory_order_relaxed);
            }
            q_cv.notify_one();
        }

        q_cv.notify_all();
        worker.join();
        ::close(srv);
    }

    void cleanup() {
        if (rdma_zc_ok) {
            cudaHostUnregister(rdma.tx_base);
            cudaHostUnregister(rdma.rx_base);
            rdma_zc_ok = false;
        }
        if (h_ids_pin) cudaFreeHost(h_ids_pin);
        if (h_weights_pin) cudaFreeHost(h_weights_pin);
        if (d_prompt_bits) cudaFree(d_prompt_bits);
        if (samp_scratch.hist) cudaFree(samp_scratch.hist);
        if (samp_scratch.blk_max) cudaFree(samp_scratch.blk_max);
        if (samp_scratch.g_max_lse) cudaFree(samp_scratch.g_max_lse);
        if (samp_scratch.meta) cudaFree(samp_scratch.meta);
        if (samp_scratch.cand_ids) cudaFree(samp_scratch.cand_ids);
        if (samp_scratch.cand_vals) cudaFree(samp_scratch.cand_vals);
        if (d_cp2_q_full) cudaFree(d_cp2_q_full);
        if (d_cp2_head_oml) cudaFree(d_cp2_head_oml);
        if (d_cp2_local_surv) cudaFree(d_cp2_local_surv);
        c12.destroy();
        gdp_bscratch.destroy();
        free_extra_slots_local();
        exp_runner.destroy();
        kv_cache.destroy();
        rdma.cleanup();
        if (cublas) cublasDestroy(cublas);
        if (d_dense_pool) cudaFree(d_dense_pool);
        if (d_mtp_dense_pool) cudaFree(d_mtp_dense_pool);
        if (comp_pool) munmap(comp_pool, comp_pool_size);
        if (peer_fd >= 0) ::close(peer_fd);
    }
};

}  // namespace

int main(int argc, char** argv) {
    mallopt(M_ARENA_MAX, 4); mallopt(M_MMAP_THRESHOLD, 4 << 20); mallopt(M_TRIM_THRESHOLD, 16 << 20);
    int node = 0;
    std::string plan_path, shard_path, spark1_ip;
    bool enable_2way = false;
    bool cp2_sharded = false;
    bool interleave_long = true;
    int interleave_decode_steps = 8;
    bool dsa_batched = true;
    bool decomp_overlap = true;
    bool rans_opt = true;
    bool native_experts = true;
    bool macro_pipe = true, sorted_topk = true, gpu_merge = true;
    int nat_sparse_k = 2;
    int max_prefill_chunk = MAX_CHUNK;
    bool gdp_batched = true;
    int macro_chunk = MACRO_MAX, shared_chunk = 2048;
    int max_conc = MAX_CONC_SLOTS;                                       // R10: many users and long prompts together are the normal case
    int fixed_slabs = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--node" && i + 1 < argc) node = std::atoi(argv[++i]);
        else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
        else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--spark1" && i + 1 < argc) spark1_ip = argv[++i];
        else if (a == "--enable-2way") { enable_2way = true; max_conc = std::max(max_conc, 2); }
        else if (a == "--max-concurrent" && i + 1 < argc) max_conc = std::max(1, std::min(MAX_CONC_SLOTS, std::atoi(argv[++i])));
        else if (a == "--fixed-cache-slabs" && i + 1 < argc) fixed_slabs = std::max(0, std::min(MAX_CACHE_SLABS, std::atoi(argv[++i])));
        else if (a == "--interleave-long") { interleave_long = true; }
        else if (a == "--no-interleave-long") { interleave_long = false; }
        else if (a == "--interleave-decode-steps" && i + 1 < argc) interleave_decode_steps = std::max(1, std::min(32, std::atoi(argv[++i])));
        else if (a == "--no-macro-pipe") { macro_pipe = false; }
        else if (a == "--no-gpu-merge") { gpu_merge = false; }
        else if (a == "--no-sorted-topk") { sorted_topk = false; }
        else if (a == "--no-native-experts") { native_experts = false; }
        else if (a == "--nat-sparse-k" && i + 1 < argc) { int v = std::atoi(argv[++i]); nat_sparse_k = v >= 4 ? 4 : v >= 2 ? 2 : v >= 1 ? 1 : 0; }
        else if (a == "--no-gdp-batched") { gdp_batched = false; }
        else if (a == "--macro-chunk" && i + 1 < argc) macro_chunk = std::max(0, std::min(MACRO_MAX, std::atoi(argv[++i])));
        else if (a == "--shared-chunk" && i + 1 < argc) shared_chunk = std::max(128, std::min(MACRO_MAX, std::atoi(argv[++i])));
        else if (a == "--no-dsa-batched") { dsa_batched = false; }
        else if (a == "--dsa-batched") { dsa_batched = true; }
        else if (a == "--no-decomp-overlap") { decomp_overlap = false; }
        else if (a == "--decomp-overlap") { decomp_overlap = true; }
        else if (a == "--no-rans-opt") { rans_opt = false; }
        else if (a == "--rans-opt") { rans_opt = true; }
        else if (a == "--max-prefill-chunk" && i + 1 < argc) max_prefill_chunk = std::max(128, std::min(MAX_CHUNK, std::atoi(argv[++i])));
        else if (a == "--kv-mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "sharded") cp2_sharded = true;
            else if (m == "replicated") cp2_sharded = false;
            else { std::fprintf(stderr, "Invalid --kv-mode '%s' (expected replicated|sharded)\n", m.c_str()); return 2; }
        }
    }
    in_addr direct{};
    if ((node != 1 && node != 2) || plan_path.empty() || shard_path.empty() ||
        inet_pton(AF_INET, spark1_ip.c_str(), &direct) != 1 || direct.s_addr == INADDR_ANY) {
        std::fprintf(stderr, "Usage: %s --node <1|2> --plan <plan_v4.bin> --shard <weights.bin> --spark1 NODE1_IPV4\n", argv[0]);
        return 1;
    }

    std::atomic<bool> monitor_stop{false}; std::atomic<int> peer_seen{-1};
    std::thread monitor([&]() {
        for (unsigned k = 0; !monitor_stop.load(); k++) {
            if (k % 50 == 0) Watch::alive();
            if (const std::string why = watch.look(peer_seen.load()); !why.empty()) { std::printf("[WATCH] node %d ends: %s\n", node, why.c_str()); std::fflush(stdout); _exit(61); }
            uint64_t sw = get_vm_swap_bytes();
            uint64_t av = get_mem_avail_bytes();
            if (sw > 0) {
                std::fprintf(stderr, "SAFETY STOP: VmSwap=%llu > 0!\n", static_cast<unsigned long long>(sw));
                _exit(77);
            }
            if (av < (1536ull << 20)) {
                std::fprintf(stderr, "SAFETY STOP: MemAvailable=%.2f GiB < 1.5 GiB!\n", av / 1073741824.0);
                _exit(78);
            }
            usleep(100000);
        }
    });

    EngineV4 eng;
    eng.node = node;
    eng.enable_2way_default = enable_2way;
    eng.max_concurrent_default = max_conc;
    eng.cp2_sharded = cp2_sharded;
    eng.fixed_cache_slabs = fixed_slabs;
    eng.interleave_long = interleave_long;
    eng.interleave_decode_steps = interleave_decode_steps;
    eng.dsa_batched = dsa_batched;
    eng.exp_runner.decomp_overlap = decomp_overlap;
    eng.exp_runner.rans_opt = rans_opt;
    eng.exp_runner.native = native_experts;
    eng.macro_pipe = macro_pipe; eng.sorted_topk = sorted_topk; eng.gpu_merge = gpu_merge;
    eng.exp_runner.nat_sparse_k = nat_sparse_k;
    eng.max_prefill_chunk = max_prefill_chunk;
    eng.gdp_batched = gdp_batched;
    eng.macro_chunk = macro_chunk;
    eng.shared_chunk = shared_chunk;
    if (!native_experts) { std::fprintf(stderr, "R08 engine: only native experts are implemented\n"); return 2; }
    eng.load_plan(plan_path);
    {      // R10: how to calculate (canon.hpp). Chosen here once: kept conversations, the SSD store and encoded images live no longer than the engine, so nothing of one mode ever meets the other
        const char* m = std::getenv("NC422_MODE"); const std::string v = m && *m ? m : "precise"; char* end = nullptr; const long bits = v == "precise" ? canon::CM_PRECISE : v == "official" ? canon::CM_OFFICIAL : std::strtol(v.c_str(), &end, 10);
        if ((end && *end) || bits < 0 || bits > canon::CM_OFFICIAL) { std::fprintf(stderr, "NC422_MODE must be precise or official (or a number for tests)\n"); return 2; }
        canon::set_mode(static_cast<int>(bits)); std::printf("[MODE] node %d calculates in the mode: %s\n", node, mode_name().c_str()); std::fflush(stdout);
    }
    eng.peer_fd = connect_peer_tcp(node, spark1_ip);
    {
        const uint32_t mine[2] = {0x524D4F44u, static_cast<uint32_t>(canon::calc_mode)}; uint32_t other[2] = {}; RdmaPeerLink::tcp_send_all(eng.peer_fd, mine, 8); RdmaPeerLink::tcp_recv_all(eng.peer_fd, other, 8);
        if (std::memcmp(mine, other, 8) != 0) { std::fprintf(stderr, "FATAL: the two nodes were started in different modes (here %u, there %u)\n", mine[1], other[1]); return 2; }
    }
    size_t req_rdma_slot = std::max({
        static_cast<size_t>(MAX_CHUNK) * (D_MODEL + MOE_LATENT) * sizeof(float),
        static_cast<size_t>(MAX_CHUNK) * DSA_TOPK * sizeof(Cp2ScorePos),
        static_cast<size_t>(MAX_CHUNK) * 16 * 258 * sizeof(float)
    });
    size_t rdma_slot_bytes = 16ull << 20;
    while (rdma_slot_bytes < req_rdma_slot) rdma_slot_bytes <<= 1;
    eng.rdma.idle_arg = &eng; eng.rdma.idle = [](void* e) { static_cast<decltype(&eng)>(e)->cm_idle(); };
    if (!eng.rdma.init(node, eng.peer_fd, rdma_slot_bytes)) {
        std::fprintf(stderr, "Required RDMA setup failed. Stopping before loading weights.\n");
        monitor_stop.store(true);
        monitor.join();
        ::close(eng.peer_fd);
        return 3;
    }
    eng.load_and_verify(shard_path);

    peer_seen.store(eng.peer_fd); watch.rest(); watch.armed.store(true);
    if (node == 1) eng.run_server();
    else eng.run_worker();

    monitor_stop.store(true);
    monitor.join();
    eng.cleanup();
    return 0;
}
