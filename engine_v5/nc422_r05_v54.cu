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
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../engine_v4/codec.hpp"
#include "full_sampler.hpp"
#include "kernels_v4.cuh"
#include "cp2_kernels.cuh"
#include "../engine_v4/rdma_link.hpp"

namespace {

using namespace nc422;

static constexpr int NUM_LAYERS = 92;
static constexpr int NUM_GDP = 40;
static constexpr int NUM_DSA = 12;
static constexpr int NUM_MOE = 36;
static constexpr int EID_SPLIT = 246;           // Text experts: eid<246 on Node 1, eid>=246 on Node 2 (balanced with 256/256 MTP!)
static constexpr int MTP_EID_SPLIT = 256;       // MTP experts: eid<256 on Node 1, eid>=256 on Node 2!
static constexpr int MTP_DEPTH = 3;
static constexpr size_t W_BYTES = 5505024;
static constexpr size_t S_BYTES = 344064;
static constexpr size_t PAIR_BYTES = W_BYTES + S_BYTES;
static constexpr size_t ITEM_BYTES = 2 * PAIR_BYTES;  // 11,698,176 B
static constexpr int SLAB_SLOTS = 32;           // 32 expert slots per Elastic Cache slab (~374 MB)
static constexpr int MAX_CACHE_SLABS = 14;      // Up to 448 slots/Spark (896 total!) during short context!
static constexpr int MAX_PREFIX_CPS = 8;        // 8 GDP Prefix-Cache checkpoints (236 MB/Spark)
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
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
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
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind peer"); std::exit(43); }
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
        for (int tries = 0; tries < 600; tries++) {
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
    SPMD_QUIT = 99,
};

static constexpr int MAX_CONC_SLOTS = 16;
static constexpr int MAX_MULTI_T = 64;  // Up to 16 concurrent slots x 4 MTP verify tokens = 64!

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

struct MtpResidentExpert {
    uint64_t w1_off = 0, w2_off = 0;  // direct offsets of raw uncompressed MXFP4 weights in comp_pool!
    uint32_t local_idx = 0;           // 0..255 index into d_mtp_scales!
    bool present = false;
};

static inline int text_expert_owner(uint32_t ek) { return (static_cast<int>(ek % 512u) < EID_SPLIT) ? 1 : 2; }
static inline int mtp_expert_owner(uint32_t eid) { return (static_cast<int>(eid) < MTP_EID_SPLIT) ? 1 : 2; }

// ---------- Elastic 2Q/LFU Hot Expert Cache + Batched Fused rANS-MXFP4 + Direct GPU MTP Runner ----------

struct ElasticExpertRunner {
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
    float* d_hidden_batch = nullptr;        // [8 * MOE_HIDDEN] for cached batched GEMM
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
    uint8_t* d_prefill_scratch = nullptr;

    // Pre-decoded Group 3 MTP expert scales (256 local experts × 2 × 344,064 B = 176 MB)
    uint8_t* d_mtp_scales = nullptr;

    // Persistent host staging for async kernel descriptors (ZERO host stall during decode overlap!)
    RansSegDesc h_s_stage[EXP_BATCH_CAP * 2]{};
    RansSegDesc h_w_stage[EXP_BATCH_CAP * 2]{};
    RansSegDesc h_bs_stage[BYPASS_BATCH_CAP * 2]{};
    FusedBypassDesc h_bd_stage[BYPASS_BATCH_CAP]{};

    cudaStream_t stream = 0;
    cudaEvent_t ev_done = nullptr;

    void init(int initial_slabs) {
        freq_cnt.assign(NUM_MOE * 512, 0);
        check_cuda(cudaMalloc(&d_s_segs, EXP_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_s_segs");
        check_cuda(cudaMalloc(&d_w_segs, EXP_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_w_segs");
        check_cuda(cudaMalloc(&d_latents_q_all, MAX_CHUNK * MOE_LATENT * sizeof(float)), "d_lat_q");
        check_cuda(cudaMalloc(&d_hidden_batch, 8 * MOE_HIDDEN * sizeof(float)), "d_hid_b");
        check_cuda(cudaMalloc(&d_exp_tok_ids, MAX_CHUNK * sizeof(int32_t)), "d_etids");
        check_cuda(cudaMalloc(&d_exp_tok_weights, MAX_CHUNK * sizeof(float)), "d_etw");
        check_cuda(cudaMalloc(&d_partial_batch, MAX_CHUNK * MOE_LATENT * sizeof(float)), "d_p_b");
        check_cuda(cudaMalloc(&d_bypass_descs, BYPASS_BATCH_CAP * sizeof(FusedBypassDesc)), "d_bdesc");
        check_cuda(cudaMalloc(&d_bs_segs, BYPASS_BATCH_CAP * 2 * sizeof(RansSegDesc)), "d_bss");
        check_cuda(cudaMalloc(&d_bypass_scales, static_cast<size_t>(BYPASS_BATCH_CAP) * 2 * S_BYTES), "d_bsc");
        check_cuda(cudaMalloc(&d_bypass_hidden, static_cast<size_t>(BYPASS_BATCH_CAP) * BYPASS_K_MAX * MOE_HIDDEN * sizeof(float)), "d_bhid");
        check_cuda(cudaMalloc(&d_mtp_scales, static_cast<size_t>(256) * 2 * S_BYTES), "d_mtp_sc");
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "exp stream");
        check_cuda(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming), "ev_done");
        grow_to_slabs(initial_slabs);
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
        while (static_cast<int>(slabs.size()) < target) {
            if (get_mem_avail_bytes() < (3400ull << 20)) break;  // Keep >= 3.0 GiB safe floor after 374 MB slab!
            if (!grow_one_slab()) break;
        }
    }

    void free_prefill_scratch() {
        if (d_prefill_scratch) {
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
        for (uint8_t* p : slabs) cudaFree(p);
        slabs.clear();
        if (d_s_segs) cudaFree(d_s_segs);
        if (d_w_segs) cudaFree(d_w_segs);
        if (d_latents_q_all) cudaFree(d_latents_q_all);
        if (d_hidden_batch) cudaFree(d_hidden_batch);
        if (d_exp_tok_ids) cudaFree(d_exp_tok_ids);
        if (d_exp_tok_weights) cudaFree(d_exp_tok_weights);
        if (d_partial_batch) cudaFree(d_partial_batch);
        if (d_bypass_descs) cudaFree(d_bypass_descs);
        if (d_bs_segs) cudaFree(d_bs_segs);
        if (d_bypass_scales) cudaFree(d_bypass_scales);
        if (d_bypass_hidden) cudaFree(d_bypass_hidden);
        if (d_prefill_scratch) cudaFree(d_prefill_scratch);
        if (d_mtp_scales) cudaFree(d_mtp_scales);
        if (ev_done) cudaEventDestroy(ev_done);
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
                        h_s_stage[ns++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j)};
                    }
                }
                for (int j : {0, 2}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "raw wt");
                    } else {
                        h_w_stage[nw++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j)};
                    }
                }
            }
            if (ns > 0) {
                check_cuda(cudaMemcpyAsync(d_s_segs, h_s_stage, ns * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "h2d s");
                gpu_batch_unpack_scales(d_s_segs, ns, stream);
            }
            if (nw > 0) {
                check_cuda(cudaMemcpyAsync(d_w_segs, h_w_stage, nw * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "h2d w");
                gpu_batch_unpack_weights(d_w_segs, nw, stream);
            }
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
    void run_bypass_prefill_e2m1(const uint8_t* comp_pool,
                                 const std::vector<ResidentExpert>& experts,
                                 const std::vector<int>& bypass_eks,
                                 const std::unordered_map<int, std::vector<std::pair<int, float>>>& grouped) {
        if (!d_prefill_scratch) {
            if (get_mem_avail_bytes() < (1900ull << 20) ||
                cudaMalloc(&d_prefill_scratch, static_cast<size_t>(PREFILL_SCRATCH_SLOTS) * ITEM_BYTES) != cudaSuccess) {
                d_prefill_scratch = nullptr;
                run_bypass_fused(comp_pool, experts, bypass_eks, grouped);
                return;
            }
        }
        for (size_t base = 0; base < bypass_eks.size(); base += PREFILL_SCRATCH_SLOTS) {
            check_cuda(cudaStreamSynchronize(stream), "sync pf sub");
            int cnt = static_cast<int>(std::min<size_t>(PREFILL_SCRATCH_SLOTS, bypass_eks.size() - base));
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
                        h_s_stage[ns++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j)};
                    }
                }
                for (int j : {0, 2}) {
                    uint8_t* pair = dst_base + (j / 2) * PAIR_BYTES;
                    if (sizes[j] < 0) {
                        check_cuda(cudaMemcpyAsync(pair, src + off[j], static_cast<size_t>(-sizes[j]),
                                                   cudaMemcpyHostToDevice, stream), "pf raw wt");
                    } else {
                        h_w_stage[nw++] = RansSegDesc{src + off[j], pair, static_cast<uint8_t>(j)};
                    }
                }
            }
            if (ns > 0) {
                check_cuda(cudaMemcpyAsync(d_s_segs, h_s_stage, ns * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "pf h2d s");
                gpu_batch_unpack_scales(d_s_segs, ns, stream);
            }
            if (nw > 0) {
                check_cuda(cudaMemcpyAsync(d_w_segs, h_w_stage, nw * sizeof(RansSegDesc), cudaMemcpyHostToDevice, stream), "pf h2d w");
                gpu_batch_unpack_weights(d_w_segs, nw, stream);
            }
            for (int i = 0; i < cnt; i++) {
                int ek = bypass_eks[base + i];
                const auto& toks = grouped.at(ek);
                const uint8_t* dbuf = d_prefill_scratch + static_cast<size_t>(i) * ITEM_BYTES;
                for (size_t off = 0; off < toks.size(); off += 8) {
                    TokBatch8 tb{};
                    tb.K = static_cast<int32_t>(std::min<size_t>(8, toks.size() - off));
                    for (int k = 0; k < tb.K; k++) {
                        tb.ids[k] = toks[off + k].first;
                        tb.weights[k] = toks[off + k].second;
                    }
                    gpu_mxfp4_expert_batched(dbuf, dbuf + W_BYTES, dbuf + PAIR_BYTES, dbuf + PAIR_BYTES + W_BYTES,
                                             d_latents_q_all, tb, d_hidden_batch, d_partial_batch, stream);
                }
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
    void launch_local_gpu_async(const uint8_t* comp_pool,
                                const std::vector<ResidentExpert>& experts,
                                uint32_t layer_order, int T,
                                const int32_t* h_ids, const float* h_weights,
                                const float* d_latents_f32, float* h_partial_out,
                                bool allow_admit, cudaEvent_t ev_wait_input,
                                int moe_mode = 0) {
        if (T <= 4 && moe_mode == 0 && d_prefill_scratch) free_prefill_scratch();
        if (ev_wait_input) check_cuda(cudaStreamWaitEvent(stream, ev_wait_input, 0), "wait shortcut");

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
        check_cuda(cudaMemsetAsync(d_partial_batch, 0, static_cast<size_t>(T) * MOE_LATENT * sizeof(float), stream), "zero p");
        if (unique_eks.empty()) {
            check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                       cudaMemcpyDefault, stream), "d2h z");
            check_cuda(cudaEventRecord(ev_done, stream), "rec done");
            return;
        }

        // Pre-quantize all T latent vectors ONCE into d_latents_q_all!
        gpu_mxfp8_quant_batch(d_latents_f32, d_latents_q_all, T, MOE_LATENT, stream);

        // Diagnostic forced paths (bypass LRU cache completely for controlled A/B comparison!)
        if (moe_mode == 1 || moe_mode == 3) {
            if (moe_mode == 3) std::sort(unique_eks.begin(), unique_eks.end());
            misses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            bypasses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            run_bypass_prefill_e2m1(comp_pool, experts, unique_eks, grouped);
            check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                       cudaMemcpyDefault, stream), "d2h p");
            check_cuda(cudaEventRecord(ev_done, stream), "rec done");
            return;
        }
        if (moe_mode == 2) {
            misses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            bypasses.fetch_add(unique_eks.size(), std::memory_order_relaxed);
            run_bypass_fused(comp_pool, experts, unique_eks, grouped);
            check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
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

        // 1. Run ALL cache hits FIRST (before any eviction can touch them!) using Blackwell e2m1x2 Batched GEMM!
        // TokBatch8 passed BY VALUE directly in CUDA kernel args -> ZERO H2D memcpy, ZERO race!
        auto run_cached_list = [&](const std::vector<std::pair<int, int>>& list) {
            for (const auto& es : list) {
                int ek = es.first, slot = es.second;
                const auto& toks = grouped[ek];
                const uint8_t* dbuf = slot_ptr(slot);
                for (size_t off = 0; off < toks.size(); off += 8) {
                    TokBatch8 tb{};
                    tb.K = static_cast<int32_t>(std::min<size_t>(8, toks.size() - off));
                    for (int k = 0; k < tb.K; k++) {
                        tb.ids[k] = toks[off + k].first;
                        tb.weights[k] = toks[off + k].second;
                    }
                    gpu_mxfp4_expert_batched(dbuf, dbuf + W_BYTES, dbuf + PAIR_BYTES, dbuf + PAIR_BYTES + W_BYTES,
                                             d_latents_q_all, tb, d_hidden_batch, d_partial_batch, stream);
                }
            }
        };
        run_cached_list(cached_ek_slots);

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
                decode_misses_into_cache(comp_pool, experts, batch_slots);
                run_cached_list(batch_slots);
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

        check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                   cudaMemcpyDefault, stream), "d2h p");
        check_cuda(cudaEventRecord(ev_done, stream), "rec done");
    }

    // 50/50 Sharded GPU-Native MTP Bank Experts!
    // Reads raw uncompressed MXFP4 weights DIRECTLY from coherent comp_pool + pre-decoded d_mtp_scales (0.35 ms/step!)
    void run_mtp_local_gpu(const uint8_t* comp_pool,
                           const std::vector<MtpResidentExpert>& mtp_experts,
                           int T, const int32_t* h_ids, const float* h_weights,
                           const float* d_latents_f32, float* h_partial_out) {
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
        check_cuda(cudaMemcpyAsync(h_partial_out, d_partial_batch, static_cast<size_t>(T) * MOE_LATENT * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "d2h mp");
        check_cuda(cudaStreamSynchronize(stream), "sync mp");
    }
};

// ---------- Dynamic Paged Ultra-Long KV/DSA Manager (8K-token pages, elastic up to 512K–1M!) ----------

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
            check_cuda(cudaMalloc(&d_kv_ptrs[l], MAX_KV_PAGES * sizeof(uint8_t*)), "kv_ptrs");
            check_cuda(cudaMalloc(&d_idx_ptrs[l], MAX_KV_PAGES * sizeof(uint8_t*)), "idx_ptrs");
            check_cuda(cudaMemset(d_kv_ptrs[l], 0, MAX_KV_PAGES * sizeof(uint8_t*)), "z kv_ptrs");
            check_cuda(cudaMemset(d_idx_ptrs[l], 0, MAX_KV_PAGES * sizeof(uint8_t*)), "z idx_ptrs");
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
            if (get_mem_avail_bytes() < (2100ull << 20)) {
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
        int cap = cp2_sharded ? (capacity_tokens() / 2) : capacity_tokens();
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
                cudaFree(h_kv_pages[l][pg]); h_kv_pages[l][pg] = nullptr;
                cudaFree(h_idx_pages[l][pg]); h_idx_pages[l][pg] = nullptr;
                cudaMemcpy(d_kv_ptrs[l] + pg, &nullp, sizeof(uint8_t*), cudaMemcpyHostToDevice);
                cudaMemcpy(d_idx_ptrs[l] + pg, &nullp, sizeof(uint8_t*), cudaMemcpyHostToDevice);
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
                if (h_kv_pages[l][pg]) cudaFree(h_kv_pages[l][pg]);
                if (h_idx_pages[l][pg]) cudaFree(h_idx_pages[l][pg]);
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
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_y = nullptr;
    float* d_y_local_f32 = nullptr;
    float* d_y_peer_f32 = nullptr;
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
    __nv_bfloat16* d_gdp_conv_snap = nullptr;
    float* d_gdp_state_snap = nullptr;
    __nv_bfloat16* d_prefix_conv[MAX_PREFIX_CPS]{};
    float* d_prefix_state[MAX_PREFIX_CPS]{};
    __nv_bfloat16* d_prefix_last_h[MAX_PREFIX_CPS]{};

    // R05 V5.3 Track A: Isolated Extra Slots 1..15 (lazy-allocated; base ~91 MiB/slot, dynamic MTP D=1/2/3 = +37..94 MiB/slot!)
    struct ExtraSlotState {
        bool allocated = false;
        bool mtp_allocated = false;
        int mtp_snaps_allocated = 0;            // 0..3 GDP snapshots (dynamic depth saves ~56 MiB/slot at D=1!)
        uint8_t* h_kv[NUM_DSA]{};
        uint8_t* h_idx[NUM_DSA]{};
        uint8_t** d_kv_ptrs[NUM_DSA]{};
        uint8_t** d_idx_ptrs[NUM_DSA]{};
        __nv_bfloat16* d_gdp_conv = nullptr;
        float* d_gdp_state = nullptr;
        __nv_bfloat16* d_gdp_conv_snap = nullptr;
        float* d_gdp_state_snap = nullptr;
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

    // Experimental CP=2 (Mode B) scratch buffers (allocated ONLY when cp2_sharded == true!)
    __nv_bfloat16* d_cp2_q_full = nullptr;      // [MAX_CHUNK, 32 * 256]
    float* d_cp2_head_oml = nullptr;            // [MAX_CHUNK, 32 * 258]
    int32_t* d_cp2_local_surv = nullptr;        // [MAX_CHUNK, DSA_TOPK]
    std::vector<int32_t> h_cp2_local_surv;
    std::vector<Cp2ScorePos> h_cp2_tk_mine;

    inline __nv_bfloat16* slot_gdp_conv(int sid) const { return (sid == 0) ? d_gdp_conv : extra[sid - 1].d_gdp_conv; }
    inline float* slot_gdp_state(int sid) const { return (sid == 0) ? d_gdp_state : extra[sid - 1].d_gdp_state; }
    inline __nv_bfloat16* slot_gdp_conv_snap(int sid) const { return (sid == 0) ? d_gdp_conv_snap : extra[sid - 1].d_gdp_conv_snap; }
    inline float* slot_gdp_state_snap(int sid) const { return (sid == 0) ? d_gdp_state_snap : extra[sid - 1].d_gdp_state_snap; }
    inline uint8_t** slot_kv_ptrs(int sid, int dsa_idx) const { return (sid == 0) ? kv_cache.d_kv_ptrs[dsa_idx] : extra[sid - 1].d_kv_ptrs[dsa_idx]; }
    inline uint8_t** slot_idx_ptrs(int sid, int dsa_idx) const { return (sid == 0) ? kv_cache.d_idx_ptrs[dsa_idx] : extra[sid - 1].d_idx_ptrs[dsa_idx]; }
    inline __nv_bfloat16** slot_mtp_kv_ptrs(int sid) const { return (sid == 0) ? kv_cache.d_mtp_kv_ptrs : extra[sid - 1].d_mtp_kv_ptrs; }
    inline uint8_t** slot_mtp_idx_ptrs(int sid) const { return (sid == 0) ? kv_cache.d_mtp_idx_ptrs : extra[sid - 1].d_mtp_idx_ptrs; }
    inline int slot_mtp_cap(int sid) const { return (sid == 0) ? kv_cache.mtp_capacity_tokens() : (extra[sid - 1].mtp_allocated ? KV_PAGE_TOKENS : 0); }
    inline uint32_t* slot_prompt_bits(int sid) const { return (sid == 0) ? d_prompt_bits : extra[sid - 1].d_prompt_bits; }
    inline int32_t* slot_hist_counts(int sid) const { return (sid == 0) ? d_hist_counts : extra[sid - 1].d_hist_counts; }

    // Prefix Cache metadata (Node 1 authoritative, mirrored via SPMD commands!)
    std::vector<int32_t> cached_tokens;
    bool cached_has_vision = false;
    bool cached_mtp_valid = false;
    struct PrefixCp { int pos = -1; int slot = -1; };
    std::vector<PrefixCp> prefix_cps;
    int next_cp_slot = 0;

    // MTP activation buffers (Node 1 only)
    __nv_bfloat16* d_mtp_e = nullptr;
    __nv_bfloat16* d_mtp_h = nullptr;
    __nv_bfloat16* d_mtp_cat = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    __nv_bfloat16* d_mtp_q = nullptr;
    __nv_bfloat16* d_mtp_mid = nullptr;
    __nv_bfloat16* d_mtp_sh_mid = nullptr;
    __nv_bfloat16* d_mtp_out_h = nullptr;

    // Reusable GPU buffer for Native CUDA Pixtral Vision (Node 1, allocated on-demand & freed right after!)
    std::vector<uint16_t> cached_vision_embeds;

    cudaEvent_t ev_shortcut_ready = nullptr;
    cudaEvent_t ev_router_ready = nullptr;

    // Zero-copy CUDA-mapped RDMA buffers (GB10 coherent unified memory -> ZERO cudaMemcpy D2H/H2D on all 92 layers!)
    uint8_t* rdma_tx_base_dev = nullptr;
    uint8_t* rdma_rx_base_dev = nullptr;
    bool rdma_zc_ok = false;

    inline float* rdma_tx_slot_dev(uint32_t slot) const {
        return reinterpret_cast<float*>(rdma_tx_base_dev + static_cast<size_t>(slot & 1u) * rdma.buf_bytes);
    }
    inline float* rdma_tx_cur_dev() const { return rdma_tx_slot_dev(rdma.seq_id); }
    inline float* rdma_tx_last_dev() const { return rdma_tx_slot_dev(rdma.seq_id - 1u); }
    inline float* rdma_rx_last_dev() const {
        return reinterpret_cast<float*>(rdma_rx_base_dev + static_cast<size_t>((rdma.seq_id - 1u) & 1u) * rdma.buf_bytes);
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

    inline const __nv_bfloat16* dense_bf16(int32_t tid) const {
        return reinterpret_cast<const __nv_bfloat16*>(d_dense_pool + dense_info[tid].local_offset);
    }
    inline const float* dense_f32(int32_t tid) const {
        return reinterpret_cast<const float*>(d_dense_pool + dense_info[tid].local_offset);
    }
    inline const __nv_bfloat16* mtp_bf16(int idx) const {
        return reinterpret_cast<const __nv_bfloat16*>(d_mtp_dense_pool + mtp_info[mtp_ids[idx]].offset);
    }
    inline const float* mtp_f32(int idx) const {
        return reinterpret_cast<const float*>(d_mtp_dense_pool + mtp_info[mtp_ids[idx]].offset);
    }

    void load_plan(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::perror("open plan"); std::exit(32); }
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (std::memcmp(hdr.magic, "NC422V04", 8) != 0 || hdr.node != static_cast<uint32_t>(node)) {
            std::fprintf(stderr, "Bad V4 plan header\n"); std::exit(33);
        }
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

        check_cuda(cudaMalloc(&d_dense_pool, hdr.local_dense_pool_bytes), "d_dense_pool");
        if (node == 1) check_cuda(cudaMalloc(&d_mtp_dense_pool, hdr.mtp_dense_pool_bytes), "d_mtp_dense_pool");

        std::unordered_map<uint32_t, size_t> bi_to_g34;
        for (size_t i = 0; i < g34_checks.size(); i++) bi_to_g34[g34_checks[i].bi] = i;

        uint32_t keys_ok = 0;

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
                                check_cuda(cudaMemcpy(d_dense_pool + de.local_offset + b.t, rp, b.raw_n, cudaMemcpyHostToDevice), "h2d emb");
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
                            check_cuda(cudaMemcpy(d_dense_pool + de.local_offset, full_tensor.data(), total_n, cudaMemcpyHostToDevice), "h2d rep");
                            rdma.send_bulk(full_tensor.data(), total_n);
                        } else if (de.shard_mode == SHARD_ROW) {
                            uint64_t half_b = total_n / 2;
                            check_cuda(cudaMemcpy(d_dense_pool + de.local_offset, full_tensor.data(), half_b, cudaMemcpyHostToDevice), "h2d row1");
                            rdma.send_bulk(full_tensor.data() + half_b, half_b);
                        } else if (de.shard_mode == SHARD_COL) {
                            uint64_t row_b = static_cast<uint64_t>(de.cols) * de.bpe;
                            uint64_t hrow_b = row_b / 2;
                            h0_buf.resize(static_cast<size_t>(de.rows) * hrow_b);
                            h1_buf.resize(static_cast<size_t>(de.rows) * hrow_b);
                            for (uint32_t r = 0; r < de.rows; r++) {
                                std::memcpy(h0_buf.data() + r * hrow_b, full_tensor.data() + r * row_b, hrow_b);
                                std::memcpy(h1_buf.data() + r * hrow_b, full_tensor.data() + r * row_b + hrow_b, hrow_b);
                            }
                            check_cuda(cudaMemcpy(d_dense_pool + de.local_offset, h0_buf.data(), h0_buf.size(), cudaMemcpyHostToDevice), "h2d col1");
                            rdma.send_bulk(h1_buf.data(), h1_buf.size());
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
                    uint64_t rem = de.local_bytes, off = 0;
                    while (rem > 0) {
                        size_t chunk = static_cast<size_t>(std::min<uint64_t>(rbuf.size(), rem));
                        rdma.recv_bulk(rbuf.data(), chunk);
                        check_cuda(cudaMemcpy(d_dense_pool + de.local_offset + off, rbuf.data(), chunk, cudaMemcpyHostToDevice), "h2d n2 dense");
                        off += chunk; rem -= chunk;
                    }
                }
                std::printf("[Node 2] RDMA-received %.3f GB TP=2 Text Dense into cudaMalloc in %.2f s\n",
                            hdr.local_dense_pool_bytes / 1e9, now_sec() - td0);
                std::fflush(stdout);
            }
        }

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
            std::printf("[Node 1] Group 2 MTP Dense verified (24 keys, 0.532 GB cudaMalloc)\n");
            std::fflush(stdout);
        }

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

        #pragma omp parallel
        {
            std::vector<uint8_t> raw_buf(ITEM_BYTES);
            #pragma omp for schedule(dynamic, 16)
            for (size_t ci = 0; ci < comp_items.size(); ci++) {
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
                    experts[cp.k].present = true;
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
        }
        if (fail_flag.load() != 0) { std::fprintf(stderr, "FATAL: Verify failed code=%d\n", fail_flag.load()); std::exit(39); }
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
        check_cuda(cudaMalloc(&d_tokens_b, B * sizeof(int32_t)), "d_tokens");
        check_cuda(cudaMalloc(&d_emb_b, B * D_MODEL * sizeof(__nv_bfloat16)), "d_emb");
        check_cuda(cudaMalloc(&d_wide, B * NUM_WIDE * D_MODEL * sizeof(__nv_bfloat16)), "d_wide");
        check_cuda(cudaMalloc(&d_x, B * D_MODEL * sizeof(__nv_bfloat16)), "d_x");
        check_cuda(cudaMalloc(&d_shortcut, B * D_MODEL * sizeof(__nv_bfloat16)), "d_sc");
        check_cuda(cudaMalloc(&d_y, B * D_MODEL * sizeof(__nv_bfloat16)), "d_y");
        check_cuda(cudaMalloc(&d_y_local_f32, B * D_MODEL * sizeof(float)), "d_yl");
        check_cuda(cudaMalloc(&d_y_peer_f32, B * D_MODEL * sizeof(float)), "d_yp");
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
        check_cuda(cudaMalloc(&d_router_logits, B * MOE_NUM_EXPERTS * sizeof(float)), "d_rl");
        check_cuda(cudaMalloc(&d_router_ids, B * MOE_TOPK * sizeof(int32_t)), "d_rids");
        check_cuda(cudaMalloc(&d_router_weights, B * MOE_TOPK * sizeof(float)), "d_rw");
        check_cuda(cudaMalloc(&d_latent_bf16, B * MOE_LATENT * sizeof(__nv_bfloat16)), "d_lb");
        check_cuda(cudaMalloc(&d_latent_f32, B * MOE_LATENT * sizeof(float)), "d_lf");
        check_cuda(cudaMalloc(&d_moe_sum, B * MOE_LATENT * sizeof(float)), "d_ms");
        check_cuda(cudaMalloc(&d_moe_normed, B * MOE_LATENT * sizeof(__nv_bfloat16)), "d_mn");
        check_cuda(cudaMalloc(&d_x_final, B * D_MODEL * sizeof(__nv_bfloat16)), "d_xf");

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
        check_cuda(cudaMalloc(&d_gdp_conv_snap, 3 * gdp_conv_sz), "d_gdp_csnap");
        check_cuda(cudaMalloc(&d_gdp_state_snap, 3 * gdp_st_sz), "d_gdp_ssnap");
        for (int c = 0; c < MAX_PREFIX_CPS; c++) {
            check_cuda(cudaMalloc(&d_prefix_conv[c], gdp_conv_sz), "d_pconv");
            check_cuda(cudaMalloc(&d_prefix_state[c], gdp_st_sz), "d_pstate");
            if (node == 1) check_cuda(cudaMalloc(&d_prefix_last_h[c], D_MODEL * 2), "d_plh");
        }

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

        if (node == 1) {
            check_cuda(cudaMalloc(&d_mtp_e, B * D_MODEL * sizeof(__nv_bfloat16)), "d_me");
            check_cuda(cudaMalloc(&d_mtp_h, B * D_MODEL * sizeof(__nv_bfloat16)), "d_mh");
            check_cuda(cudaMalloc(&d_mtp_cat, B * 2 * D_MODEL * sizeof(__nv_bfloat16)), "d_mcat");
            check_cuda(cudaMalloc(&d_mtp_res, B * D_MODEL * sizeof(__nv_bfloat16)), "d_mres");
            check_cuda(cudaMalloc(&d_mtp_q, B * 8192 * sizeof(__nv_bfloat16)), "d_mq");
            check_cuda(cudaMalloc(&d_mtp_mid, B * 8192 * sizeof(__nv_bfloat16)), "d_mmid");
            check_cuda(cudaMalloc(&d_mtp_sh_mid, B * 7168 * sizeof(__nv_bfloat16)), "d_msh");
            check_cuda(cudaMalloc(&d_mtp_out_h, B * D_MODEL * sizeof(__nv_bfloat16)), "d_mout");
        }

        h_tx_buf.resize(B * (D_MODEL + MOE_LATENT));
        h_rx_buf.resize(B * (D_MODEL + MOE_LATENT));
        check_cuda(cudaHostAlloc(&h_ids_pin, B * 10 * sizeof(int32_t), cudaHostAllocMapped), "pin ids");
        check_cuda(cudaHostAlloc(&h_weights_pin, B * 10 * sizeof(float), cudaHostAllocMapped), "pin w");

        // Register RDMA ping-pong buffers as zero-copy CUDA mapped memory (proven coherent on GB10!)
        if (rdma.rdma_ok && rdma.tx_base && rdma.rx_base) {
            cudaError_t e1 = cudaHostRegister(rdma.tx_base, 2 * rdma.buf_bytes, cudaHostRegisterMapped);
            cudaError_t e2 = cudaHostRegister(rdma.rx_base, 2 * rdma.buf_bytes, cudaHostRegisterMapped);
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
        kv_cache.init(node == 1, cp2_sharded);
        if (cp2_sharded) {
            check_cuda(cudaMalloc(&d_cp2_q_full, static_cast<size_t>(MAX_CHUNK) * 8192 * sizeof(__nv_bfloat16)), "cp2 qf");
            check_cuda(cudaMalloc(&d_cp2_head_oml, static_cast<size_t>(MAX_CHUNK) * 32 * 258 * sizeof(float)), "cp2 oml");
            check_cuda(cudaMalloc(&d_cp2_local_surv, static_cast<size_t>(MAX_CHUNK) * DSA_TOPK * sizeof(int32_t)), "cp2 lsurv");
            h_cp2_local_surv.resize(static_cast<size_t>(MAX_CHUNK) * DSA_TOPK);
            h_cp2_tk_mine.resize(static_cast<size_t>(MAX_CHUNK) * DSA_TOPK);
            std::printf("[Node %d] Experimental CP=2 Sharded Main DSA KV+Indexer ENABLED (4096 local tok/page = 50%% KV RAM)!\n", node);
            std::fflush(stdout);
        }
        exp_runner.init(0);
        check_cuda(cudaMemcpy(exp_runner.d_mtp_scales, mtp_scales_host.data(), mtp_scales_host.size(), cudaMemcpyHostToDevice), "h2d mtp sc");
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
        for (int t_w : {1, 4, 24, 128, 512}) {
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[4]), d_x, d_q, 2560, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[5]), d_x, d_k, 7680, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[6]), d_x, d_v, 3840, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[7]), d_x, d_dec, 20, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[8]), d_x, d_beta, 60, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[0].tids[9]), d_x, d_gate, 1280, D_MODEL, t_w);
            gpu_linear_fp32_batch(cublas, dense_bf16(layers[0].tids[16]), d_attn_mid, d_y_local_f32, D_MODEL, 1280, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[1].tids[4]), d_x, d_ffn_mid, 11264, D_MODEL, t_w);
            gpu_linear_fp32_batch(cublas, dense_bf16(layers[1].tids[5]), d_ffn_mid, d_y_local_f32, D_MODEL, 11264, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[5].tids[4]), d_x, d_q, 4096, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[5].tids[5]), d_x, d_k, 256, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[5].tids[9]), d_x, d_iq, 1024, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[5].tids[10]), d_x, d_ik, 128, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[5].tids[11]), d_x, d_iw, 8, D_MODEL, t_w);
            gpu_linear_fp32_batch(cublas, dense_bf16(layers[5].tids[14]), d_attn_mid, d_y_local_f32, D_MODEL, 4096, t_w);
            gpu_linear_fp32_batch(cublas, dense_bf16(layers[7].tids[6]), d_x, d_router_logits, MOE_NUM_EXPERTS, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[7].tids[8]), d_x, d_latent_bf16, MOE_LATENT, D_MODEL, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[7].tids[10]), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, t_w);
            gpu_linear_bf16_batch(cublas, dense_bf16(layers[7].tids[11]), d_x, d_ffn_mid, 3584, D_MODEL, t_w);
            gpu_linear_fp32_batch(cublas, dense_bf16(layers[7].tids[12]), d_ffn_mid, d_y_local_f32, D_MODEL, 3584, t_w);
        }
        if (node == 1) {
            for (int t_w : {1, 4, 24, 128, 512}) {
                gpu_linear_bf16_batch(cublas, mtp_bf16(0), d_mtp_cat, d_mtp_res, D_MODEL, 2 * D_MODEL, t_w);
                gpu_linear_bf16_batch(cublas, mtp_bf16(6), d_x, d_mtp_q, 8192, D_MODEL, t_w);
                gpu_linear_bf16_batch(cublas, mtp_bf16(9), d_mtp_mid, d_y, D_MODEL, 8192, t_w);
                gpu_linear_bf16_batch(cublas, mtp_bf16(22), d_x, d_mtp_sh_mid, 7168, D_MODEL, t_w);
                gpu_linear_bf16_batch(cublas, mtp_bf16(23), d_mtp_sh_mid, d_y, D_MODEL, 7168, t_w);
            }
        }
        gpu_linear_fp32_batch(cublas, dense_bf16(global_ids[3]), d_x, d_logits_batch, VOCAB_LOCAL, D_MODEL, 1);
        gpu_linear_fp32_batch(cublas, dense_bf16(global_ids[3]), d_x, d_logits_batch, VOCAB_LOCAL, D_MODEL, 4);
        check_cuda(cudaDeviceSynchronize(), "warmup sync");

        sealed_io_read_bytes = get_io_read_bytes();
        std::printf("[Node %d] V5 Ready! Elastic Cache=%d slots (%.2f GB) | KV=%dK | RDMA=%s | MemAvail=%.2f GiB | Swap=%llu B\n",
                    node, exp_runner.active_slots.load(), exp_runner.active_slots.load() * static_cast<double>(ITEM_BYTES) / 1e9,
                    kv_cache.capacity_tokens() / 1024, rdma.rdma_ok ? "RoCEv2" : "TCP",
                    get_mem_avail_bytes() / 1073741824.0, static_cast<unsigned long long>(get_vm_swap_bytes()));
        std::fflush(stdout);
    }

    void reset_state_local() {
        check_cuda(cudaMemset(d_gdp_conv, 0, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "rc");
        check_cuda(cudaMemset(d_gdp_state, 0, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "rs");
        check_cuda(cudaDeviceSynchronize(), "rsync");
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
            if (get_mem_avail_bytes() < (2000ull << 20)) return false;
            const size_t rows_pg = cp2_sharded ? static_cast<size_t>(CP2_LOCAL_PAGE_TOKENS) : static_cast<size_t>(KV_PAGE_TOKENS);
            for (int l = 0; l < NUM_DSA; l++) {
                check_cuda(cudaMalloc(&st.h_kv[l], rows_pg * DSA_KV_ROW_BYTES), "ex kv");
                check_cuda(cudaMalloc(&st.h_idx[l], rows_pg * DSA_IDX_ROW_BYTES), "ex idx");
                check_cuda(cudaMalloc(&st.d_kv_ptrs[l], sizeof(uint8_t*)), "ex kvp");
                check_cuda(cudaMalloc(&st.d_idx_ptrs[l], sizeof(uint8_t*)), "ex idxp");
                check_cuda(cudaMemcpy(st.d_kv_ptrs[l], &st.h_kv[l], sizeof(uint8_t*), cudaMemcpyHostToDevice), "ex cp kvp");
                check_cuda(cudaMemcpy(st.d_idx_ptrs[l], &st.h_idx[l], sizeof(uint8_t*), cudaMemcpyHostToDevice), "ex cp idxp");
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
        if (need_mtp_snaps > 0 && st.mtp_snaps_allocated < need_mtp_snaps) {
            const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
            const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
            while (get_mem_avail_bytes() < (2350ull << 20) && exp_runner.shrink_one_slab()) {
                std::printf("[Node %d] Yielded 32 cache slots for Slot %d MTP(D=%d) (MemAvail=%.2f GiB)\n",
                            node, sid, need_mtp_snaps, get_mem_avail_bytes() / 1073741824.0);
                std::fflush(stdout);
            }
            if (get_mem_avail_bytes() < (2000ull << 20)) return false;
            if (st.d_gdp_conv_snap) { cudaFree(st.d_gdp_conv_snap); st.d_gdp_conv_snap = nullptr; }
            if (st.d_gdp_state_snap) { cudaFree(st.d_gdp_state_snap); st.d_gdp_state_snap = nullptr; }
            check_cuda(cudaMalloc(&st.d_gdp_conv_snap, static_cast<size_t>(need_mtp_snaps) * c_sz), "ex gcs");
            check_cuda(cudaMalloc(&st.d_gdp_state_snap, static_cast<size_t>(need_mtp_snaps) * s_sz), "ex gss");
            if (node == 1 && !st.mtp_allocated) {
                check_cuda(cudaMalloc(&st.h_mtp_kv, static_cast<size_t>(KV_PAGE_TOKENS) * 512 * sizeof(__nv_bfloat16)), "ex mkv");
                check_cuda(cudaMalloc(&st.h_mtp_idx, static_cast<size_t>(KV_PAGE_TOKENS) * DSA_IDX_ROW_BYTES), "ex midx");
                check_cuda(cudaMalloc(&st.d_mtp_kv_ptrs, sizeof(__nv_bfloat16*)), "ex mkvp");
                check_cuda(cudaMalloc(&st.d_mtp_idx_ptrs, sizeof(uint8_t*)), "ex midxp");
                check_cuda(cudaMemcpy(st.d_mtp_kv_ptrs, &st.h_mtp_kv, sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "ex cp mkvp");
                check_cuda(cudaMemcpy(st.d_mtp_idx_ptrs, &st.h_mtp_idx, sizeof(uint8_t*), cudaMemcpyHostToDevice), "ex cp midxp");
            }
            st.mtp_allocated = true;
            st.mtp_snaps_allocated = need_mtp_snaps;
            std::printf("[Node %d] Allocated isolated Slot %d MTP(D=%d) | MemAvail=%.2f GiB\n",
                        node, sid, need_mtp_snaps, get_mem_avail_bytes() / 1073741824.0);
            std::fflush(stdout);
        }
        return true;
    }

    void free_extra_slots_local() {
        for (int idx = 0; idx < MAX_CONC_SLOTS - 1; idx++) {
            ExtraSlotState& st = extra[idx];
            if (st.mtp_allocated || st.mtp_snaps_allocated > 0) {
                if (st.d_gdp_conv_snap) cudaFree(st.d_gdp_conv_snap); st.d_gdp_conv_snap = nullptr;
                if (st.d_gdp_state_snap) cudaFree(st.d_gdp_state_snap); st.d_gdp_state_snap = nullptr;
                if (st.h_mtp_kv) cudaFree(st.h_mtp_kv); st.h_mtp_kv = nullptr;
                if (st.h_mtp_idx) cudaFree(st.h_mtp_idx); st.h_mtp_idx = nullptr;
                if (st.d_mtp_kv_ptrs) cudaFree(st.d_mtp_kv_ptrs); st.d_mtp_kv_ptrs = nullptr;
                if (st.d_mtp_idx_ptrs) cudaFree(st.d_mtp_idx_ptrs); st.d_mtp_idx_ptrs = nullptr;
                st.mtp_allocated = false;
                st.mtp_snaps_allocated = 0;
            }
            if (st.allocated) {
                for (int l = 0; l < NUM_DSA; l++) {
                    if (st.h_kv[l]) cudaFree(st.h_kv[l]); st.h_kv[l] = nullptr;
                    if (st.h_idx[l]) cudaFree(st.h_idx[l]); st.h_idx[l] = nullptr;
                    if (st.d_kv_ptrs[l]) cudaFree(st.d_kv_ptrs[l]); st.d_kv_ptrs[l] = nullptr;
                    if (st.d_idx_ptrs[l]) cudaFree(st.d_idx_ptrs[l]); st.d_idx_ptrs[l] = nullptr;
                }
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
        check_cuda(cudaMemset(extra[sid - 1].d_gdp_conv, 0, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "rcs");
        check_cuda(cudaMemset(extra[sid - 1].d_gdp_state, 0, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "rss");
        check_cuda(cudaDeviceSynchronize(), "rsyncs");
    }

    void restore_gdp_slot_local(int sid, int snap_idx) {
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(slot_gdp_conv(sid), slot_gdp_conv_snap(sid) + static_cast<size_t>(snap_idx) * NUM_GDP * GDP_CONV_CH_LOCAL * 3, c_sz, cudaMemcpyDeviceToDevice), "rcs");
        check_cuda(cudaMemcpy(slot_gdp_state(sid), slot_gdp_state_snap(sid) + static_cast<size_t>(snap_idx) * NUM_GDP * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM, s_sz, cudaMemcpyDeviceToDevice), "rss");
    }

    void restore_gdp_snapshot_local(int slot) {
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(d_gdp_conv, d_gdp_conv_snap + static_cast<size_t>(slot) * NUM_GDP * GDP_CONV_CH_LOCAL * 3, c_sz, cudaMemcpyDeviceToDevice), "rc");
        check_cuda(cudaMemcpy(d_gdp_state, d_gdp_state_snap + static_cast<size_t>(slot) * NUM_GDP * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM, s_sz, cudaMemcpyDeviceToDevice), "rs");
    }

    void save_prefix_cp_local(int slot) {
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(d_prefix_conv[slot], d_gdp_conv, c_sz, cudaMemcpyDeviceToDevice), "spc");
        check_cuda(cudaMemcpy(d_prefix_state[slot], d_gdp_state, s_sz, cudaMemcpyDeviceToDevice), "sps");
    }

    void load_prefix_cp_local(int slot) {
        const size_t c_sz = static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16);
        const size_t s_sz = static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float);
        check_cuda(cudaMemcpy(d_gdp_conv, d_prefix_conv[slot], c_sz, cudaMemcpyDeviceToDevice), "lpc");
        check_cuda(cudaMemcpy(d_gdp_state, d_prefix_state[slot], s_sz, cudaMemcpyDeviceToDevice), "lps");
    }

    // Zero-Copy ConnectX-7 RoCE v2 RDMA AllReduce + Fused Wide-Write (ZERO cudaMemcpy D2H/H2D!)
    void allreduce_and_wide_write(int T, const __nv_bfloat16* write_logit, const __nv_bfloat16* ret_logit,
                                  const __nv_bfloat16* extra) {
        size_t bytes = static_cast<size_t>(T) * D_MODEL * sizeof(float);
        if (rdma_zc_ok) {
            double tr0 = now_sec();
            rdma.exchange_inplace(bytes);
            prof.rdma_s += (now_sec() - tr0);
            gpu_allreduce_wide_write(rdma_tx_last_dev(), rdma_rx_last_dev(), d_wide, write_logit, ret_logit, extra, T);
        } else {
            check_cuda(cudaMemcpy(rdma.cur_tx(), d_y_local_f32, bytes, cudaMemcpyDeviceToHost), "d2h ary");
            double tr0 = now_sec();
            rdma.exchange_inplace(bytes);
            prof.rdma_s += (now_sec() - tr0);
            check_cuda(cudaMemcpy(d_y_peer_f32, rdma.last_rx(), bytes, cudaMemcpyHostToDevice), "h2d ary");
            gpu_allreduce_wide_write(d_y_local_f32, d_y_peer_f32, d_wide, write_logit, ret_logit, extra, T);
        }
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
        gpu_linear_fp32_batch(cublas, dense_bf16(global_ids[3]), d_x_batch, d_logits_batch, VOCAB_LOCAL, D_MODEL, T);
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
            gpu_batch_argmax_top5(d_logits_batch, VOCAB_LOCAL, T, d_top5_ids, d_top5_vals);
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

    // Batched TP=2 LM Head for Multi-Slot Concurrent Decode / MTP Verify (T = 1..16, independent per-slot penalties & sampling!)
    void run_lm_head_multi_local(const __nv_bfloat16* d_x_batch, int T, bool need_full,
                                 const uint8_t* slot_of, const uint32_t* flags_s,
                                 const float* rep_s, const float* pres_s, const float* freq_s,
                                 std::vector<Top5Pack>& out_t5) {
        double tl0 = now_sec();
        gpu_linear_fp32_batch(cublas, dense_bf16(global_ids[3]), d_x_batch, d_logits_batch, VOCAB_LOCAL, D_MODEL, T);
        for (int t = 0; t < T; t++) {
            int sid = slot_of[t];
            if ((flags_s[sid] & 8u) != 0) {
                gpu_apply_logit_penalties_v5(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL,
                                             slot_prompt_bits(sid), slot_hist_counts(sid),
                                             rep_s[sid], pres_s[sid], freq_s[sid], nullptr);
            }
        }
        if (!need_full) {
            gpu_batch_argmax_top5(d_logits_batch, VOCAB_LOCAL, T, d_top5_ids, d_top5_vals);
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
        } else {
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

    // ---------- Experimental CP=2 Batch-Amortized Sharded Main DSA Attention (3 RDMA Exchanges Total for ANY T=1..512!) ----------
    void run_dsa_layer_cp2_batched(int dsa_idx, int T, const uint8_t* slot_of, int fixed_sid,
                                   const int32_t* pos_of, int start_pos) {
        const int rank = node - 1;  // 0 on Spark 1 (even pos), 1 on Spark 2 (odd pos)

        // Step 1: ONE Batched Q AllGather across all T tokens (T * 8 KiB <= 4 MiB fits in 16 MiB RDMA slot!)
        const size_t q_bytes = static_cast<size_t>(T) * 4096 * sizeof(__nv_bfloat16);
        if (rdma_zc_ok) {
            check_cuda(cudaMemcpyAsync(rdma_tx_cur_dev(), d_q, q_bytes, cudaMemcpyDeviceToDevice, 0), "cp2 q tx");
            check_cuda(cudaStreamSynchronize(0), "cp2 q sync");
            rdma.exchange_inplace(q_bytes);
            const __nv_bfloat16* q_peer_dev = reinterpret_cast<const __nv_bfloat16*>(rdma_rx_last_dev());
            cp2_assemble_q_full_kernel<<<T, 256>>>(d_q, q_peer_dev, d_cp2_q_full, T, rank);
        } else {
            check_cuda(cudaMemcpy(rdma.cur_tx(), d_q, q_bytes, cudaMemcpyDeviceToHost), "cp2 q d2h");
            rdma.exchange_inplace(q_bytes);
            check_cuda(cudaMemcpy(d_attn_mid, rdma.last_rx(), q_bytes, cudaMemcpyHostToDevice), "cp2 q h2d");
            cp2_assemble_q_full_kernel<<<T, 256>>>(d_q, d_attn_mid, d_cp2_q_full, T, rank);
        }

        // Step 2: Quantize + Write Local KV/Idx (causally in ascending t!) + Local Indexer & Top-2048 Pack!
        int n_need_tk = 0;
        std::vector<int> tk_t_map(T, -1);
        std::vector<int> local_k_of(T, 0);
        Cp2ScorePos* tk_tx_dev = rdma_zc_ok ? reinterpret_cast<Cp2ScorePos*>(rdma_tx_cur_dev()) : nullptr;

        for (int t = 0; t < T; t++) {
            const int sid = slot_of ? static_cast<int>(slot_of[t]) : fixed_sid;
            const int pos = pos_of ? pos_of[t] : (start_pos + t);
            const int n_pos = pos + 1;
            const int n_local = (rank == 0) ? ((n_pos + 1) / 2) : (n_pos / 2);
            const bool write_local = ((pos & 1) == rank);
            uint8_t** kvp = slot_kv_ptrs(sid, dsa_idx);
            uint8_t** idxp = slot_idx_ptrs(sid, dsa_idx);

            cp2_quantize_paged_kernel<<<13, 128>>>(
                d_k + static_cast<size_t>(t) * 256, d_v + static_cast<size_t>(t) * 256,
                d_iq + static_cast<size_t>(t) * 1024, d_ik_norm + static_cast<size_t>(t) * 128,
                kvp, idxp, dsa_scratch.iq_fp8, dsa_scratch.iq_scales, pos >> 1, write_local);

            if (n_pos <= DSA_TOPK) {
                local_k_of[t] = n_local;
                int32_t* dst = h_cp2_local_surv.data() + static_cast<size_t>(t) * DSA_TOPK;
                for (int i = 0; i < n_local; i++) dst[i] = i;
            } else {
                const int local_k = std::min(DSA_TOPK, n_local);
                if (n_local > 0) {
                    cp2_index_scores_paged_kernel<<<(n_local + 7) / 8, 256>>>(
                        dsa_scratch.iq_fp8, dsa_scratch.iq_scales, d_iw + static_cast<size_t>(t) * 8,
                        idxp, n_local, dsa_scratch.idx_scores);
                    cp2_launch_topk_select(dsa_scratch, n_local, 0);
                }
                Cp2ScorePos* out_p = tk_tx_dev
                    ? (tk_tx_dev + static_cast<size_t>(n_need_tk) * DSA_TOPK)
                    : (reinterpret_cast<Cp2ScorePos*>(d_cp2_head_oml) + static_cast<size_t>(n_need_tk) * DSA_TOPK);
                cp2_pack_topk_padded_kernel<<<(DSA_TOPK + 255) / 256, 256>>>(
                    dsa_scratch.idx_scores, dsa_scratch.topk_ids, local_k, rank, out_p);
                tk_t_map[t] = n_need_tk++;
            }
        }

        // ONE Batched Top-2048 RDMA Exchange + OpenMP Parallel Exact Global Top-2048 Merge!
        if (n_need_tk > 0) {
            const size_t tk_bytes = static_cast<size_t>(n_need_tk) * DSA_TOPK * sizeof(Cp2ScorePos);
            if (rdma_zc_ok) {
                check_cuda(cudaStreamSynchronize(0), "cp2 tk sync");
                std::memcpy(h_cp2_tk_mine.data(), rdma.cur_tx(), tk_bytes);
                rdma.exchange_inplace(tk_bytes);
            } else {
                check_cuda(cudaMemcpy(h_cp2_tk_mine.data(), d_cp2_head_oml, tk_bytes, cudaMemcpyDeviceToHost), "cp2 tk d2h");
                std::memcpy(rdma.cur_tx(), h_cp2_tk_mine.data(), tk_bytes);
                rdma.exchange_inplace(tk_bytes);
            }
            const Cp2ScorePos* peer_all = reinterpret_cast<const Cp2ScorePos*>(rdma.last_rx());
            #pragma omp parallel for schedule(static) if (n_need_tk >= 8)
            for (int t = 0; t < T; t++) {
                int idx = tk_t_map[t];
                if (idx < 0) continue;
                Cp2ScorePos cands[2 * DSA_TOPK];
                int nc = 0;
                const Cp2ScorePos* m_row = h_cp2_tk_mine.data() + static_cast<size_t>(idx) * DSA_TOPK;
                const Cp2ScorePos* p_row = peer_all + static_cast<size_t>(idx) * DSA_TOPK;
                for (int i = 0; i < DSA_TOPK; i++) if (m_row[i].global_pos != INT32_MAX) cands[nc++] = m_row[i];
                for (int i = 0; i < DSA_TOPK; i++) if (p_row[i].global_pos != INT32_MAX) cands[nc++] = p_row[i];
                auto cmp = [](const Cp2ScorePos& a, const Cp2ScorePos& b) {
                    return (a.score > b.score) || (a.score == b.score && a.global_pos < b.global_pos);
                };
                if (nc > DSA_TOPK) std::nth_element(cands, cands + DSA_TOPK, cands + nc, cmp);
                const int keep = std::min(nc, DSA_TOPK);
                int32_t* dst = h_cp2_local_surv.data() + static_cast<size_t>(t) * DSA_TOPK;
                int lk = 0;
                for (int i = 0; i < keep; i++) {
                    if ((cands[i].global_pos & 1) == rank) dst[lk++] = (cands[i].global_pos >> 1);
                }
                local_k_of[t] = lk;
            }
        }
        check_cuda(cudaMemcpyAsync(d_cp2_local_surv, h_cp2_local_surv.data(),
                                   static_cast<size_t>(T) * DSA_TOPK * sizeof(int32_t), cudaMemcpyHostToDevice, 0), "cp2 h2d ls");

        // Step 3: Local Split-K FP8 MQA (all 32 Q heads) + ONE Batched Half-Head (O, m, l) Reduce-Scatter + Online-Softmax Merge!
        for (int t = 0; t < T; t++) {
            const int sid = slot_of ? static_cast<int>(slot_of[t]) : fixed_sid;
            cp2_mqa_fp8_splitk_kernel<<<dim3(DSA_Q_HEADS_FULL, CP2_SPLITS), 256>>>(
                d_cp2_q_full + static_cast<size_t>(t) * 8192,
                slot_kv_ptrs(sid, dsa_idx),
                d_cp2_local_surv + static_cast<size_t>(t) * DSA_TOPK,
                local_k_of[t],
                dsa_scratch.split_out, dsa_scratch.split_ml);
            cp2_reduce_local_splits_kernel<<<DSA_Q_HEADS_FULL, 256>>>(
                dsa_scratch.split_out, dsa_scratch.split_ml,
                d_cp2_head_oml + static_cast<size_t>(t) * 32 * 258);
        }

        const int send_head_base = (1 - rank) * 16;
        const int keep_head_base = rank * 16;
        const size_t oml_bytes = static_cast<size_t>(T) * 16 * 258 * sizeof(float);
        if (rdma_zc_ok) {
            cp2_pack_peer_oml_batched_kernel<<<dim3(T, 16), 256>>>(
                d_cp2_head_oml, rdma_tx_cur_dev(), T, send_head_base);
            check_cuda(cudaStreamSynchronize(0), "cp2 oml sync");
            rdma.exchange_inplace(oml_bytes);
            cp2_merge_peer_oml_batched_kernel<<<dim3(T, 16), 256>>>(
                d_cp2_head_oml, rdma_rx_last_dev(), d_attn_mid, T, keep_head_base);
        } else {
            // Fallback path reusing d_y_local_f32/d_y_peer_f32 if non-zero-copy
            cp2_pack_peer_oml_batched_kernel<<<dim3(T, 16), 256>>>(
                d_cp2_head_oml, reinterpret_cast<float*>(d_cp2_local_surv), T, send_head_base);
            check_cuda(cudaMemcpy(rdma.cur_tx(), d_cp2_local_surv, oml_bytes, cudaMemcpyDeviceToHost), "cp2 oml d2h");
            rdma.exchange_inplace(oml_bytes);
            check_cuda(cudaMemcpy(d_cp2_local_surv, rdma.last_rx(), oml_bytes, cudaMemcpyHostToDevice), "cp2 oml h2d");
            cp2_merge_peer_oml_batched_kernel<<<dim3(T, 16), 256>>>(
                d_cp2_head_oml, reinterpret_cast<const float*>(d_cp2_local_surv), d_attn_mid, T, keep_head_base);
        }
    }

    // ---------- Unified SPMD TP=2 Forward Batch with True shortcut_moe_pos1 Dual-Stream Overlap! ----------
    void forward_batch_spmd(int T, int start_pos, int need_logits_count, uint32_t flags,
                            float inv_temp, float rep_p, float pres_p, float freq_p,
                            std::vector<Top5Pack>& out_t5,
                            std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2,
                            int slot_id = 0) {
        const bool snap_gdp = (flags & 1u) != 0;
        const bool use_sampling = (flags & 2u) != 0;
        const bool allow_admit = (flags & 4u) != 0;
        const bool has_pen = (flags & 8u) != 0;
        const bool has_mask = (flags & 16u) != 0;
        const bool dump_full_logits = (flags & 32u) != 0;
        const int moe_mode = static_cast<int>((flags >> 6) & 7u);
        const bool do_trace = (node == 1) && ((flags & 512u) != 0);
        if (do_trace) layer_traces.clear();

        gpu_expand_emb_to_wide(d_emb_b, T, d_wide);

        int gdp_idx = 0, dsa_idx = 0, moe_idx = 0;
        bool moe_in_flight = false;
        const size_t y_n = static_cast<size_t>(T) * D_MODEL;
        const size_t m_n = static_cast<size_t>(T) * MOE_LATENT;

        for (int i = 0; i < NUM_LAYERS; i++) {
            const LayerSpec& L = layers[i];
            const char op = static_cast<char>(L.op);

            if (op == 'M' || op == '*') {
                double td0 = now_sec();
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);

                // TRUE shortcut_moe_pos1 OVERLAP with ZERO Stream-0 GPU Idle Bubble!
                // 1) Queue Router + Async Pinned D2H + Latent on stream 0
                // 2) Immediately queue ALL Attention kernels on stream 0 BEFORE syncing ev_router_ready!
                // 3) Sync ev_router_ready (already done while Attention runs!) and launch MoE async on exp_runner.stream!
                bool launch_moe_after_attn = false;
                if (i + 1 < NUM_LAYERS && static_cast<char>(layers[i + 1].op) == 'E') {
                    const LayerSpec& LE = layers[i + 1];
                    gpu_wide_read_rmsnorm(d_wide, dense_bf16(LE.tids[4]), dense_bf16(LE.tids[5]), d_shortcut, T);
                    gpu_linear_fp32_batch(cublas, dense_bf16(LE.tids[6]), d_shortcut, d_router_logits, MOE_NUM_EXPERTS, D_MODEL, T);
                    gpu_router_topk(d_router_logits, dense_f32(LE.tids[7]), d_router_ids, d_router_weights, T);
                    check_cuda(cudaMemcpyAsync(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, 0), "d2h ids");
                    check_cuda(cudaMemcpyAsync(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, 0), "d2h w");
                    check_cuda(cudaEventRecord(ev_router_ready, 0), "rec rr");
                    gpu_linear_bf16_batch(cublas, dense_bf16(LE.tids[8]), d_shortcut, d_latent_bf16, MOE_LATENT, D_MODEL, T);
                    gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);
                    check_cuda(cudaEventRecord(ev_shortcut_ready, 0), "rec sc");
                    launch_moe_after_attn = true;
                }

                // Now queue Attention (M or *) on stream 0 IMMEDIATELY (zero GPU bubble!)
                float* y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                if (op == 'M') {
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_q, 2560, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[5]), d_x, d_k, 7680, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[6]), d_x, d_v, 3840, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[7]), d_x, d_dec, 20, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[8]), d_x, d_beta, 60, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[9]), d_x, d_gate, 1280, D_MODEL, T);

                    __nv_bfloat16* conv_base = slot_gdp_conv(slot_id);
                    float* ssm_base = slot_gdp_state(slot_id);
                    __nv_bfloat16* conv_win = conv_base + static_cast<size_t>(gdp_idx) * GDP_CONV_CH_LOCAL * 3;
                    float* ssm_st = ssm_base + static_cast<size_t>(gdp_idx) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM;
                    for (int t = 0; t < T; t++) {
                        gpu_gdp_step_tp2(d_q + t * 2560, d_k + t * 7680, d_v + t * 3840,
                                         d_dec + t * 20, d_beta + t * 60, d_gate + t * 1280,
                                         dense_bf16(L.tids[10]), dense_bf16(L.tids[11]), dense_bf16(L.tids[12]),
                                         dense_bf16(L.tids[13]), dense_bf16(L.tids[14]), dense_bf16(L.tids[15]),
                                         conv_win, ssm_st, d_attn_mid + t * 1280);
                        if (snap_gdp && t < 3) {
                            const size_t c_layer = static_cast<size_t>(GDP_CONV_CH_LOCAL) * 3;
                            const size_t s_layer = static_cast<size_t>(GDP_HEADS_LOCAL) * GDP_V_DIM * GDP_K_DIM;
                            check_cuda(cudaMemcpyAsync(d_gdp_conv_snap + (static_cast<size_t>(t) * NUM_GDP + gdp_idx) * c_layer,
                                                       conv_win, c_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice), "sc");
                            check_cuda(cudaMemcpyAsync(d_gdp_state_snap + (static_cast<size_t>(t) * NUM_GDP + gdp_idx) * s_layer,
                                                       ssm_st, s_layer * sizeof(float), cudaMemcpyDeviceToDevice), "ss");
                        }
                    }
                    gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[16]), d_attn_mid, y_dst, D_MODEL, 1280, T);
                    gdp_idx++;
                } else {
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_q, 4096, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[5]), d_x, d_k, 256, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[6]), d_x, d_v, 256, D_MODEL, T);
                    gpu_layernorm_bf16(d_x, dense_bf16(L.tids[7]), dense_bf16(L.tids[8]), d_idx_t, D_MODEL, 1e-6f, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[9]), d_idx_t, d_iq, 1024, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_x, d_ik, 128, D_MODEL, T);
                    gpu_layernorm_bf16(d_ik, dense_bf16(L.tids[12]), dense_bf16(L.tids[13]), d_ik_norm, 128, 1e-6f, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[11]), d_x, d_iw, 8, D_MODEL, T);
                    if (cp2_sharded) {
                        run_dsa_layer_cp2_batched(dsa_idx, T, nullptr, slot_id, nullptr, start_pos);
                        y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                    } else {
                        uint8_t** kvp_use = slot_kv_ptrs(slot_id, dsa_idx);
                        uint8_t** idxp_use = slot_idx_ptrs(slot_id, dsa_idx);
                        for (int t = 0; t < T; t++) {
                            gpu_dsa_step_tp2_paged(d_q + t * 4096, d_k + t * 256, d_v + t * 256,
                                                   d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                                   kvp_use, idxp_use,
                                                   start_pos + t, dsa_scratch, d_attn_mid + t * 4096);
                        }
                    }
                    gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[14]), d_attn_mid, y_dst, D_MODEL, 4096, T);
                    dsa_idx++;
                }
                if (launch_moe_after_attn) {
                    check_cuda(cudaEventSynchronize(ev_router_ready), "sync rr");
                    float* moe_tx_dst = rdma_zc_ok ? (rdma_tx_slot_dev(rdma.seq_id + 1u) + y_n) : (h_tx_buf.data() + y_n);
                    exp_runner.launch_local_gpu_async(
                        comp_pool, experts, static_cast<uint32_t>(moe_idx), T,
                        h_ids_pin, h_weights_pin, d_latent_f32,
                        moe_tx_dst, allow_admit, ev_shortcut_ready, moe_mode);
                    moe_in_flight = true;
                }
                check_cuda(cudaStreamSynchronize(0), "sync att");
                prof.dense_attn_s += (now_sec() - td0);
                allreduce_and_wide_write(T, dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), nullptr);
            } else if (op == '-') {
                double td0 = now_sec();
                float* y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);
                gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_ffn_mid, 11264, D_MODEL, T);
                gpu_clamped_relu2(d_ffn_mid, T * 11264);
                gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[5]), d_ffn_mid, y_dst, D_MODEL, 11264, T);
                check_cuda(cudaStreamSynchronize(0), "sync ffn");
                prof.dense_attn_s += (now_sec() - td0);
                allreduce_and_wide_write(T, dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), nullptr);
            } else {
                if (!moe_in_flight) std::exit(50);
                // Shared experts run on stream 0 STILL CONCURRENTLY with MoE on exp_runner.stream!
                double td0 = now_sec();
                float* sh_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);
                gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[11]), d_x, d_ffn_mid, 3584, D_MODEL, T);
                gpu_clamped_relu2(d_ffn_mid, T * 3584);
                gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[12]), d_ffn_mid, sh_dst, D_MODEL, 3584, T);
                if (rdma_zc_ok) {
                    check_cuda(cudaStreamSynchronize(0), "sync sh");
                } else {
                    check_cuda(cudaMemcpy(h_tx_buf.data(), d_y_local_f32, y_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h sh");
                }
                prof.dense_attn_s += (now_sec() - td0);

                // Wait for overlapped MoE stream to finish (often ALREADY done!)
                double tm0 = now_sec();
                check_cuda(cudaEventSynchronize(exp_runner.ev_done), "sync moe");
                prof.moe_wait_s += (now_sec() - tm0);

                // ONE COMBINED ZERO-COPY RoCE v2 RDMA AllReduce for shared_y + moe_partial! (5.68 us for T=1!)
                double tr0 = now_sec();
                size_t total_b = (y_n + m_n) * sizeof(float);
                if (rdma_zc_ok) {
                    rdma.exchange_inplace(total_b);
                    prof.rdma_s += (now_sec() - tr0);
                    gpu_combine_rmsnorm_add(rdma_tx_last_dev() + y_n, rdma_rx_last_dev() + y_n,
                                            dense_bf16(L.tids[9]), d_moe_normed, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
                    gpu_allreduce_wide_write(rdma_tx_last_dev(), rdma_rx_last_dev(), d_wide,
                                             dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), d_extra, T);
                } else {
                    rdma.exchange(h_tx_buf.data(), h_rx_buf.data(), total_b);
                    prof.rdma_s += (now_sec() - tr0);
                    check_cuda(cudaMemcpy(d_y_peer_f32, h_rx_buf.data(), y_n * sizeof(float), cudaMemcpyHostToDevice), "h2d sh");
                    for (size_t c = 0; c < m_n; c++) h_tx_buf[y_n + c] += h_rx_buf[y_n + c];
                    check_cuda(cudaMemcpy(d_moe_sum, h_tx_buf.data() + y_n, m_n * sizeof(float), cudaMemcpyHostToDevice), "h2d ms");
                    gpu_combine_rmsnorm(d_moe_sum, dense_bf16(L.tids[9]), d_moe_normed, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
                    gpu_allreduce_wide_write(d_y_local_f32, d_y_peer_f32, d_wide,
                                             dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), d_extra, T);
                }

                moe_in_flight = false;
                moe_idx++;
            }
            if (do_trace) {
                check_cuda(cudaStreamSynchronize(0), "trace sync");
                LayerTraceRec rec{};
                rec.layer = i;
                rec.op = op;
                std::vector<__nv_bfloat16> wb(NUM_WIDE * D_MODEL);
                check_cuda(cudaMemcpy(wb.data(), d_wide + static_cast<size_t>(T - 1) * NUM_WIDE * D_MODEL,
                                      NUM_WIDE * D_MODEL * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "tr d2h");
                rec.wide_last.resize(NUM_WIDE * D_MODEL);
                for (size_t k = 0; k < rec.wide_last.size(); k++) rec.wide_last[k] = __bfloat162float(wb[k]);
                if (op == 'E') {
                    rec.has_router = true;
                    std::memcpy(rec.router_ids, h_ids_pin + (T - 1) * 10, 10 * sizeof(int32_t));
                    std::memcpy(rec.router_weights, h_weights_pin + (T - 1) * 10, 10 * sizeof(float));
                }
                layer_traces.push_back(std::move(rec));
            }
        }

        gpu_wide_read_rmsnorm(d_wide, dense_bf16(global_ids[1]), dense_bf16(global_ids[2]), d_x_final, T);

        out_t5.clear(); out_s1.clear(); out_s2.clear();
        if (need_logits_count == 1) {
            run_lm_head_batch_tp2_local(d_x_final + static_cast<size_t>(T - 1) * D_MODEL, 1,
                                        use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, has_mask,
                                        out_t5, out_s1, out_s2, dump_full_logits, slot_id);
        } else if (need_logits_count == T && T <= 4) {
            run_lm_head_batch_tp2_local(d_x_final, T, use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, has_mask,
                                        out_t5, out_s1, out_s2, dump_full_logits, slot_id);
        }
    }

    // ---------- UNIFIED MULTI-SLOT CONCURRENT DECODE / MTP-VERIFY FORWARD (B <= 4, T <= 16!) ----------
    // Handles Batch-2/4 MTP=OFF (T=2/4), Batch-2 MTP=ON (T=8), Batch-4 MTP=ON (T=16), and mixed batches in ONE 92-layer pass!
    void forward_batch_spmd_multi(const FwdMultiHdr& h, std::vector<Top5Pack>& out_t5) {
        const int T = h.T;
        bool allow_admit = false, need_full = false;
        int moe_mode = static_cast<int>((h.flags_s[h.slot_of[0]] >> 6) & 7u);
        for (int t = 0; t < T; t++) {
            uint32_t fl = h.flags_s[h.slot_of[t]];
            if (fl & 4u) allow_admit = true;
            if (fl & 2u) need_full = true;
        }

        gpu_expand_emb_to_wide(d_emb_b, T, d_wide);

        int gdp_idx = 0, dsa_idx = 0, moe_idx = 0;
        bool moe_in_flight = false;
        const size_t y_n = static_cast<size_t>(T) * D_MODEL;
        const size_t m_n = static_cast<size_t>(T) * MOE_LATENT;
        const size_t c_layer = static_cast<size_t>(GDP_CONV_CH_LOCAL) * 3;
        const size_t s_layer = static_cast<size_t>(GDP_HEADS_LOCAL) * GDP_V_DIM * GDP_K_DIM;

        for (int i = 0; i < NUM_LAYERS; i++) {
            const LayerSpec& L = layers[i];
            const char op = static_cast<char>(L.op);

            if (op == 'M' || op == '*') {
                double td0 = now_sec();
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);

                bool launch_moe_after_attn = false;
                if (i + 1 < NUM_LAYERS && static_cast<char>(layers[i + 1].op) == 'E') {
                    const LayerSpec& LE = layers[i + 1];
                    gpu_wide_read_rmsnorm(d_wide, dense_bf16(LE.tids[4]), dense_bf16(LE.tids[5]), d_shortcut, T);
                    gpu_linear_fp32_batch(cublas, dense_bf16(LE.tids[6]), d_shortcut, d_router_logits, MOE_NUM_EXPERTS, D_MODEL, T);
                    gpu_router_topk(d_router_logits, dense_f32(LE.tids[7]), d_router_ids, d_router_weights, T);
                    check_cuda(cudaMemcpyAsync(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, 0), "m d2h ids");
                    check_cuda(cudaMemcpyAsync(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost, 0), "m d2h w");
                    check_cuda(cudaEventRecord(ev_router_ready, 0), "m rec rr");
                    gpu_linear_bf16_batch(cublas, dense_bf16(LE.tids[8]), d_shortcut, d_latent_bf16, MOE_LATENT, D_MODEL, T);
                    gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);
                    check_cuda(cudaEventRecord(ev_shortcut_ready, 0), "m rec sc");
                    launch_moe_after_attn = true;
                }

                float* y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                if (op == 'M') {
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_q, 2560, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[5]), d_x, d_k, 7680, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[6]), d_x, d_v, 3840, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[7]), d_x, d_dec, 20, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[8]), d_x, d_beta, 60, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[9]), d_x, d_gate, 1280, D_MODEL, T);

                    for (int t = 0; t < T; t++) {
                        int sid = h.slot_of[t];
                        __nv_bfloat16* conv_win = slot_gdp_conv(sid) + static_cast<size_t>(gdp_idx) * c_layer;
                        float* ssm_st = slot_gdp_state(sid) + static_cast<size_t>(gdp_idx) * s_layer;
                        gpu_gdp_step_tp2(d_q + t * 2560, d_k + t * 7680, d_v + t * 3840,
                                         d_dec + t * 20, d_beta + t * 60, d_gate + t * 1280,
                                         dense_bf16(L.tids[10]), dense_bf16(L.tids[11]), dense_bf16(L.tids[12]),
                                         dense_bf16(L.tids[13]), dense_bf16(L.tids[14]), dense_bf16(L.tids[15]),
                                         conv_win, ssm_st, d_attn_mid + t * 1280);
                        int sn = h.snap_of[t];
                        if (sn >= 0 && sn < 3) {
                            check_cuda(cudaMemcpyAsync(slot_gdp_conv_snap(sid) + (static_cast<size_t>(sn) * NUM_GDP + gdp_idx) * c_layer,
                                                       conv_win, c_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice), "m sc");
                            check_cuda(cudaMemcpyAsync(slot_gdp_state_snap(sid) + (static_cast<size_t>(sn) * NUM_GDP + gdp_idx) * s_layer,
                                                       ssm_st, s_layer * sizeof(float), cudaMemcpyDeviceToDevice), "m ss");
                        }
                    }
                    gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[16]), d_attn_mid, y_dst, D_MODEL, 1280, T);
                    gdp_idx++;
                } else {
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_q, 4096, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[5]), d_x, d_k, 256, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[6]), d_x, d_v, 256, D_MODEL, T);
                    gpu_layernorm_bf16(d_x, dense_bf16(L.tids[7]), dense_bf16(L.tids[8]), d_idx_t, D_MODEL, 1e-6f, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[9]), d_idx_t, d_iq, 1024, D_MODEL, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_x, d_ik, 128, D_MODEL, T);
                    gpu_layernorm_bf16(d_ik, dense_bf16(L.tids[12]), dense_bf16(L.tids[13]), d_ik_norm, 128, 1e-6f, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[11]), d_x, d_iw, 8, D_MODEL, T);
                    if (cp2_sharded) {
                        run_dsa_layer_cp2_batched(dsa_idx, T, h.slot_of, 0, h.pos_of, 0);
                        y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                    } else {
                        for (int t = 0; t < T; t++) {
                            int sid = h.slot_of[t];
                            gpu_dsa_step_tp2_paged(d_q + t * 4096, d_k + t * 256, d_v + t * 256,
                                                   d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                                   slot_kv_ptrs(sid, dsa_idx), slot_idx_ptrs(sid, dsa_idx),
                                                   h.pos_of[t], dsa_scratch, d_attn_mid + t * 4096);
                        }
                    }
                    gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[14]), d_attn_mid, y_dst, D_MODEL, 4096, T);
                    dsa_idx++;
                }
                if (launch_moe_after_attn) {
                    check_cuda(cudaEventSynchronize(ev_router_ready), "m sync rr");
                    float* moe_tx_dst = rdma_zc_ok ? (rdma_tx_slot_dev(rdma.seq_id + 1u) + y_n) : (h_tx_buf.data() + y_n);
                    exp_runner.launch_local_gpu_async(
                        comp_pool, experts, static_cast<uint32_t>(moe_idx), T,
                        h_ids_pin, h_weights_pin, d_latent_f32,
                        moe_tx_dst, allow_admit, ev_shortcut_ready, moe_mode);
                    moe_in_flight = true;
                }
                check_cuda(cudaStreamSynchronize(0), "m sync att");
                prof.dense_attn_s += (now_sec() - td0);
                allreduce_and_wide_write(T, dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), nullptr);
            } else if (op == '-') {
                double td0 = now_sec();
                float* y_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);
                gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[4]), d_x, d_ffn_mid, 11264, D_MODEL, T);
                gpu_clamped_relu2(d_ffn_mid, T * 11264);
                gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[5]), d_ffn_mid, y_dst, D_MODEL, 11264, T);
                check_cuda(cudaStreamSynchronize(0), "m sync ffn");
                prof.dense_attn_s += (now_sec() - td0);
                allreduce_and_wide_write(T, dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), nullptr);
            } else {
                if (!moe_in_flight) std::exit(50);
                double td0 = now_sec();
                float* sh_dst = rdma_zc_ok ? rdma_tx_cur_dev() : d_y_local_f32;
                gpu_wide_read_rmsnorm(d_wide, dense_bf16(L.tids[0]), dense_bf16(L.tids[3]), d_x, T);
                gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[11]), d_x, d_ffn_mid, 3584, D_MODEL, T);
                gpu_clamped_relu2(d_ffn_mid, T * 3584);
                gpu_linear_fp32_batch(cublas, dense_bf16(L.tids[12]), d_ffn_mid, sh_dst, D_MODEL, 3584, T);
                if (rdma_zc_ok) {
                    check_cuda(cudaStreamSynchronize(0), "m sync sh");
                } else {
                    check_cuda(cudaMemcpy(h_tx_buf.data(), d_y_local_f32, y_n * sizeof(float), cudaMemcpyDeviceToHost), "m d2h sh");
                }
                prof.dense_attn_s += (now_sec() - td0);

                double tm0 = now_sec();
                check_cuda(cudaEventSynchronize(exp_runner.ev_done), "m sync moe");
                prof.moe_wait_s += (now_sec() - tm0);

                double tr0 = now_sec();
                size_t total_b = (y_n + m_n) * sizeof(float);
                if (rdma_zc_ok) {
                    rdma.exchange_inplace(total_b);
                    prof.rdma_s += (now_sec() - tr0);
                    gpu_combine_rmsnorm_add(rdma_tx_last_dev() + y_n, rdma_rx_last_dev() + y_n,
                                            dense_bf16(L.tids[9]), d_moe_normed, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
                    gpu_allreduce_wide_write(rdma_tx_last_dev(), rdma_rx_last_dev(), d_wide,
                                             dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), d_extra, T);
                } else {
                    rdma.exchange(h_tx_buf.data(), h_rx_buf.data(), total_b);
                    prof.rdma_s += (now_sec() - tr0);
                    check_cuda(cudaMemcpy(d_y_peer_f32, h_rx_buf.data(), y_n * sizeof(float), cudaMemcpyHostToDevice), "m h2d sh");
                    for (size_t c = 0; c < m_n; c++) h_tx_buf[y_n + c] += h_rx_buf[y_n + c];
                    check_cuda(cudaMemcpy(d_moe_sum, h_tx_buf.data() + y_n, m_n * sizeof(float), cudaMemcpyHostToDevice), "m h2d ms");
                    gpu_combine_rmsnorm(d_moe_sum, dense_bf16(L.tids[9]), d_moe_normed, T);
                    gpu_linear_bf16_batch(cublas, dense_bf16(L.tids[10]), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
                    gpu_allreduce_wide_write(d_y_local_f32, d_y_peer_f32, d_wide,
                                             dense_bf16(L.tids[1]), dense_bf16(L.tids[2]), d_extra, T);
                }
                moe_in_flight = false;
                moe_idx++;
            }
        }

        gpu_wide_read_rmsnorm(d_wide, dense_bf16(global_ids[1]), dense_bf16(global_ids[2]), d_x_final, T);
        out_t5.clear();
        run_lm_head_multi_local(d_x_final, T, need_full, h.slot_of, h.flags_s, h.rep_s, h.pres_s, h.freq_s, out_t5);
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

    bool driver_ensure_cap(int need_tokens) {
        if (need_tokens > 16384 && any_extra_allocated()) driver_free_extra_slots();
        uint32_t hdr_c[2] = {SPMD_ENSURE_CAP, static_cast<uint32_t>(need_tokens)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr_c, 8);
        bool ok1 = kv_cache.ensure_capacity(need_tokens, exp_runner, dsa_scratch);
        uint32_t ok2 = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ok2, 4);
        return ok1 && (ok2 != 0);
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

    void driver_free_extra_slots() {
        uint32_t cmd = SPMD_FREE_EXTRA_SLOTS;
        RdmaPeerLink::tcp_send_all(peer_fd, &cmd, 4);
        free_extra_slots_local();
        uint32_t ack = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ack, 4);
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
        RdmaPeerLink::tcp_send_all(peer_fd, msg, 12);
        restore_gdp_slot_local(sid, snap_idx);
    }

    void driver_set_pen_prompt_slot(int sid, const std::vector<int>& prompt) {
        if (sid == 0) { driver_set_pen_prompt(prompt); return; }
        std::vector<uint32_t> pb1(VOCAB_LOCAL / 32, 0u), pb2(VOCAB_LOCAL / 32, 0u);
        for (int tid : prompt) {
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
        RdmaPeerLink::tcp_send_all(peer_fd, c, 8);
        restore_gdp_snapshot_local(slot);
    }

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
        FwdCmdHdr ch{SPMD_FORWARD, T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p};
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        size_t emb_b = static_cast<size_t>(T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, emb_b, cudaMemcpyDeviceToHost), "d2h emb");
        rdma.exchange_asymmetric_chunk(nullptr, emb_b, nullptr, 0);
        forward_batch_spmd(T, start_pos, need_logits_count, flags, inv_temp, rep_p, pres_p, freq_p, out_t5, out_s1, out_s2);
    }

    void driver_forward_tokens(const int* toks, int T, int start_pos, int need_logits_count, uint32_t flags,
                               float inv_temp, float rep_p, float pres_p, float freq_p,
                               std::vector<Top5Pack>& out_t5,
                               std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2) {
        check_cuda(cudaMemcpy(d_tokens_b, toks, T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, T, d_emb_b);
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
        check_cuda(cudaMemcpy(d_tokens_b, toks, T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d sl tok");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, T, d_emb_b);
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
        ch.cmd = SPMD_FORWARD_MULTI;
        check_cuda(cudaMemcpy(d_tokens_b, toks, ch.T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d m tok");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, ch.T, d_emb_b);
        RdmaPeerLink::tcp_send_all(peer_fd, &ch, sizeof(ch));
        size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_emb_b, emb_b, cudaMemcpyDeviceToHost), "d2h m emb");
        rdma.exchange_asymmetric_chunk(nullptr, emb_b, nullptr, 0);
        forward_batch_spmd_multi(ch, out_t5);
    }

    // ---------- Node 1 + Node 2 Parallel 50/50 GPU-Native MTP Forward (~3 ms/draft!) ----------
    // Enforces strict mtp_cap_limit bounds so unallocated MTP KV pages can NEVER be dereferenced!
    bool mtp_forward_batch(const int* toks, const __nv_bfloat16* d_h_in, int T, int mtp_start_pos,
                           int mtp_cap_limit,
                           bool need_logits, bool use_sampling, float inv_temp,
                           bool has_pen, float rep_p, float pres_p, float freq_p,
                           Top5Pack& out_t5, SamplePack& out_s1, SamplePack& out_s2,
                           int slot_id = 0) {
        const int hard_cap = slot_mtp_cap(slot_id);
        const int eff_cap = std::min(hard_cap, mtp_cap_limit);
        if (T <= 0 || mtp_start_pos < 0 || mtp_start_pos + T > eff_cap) {
            return false;
        }
        double tm0 = now_sec();
        check_cuda(cudaMemcpy(d_tokens_b, toks, T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d mt");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, T, d_emb_b);
        gpu_rmsnorm_bf16(d_emb_b, mtp_bf16(2), d_mtp_e, D_MODEL, 1e-5f, T);
        gpu_rmsnorm_bf16(d_h_in, mtp_bf16(3), d_mtp_h, D_MODEL, 1e-5f, T);
        gpu_concat_2xD(d_mtp_e, d_mtp_h, d_mtp_cat, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(0), d_mtp_cat, d_mtp_res, D_MODEL, 2 * D_MODEL, T);

        // MTP DSA Layer (BF16 KV cache, Paged!)
        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(4), d_x, D_MODEL, 1e-5f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(6), d_x, d_mtp_q, 8192, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(7), d_x, d_k, 256, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(8), d_x, d_v, 256, D_MODEL, T);
        gpu_layernorm_bf16(d_x, mtp_bf16(10), mtp_bf16(11), d_idx_t, D_MODEL, 1e-6f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(12), d_idx_t, d_iq, 1024, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(13), d_x, d_ik, 128, D_MODEL, T);
        gpu_layernorm_bf16(d_ik, mtp_bf16(15), mtp_bf16(16), d_ik_norm, 128, 1e-6f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(14), d_x, d_iw, 8, D_MODEL, T);

        __nv_bfloat16** mkvp = slot_mtp_kv_ptrs(slot_id);
        uint8_t** midxp = slot_mtp_idx_ptrs(slot_id);
        for (int t = 0; t < T; t++) {
            gpu_mtp_dsa_step_paged(d_mtp_q + t * 8192, d_k + t * 256, d_v + t * 256,
                                   d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                   mkvp, midxp,
                                   mtp_start_pos + t, dsa_scratch, d_mtp_mid + t * 8192);
        }
        gpu_linear_bf16_batch(cublas, mtp_bf16(9), d_mtp_mid, d_y, D_MODEL, 8192, T);
        gpu_add_bf16(d_mtp_res, d_y, d_mtp_res, T * D_MODEL);

        // MTP MoE Layer (50/50 Parallel GPU across Node 1 & Node 2!)
        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(5), d_x, D_MODEL, 1e-5f, T);
        gpu_linear_fp32_batch(cublas, mtp_bf16(17), d_x, d_router_logits, MOE_NUM_EXPERTS, D_MODEL, T);
        gpu_router_topk(d_router_logits, mtp_f32(18), d_router_ids, d_router_weights, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(19), d_x, d_latent_bf16, MOE_LATENT, D_MODEL, T);
        gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);

        check_cuda(cudaMemcpy(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h mi");
        check_cuda(cudaMemcpy(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost), "d2h mw");
        check_cuda(cudaMemcpy(h_tx_buf.data(), d_latent_f32, T * MOE_LATENT * sizeof(float), cudaMemcpyDeviceToHost), "d2h ml");

        // Dispatch Node 2's 256 MTP experts over fast RDMA while Node 1 runs its 256 MTP experts + shared_experts!
        uint32_t mcmd[2] = {SPMD_MTP_EXPERTS, static_cast<uint32_t>(T)};
        RdmaPeerLink::tcp_send_all(peer_fd, mcmd, 8);
        size_t pay_b = T * 10 * sizeof(int32_t) + T * 10 * sizeof(float) + T * MOE_LATENT * sizeof(float);
        uint8_t* p = rdma.cur_tx();
        std::memcpy(p, h_ids_pin, T * 10 * sizeof(int32_t)); p += T * 10 * sizeof(int32_t);
        std::memcpy(p, h_weights_pin, T * 10 * sizeof(float)); p += T * 10 * sizeof(float);
        std::memcpy(p, h_tx_buf.data(), T * MOE_LATENT * sizeof(float));
        rdma.exchange_asymmetric_chunk(nullptr, pay_b, nullptr, 0);

        // Node 1 runs shared_experts on stream 0 AND its local 256 MTP experts on exp_runner.stream!
        gpu_linear_bf16_batch(cublas, mtp_bf16(22), d_x, d_mtp_sh_mid, 7168, D_MODEL, T);
        gpu_clamped_relu2(d_mtp_sh_mid, T * 7168);
        gpu_linear_bf16_batch(cublas, mtp_bf16(23), d_mtp_sh_mid, d_y, D_MODEL, 7168, T);
        exp_runner.run_mtp_local_gpu(comp_pool, mtp_experts, T, h_ids_pin, h_weights_pin,
                                     d_latent_f32, h_tx_buf.data());

        // Exchange T*1536 partial sum via RDMA (3 us!)
        size_t m_b = static_cast<size_t>(T) * MOE_LATENT * sizeof(float);
        rdma.exchange_asymmetric_chunk(nullptr, 0, h_rx_buf.data(), m_b);
        for (int c = 0; c < T * MOE_LATENT; c++) h_tx_buf[c] += h_rx_buf[c];

        check_cuda(cudaMemcpy(d_moe_sum, h_tx_buf.data(), m_b, cudaMemcpyHostToDevice), "h2d mtp m");
        gpu_combine_rmsnorm(d_moe_sum, mtp_bf16(20), d_moe_normed, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(21), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
        gpu_add_bf16(d_y, d_extra, d_y, T * D_MODEL);
        gpu_add_bf16(d_mtp_res, d_y, d_mtp_res, T * D_MODEL);
        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(1), d_mtp_out_h, D_MODEL, 1e-5f, T);
        prof.mtp_s += (now_sec() - tm0);

        if (!need_logits) return true;

        // Run TP=2 LM Head on last MTP hidden state!
        const __nv_bfloat16* last_h = d_mtp_out_h + static_cast<size_t>(T - 1) * D_MODEL;
        struct LmCmd { uint32_t cmd; uint32_t flags; float inv_t, rp, pp, fp; } lc{
            use_sampling ? SPMD_LM_HEAD_SAMPLE : SPMD_LM_HEAD_TP2,
            (has_pen ? 8u : 0u), inv_temp, rep_p, pres_p, freq_p
        };
        RdmaPeerLink::tcp_send_all(peer_fd, &lc, sizeof(lc));
        check_cuda(cudaMemcpy(rdma.cur_tx(), last_h, D_MODEL * 2, cudaMemcpyDeviceToHost), "d2h mh");
        rdma.exchange_asymmetric_chunk(nullptr, D_MODEL * 2, nullptr, 0);
        std::vector<Top5Pack> t5v; std::vector<SamplePack> s1v, s2v;
        run_lm_head_batch_tp2_local(last_h, 1, use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, false, t5v, s1v, s2v, false, slot_id);
        if (!t5v.empty()) out_t5 = t5v[0];
        return true;
    }

    // Batched Multi-Slot MTP Forward (T <= 16 across slots 0..3; runs 1 MTP layer + 1 TP=2 LM head for selected output indices!)
    bool mtp_forward_multi(const int* toks, const __nv_bfloat16* d_h_in, int T,
                           const uint8_t* slot_of, const int* mtp_pos_of,
                           const int* emit_logit_indices, int n_logits, bool need_full,
                           const uint32_t* flags_s, const float* rep_s, const float* pres_s, const float* freq_s,
                           std::vector<Top5Pack>& out_t5) {
        if (T <= 0 || T > MAX_MULTI_T) return false;
        for (int t = 0; t < T; t++) {
            int cap = slot_mtp_cap(slot_of[t]);
            if (mtp_pos_of[t] < 0 || mtp_pos_of[t] >= cap) return false;
        }
        double tm0 = now_sec();
        check_cuda(cudaMemcpy(d_tokens_b, toks, T * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d mm");
        gpu_lookup_emb_batch(dense_bf16(global_ids[0]), d_tokens_b, T, d_emb_b);
        gpu_rmsnorm_bf16(d_emb_b, mtp_bf16(2), d_mtp_e, D_MODEL, 1e-5f, T);
        gpu_rmsnorm_bf16(d_h_in, mtp_bf16(3), d_mtp_h, D_MODEL, 1e-5f, T);
        gpu_concat_2xD(d_mtp_e, d_mtp_h, d_mtp_cat, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(0), d_mtp_cat, d_mtp_res, D_MODEL, 2 * D_MODEL, T);

        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(4), d_x, D_MODEL, 1e-5f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(6), d_x, d_mtp_q, 8192, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(7), d_x, d_k, 256, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(8), d_x, d_v, 256, D_MODEL, T);
        gpu_layernorm_bf16(d_x, mtp_bf16(10), mtp_bf16(11), d_idx_t, D_MODEL, 1e-6f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(12), d_idx_t, d_iq, 1024, D_MODEL, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(13), d_x, d_ik, 128, D_MODEL, T);
        gpu_layernorm_bf16(d_ik, mtp_bf16(15), mtp_bf16(16), d_ik_norm, 128, 1e-6f, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(14), d_x, d_iw, 8, D_MODEL, T);

        for (int t = 0; t < T; t++) {
            int sid = slot_of[t];
            gpu_mtp_dsa_step_paged(d_mtp_q + t * 8192, d_k + t * 256, d_v + t * 256,
                                   d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                   slot_mtp_kv_ptrs(sid), slot_mtp_idx_ptrs(sid),
                                   mtp_pos_of[t], dsa_scratch, d_mtp_mid + t * 8192);
        }
        gpu_linear_bf16_batch(cublas, mtp_bf16(9), d_mtp_mid, d_y, D_MODEL, 8192, T);
        gpu_add_bf16(d_mtp_res, d_y, d_mtp_res, T * D_MODEL);

        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(5), d_x, D_MODEL, 1e-5f, T);
        gpu_linear_fp32_batch(cublas, mtp_bf16(17), d_x, d_router_logits, MOE_NUM_EXPERTS, D_MODEL, T);
        gpu_router_topk(d_router_logits, mtp_f32(18), d_router_ids, d_router_weights, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(19), d_x, d_latent_bf16, MOE_LATENT, D_MODEL, T);
        gpu_bf16_to_f32(d_latent_bf16, d_latent_f32, T * MOE_LATENT);

        check_cuda(cudaMemcpy(h_ids_pin, d_router_ids, T * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h mmi");
        check_cuda(cudaMemcpy(h_weights_pin, d_router_weights, T * 10 * sizeof(float), cudaMemcpyDeviceToHost), "d2h mmw");
        check_cuda(cudaMemcpy(h_tx_buf.data(), d_latent_f32, T * MOE_LATENT * sizeof(float), cudaMemcpyDeviceToHost), "d2h mml");

        uint32_t mcmd[2] = {SPMD_MTP_EXPERTS, static_cast<uint32_t>(T)};
        RdmaPeerLink::tcp_send_all(peer_fd, mcmd, 8);
        size_t pay_b = T * 10 * sizeof(int32_t) + T * 10 * sizeof(float) + T * MOE_LATENT * sizeof(float);
        uint8_t* p = rdma.cur_tx();
        std::memcpy(p, h_ids_pin, T * 10 * sizeof(int32_t)); p += T * 10 * sizeof(int32_t);
        std::memcpy(p, h_weights_pin, T * 10 * sizeof(float)); p += T * 10 * sizeof(float);
        std::memcpy(p, h_tx_buf.data(), T * MOE_LATENT * sizeof(float));
        rdma.exchange_asymmetric_chunk(nullptr, pay_b, nullptr, 0);

        gpu_linear_bf16_batch(cublas, mtp_bf16(22), d_x, d_mtp_sh_mid, 7168, D_MODEL, T);
        gpu_clamped_relu2(d_mtp_sh_mid, T * 7168);
        gpu_linear_bf16_batch(cublas, mtp_bf16(23), d_mtp_sh_mid, d_y, D_MODEL, 7168, T);
        exp_runner.run_mtp_local_gpu(comp_pool, mtp_experts, T, h_ids_pin, h_weights_pin, d_latent_f32, h_tx_buf.data());

        size_t m_b = static_cast<size_t>(T) * MOE_LATENT * sizeof(float);
        rdma.exchange_asymmetric_chunk(nullptr, 0, h_rx_buf.data(), m_b);
        for (int c = 0; c < T * MOE_LATENT; c++) h_tx_buf[c] += h_rx_buf[c];

        check_cuda(cudaMemcpy(d_moe_sum, h_tx_buf.data(), m_b, cudaMemcpyHostToDevice), "h2d mm m");
        gpu_combine_rmsnorm(d_moe_sum, mtp_bf16(20), d_moe_normed, T);
        gpu_linear_bf16_batch(cublas, mtp_bf16(21), d_moe_normed, d_extra, D_MODEL, MOE_LATENT, T);
        gpu_add_bf16(d_y, d_extra, d_y, T * D_MODEL);
        gpu_add_bf16(d_mtp_res, d_y, d_mtp_res, T * D_MODEL);
        gpu_rmsnorm_bf16(d_mtp_res, mtp_bf16(1), d_mtp_out_h, D_MODEL, 1e-5f, T);
        prof.mtp_s += (now_sec() - tm0);

        if (n_logits <= 0) return true;
        // Pack the n_logits selected MTP hidden states into d_x (contiguous [n_logits, D_MODEL]) for ONE TP=2 LM head!
        LmMultiHdr lh{};
        lh.cmd = SPMD_LM_HEAD_MULTI;
        lh.T = n_logits;
        lh.need_full = need_full ? 1u : 0u;
        for (int s = 0; s < MAX_CONC_SLOTS; s++) {
            lh.flags_s[s] = flags_s[s] & ~8u;  // Draft logits: no penalty distortion (exact rejection sampling handles target penalties!)
            lh.rep_s[s] = rep_s[s]; lh.pres_s[s] = pres_s[s]; lh.freq_s[s] = freq_s[s];
        }
        for (int j = 0; j < n_logits; j++) {
            int idx = emit_logit_indices[j];
            lh.slot_of[j] = slot_of[idx];
            check_cuda(cudaMemcpy(d_x + static_cast<size_t>(j) * D_MODEL,
                                  d_mtp_out_h + static_cast<size_t>(idx) * D_MODEL,
                                  D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp mm h");
        }
        RdmaPeerLink::tcp_send_all(peer_fd, &lh, sizeof(lh));
        size_t hb = static_cast<size_t>(n_logits) * D_MODEL * 2;
        check_cuda(cudaMemcpy(rdma.cur_tx(), d_x, hb, cudaMemcpyDeviceToHost), "d2h mmh");
        rdma.exchange_asymmetric_chunk(nullptr, hb, nullptr, 0);
        run_lm_head_multi_local(d_x, n_logits, need_full, lh.slot_of, lh.flags_s, lh.rep_s, lh.pres_s, lh.freq_s, out_t5);
        return true;
    }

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
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 4), d_va, d_vh, 2048, 2048, N);
            gpu_add_bf16(d_vx, d_vh, d_vx, N * 2048);

            gpu_rmsnorm_bf16(d_vx, load_vis_w(base + 5), d_vh, 2048, 1e-5f, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 6), d_vh, d_vf1, 6144, 2048, N);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 8), d_vh, d_vf3, 6144, 2048, N);
            gpu_vision_silu_mul(d_vf1, d_vf3, d_vf1, N * 6144);
            gpu_linear_bf16_batch(cublas, load_vis_w(base + 7), d_vf1, d_vh, 2048, 6144, N);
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

    // ---------- Node 2 SPMD Worker Loop ----------
    void run_worker() {
        std::printf("[Node 2] Entering V4 SPMD TP=2 + RoCE v2 RDMA + Elastic LRU + Ultra-Long DSA + MTP Worker Loop...\n");
        std::fflush(stdout);
        std::vector<Top5Pack> dt5;
        std::vector<SamplePack> ds1, ds2;
        while (true) {
            uint32_t cmd = 0;
            ssize_t r = ::recv(peer_fd, &cmd, 4, MSG_WAITALL);
            if (r <= 0) break;
            if (cmd == SPMD_RESET) {
                reset_state_local();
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
            } else if (cmd == SPMD_SAVE_PREFIX_CP) {
                uint32_t slot = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &slot, 4);
                save_prefix_cp_local(static_cast<int>(slot));
            } else if (cmd == SPMD_LOAD_PREFIX_CP) {
                uint32_t slot = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &slot, 4);
                load_prefix_cp_local(static_cast<int>(slot));
            } else if (cmd == SPMD_MTP_EXPERTS) {
                uint32_t T = 0;
                RdmaPeerLink::tcp_recv_all(peer_fd, &T, 4);
                size_t pay_b = T * 10 * sizeof(int32_t) + T * 10 * sizeof(float) + T * MOE_LATENT * sizeof(float);
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, pay_b);
                uint8_t* p = rdma.last_rx();
                std::memcpy(h_ids_pin, p, T * 10 * sizeof(int32_t)); p += T * 10 * sizeof(int32_t);
                std::memcpy(h_weights_pin, p, T * 10 * sizeof(float)); p += T * 10 * sizeof(float);
                check_cuda(cudaMemcpy(d_latent_f32, p, T * MOE_LATENT * sizeof(float), cudaMemcpyHostToDevice), "h2d n2 ml");
                exp_runner.run_mtp_local_gpu(comp_pool, mtp_experts, static_cast<int>(T),
                                             h_ids_pin, h_weights_pin, d_latent_f32, h_tx_buf.data());
                rdma.exchange_asymmetric_chunk(h_tx_buf.data(), T * MOE_LATENT * sizeof(float), nullptr, 0);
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
            } else if (cmd == SPMD_FORWARD_MULTI) {
                FwdMultiHdr ch{}; ch.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&ch) + 4, sizeof(ch) - 4);
                size_t emb_b = static_cast<size_t>(ch.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, emb_b);
                check_cuda(cudaMemcpy(d_emb_b, rdma.last_rx(), emb_b, cudaMemcpyHostToDevice), "h2d n2 m emb");
                forward_batch_spmd_multi(ch, dt5);
            } else if (cmd == SPMD_LM_HEAD_MULTI) {
                LmMultiHdr lh{}; lh.cmd = cmd;
                RdmaPeerLink::tcp_recv_all(peer_fd, reinterpret_cast<uint8_t*>(&lh) + 4, sizeof(lh) - 4);
                size_t hb = static_cast<size_t>(lh.T) * D_MODEL * 2;
                rdma.exchange_asymmetric_chunk(nullptr, 0, nullptr, hb);
                check_cuda(cudaMemcpy(d_x_final, rdma.last_rx(), hb, cudaMemcpyHostToDevice), "h2d n2 lm m");
                run_lm_head_multi_local(d_x_final, lh.T, lh.need_full != 0, lh.slot_of, lh.flags_s, lh.rep_s, lh.pres_s, lh.freq_s, dt5);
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
    static std::string staged_input(const std::string& line, const std::string& key) {
        std::string file = extract_str(line, key);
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
        os << "{\"ready\":true,\"engine\":\"r05-v5.4-tp2-rdma-elastic-dsa-mtp3-vision-fullsamp-multi16-cp2\""
           << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
           << ",\"multi_image\":true"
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

    void handle_work_job(int cli, const std::string& op, const std::string& line, int srv_fd) {
        std::lock_guard<std::mutex> wlk(work_mu);
        worker_busy.store(true, std::memory_order_release);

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
                   << ",\"elapsed_ms\":" << ((now_sec() - tv0) * 1000.0) << "}\n";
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
            bool use_mtp = extract_bool(line, "mtp", true);
            bool use_prefix_cache = extract_bool(line, "prefix_cache", true);
            bool use_cached_vision = extract_bool(line, "use_vision", false);
            float temperature = extract_float(line, "temperature", 0.0f);
            float top_p = extract_float(line, "top_p", 1.0f);
            int top_k = extract_int(line, "top_k", 0);
            float min_p = extract_float(line, "min_p", 0.0f);
            float rep_pen = extract_float(line, "repetition_penalty", 1.0f);
            float pres_pen = extract_float(line, "presence_penalty", 0.0f);
            float freq_pen = extract_float(line, "frequency_penalty", 0.0f);
            uint64_t seed = extract_u64(line, "seed", 42ull);

            // R05 Diagnostic & Testing Controls (default OFF -> 0 overhead!)
            int mtp_kv_limit_req = extract_int(line, "mtp_kv_limit", 0);
            int force_chunk = extract_int(line, "force_chunk", 0);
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
            const bool has_pen = (rep_pen != 1.0f || pres_pen != 0.0f || freq_pen != 0.0f);
            const bool want_dump_logits = !dump_logits_path.empty();
            const SamplerParams sp{temperature, top_k, top_p, min_p};
            std::mt19937_64 rng(seed);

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

            // Compute strict MTP KV capacity (never exceeds actual allocated MTP pages!)
            const int actual_mtp_cap = kv_cache.mtp_capacity_tokens();
            int mtp_kv_limit = actual_mtp_cap;
            if (mtp_kv_limit_req > 0) {
                mtp_kv_limit = std::max(16, std::min(actual_mtp_cap, mtp_kv_limit_req));
            }

            prof.reset();
            double t_req0 = now_sec();
            std::vector<Top5Pack> t5s;
            std::vector<SamplePack> s1s, s2s;

            __nv_bfloat16* d_prev_chunk_last_h = nullptr;
            __nv_bfloat16* d_cur_chunk_h = nullptr;
            int mtp_pos = 0;
            int draft1 = -1;
            FullVocabDist draft1_dist;
            if (use_mtp) {
                check_cuda(cudaMalloc(&d_prev_chunk_last_h, D_MODEL * 2), "plh");
                check_cuda(cudaMalloc(&d_cur_chunk_h, MAX_CHUNK * D_MODEL * 2), "cch");
                if (loaded_cp_slot >= 0) {
                    check_cuda(cudaMemcpy(d_prev_chunk_last_h, d_prefix_last_h[loaded_cp_slot], D_MODEL * 2, cudaMemcpyDeviceToDevice), "ld plh");
                }
            }
            bool mtp_prefilled_clean = use_mtp && (prefill_start == 0 || cached_mtp_valid || n_prompt > 4096);
            if (use_mtp && !mtp_prefilled_clean && mtp_disabled_reason.empty()) {
                mtp_disabled_reason = "prefix_cache_no_mtp_state";
            }
            const bool mtp_windowed = (n_prompt > 4096);
            const int mtp_win_start = mtp_windowed ? std::max(prefill_start, n_prompt - 2048) : 0;
            int mtp_local_pos = mtp_windowed ? 0 : prefill_start;
            bool mtp_has_prev_h = (!mtp_windowed && prefill_start > 0);
            if (mtp_prefilled_clean && mtp_local_pos >= mtp_kv_limit) {
                mtp_prefilled_clean = false;
                mtp_disabled_reason = "mtp_kv_limit_prefill";
            }

            const int chunk_sz = (force_chunk > 0) ? std::min(MAX_CHUNK, force_chunk) : MAX_CHUNK;
            const uint32_t base_admit_flag = disable_cache ? 0u : 4u;
            const uint32_t moe_mode_bits = (static_cast<uint32_t>(moe_mode & 7) << 6);

            bool client_ok = true;
            bool cancelled_in_prefill = false;
            size_t img_cursor = 0;
            int last_saved_cp_pos = prefill_start;

            for (int off = prefill_start; off < n_prompt; off += chunk_sz) {
                if (!client_socket_alive(cli)) {
                    client_ok = false;
                    cancelled_in_prefill = true;
                    break;
                }
                int chunk = std::min(chunk_sz, n_prompt - off);
                bool is_last = (off + chunk == n_prompt);
                bool trace_this = is_last && tf_tokens.empty() && !trace_layers_path.empty();
                uint32_t pflags = base_admit_flag | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u)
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
                } else {
                    driver_forward_tokens(prompt.data() + off, chunk, off, is_last ? 1 : 0, pflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                }
                if (trace_this) save_layer_traces_to_disk(trace_layers_path);

                // Streaming Chunked MTP Prefill with strict mtp_kv_limit guard!
                if (mtp_prefilled_clean && (off + chunk > mtp_win_start)) {
                    int m_lo = std::max(0, mtp_win_start - off);
                    int m_cnt = chunk - m_lo;
                    if (mtp_local_pos + m_cnt > mtp_kv_limit) {
                        mtp_prefilled_clean = false;
                        mtp_disabled_reason = "mtp_kv_limit_prefill";
                    } else {
                        bool ok_m = true;
                        if (mtp_has_prev_h) {
                            Top5Pack dt; SamplePack ds1, ds2;
                            ok_m = mtp_forward_batch(&prompt[off + m_lo], d_prev_chunk_last_h, 1, mtp_local_pos - 1,
                                                     mtp_kv_limit, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2);
                        }
                        if (ok_m && m_cnt > 1) {
                            check_cuda(cudaMemcpy(d_cur_chunk_h, d_x_final + static_cast<size_t>(m_lo) * D_MODEL,
                                                  static_cast<size_t>(m_cnt) * D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp ch");
                            Top5Pack dt; SamplePack ds1, ds2;
                            ok_m = mtp_forward_batch(prompt.data() + off + m_lo + 1, d_cur_chunk_h, m_cnt - 1, mtp_local_pos,
                                                     mtp_kv_limit, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2);
                        }
                        if (!ok_m) {
                            mtp_prefilled_clean = false;
                            mtp_disabled_reason = "mtp_kv_limit_prefill";
                        } else {
                            check_cuda(cudaMemcpy(d_prev_chunk_last_h, d_x_final + static_cast<size_t>(chunk - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice), "sv lh");
                            mtp_local_pos += m_cnt;
                            mtp_has_prev_h = true;
                        }
                    }
                }

                // Periodic Prefix-Cache GDP Checkpoints
                int end_pos = off + chunk;
                if (!use_cached_vision && (is_last || (end_pos % 1024 == 0))) {
                    int slot = next_cp_slot % MAX_PREFIX_CPS;
                    next_cp_slot++;
                    driver_save_prefix_cp(slot);
                    check_cuda(cudaMemcpy(d_prefix_last_h[slot], d_x_final + static_cast<size_t>(chunk - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice), "sv plh");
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
            }

            if (cancelled_in_prefill) {
                // Keep prefix cache strictly consistent with last completed checkpoint!
                if (!use_cached_vision) {
                    if (last_saved_cp_pos > 0) {
                        cached_tokens.assign(prompt.begin(), prompt.begin() + last_saved_cp_pos);
                    } else {
                        cached_tokens.clear();
                        prefix_cps.clear();
                    }
                    cached_tokens_len.store(cached_tokens.size(), std::memory_order_relaxed);
                    cached_mtp_valid = false;
                }
                if (d_prev_chunk_last_h) cudaFree(d_prev_chunk_last_h);
                if (d_cur_chunk_h) cudaFree(d_cur_chunk_h);
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }

            if (!use_cached_vision) {
                cached_tokens = prompt;
                cached_tokens_len.store(cached_tokens.size(), std::memory_order_relaxed);
                cached_mtp_valid = (mtp_prefilled_clean && !mtp_windowed);
            }

            // Optional full-logits dump file (262,144 FP32 floats per step!)
            std::ofstream dump_f;
            if (want_dump_logits) {
                dump_f.open(dump_logits_path, std::ios::binary | std::ios::trunc);
                dump_f.write(reinterpret_cast<const char*>(h_full_logits.data()), VOCAB_SIZE * sizeof(float));
            }

            double ttft_ms = (now_sec() - t_req0) * 1000.0;
            int cur_tok = 0;
            Top5Pack first_t5 = t5s[0];
            if (!use_sampling) {
                cur_tok = first_t5.ids[0];
            } else {
                FullVocabDist gd = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                cur_tok = sample_from_full_dist(gd, rng);
            }

            if (has_pen && mtp_prefilled_clean) {
                mtp_disabled_reason = "penalties_active";
            }
            bool active_mtp = (use_mtp && mtp_prefilled_clean && !has_pen && tf_tokens.empty());
            int mtp_last_pos = std::max(0, mtp_local_pos - 1);
            if (active_mtp && (mtp_last_pos + 1 >= mtp_kv_limit)) {
                active_mtp = false;
                mtp_disabled_reason = "mtp_kv_limit_start";
            }

            {
                std::ostringstream os;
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
                   << "," << first_t5.vals[2] << "," << first_t5.vals[3] << "," << first_t5.vals[4] << "]}\n";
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
                    std::ostringstream os;
                    os << "{\"event\":\"tf_step\",\"step\":" << k << ",\"pos\":" << cur_pos << ",\"in_id\":" << tid
                       << ",\"top5_ids\":[" << t5s[0].ids[0] << "," << t5s[0].ids[1]
                       << "," << t5s[0].ids[2] << "," << t5s[0].ids[3] << "," << t5s[0].ids[4] << "]"
                       << ",\"top5_vals\":[" << t5s[0].vals[0] << "," << t5s[0].vals[1]
                       << "," << t5s[0].vals[2] << "," << t5s[0].vals[3] << "," << t5s[0].vals[4] << "]}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                    cur_pos++;
                }
                if (d_prev_chunk_last_h) cudaFree(d_prev_chunk_last_h);
                if (d_cur_chunk_h) cudaFree(d_cur_chunk_h);
                std::string dmsg = "{\"event\":\"done\",\"generated\":0,\"finish_reason\":\"teacher_force\",\"mtp\":false}\n";
                try_send_all(cli, dmsg.data(), dmsg.size());
                update_snap_phase("idle", 0, 0, 0);
                worker_busy.store(false, std::memory_order_release);
                ::close(cli);
                return;
            }

            // Record generated token #0 into incremental penalty history!
            if (has_pen) driver_inc_pen_gen(cur_tok);

            if (client_ok) {
                std::ostringstream os;
                os << "{\"event\":\"token\",\"idx\":0,\"id\":" << cur_tok << ",\"ms\":" << ttft_ms << "}\n";
                std::string msg = os.str();
                client_ok = try_send_all(cli, msg.data(), msg.size());
            }

            int generated = 1;
            int cur_pos = n_prompt;
            bool hit_eos = (!ignore_eos && cur_tok == 2);
            int mtp_cycles = 0, mtp_accepted_drafts = 0, mtp_total_drafts = 0;
            bool mtp_did_fallback = false;
            int main_decode_steps = 0;

            update_snap_phase("decode", n_prompt, n_prompt, generated);
            prof.reset();
            double t_dec0 = now_sec();

            // --- Phase 1: MTP Speculative Decode (with strict mtp_kv_limit guard & seamless fallback!) ---
            if (active_mtp && client_ok && generated < max_tokens && !hit_eos) {
                Top5Pack dt; SamplePack ds1, ds2;
                bool ok_init = mtp_forward_batch(&cur_tok, d_prev_chunk_last_h, 1, mtp_last_pos,
                                                 mtp_kv_limit, true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                if (!ok_init) {
                    mtp_did_fallback = true;
                    active_mtp = false;
                } else {
                    if (!use_sampling) draft1 = dt.ids[0];
                    else {
                        draft1_dist = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                        draft1 = sample_from_full_dist(draft1_dist, rng);
                    }
                    mtp_pos = mtp_last_pos + 1;

                    __nv_bfloat16* d_h_draft = nullptr;
                    __nv_bfloat16* d_ver_h = nullptr;
                    check_cuda(cudaMalloc(&d_h_draft, D_MODEL * 2), "d_hd");
                    check_cuda(cudaMalloc(&d_ver_h, 4 * D_MODEL * 2), "d_vh");
                    check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp hd1");

                    while (client_ok && generated < max_tokens && !hit_eos) {
                        if (!client_socket_alive(cli)) { client_ok = false; break; }

                        // Strict MTP KV boundary check BEFORE drafting!
                        // One cycle writes up to mtp_pos + k_draft (post-verify n_emit <= k_draft + 1).
                        int avail_mtp_slots = mtp_kv_limit - mtp_pos;
                        if (avail_mtp_slots <= 1) {
                            mtp_did_fallback = true;
                            std::ostringstream fb;
                            fb << "{\"event\":\"mtp_fallback\",\"reason\":\"mtp_kv_limit\",\"generated\":" << generated
                               << ",\"mtp_pos\":" << mtp_pos << ",\"mtp_kv_limit\":" << mtp_kv_limit << "}\n";
                            std::string fb_s = fb.str();
                            client_ok = try_send_all(cli, fb_s.data(), fb_s.size());
                            break;
                        }

                        double tc0 = now_sec();
                        int k_draft = std::min({MTP_DEPTH, max_tokens - generated, avail_mtp_slots - 1});
                        int drafts[3] = {draft1, -1, -1};
                        FullVocabDist q_dists[3];
                        if (use_sampling) q_dists[0] = draft1_dist;

                        if (k_draft >= 2) {
                            mtp_forward_batch(&drafts[0], d_h_draft, 1, mtp_pos, mtp_kv_limit,
                                              true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!use_sampling) drafts[1] = dt.ids[0];
                            else {
                                q_dists[1] = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                                drafts[1] = sample_from_full_dist(q_dists[1], rng);
                            }
                            check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp hd2");
                        }
                        if (k_draft >= 3) {
                            mtp_forward_batch(&drafts[1], d_h_draft, 1, mtp_pos + 1, mtp_kv_limit,
                                              true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!use_sampling) drafts[2] = dt.ids[0];
                            else {
                                q_dists[2] = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                                drafts[2] = sample_from_full_dist(q_dists[2], rng);
                            }
                        }

                        // Diagnostic hook: allow forcing specific drafts on cycle 0 to test 0/1/2/3 acceptance & rollback!
                        if (mtp_cycles == 0 && !force_mtp_drafts.empty() && !use_sampling) {
                            for (int k = 0; k < k_draft && k < static_cast<int>(force_mtp_drafts.size()); k++) {
                                drafts[k] = force_mtp_drafts[k];
                            }
                        }

                        int verify_toks[4] = {cur_tok, drafts[0], drafts[1], drafts[2]};
                        int T_ver = k_draft + 1;
                        uint32_t vflags = 1u | base_admit_flag | (use_sampling ? 2u : 0u) | moe_mode_bits;
                        driver_forward_tokens(verify_toks, T_ver, cur_pos, T_ver, vflags, inv_temp, 1, 0, 0, t5s, s1s, s2s);
                        check_cuda(cudaMemcpy(d_ver_h, d_x_final, static_cast<size_t>(T_ver) * D_MODEL * 2, cudaMemcpyDeviceToDevice), "sv vh");

                        int accepted = 0;
                        int bonus = 0;
                        if (!use_sampling) {
                            for (int k = 0; k < k_draft; k++) {
                                if (t5s[k].ids[0] == drafts[k]) accepted++;
                                else break;
                            }
                            bonus = t5s[accepted].ids[0];
                        } else {
                            // Full-vocabulary speculative rejection sampling.
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            bool rejected = false;
                            for (int k = 0; k < k_draft; k++) {
                                FullVocabDist p_k = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(k) * VOCAB_SIZE, VOCAB_SIZE, sp);
                                double pk = static_cast<double>(p_k.prob_of(drafts[k]));
                                double qk = std::max(1e-30, static_cast<double>(q_dists[k].prob_of(drafts[k])));
                                if (u01(rng) <= pk / qk) {
                                    accepted++;
                                } else {
                                    bonus = sample_residual_full_dist(p_k, q_dists[k], rng);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected) {
                                FullVocabDist p_last = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(k_draft) * VOCAB_SIZE, VOCAB_SIZE, sp);
                                bonus = sample_from_full_dist(p_last, rng);
                            }
                        }

                        mtp_cycles++;
                        mtp_accepted_drafts += accepted;
                        mtp_total_drafts += k_draft;

                        int emit_toks[4], n_emit = 0;
                        for (int k = 0; k < accepted; k++) emit_toks[n_emit++] = drafts[k];
                        emit_toks[n_emit++] = bonus;

                        if (accepted < k_draft) driver_restore_gdp(accepted);
                        cur_pos += n_emit;
                        cur_tok = bonus;

                        double cycle_ms = (now_sec() - tc0) * 1000.0;
                        for (int e = 0; e < n_emit && generated < max_tokens && client_ok; e++) {
                            int tid = emit_toks[e];
                            if (has_pen) driver_inc_pen_gen(tid);
                            std::ostringstream os;
                            os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << tid
                               << ",\"ms\":" << (cycle_ms / n_emit) << ",\"mtp_acc\":" << accepted << "}\n";
                            std::string msg = os.str();
                            client_ok = try_send_all(cli, msg.data(), msg.size());
                            generated++;
                            if (!ignore_eos && tid == 2) { hit_eos = true; break; }
                        }
                        update_snap_phase("decode", n_prompt, n_prompt, generated);

                        if (!hit_eos && generated < max_tokens && client_ok) {
                            // Check if there is room for BOTH this post-verify update AND at least 1 next cycle!
                            if (mtp_pos + n_emit + 1 >= mtp_kv_limit) {
                                mtp_did_fallback = true;
                                std::ostringstream fb;
                                fb << "{\"event\":\"mtp_fallback\",\"reason\":\"mtp_kv_limit\",\"generated\":" << generated
                                   << ",\"mtp_pos\":" << (mtp_pos + n_emit) << ",\"mtp_kv_limit\":" << mtp_kv_limit << "}\n";
                                std::string fb_s = fb.str();
                                client_ok = try_send_all(cli, fb_s.data(), fb_s.size());
                                break;
                            }
                            bool ok_post = mtp_forward_batch(emit_toks, d_ver_h, n_emit, mtp_pos, mtp_kv_limit,
                                                             true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!ok_post) {
                                mtp_did_fallback = true;
                                break;
                            }
                            if (!use_sampling) draft1 = dt.ids[0];
                            else {
                                draft1_dist = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp);
                                draft1 = sample_from_full_dist(draft1_dist, rng);
                            }
                            check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h + static_cast<size_t>(n_emit - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp nh1");
                            mtp_pos += n_emit;
                        }
                    }
                    cudaFree(d_h_draft);
                    cudaFree(d_ver_h);
                }
            }

            // --- Phase 2: Standard Main-Model T=1 Decode (used when MTP OFF OR after seamless MTP boundary fallback!) ---
            if ((!active_mtp || mtp_did_fallback) && client_ok && generated < max_tokens && !hit_eos) {
                uint32_t dflags = base_admit_flag | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u)
                                | (want_dump_logits ? 32u : 0u) | moe_mode_bits;
                while (client_ok && generated < max_tokens && !hit_eos) {
                    if (!client_socket_alive(cli)) { client_ok = false; break; }
                    double ts0 = now_sec();
                    driver_forward_tokens(&cur_tok, 1, cur_pos, 1, dflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                    if (want_dump_logits) {
                        dump_f.write(reinterpret_cast<const char*>(h_full_logits.data()), VOCAB_SIZE * sizeof(float));
                    }
                    if (!use_sampling) cur_tok = t5s[0].ids[0];
                    else cur_tok = sample_from_full_dist(build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, sp), rng);
                    if (has_pen) driver_inc_pen_gen(cur_tok);
                    cur_pos++;
                    main_decode_steps++;
                    double ms = (now_sec() - ts0) * 1000.0;
                    std::ostringstream os;
                    os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << cur_tok << ",\"ms\":" << ms << "}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                    generated++;
                    update_snap_phase("decode", n_prompt, n_prompt, generated);
                    if (!ignore_eos && cur_tok == 2) hit_eos = true;
                }
            }

            if (d_prev_chunk_last_h) cudaFree(d_prev_chunk_last_h);
            if (d_cur_chunk_h) cudaFree(d_cur_chunk_h);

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
                   << ",\"finish_reason\":\"" << (hit_eos ? "stop" : "length") << "\""
                   << ",\"decode_tok_s\":" << ((generated > 1 && dec_s > 0) ? ((generated - 1) / dec_s) : 0.0)
                   << ",\"mtp\":" << (active_mtp ? "true" : "false")
                   << ",\"mtp_depth\":" << (active_mtp ? MTP_DEPTH : 0)
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":false"
                   << ",\"max_batch_seen\":1"
                   << ",\"paired_2way_steps\":0"
                   << ",\"solo_steps\":" << dec_steps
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
    struct PendingJob { int cli; std::string op; std::string line; };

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

    bool is_multi_eligible(const PendingJob& job) const {
        if (job.op != "generate") return false;
        if (requested_batch_limit(job.line) < 2) return false;
        if (extract_bool(job.line, "use_vision", false)) return false;
        if (extract_bool(job.line, "ignore_eos", false)) return false;
        if (!extract_str(job.line, "dump_logits_path").empty()) return false;
        if (!extract_str(job.line, "trace_layers_path").empty()) return false;
        if (!extract_int_array(job.line, "teacher_force_tokens").empty()) return false;
        int n_p = peek_job_token_count(job.line);
        int max_t = extract_int(job.line, "max_tokens", 128);
        if (n_p < 1 || max_t < 1 || n_p + max_t + 8 > KV_PAGE_TOKENS) return false;
        return true;
    }

    void handle_multi_session(PendingJob first_job, std::mutex& q_mu, std::deque<PendingJob>& job_q) {
        std::lock_guard<std::mutex> wlk(work_mu);
        worker_busy.store(true, std::memory_order_release);

        // Invalidate single-stream prefix cache cleanly so concurrent slots have independent state.
        cached_tokens.clear();
        cached_tokens_len.store(0, std::memory_order_relaxed);
        cached_has_vision = false;
        cached_mtp_valid = false;
        prefix_cps.clear();

        // Session-scoped device scratch for multi-slot MTP hidden states (~1.6 MB total!)
        __nv_bfloat16* d_slot_prev_h = nullptr;    // [MAX_CONC_SLOTS * D_MODEL]
        __nv_bfloat16* d_slot_draft_h = nullptr;   // [MAX_CONC_SLOTS * D_MODEL]
        __nv_bfloat16* d_multi_h_in = nullptr;     // [MAX_MULTI_T * D_MODEL]
        __nv_bfloat16* d_ver_h_save = nullptr;     // [MAX_MULTI_T * D_MODEL]
        __nv_bfloat16* d_cur_chunk_h = nullptr;    // [MAX_CHUNK * D_MODEL]
        check_cuda(cudaMalloc(&d_slot_prev_h, MAX_CONC_SLOTS * D_MODEL * 2), "ms ph");
        check_cuda(cudaMalloc(&d_slot_draft_h, MAX_CONC_SLOTS * D_MODEL * 2), "ms dh");
        check_cuda(cudaMalloc(&d_multi_h_in, MAX_MULTI_T * D_MODEL * 2), "ms hi");
        check_cuda(cudaMalloc(&d_ver_h_save, MAX_MULTI_T * D_MODEL * 2), "ms vh");
        check_cuda(cudaMalloc(&d_cur_chunk_h, MAX_CHUNK * D_MODEL * 2), "ms ch");

        struct ActiveSlot {
            bool active = false;
            int slot_id = 0;
            int cli = -1;
            int batch_cap = 2;
            std::vector<int> prompt;
            int n_prompt = 0, max_tokens = 128, prefill_off = 0, cur_pos = 0, cur_tok = 0, generated = 0;
            bool prefill_done = false, hit_eos = false, client_ok = true;
            bool use_sampling = false, has_pen = false, disable_cache = false;
            bool want_mtp = false, mtp_active = false, mtp_did_fallback = false, mtp_windowed = false, mtp_has_prev_h = false;
            int mtp_depth = MTP_DEPTH;
            int mtp_win_start = 0, mtp_pos = 0, mtp_kv_limit = KV_PAGE_TOKENS;
            int draft1 = -1;
            FullVocabDist draft1_dist;
            int mtp_cycles = 0, mtp_accepted_drafts = 0, mtp_total_drafts = 0;
            int moe_mode = 0;
            float inv_temp = 1.0f, rep_pen = 1.0f, pres_pen = 0.0f, freq_pen = 0.0f;
            SamplerParams sp{};
            std::mt19937_64 rng{42};
            double t_req0 = 0.0, t_dec0 = 0.0;
            int paired_steps = 0, solo_steps = 0, max_batch_seen = 1;
            uint32_t dflags() const {
                return (disable_cache ? 0u : 4u) | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u)
                     | (static_cast<uint32_t>(moe_mode & 7) << 6);
            }
        };

        ActiveSlot slots[MAX_CONC_SLOTS];
        for (int i = 0; i < MAX_CONC_SLOTS; i++) slots[i].slot_id = i;
        std::vector<Top5Pack> t5s;
        std::vector<SamplePack> s1s, s2s;

        auto admit_to_slot = [&](ActiveSlot& st, int sid, const PendingJob& job) -> bool {
            st = ActiveSlot{};
            st.slot_id = sid;
            st.cli = job.cli;
            st.batch_cap = requested_batch_limit(job.line);
            st.prompt = load_job_tokens(job.line);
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
            uint64_t seed = extract_u64(job.line, "seed", 42ull);
            st.disable_cache = extract_bool(job.line, "disable_cache", false);
            st.moe_mode = parse_moe_mode(extract_str(job.line, "moe_path"));
            st.use_sampling = (temperature > 1e-5f);
            st.inv_temp = st.use_sampling ? (1.0f / temperature) : 1.0f;
            st.has_pen = (std::fabs(st.rep_pen - 1.0f) > 1e-5f) || (std::fabs(st.pres_pen) > 1e-5f) || (std::fabs(st.freq_pen) > 1e-5f);
            st.sp = SamplerParams{temperature, top_k, top_p, min_p};
            st.rng.seed(seed);

            if (sid == 0) {
                if (!driver_ensure_cap(st.n_prompt + st.max_tokens + 8)) return false;
                driver_reset_slot(0);
            } else {
                if (!driver_ensure_slot(sid, st.want_mtp ? st.mtp_depth : 0)) return false;
                driver_reset_slot(sid);
            }
            if (st.has_pen) driver_set_pen_prompt_slot(sid, st.prompt);

            st.mtp_active = st.want_mtp;
            if (st.mtp_active) {
                int cap = slot_mtp_cap(sid);
                int req_lim = extract_int(job.line, "mtp_kv_limit", 0);
                st.mtp_kv_limit = (req_lim > 0) ? std::max(16, std::min(cap, req_lim)) : cap;
                st.mtp_windowed = (st.n_prompt > 4096);
                st.mtp_win_start = st.mtp_windowed ? (st.n_prompt - 2048) : 0;
                st.mtp_pos = 0;
                st.mtp_has_prev_h = false;
                if (st.mtp_kv_limit < 32) { st.mtp_active = false; st.mtp_did_fallback = true; }
            }
            st.t_req0 = now_sec();
            st.active = true;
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
                   << ",\"finish_reason\":\"" << (st.hit_eos ? "stop" : "length") << "\""
                   << ",\"decode_tok_s\":" << ((st.generated > 1 && dec_s > 0.0) ? ((st.generated - 1) / dec_s) : 0.0)
                   << ",\"mtp\":" << (st.want_mtp ? "true" : "false")
                   << ",\"mtp_depth\":" << (st.want_mtp ? st.mtp_depth : 0)
                   << ",\"mtp_fallback\":" << (st.mtp_did_fallback ? "true" : "false")
                   << ",\"mtp_cycles\":" << st.mtp_cycles
                   << ",\"main_decode_steps\":" << (st.paired_steps + st.solo_steps)
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":true,\"slot_id\":" << st.slot_id
                   << ",\"max_batch_seen\":" << st.max_batch_seen
                   << ",\"paired_2way_steps\":" << st.paired_steps
                   << ",\"solo_steps\":" << st.solo_steps
                   << ",\"mtp_avg_accept\":" << (st.mtp_cycles ? (1.0 + static_cast<double>(st.mtp_accepted_drafts) / st.mtp_cycles) : 1.0)
                   << ",\"mtp_accept_rate\":" << (st.mtp_total_drafts ? (static_cast<double>(st.mtp_accepted_drafts) / st.mtp_total_drafts) : 0.0)
                   << ",\"prefix_reused\":0"
                   << ",\"cache_slots\":[" << ns1.active_cache_slots << "," << ns2.active_cache_slots << "]"
                   << ",\"cache_hit_pct\":[" << hr1 << "," << hr2 << "]"
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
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
            st.active = false;
        };

        auto current_batch_cap = [&]() -> int {
            int cap = MAX_CONC_SLOTS;
            for (int i = 0; i < MAX_CONC_SLOTS; i++) if (slots[i].active) cap = std::min(cap, slots[i].batch_cap);
            return cap;
        };

        auto try_fill_free_slots = [&]() {
            int cap = current_batch_cap();
            for (int sid = 0; sid < cap; sid++) {
                if (slots[sid].active) continue;
                PendingJob next_job{-1, "", ""};
                bool has_one = false;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    if (!job_q.empty() && is_multi_eligible(job_q.front())) {
                        int req_cap = requested_batch_limit(job_q.front().line);
                        if (sid < req_cap) {
                            next_job = std::move(job_q.front());
                            job_q.pop_front();
                            has_one = true;
                        }
                    }
                }
                if (has_one) {
                    if (!admit_to_slot(slots[sid], sid, next_job)) {
                        std::lock_guard<std::mutex> lk(q_mu);
                        job_q.push_front(std::move(next_job));
                        break;
                    }
                    cap = current_batch_cap();
                }
            }
        };

        auto run_prefill_chunk = [&](ActiveSlot& st) {
            if (!client_socket_alive(st.cli)) { st.client_ok = false; finish_slot(st); return; }
            int off = st.prefill_off;
            int chunk = std::min(MAX_CHUNK, st.n_prompt - off);
            bool is_last = (off + chunk == st.n_prompt);
            driver_forward_tokens_slot(st.slot_id, st.prompt.data() + off, chunk, off,
                                       is_last ? 1 : 0, st.dflags(), st.inv_temp, st.rep_pen, st.pres_pen, st.freq_pen,
                                       t5s, s1s, s2s);
            // Streaming MTP prefill into st.slot_id's isolated MTP KV!
            if (st.mtp_active && (off + chunk > st.mtp_win_start)) {
                int m_lo = std::max(0, st.mtp_win_start - off);
                int m_cnt = chunk - m_lo;
                if (st.mtp_pos + m_cnt > st.mtp_kv_limit) {
                    st.mtp_active = false;
                    st.mtp_did_fallback = true;
                } else {
                    bool ok_m = true;
                    Top5Pack dt; SamplePack ds1, ds2;
                    if (st.mtp_has_prev_h) {
                        ok_m = mtp_forward_batch(&st.prompt[off + m_lo], d_slot_prev_h + static_cast<size_t>(st.slot_id) * D_MODEL,
                                                 1, st.mtp_pos - 1, st.mtp_kv_limit, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2, st.slot_id);
                    }
                    if (ok_m && m_cnt > 1) {
                        check_cuda(cudaMemcpy(d_cur_chunk_h, d_x_final + static_cast<size_t>(m_lo) * D_MODEL,
                                              static_cast<size_t>(m_cnt) * D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp ch");
                        ok_m = mtp_forward_batch(st.prompt.data() + off + m_lo + 1, d_cur_chunk_h, m_cnt - 1, st.mtp_pos,
                                                 st.mtp_kv_limit, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2, st.slot_id);
                    }
                    if (!ok_m) {
                        st.mtp_active = false;
                        st.mtp_did_fallback = true;
                    } else {
                        check_cuda(cudaMemcpy(d_slot_prev_h + static_cast<size_t>(st.slot_id) * D_MODEL,
                                              d_x_final + static_cast<size_t>(chunk - 1) * D_MODEL,
                                              D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms sv lh");
                        st.mtp_pos += m_cnt;
                        st.mtp_has_prev_h = true;
                    }
                }
            }
            st.prefill_off += chunk;
            if (!is_last) {
                std::ostringstream pg;
                pg << "{\"event\":\"prefill_progress\",\"done\":" << st.prefill_off << ",\"total\":" << st.n_prompt << "}\n";
                std::string pg_s = pg.str();
                if (!try_send_all(st.cli, pg_s.data(), pg_s.size())) { st.client_ok = false; finish_slot(st); }
                return;
            }
            st.prefill_done = true;
            st.cur_pos = st.n_prompt;
            if (!st.use_sampling) st.cur_tok = t5s[0].ids[0];
            else st.cur_tok = sample_from_full_dist(build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, st.sp), st.rng);
            if (st.has_pen) driver_inc_pen_gen_slot(st.slot_id, st.cur_tok);
            double ttft_ms = (now_sec() - st.t_req0) * 1000.0;
            {
                std::ostringstream os;
                os << "{\"event\":\"prefill_done\",\"prompt_tokens\":" << st.n_prompt
                   << ",\"reused_tokens\":0,\"ttft_ms\":" << ttft_ms
                   << ",\"top1_id\":" << t5s[0].ids[0] << ",\"top1_logit\":" << t5s[0].vals[0]
                   << ",\"mtp\":" << (st.mtp_active ? "true" : "false")
                   << ",\"kv_mode\":\"" << (cp2_sharded ? "sharded" : "replicated") << "\""
                   << ",\"concurrent_2way\":true,\"slot_id\":" << st.slot_id << "}\n";
                std::string msg = os.str();
                st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
            }
            if (st.client_ok) {
                std::ostringstream os;
                os << "{\"event\":\"token\",\"idx\":0,\"id\":" << st.cur_tok << ",\"ms\":" << ttft_ms << "}\n";
                std::string msg = os.str();
                st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
            }
            st.generated = 1;
            st.t_dec0 = now_sec();
            if (st.cur_tok == 2) st.hit_eos = true;
            if (!st.client_ok || st.hit_eos || st.generated >= st.max_tokens) { finish_slot(st); return; }

            // Prime initial draft1 for MTP-active slot!
            if (st.mtp_active) {
                int mtp_last_pos = st.mtp_pos - 1;
                if (mtp_last_pos < 0 || mtp_last_pos + 1 >= st.mtp_kv_limit) {
                    st.mtp_active = false;
                    st.mtp_did_fallback = true;
                } else {
                    Top5Pack dt; SamplePack ds1, ds2;
                    bool ok_i = mtp_forward_batch(&st.cur_tok, d_slot_prev_h + static_cast<size_t>(st.slot_id) * D_MODEL,
                                                  1, mtp_last_pos, st.mtp_kv_limit, true, st.use_sampling, st.inv_temp,
                                                  false, 1, 0, 0, dt, ds1, ds2, st.slot_id);
                    if (!ok_i) {
                        st.mtp_active = false;
                        st.mtp_did_fallback = true;
                    } else {
                        if (!st.use_sampling) st.draft1 = dt.ids[0];
                        else {
                            st.draft1_dist = build_full_vocab_dist(h_full_logits.data(), VOCAB_SIZE, st.sp);
                            st.draft1 = sample_from_full_dist(st.draft1_dist, st.rng);
                        }
                        check_cuda(cudaMemcpy(d_slot_draft_h + static_cast<size_t>(st.slot_id) * D_MODEL,
                                              d_mtp_out_h, D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp dh1");
                    }
                }
            }
        };

        auto run_batched_decode_step = [&](const std::vector<int>& dec_sids) {
            const int B = static_cast<int>(dec_sids.size());
            if (B == 0) return;

            // Prepare per-slot draft arrays & check MTP boundary guards
            int k_draft[MAX_CONC_SLOTS]{};
            int drafts[MAX_CONC_SLOTS][3]{};
            FullVocabDist q_dists[MAX_CONC_SLOTS][3];
            uint32_t flags_s[MAX_CONC_SLOTS]{};
            float rep_s[MAX_CONC_SLOTS], pres_s[MAX_CONC_SLOTS]{}, freq_s[MAX_CONC_SLOTS]{};
            std::fill_n(rep_s, MAX_CONC_SLOTS, 1.0f);
            bool any_samp_mtp = false;

            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                flags_s[sid] = st.dflags();
                rep_s[sid] = st.rep_pen; pres_s[sid] = st.pres_pen; freq_s[sid] = st.freq_pen;
                if (st.mtp_active) {
                    int rem = st.max_tokens - st.generated;
                    int avail = st.mtp_kv_limit - st.mtp_pos;
                    if (avail < 2) {
                        st.mtp_active = false;
                        st.mtp_did_fallback = true;
                        std::ostringstream fb;
                        fb << "{\"event\":\"mtp_fallback\",\"reason\":\"mtp_kv_limit\",\"generated\":" << st.generated
                           << ",\"mtp_pos\":" << st.mtp_pos << ",\"mtp_kv_limit\":" << st.mtp_kv_limit << "}\n";
                        std::string fbs = fb.str();
                        st.client_ok = try_send_all(st.cli, fbs.data(), fbs.size());
                    } else if (rem >= 2 && st.mtp_depth >= 1) {
                        k_draft[sid] = std::min({st.mtp_depth, rem - 1, avail - 1});
                        drafts[sid][0] = st.draft1;
                        if (st.use_sampling) { q_dists[sid][0] = st.draft1_dist; any_samp_mtp = true; }
                    }
                }
            }

            // Batched MTP Draft 2 and Draft 3 across all MTP-active slots simultaneously!
            for (int d_step = 1; d_step <= 2; d_step++) {
                int m_toks[MAX_CONC_SLOTS];
                uint8_t m_sids[MAX_CONC_SLOTS];
                int m_pos[MAX_CONC_SLOTS];
                int m_emit_idx[MAX_CONC_SLOTS];
                int cnt = 0;
                for (int sid : dec_sids) {
                    if (k_draft[sid] >= d_step + 1) {
                        m_toks[cnt] = drafts[sid][d_step - 1];
                        m_sids[cnt] = static_cast<uint8_t>(sid);
                        m_pos[cnt] = slots[sid].mtp_pos + (d_step - 1);
                        m_emit_idx[cnt] = cnt;
                        check_cuda(cudaMemcpy(d_multi_h_in + static_cast<size_t>(cnt) * D_MODEL,
                                              d_slot_draft_h + static_cast<size_t>(sid) * D_MODEL,
                                              D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp dhi");
                        cnt++;
                    }
                }
                if (cnt == 0) break;
                std::vector<Top5Pack> dt5;
                mtp_forward_multi(m_toks, d_multi_h_in, cnt, m_sids, m_pos, m_emit_idx, cnt,
                                  any_samp_mtp, flags_s, rep_s, pres_s, freq_s, dt5);
                for (int j = 0; j < cnt; j++) {
                    int sid = m_sids[j];
                    ActiveSlot& st = slots[sid];
                    if (!st.use_sampling) drafts[sid][d_step] = dt5[j].ids[0];
                    else {
                        q_dists[sid][d_step] = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(j) * VOCAB_SIZE, VOCAB_SIZE, st.sp);
                        drafts[sid][d_step] = sample_from_full_dist(q_dists[sid][d_step], st.rng);
                    }
                    check_cuda(cudaMemcpy(d_slot_draft_h + static_cast<size_t>(sid) * D_MODEL,
                                          d_mtp_out_h + static_cast<size_t>(j) * D_MODEL,
                                          D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp dho");
                }
            }

            // Build unified FwdMultiHdr for ONE SINGLE 92-layer forward/verify pass (T <= 16)!
            FwdMultiHdr fh{};
            int v_toks[MAX_MULTI_T]{};
            int base_t[MAX_CONC_SLOTS]{};
            bool any_mtp_in_batch = false;
            for (int s = 0; s < MAX_CONC_SLOTS; s++) {
                fh.flags_s[s] = flags_s[s];
                fh.rep_s[s] = rep_s[s]; fh.pres_s[s] = pres_s[s]; fh.freq_s[s] = freq_s[s];
            }
            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                base_t[sid] = fh.T;
                int kd = k_draft[sid];
                if (kd > 0) any_mtp_in_batch = true;
                v_toks[fh.T] = st.cur_tok;
                fh.slot_of[fh.T] = static_cast<uint8_t>(sid);
                fh.pos_of[fh.T] = st.cur_pos;
                fh.snap_of[fh.T] = (kd > 0) ? 0 : -1;
                fh.T++;
                for (int k = 1; k <= kd; k++) {
                    v_toks[fh.T] = drafts[sid][k - 1];
                    fh.slot_of[fh.T] = static_cast<uint8_t>(sid);
                    fh.pos_of[fh.T] = st.cur_pos + k;
                    fh.snap_of[fh.T] = (k < kd) ? static_cast<int8_t>(k) : -1;
                    fh.T++;
                }
            }

            double ts0 = now_sec();
            driver_forward_multi(v_toks, fh, t5s);
            double step_ms = (now_sec() - ts0) * 1000.0;
            if (any_mtp_in_batch) {
                check_cuda(cudaMemcpy(d_ver_h_save, d_x_final, static_cast<size_t>(fh.T) * D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms sv vh");
            }

            // Independent per-slot verify, GDP rollback, penalty update, token streaming!
            int emit_toks[MAX_CONC_SLOTS][4]{};
            int n_emit_s[MAX_CONC_SLOTS]{};
            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                int bt = base_t[sid];
                int kd = k_draft[sid];
                if (B > st.max_batch_seen) st.max_batch_seen = B;
                if (B >= 2) st.paired_steps++; else st.solo_steps++;

                if (kd == 0) {
                    int nt = !st.use_sampling ? t5s[bt].ids[0]
                           : sample_from_full_dist(build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(bt) * VOCAB_SIZE, VOCAB_SIZE, st.sp), st.rng);
                    if (st.has_pen) driver_inc_pen_gen_slot(sid, nt);
                    st.cur_tok = nt;
                    st.cur_pos++;
                    std::ostringstream os;
                    os << "{\"event\":\"token\",\"idx\":" << st.generated << ",\"id\":" << nt
                       << ",\"ms\":" << step_ms << ",\"batch\":" << B << "}\n";
                    std::string msg = os.str();
                    st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
                    st.generated++;
                    if (nt == 2) st.hit_eos = true;
                    if (!st.client_ok || st.hit_eos || st.generated >= st.max_tokens) finish_slot(st);
                } else {
                    int accepted = 0, bonus = 0;
                    if (!st.use_sampling) {
                        for (int k = 0; k < kd; k++) {
                            if (t5s[bt + k].ids[0] == drafts[sid][k]) accepted++;
                            else break;
                        }
                        bonus = t5s[bt + accepted].ids[0];
                    } else {
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        bool rejected = false;
                        for (int k = 0; k < kd; k++) {
                            FullVocabDist p_k = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(bt + k) * VOCAB_SIZE, VOCAB_SIZE, st.sp);
                            double pk = static_cast<double>(p_k.prob_of(drafts[sid][k]));
                            double qk = std::max(1e-30, static_cast<double>(q_dists[sid][k].prob_of(drafts[sid][k])));
                            if (u01(st.rng) <= pk / qk) accepted++;
                            else {
                                bonus = sample_residual_full_dist(p_k, q_dists[sid][k], st.rng);
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            FullVocabDist p_last = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(bt + kd) * VOCAB_SIZE, VOCAB_SIZE, st.sp);
                            bonus = sample_from_full_dist(p_last, st.rng);
                        }
                    }
                    st.mtp_cycles++;
                    st.mtp_accepted_drafts += accepted;
                    st.mtp_total_drafts += kd;
                    int ne = 0;
                    for (int k = 0; k < accepted; k++) emit_toks[sid][ne++] = drafts[sid][k];
                    emit_toks[sid][ne++] = bonus;
                    n_emit_s[sid] = ne;

                    if (accepted < kd) driver_restore_gdp_slot(sid, accepted);
                    st.cur_pos += ne;
                    st.cur_tok = bonus;

                    for (int e = 0; e < ne && st.generated < st.max_tokens && st.client_ok; e++) {
                        int tid = emit_toks[sid][e];
                        if (st.has_pen) driver_inc_pen_gen_slot(sid, tid);
                        std::ostringstream os;
                        os << "{\"event\":\"token\",\"idx\":" << st.generated << ",\"id\":" << tid
                           << ",\"ms\":" << (step_ms / ne) << ",\"batch\":" << B << ",\"mtp_acc\":" << accepted << "}\n";
                        std::string msg = os.str();
                        st.client_ok = try_send_all(st.cli, msg.data(), msg.size());
                        st.generated++;
                        if (tid == 2) { st.hit_eos = true; break; }
                    }
                    if (!st.client_ok || st.hit_eos || st.generated >= st.max_tokens) {
                        n_emit_s[sid] = 0;
                        finish_slot(st);
                    }
                }
            }

            // ONE SINGLE batched post-verify MTP KV update + next draft1 prediction across all surviving MTP slots!
            int p_toks[MAX_MULTI_T]{};
            uint8_t p_sids[MAX_MULTI_T]{};
            int p_pos[MAX_MULTI_T]{};
            int p_emit_idx[MAX_CONC_SLOTS]{};
            int p_emit_sid[MAX_CONC_SLOTS]{};
            int p_T = 0, p_n_out = 0;
            bool p_any_samp = false;
            for (int sid : dec_sids) {
                ActiveSlot& st = slots[sid];
                if (!st.active || !st.mtp_active || n_emit_s[sid] <= 0) continue;
                int ne = n_emit_s[sid];
                if (st.mtp_pos + ne + 1 >= st.mtp_kv_limit) {
                    st.mtp_active = false;
                    st.mtp_did_fallback = true;
                    std::ostringstream fb;
                    fb << "{\"event\":\"mtp_fallback\",\"reason\":\"mtp_kv_limit\",\"generated\":" << st.generated
                       << ",\"mtp_pos\":" << (st.mtp_pos + ne) << ",\"mtp_kv_limit\":" << st.mtp_kv_limit << "}\n";
                    std::string fbs = fb.str();
                    st.client_ok = try_send_all(st.cli, fbs.data(), fbs.size());
                    continue;
                }
                int bt = base_t[sid];
                for (int e = 0; e < ne; e++) {
                    p_toks[p_T] = emit_toks[sid][e];
                    p_sids[p_T] = static_cast<uint8_t>(sid);
                    p_pos[p_T] = st.mtp_pos + e;
                    check_cuda(cudaMemcpy(d_multi_h_in + static_cast<size_t>(p_T) * D_MODEL,
                                          d_ver_h_save + static_cast<size_t>(bt + e) * D_MODEL,
                                          D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp pvh");
                    p_T++;
                }
                p_emit_idx[p_n_out] = p_T - 1;
                p_emit_sid[p_n_out] = sid;
                p_n_out++;
                if (st.use_sampling) p_any_samp = true;
            }
            if (p_T > 0) {
                std::vector<Top5Pack> pt5;
                mtp_forward_multi(p_toks, d_multi_h_in, p_T, p_sids, p_pos, p_emit_idx, p_n_out,
                                  p_any_samp, flags_s, rep_s, pres_s, freq_s, pt5);
                for (int j = 0; j < p_n_out; j++) {
                    int sid = p_emit_sid[j];
                    ActiveSlot& st = slots[sid];
                    if (!st.use_sampling) st.draft1 = pt5[j].ids[0];
                    else {
                        st.draft1_dist = build_full_vocab_dist(h_full_logits.data() + static_cast<size_t>(j) * VOCAB_SIZE, VOCAB_SIZE, st.sp);
                        st.draft1 = sample_from_full_dist(st.draft1_dist, st.rng);
                    }
                    check_cuda(cudaMemcpy(d_slot_draft_h + static_cast<size_t>(sid) * D_MODEL,
                                          d_mtp_out_h + static_cast<size_t>(p_emit_idx[j]) * D_MODEL,
                                          D_MODEL * 2, cudaMemcpyDeviceToDevice), "ms cp pdh");
                    st.mtp_pos += n_emit_s[sid];
                }
            }
        };

        // Admit initial job into Slot 0
        if (!admit_to_slot(slots[0], 0, first_job)) {
            std::string err = "{\"error\":\"insufficient RAM for multi slot 0\"}\n";
            try_send_all(first_job.cli, err.data(), err.size());
            ::close(first_job.cli);
            cudaFree(d_slot_prev_h); cudaFree(d_slot_draft_h); cudaFree(d_multi_h_in); cudaFree(d_ver_h_save); cudaFree(d_cur_chunk_h);
            update_snap_phase("idle", 0, 0, 0);
            worker_busy.store(false, std::memory_order_release);
            return;
        }

        int prefill_rr = 0;
        while (true) {
            try_fill_free_slots();
            for (int sid = 0; sid < MAX_CONC_SLOTS; sid++) {
                if (slots[sid].active && !client_socket_alive(slots[sid].cli)) {
                    slots[sid].client_ok = false;
                    finish_slot(slots[sid]);
                }
            }
            try_fill_free_slots();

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
                // Round-robin 1 prefill chunk, then interleave 1 batched decode step across all decoding slots!
                int pick = pf_sids[prefill_rr % pf_sids.size()];
                prefill_rr++;
                update_snap_phase(n_act >= 2 ? "prefill_multi" : "prefill", slots[pick].prefill_off, slots[pick].n_prompt, tot_gen);
                run_prefill_chunk(slots[pick]);
                if (!dec_sids.empty()) {
                    std::vector<int> alive_dec;
                    for (int sid : dec_sids) if (slots[sid].active && slots[sid].prefill_done) alive_dec.push_back(sid);
                    if (!alive_dec.empty()) {
                        update_snap_phase("decode_interleaved", 0, 0, tot_gen);
                        run_batched_decode_step(alive_dec);
                    }
                }
            } else {
                update_snap_phase(n_act >= 2 ? "decode_multi" : "decode", 0, 0, tot_gen);
                run_batched_decode_step(dec_sids);
            }
        }

        cudaFree(d_slot_prev_h);
        cudaFree(d_slot_draft_h);
        cudaFree(d_multi_h_in);
        cudaFree(d_ver_h_save);
        cudaFree(d_cur_chunk_h);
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

        std::thread worker([&]() {
            while (true) {
                PendingJob job{-1, "", ""};
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    q_cv.wait(lk, [&]() { return !job_q.empty() || !running.load(); });
                    if (job_q.empty() && !running.load()) break;
                    job = std::move(job_q.front());
                    job_q.pop_front();
                }
                if (is_multi_eligible(job)) {
                    handle_multi_session(std::move(job), q_mu, job_q);
                } else {
                    handle_work_job(job.cli, job.op, job.line, srv);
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
            // Clear recv timeout before handing socket to worker thread
            timeval tv0{0, 0};
            setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));
            {
                std::lock_guard<std::mutex> lk(q_mu);
                job_q.push_back(PendingJob{cli, std::move(op), std::move(line)});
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
    int node = 0;
    std::string plan_path, shard_path, spark1_ip;
    bool enable_2way = false;
    bool cp2_sharded = false;
    int max_conc = 1;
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

    std::atomic<bool> monitor_stop{false};
    std::thread monitor([&]() {
        while (!monitor_stop.load()) {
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
    eng.load_plan(plan_path);
    eng.peer_fd = connect_peer_tcp(node, spark1_ip);
    eng.rdma.init(node, eng.peer_fd, 16ull << 20);
    eng.load_and_verify(shard_path);

    if (node == 1) eng.run_server();
    else eng.run_worker();

    monitor_stop.store(true);
    monitor.join();
    eng.cleanup();
    return 0;
}
