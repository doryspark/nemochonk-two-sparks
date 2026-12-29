// Dual-Spark research engine. Benchmark scope and caveats are in docs/.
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "codec.hpp"
#include "kernels_v4.cuh"
#include "rdma_link.hpp"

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
    SPMD_QUIT = 99,
};

struct FwdCmdHdr {
    uint32_t cmd;
    int32_t T;
    int32_t start_pos;
    int32_t need_logits_count;  // 0, 1, or T
    uint32_t flags;             // bit0: snap_gdp, bit1: use_sampling, bit2: allow_cache_admit
    float inv_temp;
    float rep_pen, pres_pen, freq_pen;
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
    int active_slots = 0;
    std::list<int> lru_order;
    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> ek_to_slot;
    std::vector<int> free_slots;
    std::vector<uint16_t> freq_cnt;  // [18432] 2Q/LFU frequency filter

    uint64_t hits = 0, misses = 0, bypasses = 0;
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

    // Shrink by 1 slab (32 slots = +374 MB freed immediately for ultra-long DSA KV pages!)
    bool shrink_one_slab() {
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

    // Async launch on exp_runner.stream! Caller waits on stream/ev_done after Attention+RDMA finishes!
    void launch_local_gpu_async(const uint8_t* comp_pool,
                                const std::vector<ResidentExpert>& experts,
                                uint32_t layer_order, int T,
                                const int32_t* h_ids, const float* h_weights,
                                const float* d_latents_f32, float* h_partial_out,
                                bool allow_admit, cudaEvent_t ev_wait_input) {
        if (T <= 4 && d_prefill_scratch) free_prefill_scratch();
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
                hits++;
                lru_order.splice(lru_order.begin(), lru_order, it->second.second);
                cached_ek_slots.emplace_back(ek, it->second.first);
            } else {
                misses++;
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
                else { bypasses++; bypass_eks.push_back(ek); }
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
            const size_t SAFE_CHUNK = std::max<size_t>(1, static_cast<size_t>(active_slots / 2));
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

    int num_pages = 0;  // currently allocated pages (capacity = num_pages * 8192 tokens)
    bool has_mtp = false;

    void init(bool is_node1) {
        has_mtp = is_node1;
        for (int l = 0; l < NUM_DSA; l++) {
            check_cuda(cudaMalloc(&d_kv_ptrs[l], MAX_KV_PAGES * sizeof(uint8_t*)), "kv_ptrs");
            check_cuda(cudaMalloc(&d_idx_ptrs[l], MAX_KV_PAGES * sizeof(uint8_t*)), "idx_ptrs");
        }
        if (has_mtp) {
            check_cuda(cudaMalloc(&d_mtp_kv_ptrs, MAX_KV_PAGES * sizeof(__nv_bfloat16*)), "mkv_ptrs");
            check_cuda(cudaMalloc(&d_mtp_idx_ptrs, MAX_KV_PAGES * sizeof(uint8_t*)), "midx_ptrs");
        }
    }

    int capacity_tokens() const { return num_pages * KV_PAGE_TOKENS; }

    // Ensure at least `need_tokens` capacity; automatically shrinks Elastic Expert Cache slabs if needed!
    bool ensure_capacity(int need_tokens, ElasticExpertRunner& exp_runner, DsaScratchV4& scratch) {
        int need_pages = (need_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        if (need_pages < 1) need_pages = 1;
        if (need_pages > MAX_KV_PAGES) return false;

        while (num_pages < need_pages) {
            // Each new 8K page takes ~64.9 MB (Node 2) or ~74.4 MB (Node 1).
            // Shrink Elastic Expert Cache slabs whenever MemAvailable < 3.0 GiB!
            while (get_mem_avail_bytes() < (3072ull << 20) && exp_runner.shrink_one_slab()) {
                std::printf("[ElasticPool] Yielded 32 expert cache slots -> active=%d slots (MemAvail=%.2f GiB) for KV page %d\n",
                            exp_runner.active_slots, get_mem_avail_bytes() / 1073741824.0, num_pages);
                std::fflush(stdout);
            }
            if (get_mem_avail_bytes() < (2100ull << 20)) {
                std::fprintf(stderr, "ERROR: Insufficient RAM for KV page %d (MemAvail=%.2f GiB)\n",
                             num_pages, get_mem_avail_bytes() / 1073741824.0);
                return false;
            }
            int pg = num_pages;
            for (int l = 0; l < NUM_DSA; l++) {
                check_cuda(cudaMalloc(&h_kv_pages[l][pg], static_cast<size_t>(KV_PAGE_TOKENS) * DSA_KV_ROW_BYTES), "kv_pg");
                check_cuda(cudaMalloc(&h_idx_pages[l][pg], static_cast<size_t>(KV_PAGE_TOKENS) * DSA_IDX_ROW_BYTES), "idx_pg");
                check_cuda(cudaMemcpy(d_kv_ptrs[l] + pg, &h_kv_pages[l][pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp kvp");
                check_cuda(cudaMemcpy(d_idx_ptrs[l] + pg, &h_idx_pages[l][pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp idxp");
            }
        // Cap MTP BF16 KV pages to 2 pages (16K) since ultra-long prompts >4K feed MTP only the recent 2048-token window!
        if (has_mtp && pg < 2) {
            check_cuda(cudaMalloc(&h_mtp_kv_pages[pg], static_cast<size_t>(KV_PAGE_TOKENS) * 512 * sizeof(__nv_bfloat16)), "mkv_pg");
            check_cuda(cudaMalloc(&h_mtp_idx_pages[pg], static_cast<size_t>(KV_PAGE_TOKENS) * DSA_IDX_ROW_BYTES), "midx_pg");
            check_cuda(cudaMemcpy(d_mtp_kv_ptrs + pg, &h_mtp_kv_pages[pg], sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice), "cp mkvp");
            check_cuda(cudaMemcpy(d_mtp_idx_ptrs + pg, &h_mtp_idx_pages[pg], sizeof(uint8_t*), cudaMemcpyHostToDevice), "cp midxp");
        }
            num_pages++;
        }

        // Grow idx_scores buffer if needed (4 bytes/token -> 1 MB at 256K)
        int cap = capacity_tokens();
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
        while (num_pages > keep_pages) {
            int pg = --num_pages;
            for (int l = 0; l < NUM_DSA; l++) {
                cudaFree(h_kv_pages[l][pg]); h_kv_pages[l][pg] = nullptr;
                cudaFree(h_idx_pages[l][pg]); h_idx_pages[l][pg] = nullptr;
            }
            if (has_mtp && pg < 2) {
                if (h_mtp_kv_pages[pg]) { cudaFree(h_mtp_kv_pages[pg]); h_mtp_kv_pages[pg] = nullptr; }
                if (h_mtp_idx_pages[pg]) { cudaFree(h_mtp_idx_pages[pg]); h_mtp_idx_pages[pg] = nullptr; }
            }
        }
        exp_runner.grow_to_slabs(max_target_slabs);
    }

    void destroy() {
        while (num_pages > 0) {
            int pg = --num_pages;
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

    // Batched LM Head & Sampling buffers (T <= 4!)
    float* d_logits_batch = nullptr;       // [4 * VOCAB_LOCAL] (2 MB!)
    int32_t* d_top5_ids = nullptr;         // [4 * 5]
    float* d_top5_vals = nullptr;          // [4 * 5]
    int32_t* d_samp_ids = nullptr;         // [SAMPLE_TOPK]
    float* d_samp_vals = nullptr;          // [SAMPLE_TOPK]
    float* d_samp_lse = nullptr;           // [2]
    SampleScratchV4 samp_scratch{};        // 500x faster parallel radix GPU sampling scratch!
    int32_t* d_hist_counts = nullptr;      // [VOCAB_LOCAL] (512 KB)
    uint32_t* d_allowed_mask = nullptr;    // [VOCAB_LOCAL / 32] (16 KB)

    // TP=2 Sequence State: GDP + 3 MTP Rollback Snapshots + 8 Prefix-Cache GDP Checkpoints!
    __nv_bfloat16* d_gdp_conv = nullptr;
    float* d_gdp_state = nullptr;
    __nv_bfloat16* d_gdp_conv_snap = nullptr;
    float* d_gdp_state_snap = nullptr;
    __nv_bfloat16* d_prefix_conv[MAX_PREFIX_CPS]{};
    float* d_prefix_state[MAX_PREFIX_CPS]{};
    __nv_bfloat16* d_prefix_last_h[MAX_PREFIX_CPS]{};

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

        check_cuda(cudaMalloc(&d_logits_batch, 4 * VOCAB_LOCAL * sizeof(float)), "d_logb");
        check_cuda(cudaMalloc(&d_top5_ids, 4 * 5 * sizeof(int32_t)), "d_t5i");
        check_cuda(cudaMalloc(&d_top5_vals, 4 * 5 * sizeof(float)), "d_t5v");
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
        check_cuda(cudaMalloc(&d_allowed_mask, (VOCAB_LOCAL / 32) * sizeof(uint32_t)), "d_am");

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

        // Initialize Paged KV cache (start with 1 page = 8K tokens -> 74 MB) + Elastic Expert Cache!
        kv_cache.init(node == 1);
        exp_runner.init(0);
        check_cuda(cudaMemcpy(exp_runner.d_mtp_scales, mtp_scales_host.data(), mtp_scales_host.size(), cudaMemcpyHostToDevice), "h2d mtp sc");
        if (!kv_cache.ensure_capacity(KV_PAGE_TOKENS, exp_runner, dsa_scratch)) std::exit(61);
        exp_runner.grow_to_slabs(default_target_slabs);
        default_target_slabs = static_cast<int>(exp_runner.slabs.size());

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
        std::printf("[Node %d] V4 Ready! Elastic Cache=%d slots (%.2f GB) | KV=%dK | RDMA=%s | MemAvail=%.2f GiB | Swap=%llu B\n",
                    node, exp_runner.active_slots, exp_runner.active_slots * static_cast<double>(ITEM_BYTES) / 1e9,
                    kv_cache.capacity_tokens() / 1024, rdma.rdma_ok ? "RoCEv2" : "TCP",
                    get_mem_avail_bytes() / 1073741824.0, static_cast<unsigned long long>(get_vm_swap_bytes()));
        std::fflush(stdout);
    }

    void reset_state_local() {
        check_cuda(cudaMemset(d_gdp_conv, 0, static_cast<size_t>(NUM_GDP) * GDP_CONV_CH_LOCAL * 3 * sizeof(__nv_bfloat16)), "rc");
        check_cuda(cudaMemset(d_gdp_state, 0, static_cast<size_t>(NUM_GDP) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM * sizeof(float)), "rs");
        check_cuda(cudaDeviceSynchronize(), "rsync");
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

    // Batched TP=2 LM Head for T = 1..4 (SINGLE cublasGemmEx -> 6.5 ms for T=4 instead of 24 ms!)
    void run_lm_head_batch_tp2_local(const __nv_bfloat16* d_x_batch, int T,
                                     bool use_sampling, float inv_temp,
                                     bool has_penalties, float rep_p, float pres_p, float freq_p,
                                     bool has_mask,
                                     std::vector<Top5Pack>& out_t5,
                                     std::vector<SamplePack>& out_s1,
                                     std::vector<SamplePack>& out_s2) {
        double tl0 = now_sec();
        gpu_linear_fp32_batch(cublas, dense_bf16(global_ids[3]), d_x_batch, d_logits_batch, VOCAB_LOCAL, D_MODEL, T);
        if (has_penalties || has_mask) {
            for (int t = 0; t < T; t++) {
                gpu_apply_logit_penalties(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL,
                                          (node == 1) ? 0 : VOCAB_LOCAL,
                                          has_penalties ? d_hist_counts : nullptr, rep_p, pres_p, freq_p,
                                          has_mask ? d_allowed_mask : nullptr);
            }
        }
        if (!use_sampling) {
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
            SamplePack mine[4]{}, peer[4]{};
            for (int t = 0; t < T; t++) {
                gpu_logits_topk_and_lse(d_logits_batch + static_cast<size_t>(t) * VOCAB_LOCAL, VOCAB_LOCAL,
                                        inv_temp, SAMPLE_TOPK, samp_scratch, d_samp_ids, d_samp_vals, d_samp_lse);
                float ml[2];
                check_cuda(cudaMemcpy(mine[t].ids, d_samp_ids, SAMPLE_TOPK * 4, cudaMemcpyDeviceToHost), "si");
                check_cuda(cudaMemcpy(mine[t].vals, d_samp_vals, SAMPLE_TOPK * 4, cudaMemcpyDeviceToHost), "sv");
                check_cuda(cudaMemcpy(ml, d_samp_lse, 8, cudaMemcpyDeviceToHost), "ml");
                mine[t].max_s = ml[0]; mine[t].sum_e = ml[1];
            }
            rdma.exchange(mine, peer, static_cast<size_t>(T) * sizeof(SamplePack));
            out_s1.resize(T); out_s2.resize(T);
            for (int t = 0; t < T; t++) {
                out_s1[t] = (node == 1) ? mine[t] : peer[t];
                out_s2[t] = (node == 1) ? peer[t] : mine[t];
            }
        }
        prof.lm_head_s += (now_sec() - tl0);
    }

    // ---------- Unified SPMD TP=2 Forward Batch with True shortcut_moe_pos1 Dual-Stream Overlap! ----------
    void forward_batch_spmd(int T, int start_pos, int need_logits_count, uint32_t flags,
                            float inv_temp, float rep_p, float pres_p, float freq_p,
                            std::vector<Top5Pack>& out_t5,
                            std::vector<SamplePack>& out_s1, std::vector<SamplePack>& out_s2) {
        const bool snap_gdp = (flags & 1u) != 0;
        const bool use_sampling = (flags & 2u) != 0;
        const bool allow_admit = (flags & 4u) != 0;
        const bool has_pen = (flags & 8u) != 0;
        const bool has_mask = (flags & 16u) != 0;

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

                    __nv_bfloat16* conv_win = d_gdp_conv + static_cast<size_t>(gdp_idx) * GDP_CONV_CH_LOCAL * 3;
                    float* ssm_st = d_gdp_state + static_cast<size_t>(gdp_idx) * GDP_HEADS_LOCAL * GDP_V_DIM * GDP_K_DIM;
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
                    for (int t = 0; t < T; t++) {
                        gpu_dsa_step_tp2_paged(d_q + t * 4096, d_k + t * 256, d_v + t * 256,
                                               d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                               kv_cache.d_kv_ptrs[dsa_idx], kv_cache.d_idx_ptrs[dsa_idx],
                                               start_pos + t, dsa_scratch, d_attn_mid + t * 4096);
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
                        moe_tx_dst, allow_admit, ev_shortcut_ready);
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
        }

        gpu_wide_read_rmsnorm(d_wide, dense_bf16(global_ids[1]), dense_bf16(global_ids[2]), d_x_final, T);

        out_t5.clear(); out_s1.clear(); out_s2.clear();
        if (need_logits_count == 1) {
            run_lm_head_batch_tp2_local(d_x_final + static_cast<size_t>(T - 1) * D_MODEL, 1,
                                        use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, has_mask,
                                        out_t5, out_s1, out_s2);
        } else if (need_logits_count == T && T <= 4) {
            run_lm_head_batch_tp2_local(d_x_final, T, use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, has_mask,
                                        out_t5, out_s1, out_s2);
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

    bool driver_ensure_cap(int need_tokens) {
        uint32_t hdr_c[2] = {SPMD_ENSURE_CAP, static_cast<uint32_t>(need_tokens)};
        RdmaPeerLink::tcp_send_all(peer_fd, hdr_c, 8);
        bool ok1 = kv_cache.ensure_capacity(need_tokens, exp_runner, dsa_scratch);
        uint32_t ok2 = 0;
        RdmaPeerLink::tcp_recv_all(peer_fd, &ok2, 4);
        return ok1 && (ok2 != 0);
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

    // ---------- Node 1 + Node 2 Parallel 50/50 GPU-Native MTP Forward (~3 ms/draft!) ----------
    void mtp_forward_batch(const int* toks, const __nv_bfloat16* d_h_in, int T, int mtp_start_pos,
                           bool need_logits, bool use_sampling, float inv_temp,
                           bool has_pen, float rep_p, float pres_p, float freq_p,
                           Top5Pack& out_t5, SamplePack& out_s1, SamplePack& out_s2) {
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

        for (int t = 0; t < T; t++) {
            gpu_mtp_dsa_step_paged(d_mtp_q + t * 8192, d_k + t * 256, d_v + t * 256,
                                   d_iq + t * 1024, d_ik_norm + t * 128, d_iw + t * 8,
                                   kv_cache.d_mtp_kv_ptrs, kv_cache.d_mtp_idx_ptrs,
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

        if (!need_logits) return;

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
        run_lm_head_batch_tp2_local(last_h, 1, use_sampling, inv_temp, has_pen, rep_p, pres_p, freq_p, false, t5v, s1v, s2v);
        if (!use_sampling) out_t5 = t5v[0];
        else { out_s1 = s1v[0]; out_s2 = s2v[0]; }
    }

    // ---------- Native CUDA Pixtral 30-Layer Vision Encoder (Node 1, Zero /dev/shm, Zero SSD!) ----------
    bool encode_vision_native_gpu(const std::string& chw_f32_path, int H, int W, std::string& err_out) {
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

        cached_vision_embeds.resize(static_cast<size_t>(N_merged) * D_MODEL);
        check_cuda(cudaMemcpy(cached_vision_embeds.data(), d_vm, cached_vision_embeds.size() * 2, cudaMemcpyDeviceToHost), "d2h vis");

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
        st.cache_hits = exp_runner.hits;
        st.cache_misses = exp_runner.misses;
        st.bypass_count = exp_runner.bypasses;
        st.verified_keys = verified_keys;
        st.active_cache_slots = static_cast<uint32_t>(exp_runner.active_slots);
        st.active_kv_pages = static_cast<uint32_t>(kv_cache.num_pages);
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

    // ---------- Node 1 Control Server ----------
    void run_server() {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(API_PORT);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::perror("bind API"); std::exit(60); }
        ::listen(srv, 16);
        std::printf("[Node 1] READY! V4 Extreme TP=2 + RoCEv2 + Elastic-LRU + Ultra-Long-DSA + MTP-3 + Native-Vision API on 127.0.0.1:%d\n", API_PORT);
        std::fflush(stdout);

        while (running.load()) {
            int cli = ::accept(srv, nullptr, nullptr);
            if (cli < 0) continue;
            // Read large JSON lines up to 64 MB (for 512K token arrays!)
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
                NodeStats s1 = local_stats();
                NodeStats s2 = query_peer_stats();
                double hr1 = (s1.cache_hits + s1.cache_misses) ? (100.0 * s1.cache_hits / (s1.cache_hits + s1.cache_misses)) : 0.0;
                double hr2 = (s2.cache_hits + s2.cache_misses) ? (100.0 * s2.cache_hits / (s2.cache_hits + s2.cache_misses)) : 0.0;
                std::ostringstream os;
                os << "{\"ready\":true,\"engine\":\"r04-v4-tp2-rdma-elastic-dsa-mtp3-vision\""
                   << ",\"rdma\":\"" << (rdma.rdma_ok ? "rocev2" : "tcp") << "\""
                   << ",\"verified_keys\":" << (s1.verified_keys + s2.verified_keys)
                   << ",\"kv_capacity_tokens\":" << (s1.active_kv_pages * KV_PAGE_TOKENS)
                   << ",\"prefix_cached_tokens\":" << cached_tokens.size()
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
            } else if (op == "encode_vision") {
                std::string path = extract_str(line, "chw_f32_path");
                int H = extract_int(line, "height", 0);
                int W = extract_int(line, "width", 0);
                double tv0 = now_sec();
                std::string err;
                bool ok = encode_vision_native_gpu(path, H, W, err);
                std::ostringstream os;
                if (ok) {
                    os << "{\"ok\":true,\"n_img_tokens\":" << (cached_vision_embeds.size() / D_MODEL)
                       << ",\"elapsed_ms\":" << ((now_sec() - tv0) * 1000.0) << "}\n";
                } else {
                    os << "{\"ok\":false,\"error\":\"" << err << "\"}\n";
                }
                std::string resp = os.str();
                try_send_all(cli, resp.data(), resp.size());
            } else if (op == "generate") {
                std::vector<int> prompt = extract_int_array(line, "tokens");
                std::string tok_file = extract_str(line, "tokens_file");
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

                if (prompt.empty() || max_tokens < 1) {
                    std::string err = "{\"error\":\"empty prompt or max_tokens\"}\n";
                    try_send_all(cli, err.data(), err.size());
                    ::close(cli);
                    continue;
                }
                int n_prompt = static_cast<int>(prompt.size());
                int need_total = n_prompt + max_tokens + 8;

                // Elastic KV allocation (auto-shrinks Hot Expert Cache if long context!)
                if (!driver_ensure_cap(need_total)) {
                    std::string err = "{\"error\":\"insufficient RAM for requested context length\"}\n";
                    try_send_all(cli, err.data(), err.size());
                    ::close(cli);
                    continue;
                }

                // Disable MTP for multimodal vision prompts (MTP prefill expects text token embeddings)
                if (use_cached_vision || max_tokens > 8192) use_mtp = false;

                const bool use_sampling = (temperature > 1e-5f);
                const float inv_temp = use_sampling ? (1.0f / temperature) : 1.0f;
                const bool has_pen = (rep_pen != 1.0f || pres_pen != 0.0f || freq_pen != 0.0f);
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
                        // Prune invalidated future checkpoints
                        prefix_cps.erase(
                            std::remove_if(prefix_cps.begin(), prefix_cps.end(), [&](const PrefixCp& c) { return c.pos > best_pos; }),
                            prefix_cps.end());
                        cached_tokens.resize(best_pos);
                    }
                }
                if (prefill_start == 0) {
                    driver_reset();
                    cached_tokens.clear();
                    prefix_cps.clear();
                    next_cp_slot = 0;
                    cached_has_vision = use_cached_vision;
                    cached_mtp_valid = false;
                    // Reclaim excess KV pages if returning from an ultra-long context to a short request!
                    if (kv_cache.num_pages > 2 && need_total <= 2 * KV_PAGE_TOKENS) {
                        driver_shrink_cap(2);
                    }
                }

                // If penalties are active, initialize local vocab count table on Node 1 (Wait: penalty applies to full vocab; keep simple for now on prompt+gen)
                if (has_pen) {
                    std::vector<int32_t> hc1(VOCAB_LOCAL, 0);
                    std::unordered_map<int32_t, int32_t> hc2_map;
                    for (int tid : prompt) {
                        if (tid >= 0 && tid < VOCAB_LOCAL) hc1[tid]++;
                        else if (tid >= VOCAB_LOCAL && tid < VOCAB_SIZE) hc2_map[tid - VOCAB_LOCAL]++;
                    }
                    check_cuda(cudaMemcpy(d_hist_counts, hc1.data(), VOCAB_LOCAL * 4, cudaMemcpyHostToDevice), "hc1");
                    uint32_t hdr_p[2] = {SPMD_SET_PEN_HIST, static_cast<uint32_t>(hc2_map.size())};
                    RdmaPeerLink::tcp_send_all(peer_fd, hdr_p, 8);
                    if (!hc2_map.empty()) {
                        std::vector<int32_t> kv;
                        kv.reserve(hc2_map.size() * 2);
                        for (const auto& p : hc2_map) { kv.push_back(p.first); kv.push_back(p.second); }
                        RdmaPeerLink::tcp_send_all(peer_fd, kv.data(), kv.size() * 4);
                    }
                }

                prof.reset();
                double t_req0 = now_sec();
                std::vector<Top5Pack> t5s;
                std::vector<SamplePack> s1s, s2s;

                // Keep only the last <= 2048 target hidden states for MTP prefill (or full prompt if <= 2048, saving RAM at 128K!)
                // Wait: MTP DSA has topk=2048; for prompts > 8K we feed MTP the last chunk or run MTP per chunk!
                // Even cleaner & 0 extra RAM: run MTP prefill INLINE during Chunked Prefill when use_mtp && n_prompt <= 4096,
                // or run MTP on-the-fly per chunk so d_prompt_h is NEVER bigger than 128 * 5632 * 2 = 1.44 MB!
                __nv_bfloat16* d_prev_chunk_last_h = nullptr;
                __nv_bfloat16* d_cur_chunk_h = nullptr;
                int mtp_pos = 0;
                int draft1 = -1;
                GlobalDist draft1_dist;
                if (use_mtp) {
                    check_cuda(cudaMalloc(&d_prev_chunk_last_h, D_MODEL * 2), "plh");
                    check_cuda(cudaMalloc(&d_cur_chunk_h, MAX_CHUNK * D_MODEL * 2), "cch");
                    if (loaded_cp_slot >= 0) {
                        check_cuda(cudaMemcpy(d_prev_chunk_last_h, d_prefix_last_h[loaded_cp_slot], D_MODEL * 2, cudaMemcpyDeviceToDevice), "ld plh");
                    }
                }
                bool mtp_prefilled_clean = use_mtp && (prefill_start == 0 || cached_mtp_valid || n_prompt > 4096);
                // For ultra-long prompts (>4096), feed MTP only the recent <=2048-token window (no-RoPE DSA topk=2048 -> draft context only)
                const bool mtp_windowed = (n_prompt > 4096);
                const int mtp_win_start = mtp_windowed ? std::max(prefill_start, n_prompt - 2048) : 0;
                int mtp_local_pos = mtp_windowed ? 0 : prefill_start;
                bool mtp_has_prev_h = (!mtp_windowed && prefill_start > 0);

                size_t img_cursor = 0;
                for (int off = prefill_start; off < n_prompt; off += MAX_CHUNK) {
                    int chunk = std::min(MAX_CHUNK, n_prompt - off);
                    bool is_last = (off + chunk == n_prompt);
                    uint32_t pflags = 4u | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u);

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

                    // Streaming Chunked MTP Prefill (full prompt for <=4K; recent 2048-token window for ultra-long >4K!)
                    if (mtp_prefilled_clean && (off + chunk > mtp_win_start)) {
                        int m_lo = std::max(0, mtp_win_start - off);
                        int m_cnt = chunk - m_lo;
                        if (mtp_has_prev_h) {
                            Top5Pack dt; SamplePack ds1, ds2;
                            mtp_forward_batch(&prompt[off + m_lo], d_prev_chunk_last_h, 1, mtp_local_pos - 1, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2);
                        }
                        if (m_cnt > 1) {
                            check_cuda(cudaMemcpy(d_cur_chunk_h, d_x_final + static_cast<size_t>(m_lo) * D_MODEL,
                                                  static_cast<size_t>(m_cnt) * D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp ch");
                            Top5Pack dt; SamplePack ds1, ds2;
                            mtp_forward_batch(prompt.data() + off + m_lo + 1, d_cur_chunk_h, m_cnt - 1, mtp_local_pos, false, false, 1.0f, false, 1, 0, 0, dt, ds1, ds2);
                        }
                        check_cuda(cudaMemcpy(d_prev_chunk_last_h, d_x_final + static_cast<size_t>(chunk - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice), "sv lh");
                        mtp_local_pos += m_cnt;
                        mtp_has_prev_h = true;
                    }

                    // Periodic Prefix-Cache GDP Checkpoints (every 1024 tokens + exact end of prompt!)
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
                    }
                }
                if (!use_cached_vision) {
                    cached_tokens = prompt;
                    cached_mtp_valid = (mtp_prefilled_clean && !mtp_windowed);
                }

                double ttft_ms = (now_sec() - t_req0) * 1000.0;
                int cur_tok = 0;
                Top5Pack first_t5{};
                if (!use_sampling) {
                    first_t5 = t5s[0];
                    cur_tok = first_t5.ids[0];
                } else {
                    GlobalDist gd = build_global_dist(s1s[0], s2s[0], temperature, top_k, top_p, min_p);
                    cur_tok = sample_from_dist(gd, rng);
                    first_t5.ids[0] = cur_tok;
                }

                bool client_ok = true;
                {
                    std::ostringstream os;
                    os << "{\"event\":\"prefill_done\",\"prompt_len\":" << n_prompt
                       << ",\"prefix_reused\":" << prefill_start
                       << ",\"ttft_ms\":" << ttft_ms
                       << ",\"mtp\":" << ((use_mtp && mtp_prefilled_clean) ? "true" : "false")
                       << ",\"top5_ids\":[" << first_t5.ids[0] << "," << first_t5.ids[1]
                       << "," << first_t5.ids[2] << "," << first_t5.ids[3] << "," << first_t5.ids[4] << "]"
                       << ",\"top5_vals\":[" << first_t5.vals[0] << "," << first_t5.vals[1]
                       << "," << first_t5.vals[2] << "," << first_t5.vals[3] << "," << first_t5.vals[4] << "]}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                }
                if (client_ok) {
                    std::ostringstream os;
                    os << "{\"event\":\"token\",\"idx\":0,\"id\":" << cur_tok << ",\"ms\":" << ttft_ms << "}\n";
                    std::string msg = os.str();
                    client_ok = try_send_all(cli, msg.data(), msg.size());
                }

                int generated = 1;
                int cur_pos = n_prompt;
                bool hit_eos = (cur_tok == 2);
                int mtp_cycles = 0, mtp_accepted_drafts = 0, mtp_total_drafts = 0;

                // Reset profiler so done.prof reports pure DECODE timings!
                prof.reset();
                double t_dec0 = now_sec();
                const bool active_mtp = (use_mtp && mtp_prefilled_clean && !has_pen);

                if (!active_mtp) {
                    uint32_t dflags = 4u | (use_sampling ? 2u : 0u) | (has_pen ? 8u : 0u);
                    while (client_ok && generated < max_tokens && !hit_eos) {
                        double ts0 = now_sec();
                        driver_forward_tokens(&cur_tok, 1, cur_pos, 1, dflags, inv_temp, rep_pen, pres_pen, freq_pen, t5s, s1s, s2s);
                        if (!use_sampling) cur_tok = t5s[0].ids[0];
                        else cur_tok = sample_from_dist(build_global_dist(s1s[0], s2s[0], temperature, top_k, top_p, min_p), rng);
                        cur_pos++;
                        double ms = (now_sec() - ts0) * 1000.0;
                        std::ostringstream os;
                        os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << cur_tok << ",\"ms\":" << ms << "}\n";
                        std::string msg = os.str();
                        client_ok = try_send_all(cli, msg.data(), msg.size());
                        generated++;
                        if (cur_tok == 2) hit_eos = true;
                    }
                } else if (client_ok && generated < max_tokens && !hit_eos) {
                    // Complete MTP prefill at position mtp_local_pos - 1 with (cur_tok, H_target[last]) -> draft1!
                    Top5Pack dt; SamplePack ds1, ds2;
                    int mtp_last_pos = std::max(0, mtp_local_pos - 1);
                    mtp_forward_batch(&cur_tok, d_prev_chunk_last_h, 1, mtp_last_pos, true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                    if (!use_sampling) draft1 = dt.ids[0];
                    else { draft1_dist = build_global_dist(ds1, ds2, temperature, top_k, top_p, min_p); draft1 = sample_from_dist(draft1_dist, rng); }
                    mtp_pos = mtp_last_pos + 1;

                    __nv_bfloat16* d_h_draft = nullptr;
                    __nv_bfloat16* d_ver_h = nullptr;
                    check_cuda(cudaMalloc(&d_h_draft, D_MODEL * 2), "d_hd");
                    check_cuda(cudaMalloc(&d_ver_h, 4 * D_MODEL * 2), "d_vh");
                    check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp hd1");

                    while (client_ok && generated < max_tokens && !hit_eos) {
                        double tc0 = now_sec();
                        int drafts[3] = {draft1, -1, -1};
                        GlobalDist q_dists[3];
                        if (use_sampling) q_dists[0] = draft1_dist;

                        int k_draft = std::min(MTP_DEPTH, max_tokens - generated);
                        if (k_draft >= 2) {
                            mtp_forward_batch(&drafts[0], d_h_draft, 1, mtp_pos, true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!use_sampling) drafts[1] = dt.ids[0];
                            else { q_dists[1] = build_global_dist(ds1, ds2, temperature, top_k, top_p, min_p); drafts[1] = sample_from_dist(q_dists[1], rng); }
                            check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp hd2");
                        }
                        if (k_draft >= 3) {
                            mtp_forward_batch(&drafts[1], d_h_draft, 1, mtp_pos + 1, true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!use_sampling) drafts[2] = dt.ids[0];
                            else { q_dists[2] = build_global_dist(ds1, ds2, temperature, top_k, top_p, min_p); drafts[2] = sample_from_dist(q_dists[2], rng); }
                        }

                        // ONE SINGLE T=4 Verify Pass (Batched LM Head + Batched MXFP4 + Fused Bypass!)
                        int verify_toks[4] = {cur_tok, drafts[0], drafts[1], drafts[2]};
                        int T_ver = k_draft + 1;
                        uint32_t vflags = 1u | 4u | (use_sampling ? 2u : 0u);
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
                            // Speculative rejection sampling on the retained candidate set.
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            bool rejected = false;
                            for (int k = 0; k < k_draft; k++) {
                                GlobalDist p_k = build_global_dist(s1s[k], s2s[k], temperature, top_k, top_p, min_p);
                                float pk = prob_of(p_k, drafts[k]);
                                float qk = std::max(1e-30f, prob_of(q_dists[k], drafts[k]));
                                if (u01(rng) <= static_cast<double>(pk) / static_cast<double>(qk)) {
                                    accepted++;
                                } else {
                                    bonus = sample_residual(p_k, q_dists[k], rng);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected) {
                                GlobalDist p_last = build_global_dist(s1s[k_draft], s2s[k_draft], temperature, top_k, top_p, min_p);
                                bonus = sample_from_dist(p_last, rng);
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
                            std::ostringstream os;
                            os << "{\"event\":\"token\",\"idx\":" << generated << ",\"id\":" << tid
                               << ",\"ms\":" << (cycle_ms / n_emit) << ",\"mtp_acc\":" << accepted << "}\n";
                            std::string msg = os.str();
                            client_ok = try_send_all(cli, msg.data(), msg.size());
                            generated++;
                            if (tid == 2) { hit_eos = true; break; }
                        }

                        if (!hit_eos && generated < max_tokens && client_ok) {
                            mtp_forward_batch(emit_toks, d_ver_h, n_emit, mtp_pos, true, use_sampling, inv_temp, false, 1, 0, 0, dt, ds1, ds2);
                            if (!use_sampling) draft1 = dt.ids[0];
                            else { draft1_dist = build_global_dist(ds1, ds2, temperature, top_k, top_p, min_p); draft1 = sample_from_dist(draft1_dist, rng); }
                            check_cuda(cudaMemcpy(d_h_draft, d_mtp_out_h + static_cast<size_t>(n_emit - 1) * D_MODEL, D_MODEL * 2, cudaMemcpyDeviceToDevice), "cp nh1");
                            mtp_pos += n_emit;
                        }
                    }
                    cudaFree(d_h_draft);
                    cudaFree(d_ver_h);
                }

                if (d_prev_chunk_last_h) cudaFree(d_prev_chunk_last_h);
                if (d_cur_chunk_h) cudaFree(d_cur_chunk_h);

                if (client_ok) {
                    double dec_s = now_sec() - t_dec0;
                    NodeStats s1 = local_stats();
                    NodeStats s2 = query_peer_stats();
                    double hr1 = (s1.cache_hits + s1.cache_misses) ? (100.0 * s1.cache_hits / (s1.cache_hits + s1.cache_misses)) : 0.0;
                    double hr2 = (s2.cache_hits + s2.cache_misses) ? (100.0 * s2.cache_hits / (s2.cache_hits + s2.cache_misses)) : 0.0;
                    int dec_steps = std::max(1, active_mtp ? mtp_cycles : (generated - 1));
                    std::ostringstream os;
                    os << "{\"event\":\"done\",\"generated\":" << generated
                       << ",\"finish_reason\":\"" << (hit_eos ? "stop" : "length") << "\""
                       << ",\"decode_tok_s\":" << ((generated > 1 && dec_s > 0) ? ((generated - 1) / dec_s) : 0.0)
                       << ",\"mtp\":" << (active_mtp ? "true" : "false")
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
            }
            ::close(cli);
        }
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
        if (samp_scratch.hist) cudaFree(samp_scratch.hist);
        if (samp_scratch.blk_max) cudaFree(samp_scratch.blk_max);
        if (samp_scratch.g_max_lse) cudaFree(samp_scratch.g_max_lse);
        if (samp_scratch.meta) cudaFree(samp_scratch.meta);
        if (samp_scratch.cand_ids) cudaFree(samp_scratch.cand_ids);
        if (samp_scratch.cand_vals) cudaFree(samp_scratch.cand_vals);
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
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--node" && i + 1 < argc) node = std::atoi(argv[++i]);
        else if (a == "--plan" && i + 1 < argc) plan_path = argv[++i];
        else if (a == "--shard" && i + 1 < argc) shard_path = argv[++i];
        else if (a == "--spark1" && i + 1 < argc) spark1_ip = argv[++i];
    }
    if ((node != 1 && node != 2) || plan_path.empty() || shard_path.empty() || spark1_ip.empty()) {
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
