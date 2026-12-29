#pragma once
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <chrono>
// Peer transport on a dedicated RoCE v2 link. RDMA setup is required.
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <fstream>
#include <string>
#include <ifaddrs.h>
#include <net/if.h>
#include "watch.hpp"

namespace nc422 {

// The entry of a RoCE device that is meant: version 2 with the IPv4 address of its own network interface. NC422_GID (a number) goes first. Ends the program when there is none or more than one: a wrong entry can work today and break after a restart of the network.
inline int gid_of(const char* dev) {
    if (const char* g = std::getenv("NC422_GID"); g && *g) { if (std::strspn(g, "0123456789") != std::strlen(g) || std::strtoul(g, nullptr, 10) > 255) { std::fprintf(stderr, "NC422_GID must be a number\n"); std::exit(2); } return std::atoi(g); }
    const std::string p = std::string("/sys/class/infiniband/") + dev + "/ports/1/"; auto line = [&](const std::string& f) { std::ifstream i(p + f); std::string s; std::getline(i, s); return s; };
    int found = -1, n = 0;
    for (int wait = 0; wait < 60; wait++, usleep(1000000)) {      // the network may be coming back just now
    ifaddrs* l = nullptr; getifaddrs(&l); n = 0;
    for (int i = 0; i < 256; i++) {
        const std::string type = line("gid_attrs/types/" + std::to_string(i)); if (type != "RoCE v2") continue; const std::string gid = line("gids/" + std::to_string(i)), net = line("gid_attrs/ndevs/" + std::to_string(i));
        if (gid.rfind("0000:0000:0000:0000:0000:ffff:", 0) != 0 || gid.size() != 39) continue; const uint32_t ip = static_cast<uint32_t>(std::stoul(gid.substr(30, 4) + gid.substr(35, 4), nullptr, 16));
        for (const ifaddrs* a = l; a; a = a->ifa_next) if (a->ifa_addr && a->ifa_addr->sa_family == AF_INET && net == a->ifa_name && ntohl(reinterpret_cast<const sockaddr_in*>(a->ifa_addr)->sin_addr.s_addr) == ip) { found = i; n++; break; }
    }
    if (l) freeifaddrs(l);
    if (n) break;
    }
    if (n != 1) { std::fprintf(stderr, "FATAL: %d entries of the RoCE device %s are version 2 with the IPv4 address of its interface, exactly one is needed (look at %sgids, or set NC422_GID)\n", n, dev, p.c_str()); std::exit(2); }
    return found;
}

struct RdmaHandshakeMsg {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t raddr;
    uint8_t gid[16];
};

// Second path to the same peer (the network card is attached through two PCIe links, each with its own RoCE device). Large messages are split over both.
struct RdmaRail {
    ibv_context* ctx = nullptr; ibv_pd* pd = nullptr; ibv_cq *scq = nullptr, *rcq = nullptr; ibv_qp* qp = nullptr; ibv_mr *tx = nullptr, *rx = nullptr;
    uint64_t raddr = 0; uint32_t rkey = 0; bool ok = false;
    void post_recv() { ibv_recv_wr w{}, *bad = nullptr; if (ibv_post_recv(qp, &w, &bad) != 0) { std::perror("rail recv"); std::exit(43); } }
    // local part; me = handshake record for the peer
    bool open(const char* name, int gid_idx, uint8_t* tb, uint8_t* rb, size_t bytes, uint32_t psn, RdmaHandshakeMsg& me, ibv_mtu& mtu) {
        int n = 0; ibv_device** l = ibv_get_device_list(&n); ibv_device* d = nullptr;
        for (int i = 0; l && i < n; i++) if (std::strcmp(ibv_get_device_name(l[i]), name) == 0) d = l[i];
        if (d) ctx = ibv_open_device(d);
        if (l) ibv_free_device_list(l);
        ibv_port_attr pa{}; ibv_gid g{};
        if (!ctx || ibv_query_port(ctx, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE || ibv_query_gid(ctx, 1, gid_idx, &g) != 0) return false;
        mtu = pa.active_mtu; pd = ibv_alloc_pd(ctx); scq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0); rcq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!pd || !scq || !rcq) return false;
        ibv_qp_init_attr q{}; q.send_cq = scq; q.recv_cq = rcq; q.qp_type = IBV_QPT_RC; q.cap.max_send_wr = q.cap.max_recv_wr = 128; q.cap.max_send_sge = q.cap.max_recv_sge = 1;
        const int ac = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE; qp = ibv_create_qp(pd, &q); tx = ibv_reg_mr(pd, tb, bytes, ac); rx = ibv_reg_mr(pd, rb, bytes, ac);
        if (!qp || !tx || !rx) return false;
        me.qpn = qp->qp_num; me.psn = psn; me.rkey = rx->rkey; me.raddr = reinterpret_cast<uint64_t>(rb); std::memcpy(me.gid, g.raw, 16); return true;
    }
    bool connect(const RdmaHandshakeMsg& p, uint32_t psn, int gid_idx, ibv_mtu mtu) {
        raddr = p.raddr; rkey = p.rkey;
        ibv_qp_attr a{}; a.qp_state = IBV_QPS_INIT; a.port_num = 1; a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return false;
        a = ibv_qp_attr{}; a.qp_state = IBV_QPS_RTR; a.path_mtu = mtu; a.dest_qp_num = p.qpn; a.rq_psn = p.psn; a.max_dest_rd_atomic = 4; a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1; a.ah_attr.port_num = 1; a.ah_attr.grh.sgid_index = gid_idx; a.ah_attr.grh.hop_limit = 1; std::memcpy(a.ah_attr.grh.dgid.raw, p.gid, 16);
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) return false;
        a = ibv_qp_attr{}; a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = psn; a.max_rd_atomic = 4;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) return false;
        for (int i = 0; i < 64; i++) post_recv();
        return ok = true;
    }
    void close() {
        ok = false; if (qp) ibv_destroy_qp(qp); if (tx) ibv_dereg_mr(tx); if (rx) ibv_dereg_mr(rx); if (scq) ibv_destroy_cq(scq); if (rcq) ibv_destroy_cq(rcq); if (pd) ibv_dealloc_pd(pd); if (ctx) ibv_close_device(ctx);
        *this = RdmaRail{};
    }
};

struct RdmaPeerLink {
    RdmaRail rail2;                                       // optional, NC422_RDMA_DEVICE2
    size_t split_min = 65536;                             // messages of at least this size use both paths
    int node = 0;
    int tcp_fd = -1;
    bool rdma_ok = false;

    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* scq = nullptr;
    ibv_cq* rcq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* tx_mr = nullptr;
    ibv_mr* rx_mr = nullptr;

    static constexpr uint32_t SLOTS = 4;                  // exchange n uses slot n % SLOTS on both sides
    uint8_t* tx_base = nullptr;  // SLOTS * buf_bytes
    uint8_t* rx_base = nullptr;  // SLOTS * buf_bytes
    size_t buf_bytes = 0;        // per-slot capacity (e.g., 16 MiB)

    uint64_t peer_raddr = 0;
    uint32_t peer_rkey = 0;
    uint32_t seq_id = 0;

    // Convenience pointers to the CURRENT slot for zero-copy callers
    inline uint8_t* cur_tx() const { return tx_base + (seq_id % SLOTS) * buf_bytes; }
    inline uint8_t* last_rx() const { return rx_base + ((seq_id - 1u) % SLOTS) * buf_bytes; }

    static void tcp_send_all(int fd, const void* buf, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        while (n > 0) {
            ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
            if (w <= 0) { std::perror("tcp_send_all"); std::exit(41); }
            p += w; n -= static_cast<size_t>(w); tcp_tx += static_cast<uint64_t>(w);
        }
    }

    // R09: commands of node 1 can travel as an exchange (some us) instead of over the network stack (some 300 us). A box is valid only for the exchange that is due next (seq), and
    // only after all bytes that node 1 sent before it over TCP have been read (tcp): commands keep their order.
    struct CmdBox { uint64_t magic, tcp; uint32_t seq, bytes; uint64_t pad; };                // 32 bytes, then the command
    static constexpr uint64_t BOX = 0x4e43523039434d44ull;
    static inline uint64_t tcp_tx = 0, tcp_rx = 0;                    // bytes sent to and received from the peer
    int stash = 0;                                                    // completions of the receive queue taken by arrived()
    // One look at a completion queue: 1 something is done, 0 not yet. A negative answer means that the queue itself cannot be read; up to g3 it counted as "done", and old bytes would have been taken for new ones
    static int cq_poll(ibv_cq* cq, ibv_wc* wc) { const int n = ibv_poll_cq(cq, 1, wc); if (n < 0) { std::fprintf(stderr, "FATAL: the completion queue cannot be read (%d)\n", n); std::exit(54); } return n; }
    bool arrived() {
        if (stash) return true;
        ibv_wc wc{}; if (!rdma_ok || cq_poll(rcq, &wc) == 0) return false;
        if (wc.status != IBV_WC_SUCCESS) { std::fprintf(stderr, "RDMA rcq err %d\n", wc.status); std::exit(54); }
        stash++; return true;
    }
    // node 2: the command waiting in the next exchange, or null
    const uint8_t* boxed() {
        if (!arrived()) return nullptr;
        const uint8_t* p = rx_base + (seq_id % SLOTS) * buf_bytes; CmdBox b; std::memcpy(&b, p, sizeof(b));
        return b.magic == BOX && b.seq == seq_id && b.tcp == tcp_rx ? p + sizeof(CmdBox) : nullptr;
    }
    // node 1: command of n bytes, already written to cur_tx() + 32 by the caller
    void send_boxed(size_t n) { const CmdBox b{BOX, tcp_tx, seq_id, static_cast<uint32_t>(n), 0}; std::memcpy(cur_tx(), &b, sizeof(b)); exchange_asymmetric_chunk(nullptr, sizeof(b) + n, nullptr, 0); }
    // node 2: until a command is there, over either way (true: boxed). Busy for `sec`, then looking once per ms.
    bool wait_command(int fd, double sec) {
        const auto t0 = std::chrono::steady_clock::now(); bool busy = true;
        for (;;) {
            if (boxed()) return true;
            char c; const ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return false;      // data, end of the connection, or an error: the reader deals with it
            if (busy) busy = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec;
            else { pollfd q{fd, POLLIN, 0}; ::poll(&q, 1, 1); }
        }
    }
    // wait for data without sleeping, for at most `sec`; a blocking recv follows
    static void tcp_spin(int fd, double sec) {
        char b; const auto t0 = std::chrono::steady_clock::now();
        while (::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > sec) return;
    }
    static void tcp_recv_all(int fd, void* buf, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(buf); tcp_spin(fd, 0.002);
        while (n > 0) {
            ssize_t r = ::recv(fd, p, n, MSG_WAITALL);
            if (r <= 0) { std::perror("tcp_recv_all"); std::exit(42); }
            p += r; n -= static_cast<size_t>(r); tcp_rx += static_cast<uint64_t>(r);
        }
        watch.beat();
    }

    void post_empty_recv() {
        ibv_recv_wr rwr{}, *bad = nullptr;
        rwr.wr_id = 1;
        if (ibv_post_recv(qp, &rwr, &bad) != 0) { std::perror("ibv_post_recv"); std::exit(43); }
    }

    bool init(int node_id, int peer_tcp_fd, size_t slot_bytes = (16ull << 20)) {
        node = node_id;
        tcp_fd = peer_tcp_fd;
        buf_bytes = slot_bytes;

        const char* want_dev = std::getenv("NC422_RDMA_DEVICE");
        if (!want_dev) { std::fprintf(stderr, "Set NC422_RDMA_DEVICE on each node.\n"); std::exit(2); }
        int num_dev = 0;
        ibv_device** dev_list = ibv_get_device_list(&num_dev);
        ibv_device* dev = nullptr;
        if (dev_list) {
            for (int i = 0; i < num_dev; i++) {
                if (std::strcmp(ibv_get_device_name(dev_list[i]), want_dev) == 0) { dev = dev_list[i]; break; }
            }
        }
        bool local_ok = (dev != nullptr);
        const int gid_idx = gid_of(want_dev);
        ibv_port_attr pattr{};
        ibv_gid my_gid{};

        if (local_ok) {
            ctx = ibv_open_device(dev);
            if (!ctx || ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) local_ok = false;
        }
        if (local_ok && ibv_query_gid(ctx, 1, gid_idx, &my_gid) != 0) local_ok = false;
        if (local_ok) {
            pd = ibv_alloc_pd(ctx);
            scq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
            rcq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
            if (!pd || !scq || !rcq) local_ok = false;
        }
        if (local_ok) {
            ibv_qp_init_attr qia{};
            qia.send_cq = scq; qia.recv_cq = rcq; qia.qp_type = IBV_QPT_RC;
            qia.cap.max_send_wr = 128; qia.cap.max_recv_wr = 128;
            qia.cap.max_send_sge = 1; qia.cap.max_recv_sge = 1; qia.cap.max_inline_data = 256;
            qp = ibv_create_qp(pd, &qia);
            if (!qp) local_ok = false;
        }
        if (local_ok) {
            void *tb = nullptr, *rb = nullptr;
            if (posix_memalign(&tb, 4096, SLOTS * buf_bytes) != 0 || posix_memalign(&rb, 4096, SLOTS * buf_bytes) != 0) {
                local_ok = false;
            } else {
                tx_base = static_cast<uint8_t*>(tb);
                rx_base = static_cast<uint8_t*>(rb);
                std::memset(tx_base, 0, SLOTS * buf_bytes);
                std::memset(rx_base, 0, SLOTS * buf_bytes);
                int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
                tx_mr = ibv_reg_mr(pd, tx_base, SLOTS * buf_bytes, access);
                rx_mr = ibv_reg_mr(pd, rx_base, SLOTS * buf_bytes, access);
                if (!tx_mr || !rx_mr) local_ok = false;
            }
        }
        if (dev_list) ibv_free_device_list(dev_list);

        uint32_t my_ok = local_ok ? 1u : 0u, peer_ok = 0u;
        if (node == 1) { tcp_send_all(tcp_fd, &my_ok, 4); tcp_recv_all(tcp_fd, &peer_ok, 4); }
        else { tcp_recv_all(tcp_fd, &peer_ok, 4); tcp_send_all(tcp_fd, &my_ok, 4); }

        if (!local_ok || !peer_ok) {
            std::printf("[Node %d] RoCE v2 RDMA unavailable; RDMA is required\n", node);
            cleanup();
            return false;
        }

        RdmaHandshakeMsg mine{}, peer{};
        mine.qpn = qp->qp_num;
        mine.psn = (node == 1) ? 0x123456u : 0x654321u;
        mine.rkey = rx_mr->rkey;
        mine.raddr = reinterpret_cast<uint64_t>(rx_base);
        std::memcpy(mine.gid, my_gid.raw, 16);

        if (node == 1) { tcp_send_all(tcp_fd, &mine, sizeof(mine)); tcp_recv_all(tcp_fd, &peer, sizeof(peer)); }
        else { tcp_recv_all(tcp_fd, &peer, sizeof(peer)); tcp_send_all(tcp_fd, &mine, sizeof(mine)); }

        peer_raddr = peer.raddr;
        peer_rkey = peer.rkey;

        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1; attr.qp_access_flags = access;
            if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                cleanup(); return false;
            }
        }
        {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_RTR; attr.path_mtu = pattr.active_mtu;
            attr.dest_qp_num = peer.qpn; attr.rq_psn = peer.psn;
            attr.max_dest_rd_atomic = 4; attr.min_rnr_timer = 12;
            attr.ah_attr.is_global = 1; attr.ah_attr.port_num = 1;
            attr.ah_attr.grh.sgid_index = gid_idx; attr.ah_attr.grh.hop_limit = 1;
            std::memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
            if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                             IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                cleanup(); return false;
            }
        }
        {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_RTS; attr.timeout = 14; attr.retry_cnt = 7; attr.rnr_retry = 7;
            attr.sq_psn = mine.psn; attr.max_rd_atomic = 4;
            if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                             IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                cleanup(); return false;
            }
        }
        for (int i = 0; i < 64; i++) post_empty_recv();

        uint32_t bar = 0x5A5Au;
        if (node == 1) { tcp_send_all(tcp_fd, &bar, 4); tcp_recv_all(tcp_fd, &bar, 4); }
        else { tcp_recv_all(tcp_fd, &bar, 4); tcp_send_all(tcp_fd, &bar, 4); }

        {   // second path: used only when both nodes can open it
            const char* d2 = std::getenv("NC422_RDMA_DEVICE2"); RdmaHandshakeMsg m2{}, p2{}; ibv_mtu mtu2 = IBV_MTU_1024; const uint32_t psn2 = mine.psn ^ 0x1111u;
            const int gid2 = d2 && *d2 ? gid_of(d2) : 0; uint32_t a = d2 && *d2 && rail2.open(d2, gid2, tx_base, rx_base, SLOTS * buf_bytes, psn2, m2, mtu2) ? 1u : 0u, b = 0;
            auto swap = [&](void* x, void* y, size_t n) { if (node == 1) { tcp_send_all(tcp_fd, x, n); tcp_recv_all(tcp_fd, y, n); } else { tcp_recv_all(tcp_fd, y, n); tcp_send_all(tcp_fd, x, n); } };
            swap(&a, &b, 4);
            if (a && b) { swap(&m2, &p2, sizeof(m2)); a = rail2.connect(p2, psn2, gid2, mtu2) ? 1u : 0u; swap(&a, &b, 4); }
            if (!a || !b) rail2.close();
            std::printf("[Node %d] second RDMA path: %s\n", node, rail2.ok ? d2 : "not used");
        }
        rdma_ok = true;
        std::printf("[Node %d] ConnectX-7 RoCE v2 RDMA ACTIVE (2-slot ping-pong, %s GID %d, MTU %d, 2x%.1f MiB)!\n",
                    node, want_dev, gid_idx, static_cast<int>(pattr.active_mtu), buf_bytes / 1048576.0);
        std::fflush(stdout);
        return true;
    }

    // R09: the first n bytes of the next exchange are complete: send them now, the exchange itself then only carries the rest. Data written before a message on the same path arrive before it.
    size_t pushed = 0;
    void push(size_t n) {
        if (!rdma_ok || n < 2 * 4096) return;
        const size_t so = (seq_id % SLOTS) * buf_bytes; uint8_t* tb = tx_base + so; n &= ~static_cast<size_t>(4095); const size_t n2 = rail2.ok && n >= split_min ? (n / 2) & ~static_cast<size_t>(4095) : 0, n1 = n - n2;
        auto post = [&](ibv_qp* q, ibv_mr* mr, uint64_t ra, uint32_t rk, size_t off, size_t k) {
            ibv_sge sge{reinterpret_cast<uint64_t>(tb) + off, static_cast<uint32_t>(k), mr->lkey}; ibv_send_wr w{}, *bad = nullptr;
            w.wr_id = seq_id; w.sg_list = &sge; w.num_sge = 1; w.opcode = IBV_WR_RDMA_WRITE; w.wr.rdma.remote_addr = ra + so + off; w.wr.rdma.rkey = rk;      // no completion of its own: the message behind it has one
            if (ibv_post_send(q, &w, &bad) != 0) { std::perror("ibv_post_send"); std::exit(53); }
        };
        post(qp, tx_mr, peer_raddr, peer_rkey, 0, n1); if (n2) post(rail2.qp, rail2.tx, rail2.raddr, rail2.rkey, n1, n2); pushed = n;
    }
    void (*idle)(void*) = nullptr; void* idle_arg = nullptr;      // R09: called again and again while the data of the peer are not here yet; must return quickly
    // Core race-free ping-pong exchange!
    // Caller writes `tx_n` bytes into `cur_tx()` (or passes src!=nullptr), calls this, then reads from `last_rx()` (or dst).
    void exchange_asymmetric_chunk(const void* src, size_t tx_n, void* dst, size_t rx_n) {
        const uint32_t tag = seq_id++;
        const size_t slot_off = (tag % SLOTS) * buf_bytes;
        uint8_t* tb = tx_base + slot_off;
        uint8_t* rb = rx_base + slot_off;

        if (tx_n > 0 && src && src != tb) std::memcpy(tb, src, tx_n);
        if (!rdma_ok) {
            if (node == 1) {
                if (tx_n) tcp_send_all(tcp_fd, tb, tx_n);
                if (rx_n) tcp_recv_all(tcp_fd, rb, rx_n);
            } else {
                if (rx_n) tcp_recv_all(tcp_fd, rb, rx_n);
                if (tx_n) tcp_send_all(tcp_fd, tb, tx_n);
            }
            if (rx_n > 0 && dst && dst != rb) std::memcpy(dst, rb, rx_n);
            return;
        }
        // Every exchange completes on both paths, so neither side has to know the other's message size.
        const size_t p0 = std::min(pushed, tx_n); pushed = 0;      // already on their way
        const size_t rest = tx_n - p0, n2 = rail2.ok && rest >= split_min ? (rest / 2) & ~static_cast<size_t>(4095) : 0, n1 = rest - n2;
        auto post = [&](ibv_qp* q, ibv_mr* mr, uint64_t ra, uint32_t rk, size_t off, size_t n, bool inl) {
            ibv_sge sge{reinterpret_cast<uint64_t>(tb) + off, static_cast<uint32_t>(n), mr->lkey};
            ibv_send_wr w{}, *bad = nullptr;
            w.wr_id = tag; w.sg_list = n ? &sge : nullptr; w.num_sge = n ? 1 : 0; w.opcode = IBV_WR_RDMA_WRITE_WITH_IMM; w.send_flags = IBV_SEND_SIGNALED | (inl && n > 0 && n <= 256 ? IBV_SEND_INLINE : 0);
            w.imm_data = htonl(tag); w.wr.rdma.remote_addr = ra + slot_off + off; w.wr.rdma.rkey = rk;
            if (ibv_post_send(q, &w, &bad) != 0) { std::perror("ibv_post_send"); std::exit(53); }
        };
        post(qp, tx_mr, peer_raddr, peer_rkey, p0, n1, true);
        if (rail2.ok) post(rail2.qp, rail2.tx, rail2.raddr, rail2.rkey, p0 + n1, n2, false);
        auto reap = [&](ibv_cq* cq, const char* what, int code, bool wait = false) {
            ibv_wc wc{};
            while (cq_poll(cq, &wc) == 0) if (wait && idle) idle(idle_arg);
            if (wc.status != IBV_WC_SUCCESS) { std::fprintf(stderr, "RDMA %s err %d\n", what, wc.status); std::exit(code); }
        };
        if (stash) stash--; else reap(rcq, "rcq", 54, true);
        post_empty_recv();
        if (rail2.ok) { reap(rail2.rcq, "rcq2", 54, true); rail2.post_recv(); }
        reap(scq, "scq", 55);
        if (rail2.ok) reap(rail2.scq, "scq2", 55);
        watch.beat();

        if (rx_n > 0 && dst && dst != rb) std::memcpy(dst, rb, rx_n);
    }

    // Zero-copy symmetric exchange: caller wrote into cur_tx(), reads peer's data from last_rx()!
    std::vector<float>* wait_log = nullptr;       // study: microseconds spent in every exchange
    void exchange_inplace(size_t bytes) {
        if (!wait_log) { exchange_asymmetric_chunk(nullptr, bytes, nullptr, bytes); return; }
        const auto a = std::chrono::steady_clock::now();
        exchange_asymmetric_chunk(nullptr, bytes, nullptr, bytes);
        wait_log->push_back(std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - a).count());
    }

    void exchange(const void* src, void* dst, size_t bytes) {
        const uint8_t* sp = static_cast<const uint8_t*>(src);
        uint8_t* dp = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < bytes) {
            size_t chunk = std::min(buf_bytes, bytes - off);
            exchange_asymmetric_chunk(sp + off, chunk, dp + off, chunk);
            off += chunk;
        }
    }

    void send_bulk(const void* src, size_t bytes) {
        const uint8_t* sp = static_cast<const uint8_t*>(src);
        size_t off = 0;
        while (off < bytes) {
            size_t chunk = std::min(buf_bytes, bytes - off);
            exchange_asymmetric_chunk(sp + off, chunk, nullptr, 0);
            off += chunk;
        }
    }

    void recv_bulk(void* dst, size_t bytes) {
        uint8_t* dp = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < bytes) {
            size_t chunk = std::min(buf_bytes, bytes - off);
            exchange_asymmetric_chunk(nullptr, 0, dp + off, chunk);
            off += chunk;
        }
    }

    void cleanup() {
        rail2.close();
        if (tx_mr) { ibv_dereg_mr(tx_mr); tx_mr = nullptr; }
        if (rx_mr) { ibv_dereg_mr(rx_mr); rx_mr = nullptr; }
        if (tx_base) { free(tx_base); tx_base = nullptr; }
        if (rx_base) { free(rx_base); rx_base = nullptr; }
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        if (scq) { ibv_destroy_cq(scq); scq = nullptr; }
        if (rcq) { ibv_destroy_cq(rcq); rcq = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
        rdma_ok = false;
    }
};

}  // namespace nc422
