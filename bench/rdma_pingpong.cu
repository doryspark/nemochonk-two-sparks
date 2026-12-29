// Pure C++17 + libibverbs ConnectX-7 RoCE v2 RDMA Ping-Pong & Bandwidth Microbenchmark (0 CUDA overhead!)
#include <arpa/inet.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

static void die(const char* msg) {
    std::perror(msg);
    std::exit(1);
}

static void send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) die("send_all");
        p += w; n -= static_cast<size_t>(w);
    }
}

static void recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, MSG_WAITALL);
        if (r <= 0) die("recv_all");
        p += r; n -= static_cast<size_t>(r);
    }
}

struct RdmaHandshake {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t raddr;
    uint8_t gid[16];
};

static int connect_tcp(int node, const char* ip, int port) {
    if (node == 1) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port);
        inet_pton(AF_INET, ip, &a.sin_addr);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) die("bind");
        ::listen(srv, 1);
        int fd = ::accept(srv, nullptr, nullptr);
        ::close(srv);
        return fd;
    } else {
        for (int tries = 0; tries < 50; tries++) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(port);
            inet_pton(AF_INET, ip, &a.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) return fd;
            ::close(fd);
            usleep(100000);
        }
        die("connect");
        return -1;
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    int node = std::atoi(argv[1]);  // 1 or 2
    const char* dev_name = std::getenv("NC422_RDMA_DEVICE");
        if (!dev_name) { std::fprintf(stderr, "Set NC422_RDMA_DEVICE on each node.\n"); std::exit(2); }
    const int gid_idx = std::getenv("NC422_GID") ? std::atoi(std::getenv("NC422_GID")) : 3;
    const size_t BUF_BYTES = 16ull << 20;  // 16 MiB TX + 16 MiB RX = 32 MiB

    int tcp_fd = connect_tcp(node, argv[2], 19555);

    int num_dev = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_dev);
    ibv_device* dev = nullptr;
    for (int i = 0; i < num_dev; i++) {
        if (std::strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) { dev = dev_list[i]; break; }
    }
    if (!dev) { std::fprintf(stderr, "Device %s not found\n", dev_name); return 2; }
    ibv_context* ctx = ibv_open_device(dev);
    if (!ctx) die("ibv_open_device");
    ibv_pd* pd = ibv_alloc_pd(ctx);
    if (!pd) die("ibv_alloc_pd");
    ibv_cq* scq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
    ibv_cq* rcq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
    if (!scq || !rcq) die("ibv_create_cq");

    ibv_qp_init_attr qia{};
    qia.send_cq = scq;
    qia.recv_cq = rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    ibv_qp* qp = ibv_create_qp(pd, &qia);
    if (!qp) die("ibv_create_qp");

    // Allocate 4K-aligned host memory and register directly with ConnectX-7 RDMA MR!
    void *tx_buf = nullptr, *rx_buf = nullptr;
    if (posix_memalign(&tx_buf, 4096, BUF_BYTES) != 0 || posix_memalign(&rx_buf, 4096, BUF_BYTES) != 0) {
        die("posix_memalign");
    }
    std::memset(tx_buf, node, BUF_BYTES);
    std::memset(rx_buf, 0, BUF_BYTES);

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    ibv_mr* tx_mr = ibv_reg_mr(pd, tx_buf, BUF_BYTES, access);
    ibv_mr* rx_mr = ibv_reg_mr(pd, rx_buf, BUF_BYTES, access);
    if (!tx_mr || !rx_mr) die("ibv_reg_mr on cudaHostAllocMapped");

    ibv_gid my_gid{};
    if (ibv_query_gid(ctx, 1, gid_idx, &my_gid) != 0) die("ibv_query_gid");

    RdmaHandshake mine{}, peer{};
    mine.qpn = qp->qp_num;
    mine.psn = (node == 1) ? 0x111111 : 0x222222;
    mine.rkey = rx_mr->rkey;
    mine.raddr = reinterpret_cast<uint64_t>(rx_buf);
    std::memcpy(mine.gid, my_gid.raw, 16);

    if (node == 1) { send_all(tcp_fd, &mine, sizeof(mine)); recv_all(tcp_fd, &peer, sizeof(peer)); }
    else { recv_all(tcp_fd, &peer, sizeof(peer)); send_all(tcp_fd, &mine, sizeof(mine)); }

    // INIT
    {
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = access;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            die("modify INIT");
    }
    ibv_port_attr pattr{};
    if (ibv_query_port(ctx, 1, &pattr) != 0) die("ibv_query_port");
    // RTR
    {
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = pattr.active_mtu;
        attr.dest_qp_num = peer.qpn;
        attr.rq_psn = peer.psn;
        attr.max_dest_rd_atomic = 4;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = gid_idx;
        attr.ah_attr.grh.hop_limit = 1;
        std::memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                         IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            die("modify RTR");
    }
    // RTS
    {
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = mine.psn;
        attr.max_rd_atomic = 4;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                         IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0)
            die("modify RTS");
    }

    // Pre-post 64 empty recv WRs for RDMA_WRITE_WITH_IMM notifications!
    auto post_recv = [&]() {
        ibv_recv_wr rwr{}, *bad = nullptr;
        rwr.wr_id = 1;
        if (ibv_post_recv(qp, &rwr, &bad) != 0) die("post_recv");
    };
    for (int i = 0; i < 64; i++) post_recv();

    // Sync barrier over TCP
    uint32_t sync_v = 0xCAFE;
    if (node == 1) { send_all(tcp_fd, &sync_v, 4); recv_all(tcp_fd, &sync_v, 4); }
    else { recv_all(tcp_fd, &sync_v, 4); send_all(tcp_fd, &sync_v, 4); }

    auto rdma_exchange = [&](size_t bytes, uint32_t imm) {
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(tx_buf);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = tx_mr->lkey;
        ibv_send_wr swr{}, *bad = nullptr;
        swr.wr_id = imm;
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        swr.send_flags = IBV_SEND_SIGNALED | (bytes <= 256 ? IBV_SEND_INLINE : 0);
        swr.imm_data = htonl(imm);
        swr.wr.rdma.remote_addr = peer.raddr;
        swr.wr.rdma.rkey = peer.rkey;
        if (ibv_post_send(qp, &swr, &bad) != 0) die("post_send");

        // Busy-poll both send and recv completions!
        ibv_wc wc{};
        while (ibv_poll_cq(rcq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) { std::fprintf(stderr, "rcq err %d\n", wc.status); std::exit(5); }
        post_recv();
        while (ibv_poll_cq(scq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) { std::fprintf(stderr, "scq err %d\n", wc.status); std::exit(6); }
    };

    // Warmup
    for (int i = 0; i < 50; i++) rdma_exchange(22528, i);

    // Benchmark typical TP=2 AllReduce sizes!
    for (size_t sz : {size_t(40), size_t(11264), size_t(22528), size_t(28672), size_t(90112), size_t(114688), size_t(16ull << 20)}) {
        int iters = (sz >= (1 << 20)) ? 50 : 1000;
        double t0 = now_us();
        for (int i = 0; i < iters; i++) rdma_exchange(sz, i);
        double dt = (now_us() - t0) / iters;
        double gbps = (2.0 * sz) / (dt * 1e3);  // bidirectional GB/s
        if (node == 1) {
            std::printf("RoCE v2 RDMA exchange %8zu B: %7.2f us/call | bidir %.2f GB/s | 92 layers = %.2f ms\n",
                        sz, dt, gbps, dt * 92.0 / 1000.0);
            std::fflush(stdout);
        }
    }
    // Verify received byte matches peer node ID!
    uint8_t got = static_cast<uint8_t*>(rx_buf)[22527];
    if (node == 1) std::printf("Verify byte = %u (expected 2): %s\n", got, got == 2 ? "PASS" : "FAIL");

    ::close(tcp_fd);
    ibv_dereg_mr(tx_mr); ibv_dereg_mr(rx_mr);
    free(tx_buf); free(rx_buf);
    ibv_destroy_qp(qp); ibv_destroy_cq(scq); ibv_destroy_cq(rcq);
    ibv_dealloc_pd(pd); ibv_close_device(ctx); ibv_free_device_list(dev_list);
    return 0;
}
