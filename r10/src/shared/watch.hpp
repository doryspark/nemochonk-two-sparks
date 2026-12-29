#pragma once
// R10: is the engine going on? Every finished exchange with the other node, reply, image step and round of the main loop is a beat. While there is nothing to do the engine is at rest.
// One thread looks ten times a second (nc422_r10.cu, main): too long without a beat, or the other node gone: the program ends with a message, so that no user waits for ever. What systemd does then: scripts/r10_engine.sh.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
namespace nc422 {
struct Watch {
    std::atomic<int64_t> last{0}, longest{0}, born{now()}; std::atomic<bool> armed{false};      // milliseconds; last 0: at rest. armed: the weights are loaded
    static int64_t now() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + 1; }
    void took(int64_t from, int64_t to) { if (!from || !armed.load(std::memory_order_relaxed)) return; int64_t was = longest.load(std::memory_order_relaxed); while (to - from > was && !longest.compare_exchange_weak(was, to - from)) {} }
    void beat() { const int64_t t = now(); took(last.exchange(t, std::memory_order_relaxed), t); }
    void rest() { took(last.exchange(0, std::memory_order_relaxed), now()); }
    int64_t quiet() const { const int64_t l = last.load(std::memory_order_relaxed); return l ? std::max<int64_t>(0, now() - l) : 0; }      // since the last beat, 0 at rest
    static int64_t env_ms(const char* n, double s) { const char* e = std::getenv(n); const double v = e && *e ? std::atof(e) : s; return v > 0 ? static_cast<int64_t>(v * 1000) : 0; }
    const int64_t limit = env_ms("NC422_STALL_S", 60), load_limit = env_ms("NC422_LOAD_S", 1800);      // 0: off. The longest time seen is in the status ("longest_step_ms")
    // the reason to end, or an empty string
    std::string look(int peer) const {
        const int64_t t = now(); char m[200] = {};
        if (!armed.load()) { if (load_limit && t - born.load() > load_limit) std::snprintf(m, sizeof m, "loading takes longer than %lld s", static_cast<long long>(load_limit / 1000)); return m; }
        if (const int64_t q = quiet(); limit && q > limit) std::snprintf(m, sizeof m, "no progress for %.1f s in the middle of work: the other node, the GPU or a disk does not answer", static_cast<double>(q) / 1000.0);
        else if (char c; peer >= 0 && ::recv(peer, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) std::snprintf(m, sizeof m, "the other node has ended the connection");
        return m;
    }
    // tells systemd that this process still runs (a frozen one does not): WatchdogSec of the unit
    static void alive() {
        static const char* p = std::getenv("NOTIFY_SOCKET"); if (!p || !*p) return; sockaddr_un a{}; a.sun_family = AF_UNIX; const size_t n = std::strlen(p); if (n >= sizeof a.sun_path) return; std::memcpy(a.sun_path, p, n); if (p[0] == '@') a.sun_path[0] = 0;
        static const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0); if (fd >= 0) (void)!::sendto(fd, "WATCHDOG=1", 10, MSG_DONTWAIT | MSG_NOSIGNAL, reinterpret_cast<sockaddr*>(&a), static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + n));
    }
};
inline Watch watch;
}  // namespace nc422
