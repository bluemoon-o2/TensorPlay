#include "tb/ProcessGroupTB.h"

#include "DType.h"
#include "Exception.h"

#ifdef USE_MPS
#include "backend/mps/MPSStream.h"
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#define TP_TB_HAS_OS_IBVERBS_H 1
#endif
#endif

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tensorplay {
namespace distributed {
namespace {

constexpr uint32_t kMeshHandshakeMagic = 0x54425031u;  // "TBP1"
constexpr uint32_t kP2PFrameMagic = 0x54425032u;       // "TBP2"
constexpr uint32_t kChannelColl = 0;
constexpr uint32_t kChannelP2P = 1;
constexpr int kTcpSocketBufCandidates[] = {
    8 * 1024 * 1024,
    4 * 1024 * 1024,
    2 * 1024 * 1024,
    1 * 1024 * 1024,
    512 * 1024,
};
constexpr size_t kLargePayloadChunkBytes = 256 * 1024;
constexpr size_t kTwoRankRsAgThresholdBytes = 128 * 1024;
constexpr size_t kTwoRankPipelinedThresholdBytes = 2 * 1024 * 1024;
constexpr size_t kTwoRankL2BlockBytes = 1024 * 1024;
constexpr size_t kBulkNoSpinThresholdBytes = 1024 * 1024;
constexpr size_t kRingThresholdBytes = 256 * 1024;
constexpr int64_t kDefaultSpinBudgetUs = 200;
constexpr int kPollSliceMs = 250;

#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

struct MeshHandshake {
  uint32_t magic;
  uint32_t rank;
  uint32_t channel;
};

struct P2PFrameHeader {
  uint32_t magic;
  uint32_t tag;
  uint64_t nbytes;
};

inline void cpuRelax() noexcept {
#if defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

int64_t spinBudgetUs() noexcept {
  static const int64_t kBudget = []() -> int64_t {
    const char* env = std::getenv("TP_TB_SPIN_US");
    if (!env || !env[0]) {
      return kDefaultSpinBudgetUs;
    }
    char* end = nullptr;
    const long long val = std::strtoll(env, &end, 10);
    if (end == env || val < 0) {
      return kDefaultSpinBudgetUs;
    }
    return static_cast<int64_t>(std::min<long long>(val, 5000));
  }();
  return kBudget;
}

inline int64_t nowUs() noexcept {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void setNonBlocking(int fd, bool nonblocking) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return;
  }
  const int next = nonblocking ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
  ::fcntl(fd, F_SETFL, next);
}

void configureSocket(int fd, std::chrono::milliseconds timeout) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  // Probe downward so macOS (where kern.ipc.maxsockbuf defaults to 8 MiB and
  // oversized setsockopt fails with ENOBUFS) receives the largest supported
  // kernel socket buffer instead of staying at the 128 KiB default.
  for (int sz : kTcpSocketBufCandidates) {
    int buf_sz = sz;
    if (::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz)) == 0) {
      break;
    }
  }
  for (int sz : kTcpSocketBufCandidates) {
    int buf_sz = sz;
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz)) == 0) {
      break;
    }
  }

  struct timeval tv{};
  if (timeout.count() > 0) {
    tv.tv_sec = static_cast<time_t>(timeout.count() / 1000);
    tv.tv_usec = static_cast<suseconds_t>((timeout.count() % 1000) * 1000);
  }
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void writeExactBlocking(int fd, const void* buf, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < nbytes) {
    const ssize_t n = ::send(fd, p + sent, nbytes - sent, kSendFlags);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: socket send failed (errno=",
        errno,
        ": ",
        std::strerror(errno),
        ")");
  }
}

void readExactBlocking(int fd, void* buf, size_t nbytes) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t received = 0;
  while (received < nbytes) {
    const ssize_t n = ::recv(fd, p + received, nbytes - received, 0);
    if (n > 0) {
      received += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      TP_THROW(RuntimeError, "ProcessGroupTB: peer closed connection unexpectedly");
    }
    if (errno == EINTR) {
      continue;
    }
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: socket recv failed (errno=",
        errno,
        ": ",
        std::strerror(errno),
        ")");
  }
}

void writeExactNB(
    int fd,
    const void* buf,
    size_t nbytes,
    std::chrono::milliseconds timeout) {
  if (nbytes == 0) return;
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  const int64_t spin_us =
      (nbytes >= kBulkNoSpinThresholdBytes) ? 0 : spinBudgetUs();
  int64_t spin_start = 0;
  uint32_t idle_iters = 0;
  auto deadline = std::chrono::steady_clock::now() + timeout;

  while (sent < nbytes) {
    const ssize_t n =
        ::send(fd, p + sent, nbytes - sent, kSendFlags | MSG_DONTWAIT);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      idle_iters = 0;
      spin_start = 0;
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (spin_us > 0) {
        if (idle_iters == 0) {
          spin_start = nowUs();
        }
        ++idle_iters;
        if ((idle_iters & 31u) != 0 || (nowUs() - spin_start) < spin_us) {
          cpuRelax();
          continue;
        }
      }
      const auto now = std::chrono::steady_clock::now();
      if (timeout.count() > 0 && now >= deadline) {
        TP_THROW(RuntimeError, "ProcessGroupTB: socket send timed out");
      }
      int wait_ms = kPollSliceMs;
      if (timeout.count() > 0) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count();
        wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
      }
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      const int pr = ::poll(&pfd, 1, wait_ms);
      if (pr < 0 && errno != EINTR) {
        TP_THROW(RuntimeError, "ProcessGroupTB: poll(POLLOUT) failed");
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        TP_THROW(RuntimeError, "ProcessGroupTB: peer socket error during send");
      }
      continue;
    }
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: socket send failed (errno=",
        errno,
        ": ",
        std::strerror(errno),
        ")");
  }
}

void writeVecExactNB(
    int fd,
    const void* hdr,
    size_t hdr_len,
    const void* data,
    size_t data_len,
    std::chrono::milliseconds timeout) {
  const size_t total = hdr_len + data_len;
  if (total == 0) return;
  const auto* hp = static_cast<const uint8_t*>(hdr);
  const auto* dp = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  const int64_t spin_us =
      (total >= kBulkNoSpinThresholdBytes) ? 0 : spinBudgetUs();
  int64_t spin_start = 0;
  uint32_t idle_iters = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  while (sent < total) {
    ssize_t n = 0;
    if (sent < hdr_len) {
      struct iovec iov[2];
      int iovcnt = 0;
      iov[iovcnt].iov_base = const_cast<uint8_t*>(hp + sent);
      iov[iovcnt].iov_len = hdr_len - sent;
      ++iovcnt;
      if (data_len > 0) {
        iov[iovcnt].iov_base = const_cast<uint8_t*>(dp);
        iov[iovcnt].iov_len = data_len;
        ++iovcnt;
      }
      struct msghdr msg{};
      msg.msg_iov = iov;
      msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(iovcnt);
      n = ::sendmsg(fd, &msg, kSendFlags | MSG_DONTWAIT);
    } else {
      const size_t doff = sent - hdr_len;
      n = ::send(fd, dp + doff, data_len - doff, kSendFlags | MSG_DONTWAIT);
    }
    if (n > 0) {
      sent += static_cast<size_t>(n);
      idle_iters = 0;
      spin_start = 0;
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (spin_us > 0) {
        if (idle_iters == 0) {
          spin_start = nowUs();
        }
        ++idle_iters;
        if ((idle_iters & 31u) != 0 || (nowUs() - spin_start) < spin_us) {
          cpuRelax();
          continue;
        }
      }
      const auto now = std::chrono::steady_clock::now();
      if (timeout.count() > 0 && now >= deadline) {
        TP_THROW(RuntimeError, "ProcessGroupTB: socket sendmsg timed out");
      }
      int wait_ms = kPollSliceMs;
      if (timeout.count() > 0) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count();
        wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
      }
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      const int pr = ::poll(&pfd, 1, wait_ms);
      if (pr < 0 && errno != EINTR) {
        TP_THROW(RuntimeError, "ProcessGroupTB: poll(POLLOUT) failed");
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        TP_THROW(RuntimeError, "ProcessGroupTB: peer socket error during sendmsg");
      }
      continue;
    }
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: socket sendmsg failed (errno=",
        errno,
        ": ",
        std::strerror(errno),
        ")");
  }
}

void readExactNB(
    int fd,
    void* buf,
    size_t nbytes,
    std::chrono::milliseconds timeout) {
  if (nbytes == 0) return;
  auto* p = static_cast<uint8_t*>(buf);
  size_t received = 0;
  const int64_t spin_us =
      (nbytes >= kBulkNoSpinThresholdBytes) ? 0 : spinBudgetUs();
  int64_t spin_start = 0;
  uint32_t idle_iters = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  while (received < nbytes) {
    const ssize_t n = ::recv(fd, p + received, nbytes - received, MSG_DONTWAIT);
    if (n > 0) {
      received += static_cast<size_t>(n);
      idle_iters = 0;
      spin_start = 0;
      continue;
    }
    if (n == 0) {
      TP_THROW(RuntimeError, "ProcessGroupTB: peer closed connection unexpectedly");
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (spin_us > 0) {
        if (idle_iters == 0) {
          spin_start = nowUs();
        }
        ++idle_iters;
        if ((idle_iters & 31u) != 0 || (nowUs() - spin_start) < spin_us) {
          cpuRelax();
          continue;
        }
      }
      const auto now = std::chrono::steady_clock::now();
      if (timeout.count() > 0 && now >= deadline) {
        TP_THROW(RuntimeError, "ProcessGroupTB: socket recv timed out");
      }
      int wait_ms = kPollSliceMs;
      if (timeout.count() > 0) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count();
        wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
      }
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLIN;
      const int pr = ::poll(&pfd, 1, wait_ms);
      if (pr < 0 && errno != EINTR) {
        TP_THROW(RuntimeError, "ProcessGroupTB: poll(POLLIN) failed");
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLNVAL))) {
        TP_THROW(RuntimeError, "ProcessGroupTB: peer socket error during recv");
      }
      continue;
    }
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: socket recv failed (errno=",
        errno,
        ": ",
        std::strerror(errno),
        ")");
  }
}

// Simultaneous full-duplex non-blocking send on `send_fd` and recv on `recv_fd`
// executed completely on the calling thread (zero pthread spawn, zero deadlock
// even for multi-hundred-MiB payloads, adaptive spin-then-poll for sub-30us RTT).
void sendRecvPairNB(
    int send_fd,
    const void* send_buf,
    size_t send_bytes,
    int recv_fd,
    void* recv_buf,
    size_t recv_bytes,
    std::chrono::milliseconds timeout) {
  const auto* sp = static_cast<const uint8_t*>(send_buf);
  auto* rp = static_cast<uint8_t*>(recv_buf);
  size_t sent = 0;
  size_t recvd = 0;
  const int64_t spin_us =
      (std::max(send_bytes, recv_bytes) >= kBulkNoSpinThresholdBytes)
          ? 0
          : spinBudgetUs();
  int64_t spin_start = 0;
  uint32_t idle_iters = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  while (sent < send_bytes || recvd < recv_bytes) {
    bool progressed = false;

    if (sent < send_bytes) {
      const ssize_t n = ::send(
          send_fd, sp + sent, send_bytes - sent, kSendFlags | MSG_DONTWAIT);
      if (n > 0) {
        sent += static_cast<size_t>(n);
        progressed = true;
      } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB: full-duplex send failed (errno=",
            errno,
            ": ",
            std::strerror(errno),
            ")");
      }
    }

    if (recvd < recv_bytes) {
      const ssize_t n = ::recv(recv_fd, rp + recvd, recv_bytes - recvd, MSG_DONTWAIT);
      if (n > 0) {
        recvd += static_cast<size_t>(n);
        progressed = true;
      } else if (n == 0) {
        TP_THROW(RuntimeError, "ProcessGroupTB: peer closed connection unexpectedly");
      } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB: full-duplex recv failed (errno=",
            errno,
            ": ",
            std::strerror(errno),
            ")");
      }
    }

    if (progressed) {
      idle_iters = 0;
      spin_start = 0;
      continue;
    }

    if (sent >= send_bytes && recvd >= recv_bytes) {
      break;
    }

    if (spin_us > 0) {
      if (idle_iters == 0) {
        spin_start = nowUs();
      }
      ++idle_iters;
      if ((idle_iters & 31u) != 0 || (nowUs() - spin_start) < spin_us) {
        cpuRelax();
        continue;
      }
    }

    const auto now = std::chrono::steady_clock::now();
    if (timeout.count() > 0 && now >= deadline) {
      TP_THROW(RuntimeError, "ProcessGroupTB: full-duplex exchange timed out");
    }
    int wait_ms = kPollSliceMs;
    if (timeout.count() > 0) {
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                           deadline - now)
                           .count();
      wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
    }

    struct pollfd pfds[2];
    nfds_t nfds = 0;
    if (send_fd == recv_fd) {
      pfds[0].fd = send_fd;
      pfds[0].events = 0;
      pfds[0].revents = 0;
      if (sent < send_bytes) pfds[0].events |= POLLOUT;
      if (recvd < recv_bytes) pfds[0].events |= POLLIN;
      nfds = 1;
    } else {
      if (sent < send_bytes) {
        pfds[nfds].fd = send_fd;
        pfds[nfds].events = POLLOUT;
        pfds[nfds].revents = 0;
        ++nfds;
      }
      if (recvd < recv_bytes) {
        pfds[nfds].fd = recv_fd;
        pfds[nfds].events = POLLIN;
        pfds[nfds].revents = 0;
        ++nfds;
      }
    }
    const int pr = ::poll(pfds, nfds, wait_ms);
    if (pr < 0 && errno != EINTR) {
      TP_THROW(RuntimeError, "ProcessGroupTB: poll failed during exchange");
    }
    for (nfds_t i = 0; i < nfds; ++i) {
      if (pfds[i].revents & (POLLERR | POLLNVAL)) {
        TP_THROW(RuntimeError, "ProcessGroupTB: socket error during exchange");
      }
    }
  }
}

// Simultaneous full-duplex non-blocking 2-buffer scatter/gather exchange on one
// socket. Used by large 2-rank pipelined ReduceScatter+AllGather to overlap
// AllGather of reduced block (b-1) with ReduceScatter of raw block (b) with
// zero intermediate copies while keeping the working block L2-cache resident.
void sendRecvIov2NB(
    int fd,
    const void* s0,
    size_t s0_len,
    const void* s1,
    size_t s1_len,
    void* r0,
    size_t r0_len,
    void* r1,
    size_t r1_len,
    std::chrono::milliseconds timeout) {
  const auto* sp0 = static_cast<const uint8_t*>(s0);
  const auto* sp1 = static_cast<const uint8_t*>(s1);
  auto* rp0 = static_cast<uint8_t*>(r0);
  auto* rp1 = static_cast<uint8_t*>(r1);
  const size_t total_send = s0_len + s1_len;
  const size_t total_recv = r0_len + r1_len;
  size_t sent = 0;
  size_t recvd = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;

  while (sent < total_send || recvd < total_recv) {
    bool progressed = false;

    if (sent < total_send) {
      ssize_t n = 0;
      if (sent < s0_len) {
        struct iovec iov[2];
        int iovcnt = 0;
        iov[iovcnt].iov_base = const_cast<uint8_t*>(sp0 + sent);
        iov[iovcnt].iov_len = s0_len - sent;
        ++iovcnt;
        if (s1_len > 0) {
          iov[iovcnt].iov_base = const_cast<uint8_t*>(sp1);
          iov[iovcnt].iov_len = s1_len;
          ++iovcnt;
        }
        struct msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(iovcnt);
        n = ::sendmsg(fd, &msg, kSendFlags | MSG_DONTWAIT);
      } else {
        const size_t off = sent - s0_len;
        n = ::send(fd, sp1 + off, s1_len - off, kSendFlags | MSG_DONTWAIT);
      }
      if (n > 0) {
        sent += static_cast<size_t>(n);
        progressed = true;
      } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB: pipelined sendmsg failed (errno=",
            errno,
            ": ",
            std::strerror(errno),
            ")");
      }
    }

    if (recvd < total_recv) {
      ssize_t n = 0;
      if (recvd < r0_len) {
        struct iovec iov[2];
        int iovcnt = 0;
        iov[iovcnt].iov_base = rp0 + recvd;
        iov[iovcnt].iov_len = r0_len - recvd;
        ++iovcnt;
        if (r1_len > 0) {
          iov[iovcnt].iov_base = rp1;
          iov[iovcnt].iov_len = r1_len;
          ++iovcnt;
        }
        struct msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(iovcnt);
        n = ::recvmsg(fd, &msg, MSG_DONTWAIT);
      } else {
        const size_t off = recvd - r0_len;
        n = ::recv(fd, rp1 + off, r1_len - off, MSG_DONTWAIT);
      }
      if (n > 0) {
        recvd += static_cast<size_t>(n);
        progressed = true;
      } else if (n == 0) {
        TP_THROW(RuntimeError, "ProcessGroupTB: peer closed connection unexpectedly");
      } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB: pipelined recvmsg failed (errno=",
            errno,
            ": ",
            std::strerror(errno),
            ")");
      }
    }

    if (progressed) {
      continue;
    }
    if (sent >= total_send && recvd >= total_recv) {
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    if (timeout.count() > 0 && now >= deadline) {
      TP_THROW(RuntimeError, "ProcessGroupTB: pipelined 2-iov exchange timed out");
    }
    int wait_ms = kPollSliceMs;
    if (timeout.count() > 0) {
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                           deadline - now)
                           .count();
      wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
    }
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = 0;
    if (sent < total_send) pfd.events |= POLLOUT;
    if (recvd < total_recv) pfd.events |= POLLIN;
    const int pr = ::poll(&pfd, 1, wait_ms);
    if (pr < 0 && errno != EINTR) {
      TP_THROW(RuntimeError, "ProcessGroupTB: poll failed during 2-iov exchange");
    }
    if (pr > 0 && (pfd.revents & (POLLERR | POLLNVAL))) {
      TP_THROW(RuntimeError, "ProcessGroupTB: socket error during 2-iov exchange");
    }
  }
}

// Captures the calling thread's active MPSStream and monotonic timeline fence
// so unified-memory `MTLStorageModeShared` pointers (`tensor.data_ptr()`) can
// be accessed directly with zero `.cpu()` copy or allocation once the GPU
// reaches `fence`.
struct StreamFence {
#ifdef USE_MPS
  tensorplay::mps::MPSStream* stream{nullptr};
  uint64_t fence{0};
#endif
};

inline StreamFence captureStreamFence(const Tensor& t) {
  StreamFence sf;
#ifdef USE_MPS
  if (t.defined() && t.device().is_mps()) {
    auto* stream = tensorplay::mps::getCurrentMPSStream();
    if (stream && stream->hasPendingWork()) {
      sf.stream = stream;
      sf.fence = stream->signalFence();
    }
  }
#else
  (void)t;
#endif
  return sf;
}

inline StreamFence captureStreamFenceList(const std::vector<Tensor>& tensors) {
  StreamFence sf;
#ifdef USE_MPS
  for (const auto& t : tensors) {
    if (t.defined() && t.device().is_mps()) {
      auto* stream = tensorplay::mps::getCurrentMPSStream();
      if (stream && stream->hasPendingWork()) {
        sf.stream = stream;
        sf.fence = stream->signalFence();
      }
      break;
    }
  }
#else
  (void)tensors;
#endif
  return sf;
}

inline void waitStreamFence(const StreamFence& sf) {
#ifdef USE_MPS
  if (sf.stream && sf.fence > 0) {
    sf.stream->waitForFenceValue(sf.fence);
  }
#else
  (void)sf;
#endif
}

inline void syncTensorDirect(const Tensor& t) {
  StreamFence sf = captureStreamFence(t);
  waitStreamFence(sf);
}

void checkContiguousHostAccessible(const Tensor& t, const char* op_name) {
  if (!t.defined()) {
    TP_THROW(ValueError, "ProcessGroupTB::", op_name, ": tensor must be defined");
  }
  if (!t.device().is_cpu() && !t.device().is_mps()) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB::",
        op_name,
        ": only MPS and CPU tensors are supported");
  }
  if (!t.is_contiguous()) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB::",
        op_name,
        ": tensor must be contiguous");
  }
}

size_t tensorByteSize(const Tensor& t) {
  return static_cast<size_t>(t.numel()) * elementSize(t.dtype());
}

void checkRankRange(int rank, int world_size, const char* op_name) {
  if (rank < 0 || rank >= world_size) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB::",
        op_name,
        ": rank ",
        rank,
        " out of range [0, ",
        world_size,
        ")");
  }
}

std::string resolveAdvertiseAddress(const std::string& explicit_addr) {
  if (!explicit_addr.empty()) {
    return explicit_addr;
  }
  if (const char* env_tb = std::getenv("TP_TB_ADDR"); env_tb && env_tb[0]) {
    return std::string(env_tb);
  }
  const char* master_env = std::getenv("MASTER_ADDR");
  if (!master_env || !master_env[0]) {
    return "127.0.0.1";
  }
  const std::string master(master_env);
  if (master == "127.0.0.1" || master == "localhost" || master == "::1") {
    return "127.0.0.1";
  }

  struct addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_DGRAM;
  struct addrinfo* res = nullptr;
  if (::getaddrinfo(master.c_str(), "29500", &hints, &res) == 0 && res) {
    int probe = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (probe >= 0) {
      if (::connect(probe, res->ai_addr, res->ai_addrlen) == 0) {
        struct sockaddr_in local{};
        socklen_t len = sizeof(local);
        if (::getsockname(
                probe, reinterpret_cast<struct sockaddr*>(&local), &len) == 0) {
          char ip_buf[INET_ADDRSTRLEN] = {};
          if (::inet_ntop(AF_INET, &local.sin_addr, ip_buf, sizeof(ip_buf))) {
            ::close(probe);
            ::freeaddrinfo(res);
            return std::string(ip_buf);
          }
        }
      }
      ::close(probe);
    }
    ::freeaddrinfo(res);
  }
  return "127.0.0.1";
}

// ---------------------------------------------------------------------------
// Vectorized ARM64 NEON & Portable Reduction Kernels
// (FP32 accumulation for Float16/BFloat16 with zero per-call heap allocation)
// ---------------------------------------------------------------------------

#if defined(__aarch64__)
inline uint16x4_t neonF32x4ToBf16(float32x4_t v) noexcept {
  const uint32x4_t bits = vreinterpretq_u32_f32(v);
  const uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u));
  const uint32x4_t rounded = vaddq_u32(vaddq_u32(bits, vdupq_n_u32(0x7FFFu)), lsb);
  const uint32x4_t is_nan =
      vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
  const uint32x4_t res = vbslq_u32(is_nan, vdupq_n_u32(0x7FC00000u), rounded);
  return vshrn_n_u32(res, 16);
}

inline void neonLoadBf16x8ToF32(
    const uint16_t* ptr,
    float32x4_t& lo,
    float32x4_t& hi) noexcept {
  const uint16x8_t raw = vld1q_u16(ptr);
  lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
  hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
}

inline void neonStoreF32ToBf16x8(
    uint16_t* ptr,
    float32x4_t lo,
    float32x4_t hi) noexcept {
  vst1q_u16(ptr, vcombine_u16(neonF32x4ToBf16(lo), neonF32x4ToBf16(hi)));
}
#endif

#if defined(__aarch64__) && (defined(__APPLE__) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC))
#define TP_TB_NEON_FP16 1
inline void neonLoadFp16x8ToF32(
    const uint16_t* ptr,
    float32x4_t& lo,
    float32x4_t& hi) noexcept {
  const float16x8_t raw = vreinterpretq_f16_u16(vld1q_u16(ptr));
  lo = vcvt_f32_f16(vget_low_f16(raw));
  hi = vcvt_f32_f16(vget_high_f16(raw));
}

inline void neonStoreF32ToFp16x8(
    uint16_t* ptr,
    float32x4_t lo,
    float32x4_t hi) noexcept {
  const float16x8_t packed = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
  vst1q_u16(ptr, vreinterpretq_u16_f16(packed));
}
#else
#define TP_TB_NEON_FP16 0
#endif

double extractPreMulFactor(const ReduceOp& op) {
  if (op.op() != ReduceOp::PREMUL_SUM || !op.supplement_) {
    return 1.0;
  }
  const auto* sup =
      dynamic_cast<const PreMulSumSupplement*>(op.supplement_.get());
  if (!sup) {
    return 1.0;
  }
  if (sup->tensor_factor.has_value()) {
    const Tensor& tf = *sup->tensor_factor;
    syncTensorDirect(tf);
    switch (tf.dtype()) {
      case DType::Float32:
        return static_cast<double>(*static_cast<const float*>(tf.data_ptr()));
      case DType::Float64:
        return *static_cast<const double*>(tf.data_ptr());
      case DType::Float16:
        return static_cast<double>(
            static_cast<float>(*static_cast<const tensorplay::Half*>(tf.data_ptr())));
      case DType::BFloat16:
        return static_cast<double>(
            static_cast<float>(*static_cast<const tensorplay::BFloat16*>(tf.data_ptr())));
      case DType::Int64:
        return static_cast<double>(*static_cast<const int64_t*>(tf.data_ptr()));
      case DType::Int32:
        return static_cast<double>(*static_cast<const int32_t*>(tf.data_ptr()));
      default:
        TP_THROW(RuntimeError, "ProcessGroupTB: unsupported PREMUL_SUM factor dtype");
    }
  }
  return sup->double_factor;
}

void scaleBufferInPlace(void* ptr, size_t numel, DType dtype, double factor) {
  if (factor == 1.0 || numel == 0) {
    return;
  }
  switch (dtype) {
    case DType::Float32: {
      auto* p = static_cast<float*>(ptr);
      const float f = static_cast<float>(factor);
      size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
      const float32x4_t vf = vdupq_n_f32(f);
      for (; i + 16 <= numel; i += 16) {
        vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), vf));
        vst1q_f32(p + i + 4, vmulq_f32(vld1q_f32(p + i + 4), vf));
        vst1q_f32(p + i + 8, vmulq_f32(vld1q_f32(p + i + 8), vf));
        vst1q_f32(p + i + 12, vmulq_f32(vld1q_f32(p + i + 12), vf));
      }
      for (; i + 4 <= numel; i += 4) {
        vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), vf));
      }
#endif
      for (; i < numel; ++i) p[i] *= f;
      return;
    }
    case DType::Float64: {
      auto* p = static_cast<double*>(ptr);
      for (size_t i = 0; i < numel; ++i) p[i] *= factor;
      return;
    }
    case DType::Float16: {
      auto* p = static_cast<tensorplay::Half*>(ptr);
      const float f = static_cast<float>(factor);
      size_t i = 0;
#if TP_TB_NEON_FP16
      auto* u = reinterpret_cast<uint16_t*>(p);
      const float32x4_t vf = vdupq_n_f32(f);
      for (; i + 8 <= numel; i += 8) {
        float32x4_t lo, hi;
        neonLoadFp16x8ToF32(u + i, lo, hi);
        neonStoreF32ToFp16x8(u + i, vmulq_f32(lo, vf), vmulq_f32(hi, vf));
      }
#endif
      for (; i < numel; ++i) {
        p[i] = tensorplay::Half(static_cast<float>(p[i]) * f);
      }
      return;
    }
    case DType::BFloat16: {
      auto* p = static_cast<tensorplay::BFloat16*>(ptr);
      const float f = static_cast<float>(factor);
      size_t i = 0;
#if defined(__aarch64__)
      auto* u = reinterpret_cast<uint16_t*>(p);
      const float32x4_t vf = vdupq_n_f32(f);
      for (; i + 8 <= numel; i += 8) {
        float32x4_t lo, hi;
        neonLoadBf16x8ToF32(u + i, lo, hi);
        neonStoreF32ToBf16x8(u + i, vmulq_f32(lo, vf), vmulq_f32(hi, vf));
      }
#endif
      for (; i < numel; ++i) {
        p[i] = tensorplay::BFloat16(static_cast<float>(p[i]) * f);
      }
      return;
    }
    case DType::Int64: {
      auto* p = static_cast<int64_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) {
        p[i] = static_cast<int64_t>(static_cast<double>(p[i]) * factor);
      }
      return;
    }
    case DType::Int32: {
      auto* p = static_cast<int32_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) {
        p[i] = static_cast<int32_t>(static_cast<double>(p[i]) * factor);
      }
      return;
    }
    default:
      TP_THROW(RuntimeError, "ProcessGroupTB: scaling unsupported for dtype");
  }
}

void divideBufferByWorldSize(void* ptr, size_t numel, DType dtype, int world_size) {
  if (world_size <= 1 || numel == 0) {
    return;
  }
  const double inv = 1.0 / static_cast<double>(world_size);
  switch (dtype) {
    case DType::Float32:
    case DType::Float16:
    case DType::BFloat16:
      scaleBufferInPlace(ptr, numel, dtype, inv);
      return;
    case DType::Float64: {
      auto* p = static_cast<double*>(ptr);
      for (size_t i = 0; i < numel; ++i) p[i] /= static_cast<double>(world_size);
      return;
    }
    case DType::Int64: {
      auto* p = static_cast<int64_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) p[i] /= static_cast<int64_t>(world_size);
      return;
    }
    case DType::Int32: {
      auto* p = static_cast<int32_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) p[i] /= static_cast<int32_t>(world_size);
      return;
    }
    case DType::Int16: {
      auto* p = static_cast<int16_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) {
        p[i] = static_cast<int16_t>(p[i] / world_size);
      }
      return;
    }
    case DType::Int8: {
      auto* p = static_cast<int8_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) {
        p[i] = static_cast<int8_t>(p[i] / world_size);
      }
      return;
    }
    case DType::UInt8: {
      auto* p = static_cast<uint8_t*>(ptr);
      for (size_t i = 0; i < numel; ++i) {
        p[i] = static_cast<uint8_t>(p[i] / world_size);
      }
      return;
    }
    default:
      return;
  }
}

template <typename T>
void reduceIntPair(T* dst, const T* src, size_t numel, ReduceOp::RedOpType op) {
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (size_t i = 0; i < numel; ++i) dst[i] = static_cast<T>(dst[i] + src[i]);
      return;
    case ReduceOp::PRODUCT:
      for (size_t i = 0; i < numel; ++i) dst[i] = static_cast<T>(dst[i] * src[i]);
      return;
    case ReduceOp::MIN:
      for (size_t i = 0; i < numel; ++i) dst[i] = std::min(dst[i], src[i]);
      return;
    case ReduceOp::MAX:
      for (size_t i = 0; i < numel; ++i) dst[i] = std::max(dst[i], src[i]);
      return;
    case ReduceOp::BAND:
      for (size_t i = 0; i < numel; ++i) dst[i] = static_cast<T>(dst[i] & src[i]);
      return;
    case ReduceOp::BOR:
      for (size_t i = 0; i < numel; ++i) dst[i] = static_cast<T>(dst[i] | src[i]);
      return;
    case ReduceOp::BXOR:
      for (size_t i = 0; i < numel; ++i) dst[i] = static_cast<T>(dst[i] ^ src[i]);
      return;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: unsupported integer reduction op");
  }
}

void reduceFloat32Pair(
    float* __restrict dst,
    const float* __restrict src,
    size_t numel,
    ReduceOp::RedOpType op) {
  size_t i = 0;
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
#if defined(__ARM_NEON) || defined(__aarch64__)
      for (; i + 16 <= numel; i += 16) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vaddq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
      }
      for (; i + 4 <= numel; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
      }
#endif
      for (; i < numel; ++i) dst[i] += src[i];
      return;
    case ReduceOp::PRODUCT:
#if defined(__ARM_NEON) || defined(__aarch64__)
      for (; i + 16 <= numel; i += 16) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vmulq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vmulq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
      }
      for (; i + 4 <= numel; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
      }
#endif
      for (; i < numel; ++i) dst[i] *= src[i];
      return;
    case ReduceOp::MIN:
#if defined(__ARM_NEON) || defined(__aarch64__)
      for (; i + 16 <= numel; i += 16) {
        vst1q_f32(dst + i, vminq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vminq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vminq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vminq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
      }
      for (; i + 4 <= numel; i += 4) {
        vst1q_f32(dst + i, vminq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
      }
#endif
      for (; i < numel; ++i) dst[i] = std::min(dst[i], src[i]);
      return;
    case ReduceOp::MAX:
#if defined(__ARM_NEON) || defined(__aarch64__)
      for (; i + 16 <= numel; i += 16) {
        vst1q_f32(dst + i, vmaxq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vmaxq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8, vmaxq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vmaxq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
      }
      for (; i + 4 <= numel; i += 4) {
        vst1q_f32(dst + i, vmaxq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
      }
#endif
      for (; i < numel; ++i) dst[i] = std::max(dst[i], src[i]);
      return;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float32");
  }
}

void reduceFloat16Pair(
    tensorplay::Half* __restrict dst,
    const tensorplay::Half* __restrict src,
    size_t numel,
    ReduceOp::RedOpType op) {
  size_t i = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  // Native ARMv8.2+ FP16 SIMD (8-wide fadd/fmul/fmin/fmax.8h, 32 elements/iter):
  // IEEE-754 binary16 pairwise +, *, min, max is bit-exact with FP32-promoted
  // pairwise ops (p32 = 24 >= 2*p16 + 2) at 4x higher throughput.
  auto* df = reinterpret_cast<__fp16*>(dst);
  const auto* sf = reinterpret_cast<const __fp16*>(src);
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (; i + 32 <= numel; i += 32) {
        vst1q_f16(df + i, vaddq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
        vst1q_f16(df + i + 8, vaddq_f16(vld1q_f16(df + i + 8), vld1q_f16(sf + i + 8)));
        vst1q_f16(df + i + 16, vaddq_f16(vld1q_f16(df + i + 16), vld1q_f16(sf + i + 16)));
        vst1q_f16(df + i + 24, vaddq_f16(vld1q_f16(df + i + 24), vld1q_f16(sf + i + 24)));
      }
      for (; i + 8 <= numel; i += 8) {
        vst1q_f16(df + i, vaddq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
      }
      break;
    case ReduceOp::PRODUCT:
      for (; i + 16 <= numel; i += 16) {
        vst1q_f16(df + i, vmulq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
        vst1q_f16(df + i + 8, vmulq_f16(vld1q_f16(df + i + 8), vld1q_f16(sf + i + 8)));
      }
      for (; i + 8 <= numel; i += 8) {
        vst1q_f16(df + i, vmulq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
      }
      break;
    case ReduceOp::MIN:
      for (; i + 16 <= numel; i += 16) {
        vst1q_f16(df + i, vminq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
        vst1q_f16(df + i + 8, vminq_f16(vld1q_f16(df + i + 8), vld1q_f16(sf + i + 8)));
      }
      for (; i + 8 <= numel; i += 8) {
        vst1q_f16(df + i, vminq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
      }
      break;
    case ReduceOp::MAX:
      for (; i + 16 <= numel; i += 16) {
        vst1q_f16(df + i, vmaxq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
        vst1q_f16(df + i + 8, vmaxq_f16(vld1q_f16(df + i + 8), vld1q_f16(sf + i + 8)));
      }
      for (; i + 8 <= numel; i += 8) {
        vst1q_f16(df + i, vmaxq_f16(vld1q_f16(df + i), vld1q_f16(sf + i)));
      }
      break;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float16");
  }
#elif TP_TB_NEON_FP16
  auto* du = reinterpret_cast<uint16_t*>(dst);
  const auto* su = reinterpret_cast<const uint16_t*>(src);
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (; i + 16 <= numel; i += 16) {
        float32x4_t a0, a1, b0, b1, a2, a3, b2, b3;
        neonLoadFp16x8ToF32(du + i, a0, a1);
        neonLoadFp16x8ToF32(su + i, b0, b1);
        neonLoadFp16x8ToF32(du + i + 8, a2, a3);
        neonLoadFp16x8ToF32(su + i + 8, b2, b3);
        neonStoreF32ToFp16x8(du + i, vaddq_f32(a0, b0), vaddq_f32(a1, b1));
        neonStoreF32ToFp16x8(du + i + 8, vaddq_f32(a2, b2), vaddq_f32(a3, b3));
      }
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadFp16x8ToF32(du + i, a0, a1);
        neonLoadFp16x8ToF32(su + i, b0, b1);
        neonStoreF32ToFp16x8(du + i, vaddq_f32(a0, b0), vaddq_f32(a1, b1));
      }
      break;
    case ReduceOp::PRODUCT:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadFp16x8ToF32(du + i, a0, a1);
        neonLoadFp16x8ToF32(su + i, b0, b1);
        neonStoreF32ToFp16x8(du + i, vmulq_f32(a0, b0), vmulq_f32(a1, b1));
      }
      break;
    case ReduceOp::MIN:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadFp16x8ToF32(du + i, a0, a1);
        neonLoadFp16x8ToF32(su + i, b0, b1);
        neonStoreF32ToFp16x8(du + i, vminq_f32(a0, b0), vminq_f32(a1, b1));
      }
      break;
    case ReduceOp::MAX:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadFp16x8ToF32(du + i, a0, a1);
        neonLoadFp16x8ToF32(su + i, b0, b1);
        neonStoreF32ToFp16x8(du + i, vmaxq_f32(a0, b0), vmaxq_f32(a1, b1));
      }
      break;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float16");
  }
#endif
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::Half(static_cast<float>(dst[i]) + static_cast<float>(src[i]));
      }
      return;
    case ReduceOp::PRODUCT:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::Half(static_cast<float>(dst[i]) * static_cast<float>(src[i]));
      }
      return;
    case ReduceOp::MIN:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::Half(
            std::min(static_cast<float>(dst[i]), static_cast<float>(src[i])));
      }
      return;
    case ReduceOp::MAX:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::Half(
            std::max(static_cast<float>(dst[i]), static_cast<float>(src[i])));
      }
      return;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float16");
  }
}

void reduceBFloat16Pair(
    tensorplay::BFloat16* __restrict dst,
    const tensorplay::BFloat16* __restrict src,
    size_t numel,
    ReduceOp::RedOpType op) {
  size_t i = 0;
#if defined(__aarch64__)
  auto* du = reinterpret_cast<uint16_t*>(dst);
  const auto* su = reinterpret_cast<const uint16_t*>(src);
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (; i + 16 <= numel; i += 16) {
        float32x4_t a0, a1, b0, b1, a2, a3, b2, b3;
        neonLoadBf16x8ToF32(du + i, a0, a1);
        neonLoadBf16x8ToF32(su + i, b0, b1);
        neonLoadBf16x8ToF32(du + i + 8, a2, a3);
        neonLoadBf16x8ToF32(su + i + 8, b2, b3);
        neonStoreF32ToBf16x8(du + i, vaddq_f32(a0, b0), vaddq_f32(a1, b1));
        neonStoreF32ToBf16x8(du + i + 8, vaddq_f32(a2, b2), vaddq_f32(a3, b3));
      }
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadBf16x8ToF32(du + i, a0, a1);
        neonLoadBf16x8ToF32(su + i, b0, b1);
        neonStoreF32ToBf16x8(du + i, vaddq_f32(a0, b0), vaddq_f32(a1, b1));
      }
      break;
    case ReduceOp::PRODUCT:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadBf16x8ToF32(du + i, a0, a1);
        neonLoadBf16x8ToF32(su + i, b0, b1);
        neonStoreF32ToBf16x8(du + i, vmulq_f32(a0, b0), vmulq_f32(a1, b1));
      }
      break;
    case ReduceOp::MIN:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadBf16x8ToF32(du + i, a0, a1);
        neonLoadBf16x8ToF32(su + i, b0, b1);
        neonStoreF32ToBf16x8(du + i, vminq_f32(a0, b0), vminq_f32(a1, b1));
      }
      break;
    case ReduceOp::MAX:
      for (; i + 8 <= numel; i += 8) {
        float32x4_t a0, a1, b0, b1;
        neonLoadBf16x8ToF32(du + i, a0, a1);
        neonLoadBf16x8ToF32(su + i, b0, b1);
        neonStoreF32ToBf16x8(du + i, vmaxq_f32(a0, b0), vmaxq_f32(a1, b1));
      }
      break;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for BFloat16");
  }
#endif
  switch (op) {
    case ReduceOp::SUM:
    case ReduceOp::AVG:
    case ReduceOp::PREMUL_SUM:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::BFloat16(
            static_cast<float>(dst[i]) + static_cast<float>(src[i]));
      }
      return;
    case ReduceOp::PRODUCT:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::BFloat16(
            static_cast<float>(dst[i]) * static_cast<float>(src[i]));
      }
      return;
    case ReduceOp::MIN:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::BFloat16(
            std::min(static_cast<float>(dst[i]), static_cast<float>(src[i])));
      }
      return;
    case ReduceOp::MAX:
      for (; i < numel; ++i) {
        dst[i] = tensorplay::BFloat16(
            std::max(static_cast<float>(dst[i]), static_cast<float>(src[i])));
      }
      return;
    default:
      TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for BFloat16");
  }
}

void reducePairInPlace(
    void* dst,
    const void* src,
    size_t numel,
    DType dtype,
    ReduceOp::RedOpType op) {
  switch (dtype) {
    case DType::Float32:
      reduceFloat32Pair(
          static_cast<float*>(dst),
          static_cast<const float*>(src),
          numel,
          op);
      return;
    case DType::Float64: {
      auto* d = static_cast<double*>(dst);
      const auto* s = static_cast<const double*>(src);
      switch (op) {
        case ReduceOp::SUM:
        case ReduceOp::AVG:
        case ReduceOp::PREMUL_SUM:
          for (size_t i = 0; i < numel; ++i) d[i] += s[i];
          return;
        case ReduceOp::PRODUCT:
          for (size_t i = 0; i < numel; ++i) d[i] *= s[i];
          return;
        case ReduceOp::MIN:
          for (size_t i = 0; i < numel; ++i) d[i] = std::min(d[i], s[i]);
          return;
        case ReduceOp::MAX:
          for (size_t i = 0; i < numel; ++i) d[i] = std::max(d[i], s[i]);
          return;
        default:
          TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float64");
      }
    }
    case DType::Float16:
      reduceFloat16Pair(
          static_cast<tensorplay::Half*>(dst),
          static_cast<const tensorplay::Half*>(src),
          numel,
          op);
      return;
    case DType::BFloat16:
      reduceBFloat16Pair(
          static_cast<tensorplay::BFloat16*>(dst),
          static_cast<const tensorplay::BFloat16*>(src),
          numel,
          op);
      return;
    case DType::Int64:
      reduceIntPair(
          static_cast<int64_t*>(dst),
          static_cast<const int64_t*>(src),
          numel,
          op);
      return;
    case DType::Int32:
      reduceIntPair(
          static_cast<int32_t*>(dst),
          static_cast<const int32_t*>(src),
          numel,
          op);
      return;
    case DType::Int16:
      reduceIntPair(
          static_cast<int16_t*>(dst),
          static_cast<const int16_t*>(src),
          numel,
          op);
      return;
    case DType::Int8:
      reduceIntPair(
          static_cast<int8_t*>(dst),
          static_cast<const int8_t*>(src),
          numel,
          op);
      return;
    case DType::UInt8:
      reduceIntPair(
          static_cast<uint8_t*>(dst),
          static_cast<const uint8_t*>(src),
          numel,
          op);
      return;
    case DType::Bool: {
      auto* d = static_cast<bool*>(dst);
      const auto* s = static_cast<const bool*>(src);
      switch (op) {
        case ReduceOp::SUM:
        case ReduceOp::BOR:
        case ReduceOp::MAX:
          for (size_t i = 0; i < numel; ++i) d[i] = d[i] || s[i];
          return;
        case ReduceOp::PRODUCT:
        case ReduceOp::BAND:
        case ReduceOp::MIN:
          for (size_t i = 0; i < numel; ++i) d[i] = d[i] && s[i];
          return;
        case ReduceOp::BXOR:
          for (size_t i = 0; i < numel; ++i) d[i] = (d[i] != s[i]);
          return;
        default:
          TP_THROW(ValueError, "ProcessGroupTB: unsupported Bool reduction op");
      }
    }
    default:
      TP_THROW(ValueError, "ProcessGroupTB: unsupported tensor dtype for reduction");
  }
}

void reduceManyDeterministic(
    void* out_ptr,
    const std::vector<const void*>& inputs,
    size_t numel,
    DType dtype,
    const ReduceOp& op,
    std::vector<float>& scratch_fp32) {
  if (inputs.empty() || numel == 0) {
    return;
  }
  const int world_size = static_cast<int>(inputs.size());
  const auto kind = op.op();

  if (inputs.size() == 2) {
    const void* other = (out_ptr == inputs[0]) ? inputs[1] : inputs[0];
    if (out_ptr != inputs[0] && out_ptr != inputs[1]) {
      std::memcpy(out_ptr, inputs[0], numel * elementSize(dtype));
      other = inputs[1];
    }
    reducePairInPlace(out_ptr, other, numel, dtype, kind);
    if (kind == ReduceOp::AVG) {
      divideBufferByWorldSize(out_ptr, numel, dtype, 2);
    }
    return;
  }

  if (dtype == DType::Float16 || dtype == DType::BFloat16) {
    if (scratch_fp32.size() < numel) {
      scratch_fp32.resize(numel);
    }
    float* acc = scratch_fp32.data();
    if (dtype == DType::Float16) {
      const auto* p0 = static_cast<const tensorplay::Half*>(inputs[0]);
      size_t i = 0;
#if TP_TB_NEON_FP16
      const auto* u0 = reinterpret_cast<const uint16_t*>(p0);
      for (; i + 8 <= numel; i += 8) {
        float32x4_t lo, hi;
        neonLoadFp16x8ToF32(u0 + i, lo, hi);
        vst1q_f32(acc + i, lo);
        vst1q_f32(acc + i + 4, hi);
      }
#endif
      for (; i < numel; ++i) acc[i] = static_cast<float>(p0[i]);

      for (size_t r = 1; r < inputs.size(); ++r) {
        const auto* pr = static_cast<const tensorplay::Half*>(inputs[r]);
        size_t j = 0;
        if (kind == ReduceOp::SUM || kind == ReduceOp::AVG ||
            kind == ReduceOp::PREMUL_SUM) {
#if TP_TB_NEON_FP16
          const auto* ur = reinterpret_cast<const uint16_t*>(pr);
          for (; j + 8 <= numel; j += 8) {
            float32x4_t lo, hi;
            neonLoadFp16x8ToF32(ur + j, lo, hi);
            vst1q_f32(acc + j, vaddq_f32(vld1q_f32(acc + j), lo));
            vst1q_f32(acc + j + 4, vaddq_f32(vld1q_f32(acc + j + 4), hi));
          }
#endif
          for (; j < numel; ++j) acc[j] += static_cast<float>(pr[j]);
        } else if (kind == ReduceOp::PRODUCT) {
          for (; j < numel; ++j) acc[j] *= static_cast<float>(pr[j]);
        } else if (kind == ReduceOp::MIN) {
          for (; j < numel; ++j) acc[j] = std::min(acc[j], static_cast<float>(pr[j]));
        } else if (kind == ReduceOp::MAX) {
          for (; j < numel; ++j) acc[j] = std::max(acc[j], static_cast<float>(pr[j]));
        } else {
          TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for Float16");
        }
      }
      if (kind == ReduceOp::AVG) {
        scaleBufferInPlace(acc, numel, DType::Float32, 1.0 / static_cast<double>(world_size));
      }
      auto* dst = static_cast<tensorplay::Half*>(out_ptr);
      size_t k = 0;
#if TP_TB_NEON_FP16
      auto* ud = reinterpret_cast<uint16_t*>(dst);
      for (; k + 8 <= numel; k += 8) {
        neonStoreF32ToFp16x8(ud + k, vld1q_f32(acc + k), vld1q_f32(acc + k + 4));
      }
#endif
      for (; k < numel; ++k) dst[k] = tensorplay::Half(acc[k]);
      return;
    }

    const auto* p0 = static_cast<const tensorplay::BFloat16*>(inputs[0]);
    size_t i = 0;
#if defined(__aarch64__)
    const auto* u0 = reinterpret_cast<const uint16_t*>(p0);
    for (; i + 8 <= numel; i += 8) {
      float32x4_t lo, hi;
      neonLoadBf16x8ToF32(u0 + i, lo, hi);
      vst1q_f32(acc + i, lo);
      vst1q_f32(acc + i + 4, hi);
    }
#endif
    for (; i < numel; ++i) acc[i] = static_cast<float>(p0[i]);

    for (size_t r = 1; r < inputs.size(); ++r) {
      const auto* pr = static_cast<const tensorplay::BFloat16*>(inputs[r]);
      size_t j = 0;
      if (kind == ReduceOp::SUM || kind == ReduceOp::AVG ||
          kind == ReduceOp::PREMUL_SUM) {
#if defined(__aarch64__)
        const auto* ur = reinterpret_cast<const uint16_t*>(pr);
        for (; j + 8 <= numel; j += 8) {
          float32x4_t lo, hi;
          neonLoadBf16x8ToF32(ur + j, lo, hi);
          vst1q_f32(acc + j, vaddq_f32(vld1q_f32(acc + j), lo));
          vst1q_f32(acc + j + 4, vaddq_f32(vld1q_f32(acc + j + 4), hi));
        }
#endif
        for (; j < numel; ++j) acc[j] += static_cast<float>(pr[j]);
      } else if (kind == ReduceOp::PRODUCT) {
        for (; j < numel; ++j) acc[j] *= static_cast<float>(pr[j]);
      } else if (kind == ReduceOp::MIN) {
        for (; j < numel; ++j) acc[j] = std::min(acc[j], static_cast<float>(pr[j]));
      } else if (kind == ReduceOp::MAX) {
        for (; j < numel; ++j) acc[j] = std::max(acc[j], static_cast<float>(pr[j]));
      } else {
        TP_THROW(ValueError, "ProcessGroupTB: bitwise reduction unsupported for BFloat16");
      }
    }
    if (kind == ReduceOp::AVG) {
      scaleBufferInPlace(acc, numel, DType::Float32, 1.0 / static_cast<double>(world_size));
    }
    auto* dst = static_cast<tensorplay::BFloat16*>(out_ptr);
    size_t k = 0;
#if defined(__aarch64__)
    auto* ud = reinterpret_cast<uint16_t*>(dst);
    for (; k + 8 <= numel; k += 8) {
      neonStoreF32ToBf16x8(ud + k, vld1q_f32(acc + k), vld1q_f32(acc + k + 4));
    }
#endif
    for (; k < numel; ++k) dst[k] = tensorplay::BFloat16(acc[k]);
    return;
  }

  const size_t nbytes = numel * elementSize(dtype);
  bool aliases_later = false;
  for (size_t r = 1; r < inputs.size(); ++r) {
    if (out_ptr == inputs[r]) {
      aliases_later = true;
      break;
    }
  }
  if (aliases_later) {
    std::vector<uint8_t> acc(nbytes);
    std::memcpy(acc.data(), inputs[0], nbytes);
    for (size_t r = 1; r < inputs.size(); ++r) {
      reducePairInPlace(acc.data(), inputs[r], numel, dtype, kind);
    }
    if (kind == ReduceOp::AVG) {
      divideBufferByWorldSize(acc.data(), numel, dtype, world_size);
    }
    std::memcpy(out_ptr, acc.data(), nbytes);
    return;
  }
  if (out_ptr != inputs[0]) {
    std::memcpy(out_ptr, inputs[0], nbytes);
  }
  for (size_t r = 1; r < inputs.size(); ++r) {
    reducePairInPlace(out_ptr, inputs[r], numel, dtype, kind);
  }
  if (kind == ReduceOp::AVG) {
    divideBufferByWorldSize(out_ptr, numel, dtype, world_size);
  }
}

// ---------------------------------------------------------------------------
// Dynamic macOS Thunderbolt 5 RDMA Runtime (dlopen("librdma.dylib"))
//
// When macOS <infiniband/verbs.h> is available at compile time, we use the OS
// ABI structs and inline context->ops fast path (`ibv_post_send`,
// `ibv_post_recv`, `ibv_poll_cq`) while dynamically resolving every exported
// verb symbol from `librdma.dylib` at runtime (zero link-time dependency).
// ---------------------------------------------------------------------------

#if defined(TP_TB_HAS_OS_IBVERBS_H)

using TbIbvGid = ibv_gid;
using TbIbvSge = ibv_sge;
using TbIbvSendWr = ibv_send_wr;
using TbIbvRecvWr = ibv_recv_wr;
using TbIbvWc = ibv_wc;
using TbIbvQpInitAttr = ibv_qp_init_attr;
using TbIbvMr = ibv_mr;
using TbIbvQpAttr = ibv_qp_attr;
using TbIbvQp = ibv_qp;
using TbIbvPortAttr = ibv_port_attr;
using TbIbvContext = ibv_context;
using TbIbvPd = ibv_pd;
using TbIbvCq = ibv_cq;
using TbIbvDevice = ibv_device;

constexpr int kIbvQptUc = IBV_QPT_UC;
constexpr int kIbvWrRdmaWriteWithImm = IBV_WR_RDMA_WRITE_WITH_IMM;
constexpr unsigned int kIbvSendSignaled = IBV_SEND_SIGNALED;
constexpr int kIbvAccessLocalWrite = IBV_ACCESS_LOCAL_WRITE;
constexpr int kIbvAccessRemoteWrite = IBV_ACCESS_REMOTE_WRITE;
constexpr int kIbvAccessRemoteRead = IBV_ACCESS_REMOTE_READ;
constexpr int kIbvQpsInit = IBV_QPS_INIT;
constexpr int kIbvQpsRtr = IBV_QPS_RTR;
constexpr int kIbvQpsRts = IBV_QPS_RTS;
constexpr int kIbvQpsErr = IBV_QPS_ERR;
constexpr int kIbvQpsSqe = IBV_QPS_SQE;
constexpr int kIbvQpState = IBV_QP_STATE;
constexpr int kIbvQpAccessFlags = IBV_QP_ACCESS_FLAGS;
constexpr int kIbvQpPkeyIndex = IBV_QP_PKEY_INDEX;
constexpr int kIbvQpPort = IBV_QP_PORT;
constexpr int kIbvQpAv = IBV_QP_AV;
constexpr int kIbvQpPathMtu = IBV_QP_PATH_MTU;
constexpr int kIbvQpRqPsn = IBV_QP_RQ_PSN;
constexpr int kIbvQpSqPsn = IBV_QP_SQ_PSN;
constexpr int kIbvQpDestQpn = IBV_QP_DEST_QPN;
constexpr int kIbvMtu1024 = IBV_MTU_1024;

#else

constexpr int kIbvQptUc = 3;
constexpr int kIbvWrRdmaWriteWithImm = 1;
constexpr unsigned int kIbvSendSignaled = 1u << 1;
constexpr int kIbvAccessLocalWrite = 1;
constexpr int kIbvAccessRemoteWrite = 1 << 1;
constexpr int kIbvAccessRemoteRead = 1 << 2;
constexpr int kIbvQpsInit = 1;
constexpr int kIbvQpsRtr = 2;
constexpr int kIbvQpsRts = 3;
constexpr int kIbvQpsErr = 6;
constexpr int kIbvQpsSqe = 5;
constexpr int kIbvQpState = 1 << 0;
constexpr int kIbvQpAccessFlags = 1 << 3;
constexpr int kIbvQpPkeyIndex = 1 << 4;
constexpr int kIbvQpPort = 1 << 5;
constexpr int kIbvQpAv = 1 << 7;
constexpr int kIbvQpPathMtu = 1 << 8;
constexpr int kIbvQpRqPsn = 1 << 11;
constexpr int kIbvQpSqPsn = 1 << 12;
constexpr int kIbvQpDestQpn = 1 << 13;
constexpr int kIbvMtu1024 = 3;

struct TbIbvGid {
  uint8_t raw[16];
};

struct TbIbvSge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};

struct TbIbvSendWr {
  uint64_t wr_id;
  TbIbvSendWr* next;
  TbIbvSge* sg_list;
  int num_sge;
  int opcode;
  unsigned int send_flags;
  uint32_t imm_data;
  struct {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
  } wr;
};

struct TbIbvRecvWr {
  uint64_t wr_id;
  TbIbvRecvWr* next;
  TbIbvSge* sg_list;
  int num_sge;
};

struct TbIbvWc {
  uint64_t wr_id;
  int status;
  int opcode;
  uint32_t vendor_err;
  uint32_t byte_len;
  uint32_t imm_data;
  uint32_t qp_num;
  uint32_t src_qp;
  unsigned int wc_flags;
  uint16_t pkey_index;
  uint16_t slid;
  uint8_t sl;
  uint8_t dlid_path_bits;
};

struct TbIbvQpCap {
  uint32_t max_send_wr;
  uint32_t max_recv_wr;
  uint32_t max_send_sge;
  uint32_t max_recv_sge;
  uint32_t max_inline_data;
};

struct TbIbvQpInitAttr {
  void* qp_context;
  void* send_cq;
  void* recv_cq;
  void* srq;
  TbIbvQpCap cap;
  int qp_type;
  int sq_sig_all;
};

struct TbIbvMr {
  void* context;
  void* pd;
  void* addr;
  size_t length;
  uint32_t handle;
  uint32_t lkey;
  uint32_t rkey;
};

struct TbIbvGlobalRoute {
  TbIbvGid dgid;
  uint32_t flow_label;
  uint8_t sgid_index;
  uint8_t hop_limit;
  uint8_t traffic_class;
};

struct TbIbvAhAttr {
  TbIbvGlobalRoute grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t src_path_bits;
  uint8_t static_rate;
  uint8_t is_global;
  uint8_t port_num;
};

struct TbIbvQpAttr {
  int qp_state;
  int cur_qp_state;
  int path_mtu;
  int path_mig_state;
  uint32_t qkey;
  uint32_t rq_psn;
  uint32_t sq_psn;
  uint32_t dest_qp_num;
  unsigned int qp_access_flags;
  TbIbvQpCap cap;
  TbIbvAhAttr ah_attr;
  TbIbvAhAttr alt_ah_attr;
  uint16_t pkey_index;
  uint16_t alt_pkey_index;
  uint8_t en_sqd_async_notify;
  uint8_t sq_draining;
  uint8_t max_rd_atomic;
  uint8_t max_dest_rd_atomic;
  uint8_t min_rnr_timer;
  uint8_t port_num;
  uint8_t timeout;
  uint8_t retry_cnt;
  uint8_t rnr_retry;
  uint8_t alt_port_num;
  uint8_t alt_timeout;
  uint32_t rate_limit;
};

struct TbIbvQp {
  void* context;
  void* qp_context;
  void* pd;
  void* send_cq;
  void* recv_cq;
  void* srq;
  uint32_t handle;
  uint32_t qp_num;
};

struct TbIbvPortAttr {
  int state;
  int max_mtu;
  int active_mtu;
  int gid_tbl_len;
  uint32_t port_cap_flags;
  uint32_t max_msg_sz;
  uint32_t bad_pkey_cntr;
  uint32_t qkey_viol_cntr;
  uint16_t pkey_tbl_len;
  uint16_t lid;
  uint16_t sm_lid;
  uint8_t lmc;
  uint8_t max_vl_num;
  uint8_t sm_sl;
  uint8_t subnet_timeout;
  uint8_t init_type_reply;
  uint8_t active_width;
  uint8_t active_speed;
  uint8_t phys_state;
  uint8_t link_layer;
};

using TbIbvContext = void;
using TbIbvPd = void;
using TbIbvCq = void;
using TbIbvDevice = void;

#endif

struct RdmaVerbsApi {
  void* dl_handle{nullptr};
  TbIbvDevice** (*get_device_list)(int* num_devices){nullptr};
  void (*free_device_list)(TbIbvDevice** list){nullptr};
  const char* (*get_device_name)(TbIbvDevice* device){nullptr};
  TbIbvContext* (*open_device)(TbIbvDevice* device){nullptr};
  int (*close_device)(TbIbvContext* context){nullptr};
  TbIbvPd* (*alloc_pd)(TbIbvContext* context){nullptr};
  int (*dealloc_pd)(TbIbvPd* pd){nullptr};
  TbIbvCq* (*create_cq)(
      TbIbvContext* context,
      int cqe,
      void* cq_context,
      void* channel,
      int comp_vector){nullptr};
  int (*destroy_cq)(TbIbvCq* cq){nullptr};
  TbIbvQp* (*create_qp)(TbIbvPd* pd, TbIbvQpInitAttr* attr){nullptr};
  int (*destroy_qp)(TbIbvQp* qp){nullptr};
  int (*modify_qp)(TbIbvQp* qp, TbIbvQpAttr* attr, int attr_mask){nullptr};
  int (*query_qp)(
      TbIbvQp* qp,
      TbIbvQpAttr* attr,
      int attr_mask,
      TbIbvQpInitAttr* init_attr){nullptr};
  TbIbvMr* (*reg_mr)(TbIbvPd* pd, void* addr, size_t length, int access){nullptr};
  int (*dereg_mr)(TbIbvMr* mr){nullptr};
  int (*query_port)(TbIbvContext* context, uint8_t port_num, TbIbvPortAttr* port_attr){nullptr};
  int (*query_gid)(TbIbvContext* context, uint8_t port_num, int index, TbIbvGid* gid){nullptr};
#if !defined(TP_TB_HAS_OS_IBVERBS_H)
  int (*post_send_sym)(TbIbvQp* qp, TbIbvSendWr* wr, TbIbvSendWr** bad_wr){nullptr};
  int (*post_recv_sym)(TbIbvQp* qp, TbIbvRecvWr* wr, TbIbvRecvWr** bad_wr){nullptr};
  int (*poll_cq_sym)(TbIbvCq* cq, int num_entries, TbIbvWc* wc){nullptr};
#endif

  int postSend(TbIbvQp* qp, TbIbvSendWr* wr, TbIbvSendWr** bad_wr) const {
#if defined(TP_TB_HAS_OS_IBVERBS_H)
    return ::ibv_post_send(qp, wr, bad_wr);
#else
    return post_send_sym ? post_send_sym(qp, wr, bad_wr) : -1;
#endif
  }

  int postRecv(TbIbvQp* qp, TbIbvRecvWr* wr, TbIbvRecvWr** bad_wr) const {
#if defined(TP_TB_HAS_OS_IBVERBS_H)
    return ::ibv_post_recv(qp, wr, bad_wr);
#else
    return post_recv_sym ? post_recv_sym(qp, wr, bad_wr) : -1;
#endif
  }

  int pollCq(TbIbvCq* cq, int num_entries, TbIbvWc* wc) const {
#if defined(TP_TB_HAS_OS_IBVERBS_H)
    return ::ibv_poll_cq(cq, num_entries, wc);
#else
    return poll_cq_sym ? poll_cq_sym(cq, num_entries, wc) : -1;
#endif
  }

  bool canPostAndPoll() const noexcept {
#if defined(TP_TB_HAS_OS_IBVERBS_H)
    return loaded();
#else
    return loaded() && post_send_sym && post_recv_sym && poll_cq_sym;
#endif
  }

  bool loaded() const noexcept {
    return dl_handle != nullptr && get_device_list && free_device_list &&
           get_device_name && open_device && close_device && alloc_pd &&
           dealloc_pd && create_cq && destroy_cq && create_qp && destroy_qp &&
           modify_qp && reg_mr && dereg_mr;
  }

  static const RdmaVerbsApi& instance() {
    static RdmaVerbsApi api = loadOnce();
    return api;
  }

 private:
  static RdmaVerbsApi loadOnce() {
    RdmaVerbsApi api;
#if defined(__APPLE__)
    const char* candidates[] = {"librdma.dylib", "/usr/lib/librdma.dylib"};
    for (const char* path : candidates) {
      api.dl_handle = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (api.dl_handle) {
        break;
      }
    }
    if (!api.dl_handle) {
      return api;
    }
    auto sym = [&](const char* name) -> void* {
      return ::dlsym(api.dl_handle, name);
    };
    api.get_device_list =
        reinterpret_cast<decltype(api.get_device_list)>(sym("ibv_get_device_list"));
    api.free_device_list =
        reinterpret_cast<decltype(api.free_device_list)>(sym("ibv_free_device_list"));
    api.get_device_name =
        reinterpret_cast<decltype(api.get_device_name)>(sym("ibv_get_device_name"));
    api.open_device =
        reinterpret_cast<decltype(api.open_device)>(sym("ibv_open_device"));
    api.close_device =
        reinterpret_cast<decltype(api.close_device)>(sym("ibv_close_device"));
    api.alloc_pd =
        reinterpret_cast<decltype(api.alloc_pd)>(sym("ibv_alloc_pd"));
    api.dealloc_pd =
        reinterpret_cast<decltype(api.dealloc_pd)>(sym("ibv_dealloc_pd"));
    api.create_cq =
        reinterpret_cast<decltype(api.create_cq)>(sym("ibv_create_cq"));
    api.destroy_cq =
        reinterpret_cast<decltype(api.destroy_cq)>(sym("ibv_destroy_cq"));
    api.create_qp =
        reinterpret_cast<decltype(api.create_qp)>(sym("ibv_create_qp"));
    api.destroy_qp =
        reinterpret_cast<decltype(api.destroy_qp)>(sym("ibv_destroy_qp"));
    api.modify_qp =
        reinterpret_cast<decltype(api.modify_qp)>(sym("ibv_modify_qp"));
    api.query_qp =
        reinterpret_cast<decltype(api.query_qp)>(sym("ibv_query_qp"));
    api.reg_mr =
        reinterpret_cast<decltype(api.reg_mr)>(sym("ibv_reg_mr"));
    api.dereg_mr =
        reinterpret_cast<decltype(api.dereg_mr)>(sym("ibv_dereg_mr"));
    api.query_port =
        reinterpret_cast<decltype(api.query_port)>(sym("ibv_query_port"));
    api.query_gid =
        reinterpret_cast<decltype(api.query_gid)>(sym("ibv_query_gid"));
#if !defined(TP_TB_HAS_OS_IBVERBS_H)
    api.post_send_sym =
        reinterpret_cast<decltype(api.post_send_sym)>(sym("ibv_post_send"));
    api.post_recv_sym =
        reinterpret_cast<decltype(api.post_recv_sym)>(sym("ibv_post_recv"));
    api.poll_cq_sym =
        reinterpret_cast<decltype(api.poll_cq_sym)>(sym("ibv_poll_cq"));
#endif
#endif
    return api;
  }
};

std::string gidToHex(const TbIbvGid& gid) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(32, '0');
  for (int i = 0; i < 16; ++i) {
    out[2 * i] = kHex[(gid.raw[i] >> 4) & 0xf];
    out[2 * i + 1] = kHex[gid.raw[i] & 0xf];
  }
  return out;
}

bool hexToGid(const std::string& hex, TbIbvGid& gid) {
  if (hex.size() != 32) {
    return false;
  }
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  for (int i = 0; i < 16; ++i) {
    int hi = nib(hex[2 * i]);
    int lo = nib(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    gid.raw[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

bool isIpv4MappedGid(const TbIbvGid& gid) noexcept {
  for (int i = 0; i < 10; ++i) {
    if (gid.raw[i] != 0) return false;
  }
  return gid.raw[10] == 0xff && gid.raw[11] == 0xff;
}

bool isNonZeroGid(const TbIbvGid& gid) noexcept {
  for (int i = 0; i < 16; ++i) {
    if (gid.raw[i] != 0) return true;
  }
  return false;
}

} // namespace

// ---------------------------------------------------------------------------
// ProcessGroupTB::RdmaState — multi-stripe Apple Silicon TB5 RDMA state
// ---------------------------------------------------------------------------

struct ProcessGroupTB::RdmaState {
  static constexpr size_t kStagingBytes = 4 * 1024 * 1024;  // 4 MiB page-aligned
  static constexpr size_t kRecvSlots = 2;  // Double-buffered UC recv slots
  static constexpr uint32_t kStallCheckPolls = 4096;

  struct StripeLink {
    std::string device_name;
    TbIbvContext* ctx{nullptr};
    TbIbvPd* pd{nullptr};
    TbIbvCq* send_cq{nullptr};
    TbIbvCq* recv_cq{nullptr};
    void* staging_send{nullptr};
    void* staging_recv[kRecvSlots]{nullptr, nullptr};
    TbIbvMr* send_mr{nullptr};
    TbIbvMr* recv_mr[kRecvSlots]{nullptr, nullptr};
    uint16_t lid{0};
    uint8_t sgid_index{0};
    TbIbvGid gid{};
    std::vector<TbIbvQp*> peer_qps;
    std::vector<std::array<uint64_t, kRecvSlots>> peer_remote_addr;
    std::vector<std::array<uint32_t, kRecvSlots>> peer_rkey;
    std::vector<uint64_t> peer_seq;
    std::vector<uint32_t> peer_qpn;
    std::vector<uint32_t> peer_psn;
    std::vector<uint16_t> peer_lid;
    std::vector<TbIbvGid> peer_gid;
  };

  std::vector<StripeLink> links;
  bool data_path_ready{false};

  ~RdmaState() {
    const auto& api = RdmaVerbsApi::instance();
    if (!api.loaded()) {
      return;
    }
    for (auto& link : links) {
      for (auto* qp : link.peer_qps) {
        if (qp) api.destroy_qp(qp);
      }
      if (link.send_mr) api.dereg_mr(link.send_mr);
      for (size_t i = 0; i < kRecvSlots; ++i) {
        if (link.recv_mr[i]) api.dereg_mr(link.recv_mr[i]);
        std::free(link.staging_recv[i]);
      }
      std::free(link.staging_send);
      if (link.send_cq) api.destroy_cq(link.send_cq);
      if (link.recv_cq) api.destroy_cq(link.recv_cq);
      if (link.pd) api.dealloc_pd(link.pd);
      if (link.ctx) api.close_device(link.ctx);
    }
    links.clear();
  }

  static bool checkQpHealthy(const RdmaVerbsApi& api, TbIbvQp* qp) {
    if (!api.query_qp || !qp) return true;
    TbIbvQpAttr attr{};
    TbIbvQpInitAttr init_attr{};
    if (api.query_qp(qp, &attr, kIbvQpState, &init_attr) != 0) {
      return true;
    }
    return attr.qp_state != kIbvQpsErr && attr.qp_state != kIbvQpsSqe;
  }

  static std::unique_ptr<RdmaState> tryInit(
      Store& store,
      const std::string& group_key,
      int rank,
      int world_size,
      int max_stripes,
      std::chrono::milliseconds timeout) {
    const auto& api = RdmaVerbsApi::instance();
    if (!api.canPostAndPoll() || world_size <= 1) {
      return nullptr;
    }
    int num_devs = 0;
    TbIbvDevice** dev_list = api.get_device_list(&num_devs);
    if (!dev_list || num_devs <= 0) {
      if (dev_list) api.free_device_list(dev_list);
      return nullptr;
    }

    auto state = std::make_unique<RdmaState>();
    const int limit = std::max(1, std::min({num_devs, max_stripes, kTBMaxStripes}));
    const int mr_access =
        kIbvAccessLocalWrite | kIbvAccessRemoteWrite | kIbvAccessRemoteRead;

    for (int d = 0; d < limit; ++d) {
      if (!dev_list[d]) break;
      const char* raw_name = api.get_device_name(dev_list[d]);
      TbIbvContext* ctx = api.open_device(dev_list[d]);
      if (!ctx) continue;

      TbIbvPortAttr pattr{};
      int gid_tbl_len = 1;
      uint16_t lid = 0;
      if (api.query_port && api.query_port(ctx, 1, &pattr) == 0) {
        lid = pattr.lid;
        gid_tbl_len = std::max(1, pattr.gid_tbl_len);
      }

      // Scan port GID table for an active IPv4-mapped GID (required by macOS
      // Thunderbolt RDMA interfaces once link-local/IPv4 is configured).
      TbIbvGid chosen_gid{};
      uint8_t chosen_sgid_index = 0;
      bool found_gid = false;
      if (api.query_gid) {
        for (int gi = 0; gi < gid_tbl_len; ++gi) {
          TbIbvGid cand{};
          if (api.query_gid(ctx, 1, gi, &cand) == 0 && isIpv4MappedGid(cand)) {
            chosen_gid = cand;
            chosen_sgid_index = static_cast<uint8_t>(gi);
            found_gid = true;
            break;
          }
        }
        if (!found_gid) {
          TbIbvGid fallback{};
          if (api.query_gid(ctx, 1, 0, &fallback) == 0 && isNonZeroGid(fallback)) {
            chosen_gid = fallback;
            chosen_sgid_index = 0;
            found_gid = true;
          }
        }
      }
      if (!found_gid) {
        api.close_device(ctx);
        continue;
      }

      TbIbvPd* pd = api.alloc_pd(ctx);
      TbIbvCq* scq = pd ? api.create_cq(ctx, 256, nullptr, nullptr, 0) : nullptr;
      TbIbvCq* rcq = scq ? api.create_cq(ctx, 256, nullptr, nullptr, 0) : nullptr;
      void* sbuf = nullptr;
      void* rbuf[kRecvSlots]{nullptr, nullptr};
      if (rcq) {
        if (::posix_memalign(&sbuf, kTBApplePageSize, kStagingBytes) != 0) sbuf = nullptr;
        for (size_t i = 0; i < kRecvSlots; ++i) {
          if (::posix_memalign(&rbuf[i], kTBApplePageSize, kStagingBytes) != 0) {
            rbuf[i] = nullptr;
          }
        }
      }
      TbIbvMr* smr = (sbuf && pd) ? api.reg_mr(pd, sbuf, kStagingBytes, mr_access) : nullptr;
      TbIbvMr* rmr[kRecvSlots]{nullptr, nullptr};
      bool all_rmr = (smr != nullptr);
      for (size_t i = 0; i < kRecvSlots; ++i) {
        rmr[i] = (rbuf[i] && pd) ? api.reg_mr(pd, rbuf[i], kStagingBytes, mr_access) : nullptr;
        if (!rmr[i]) all_rmr = false;
      }

      if (!all_rmr) {
        if (smr) api.dereg_mr(smr);
        for (size_t i = 0; i < kRecvSlots; ++i) {
          if (rmr[i]) api.dereg_mr(rmr[i]);
          std::free(rbuf[i]);
        }
        std::free(sbuf);
        if (rcq) api.destroy_cq(rcq);
        if (scq) api.destroy_cq(scq);
        if (pd) api.dealloc_pd(pd);
        api.close_device(ctx);
        continue;
      }

      StripeLink link;
      link.device_name = raw_name ? std::string(raw_name) : ("rdma_" + std::to_string(d));
      link.ctx = ctx;
      link.pd = pd;
      link.send_cq = scq;
      link.recv_cq = rcq;
      link.staging_send = sbuf;
      link.send_mr = smr;
      for (size_t i = 0; i < kRecvSlots; ++i) {
        link.staging_recv[i] = rbuf[i];
        link.recv_mr[i] = rmr[i];
      }
      link.lid = lid;
      link.sgid_index = chosen_sgid_index;
      link.gid = chosen_gid;

      link.peer_qps.assign(static_cast<size_t>(world_size), nullptr);
      link.peer_remote_addr.assign(static_cast<size_t>(world_size), {0, 0});
      link.peer_rkey.assign(static_cast<size_t>(world_size), {0, 0});
      link.peer_seq.assign(static_cast<size_t>(world_size), 0);
      link.peer_qpn.assign(static_cast<size_t>(world_size), 0);
      link.peer_psn.assign(static_cast<size_t>(world_size), 0);
      link.peer_lid.assign(static_cast<size_t>(world_size), 0);
      link.peer_gid.assign(static_cast<size_t>(world_size), TbIbvGid{});

      bool qps_ok = true;
      for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        TbIbvQpInitAttr qinit{};
        qinit.qp_context = ctx;
        qinit.send_cq = scq;
        qinit.recv_cq = rcq;
        qinit.cap.max_send_wr = 64;
        qinit.cap.max_recv_wr = 64;
        qinit.cap.max_send_sge = 1;
        qinit.cap.max_recv_sge = 1;
        qinit.cap.max_inline_data = 64;
        qinit.qp_type = static_cast<decltype(qinit.qp_type)>(kIbvQptUc);
        qinit.sq_sig_all = 0;
        TbIbvQp* qp = api.create_qp(pd, &qinit);
        if (!qp) {
          qinit.cap.max_inline_data = 0;
          qp = api.create_qp(pd, &qinit);
        }
        if (!qp) {
          qps_ok = false;
          break;
        }
        TbIbvQpAttr init_attr{};
        init_attr.qp_state = static_cast<decltype(init_attr.qp_state)>(kIbvQpsInit);
        init_attr.pkey_index = 0;
        init_attr.port_num = 1;
        init_attr.qp_access_flags = static_cast<unsigned int>(mr_access);
        const int init_mask =
            kIbvQpState | kIbvQpPkeyIndex | kIbvQpPort | kIbvQpAccessFlags;
        if (api.modify_qp(qp, &init_attr, init_mask) != 0) {
          api.destroy_qp(qp);
          qps_ok = false;
          break;
        }
        link.peer_qps[static_cast<size_t>(p)] = qp;
      }

      if (!qps_ok) {
        for (auto* qp : link.peer_qps) {
          if (qp) api.destroy_qp(qp);
        }
        api.dereg_mr(smr);
        for (size_t i = 0; i < kRecvSlots; ++i) {
          api.dereg_mr(rmr[i]);
          std::free(rbuf[i]);
        }
        std::free(sbuf);
        api.destroy_cq(rcq);
        api.destroy_cq(scq);
        api.dealloc_pd(pd);
        api.close_device(ctx);
        continue;
      }

      state->links.push_back(std::move(link));
    }

    api.free_device_list(dev_list);

    const std::string count_prefix = "tb_rdma/" + group_key + "/nlinks/";
    const std::string my_count = std::to_string(state->links.size());
    store.set(
        count_prefix + std::to_string(rank),
        std::vector<uint8_t>(my_count.begin(), my_count.end()));
    std::vector<std::string> count_keys;
    for (int r = 0; r < world_size; ++r) {
      count_keys.push_back(count_prefix + std::to_string(r));
    }
    if (!store.wait(count_keys, timeout)) {
      return nullptr;
    }
    size_t common_links = state->links.size();
    for (int r = 0; r < world_size; ++r) {
      auto raw = store.get(count_keys[static_cast<size_t>(r)]);
      std::string s(raw.begin(), raw.end());
      common_links = std::min(common_links, static_cast<size_t>(std::stoul(s)));
    }
    if (common_links == 0) {
      return nullptr;
    }
    while (state->links.size() > common_links) {
      state->links.pop_back();
    }

    bool all_rts = true;
    for (size_t s = 0; s < common_links && all_rts; ++s) {
      auto& link = state->links[s];
      for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        TbIbvQp* qp = link.peer_qps[static_cast<size_t>(p)];
        const uint32_t local_psn =
            static_cast<uint32_t>((rank * 997 + p * 31 + s * 7 + 1) & 0xffffffu);
        std::ostringstream oss;
        oss << link.lid << " " << qp->qp_num << " " << local_psn << " "
            << gidToHex(link.gid) << " "
            << reinterpret_cast<uintptr_t>(link.staging_recv[0]) << " "
            << link.recv_mr[0]->rkey << " "
            << reinterpret_cast<uintptr_t>(link.staging_recv[1]) << " "
            << link.recv_mr[1]->rkey;
        const std::string payload = oss.str();
        const std::string key =
            "tb_rdma/" + group_key + "/qp/" + std::to_string(s) + "/" +
            std::to_string(rank) + "_" + std::to_string(p);
        store.set(key, std::vector<uint8_t>(payload.begin(), payload.end()));
      }

      for (int p = 0; p < world_size; ++p) {
        if (p == rank) continue;
        const std::string peer_key =
            "tb_rdma/" + group_key + "/qp/" + std::to_string(s) + "/" +
            std::to_string(p) + "_" + std::to_string(rank);
        if (!store.wait({peer_key}, timeout)) {
          all_rts = false;
          break;
        }
        auto raw = store.get(peer_key);
        std::istringstream iss(std::string(raw.begin(), raw.end()));
        uint16_t peer_lid = 0;
        uint32_t peer_qpn = 0;
        uint32_t peer_psn = 0;
        std::string gid_hex;
        uintptr_t remote_addr0 = 0;
        uint32_t remote_rkey0 = 0;
        uintptr_t remote_addr1 = 0;
        uint32_t remote_rkey1 = 0;
        TbIbvGid peer_gid{};
        if (!(iss >> peer_lid >> peer_qpn >> peer_psn >> gid_hex >>
              remote_addr0 >> remote_rkey0 >> remote_addr1 >> remote_rkey1) ||
            !hexToGid(gid_hex, peer_gid)) {
          all_rts = false;
          break;
        }

        const uint32_t local_psn =
            static_cast<uint32_t>((rank * 997 + p * 31 + s * 7 + 1) & 0xffffffu);
        TbIbvQp* qp = link.peer_qps[static_cast<size_t>(p)];

        TbIbvQpAttr rtr{};
        rtr.qp_state = static_cast<decltype(rtr.qp_state)>(kIbvQpsRtr);
        rtr.path_mtu = static_cast<decltype(rtr.path_mtu)>(kIbvMtu1024);
        rtr.dest_qp_num = peer_qpn;
        rtr.rq_psn = peer_psn;
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.dlid = peer_lid;
        rtr.ah_attr.port_num = 1;
        rtr.ah_attr.grh.dgid = peer_gid;
        rtr.ah_attr.grh.sgid_index = link.sgid_index;
        rtr.ah_attr.grh.hop_limit = 1;
        const int rtr_mask =
            kIbvQpState | kIbvQpAv | kIbvQpPathMtu | kIbvQpDestQpn | kIbvQpRqPsn;
        if (api.modify_qp(qp, &rtr, rtr_mask) != 0) {
          all_rts = false;
          break;
        }

        TbIbvQpAttr rts{};
        rts.qp_state = static_cast<decltype(rts.qp_state)>(kIbvQpsRts);
        rts.sq_psn = local_psn;
        if (api.modify_qp(qp, &rts, kIbvQpState | kIbvQpSqPsn) != 0) {
          all_rts = false;
          break;
        }

        // Pre-post kRecvSlots recv WRs so every UC RDMA_WRITE_WITH_IMM finds a
        // posted descriptor before any peer can send.
        for (size_t slot = 0; slot < kRecvSlots; ++slot) {
          TbIbvRecvWr rwr{};
          rwr.wr_id = static_cast<uint64_t>(s);
          TbIbvRecvWr* bad_rwr = nullptr;
          if (api.postRecv(qp, &rwr, &bad_rwr) != 0) {
            all_rts = false;
            break;
          }
        }
        if (!all_rts) break;

        link.peer_remote_addr[static_cast<size_t>(p)] = {
            static_cast<uint64_t>(remote_addr0),
            static_cast<uint64_t>(remote_addr1)};
        link.peer_rkey[static_cast<size_t>(p)] = {remote_rkey0, remote_rkey1};
        link.peer_qpn[static_cast<size_t>(p)] = peer_qpn;
        link.peer_psn[static_cast<size_t>(p)] = peer_psn;
        link.peer_lid[static_cast<size_t>(p)] = peer_lid;
        link.peer_gid[static_cast<size_t>(p)] = peer_gid;
      }
    }

    // Barrier via store after RTS + initial recv WR pre-posting so no rank can
    // issue an RDMA write before all peers have pre-posted recv descriptors.
    const std::string ready_prefix = "tb_rdma/" + group_key + "/ready/";
    const std::string my_ready = all_rts ? "1" : "0";
    store.set(
        ready_prefix + std::to_string(rank),
        std::vector<uint8_t>(my_ready.begin(), my_ready.end()));
    std::vector<std::string> ready_keys;
    for (int r = 0; r < world_size; ++r) {
      ready_keys.push_back(ready_prefix + std::to_string(r));
    }
    if (!store.wait(ready_keys, timeout)) {
      return nullptr;
    }
    for (int r = 0; r < world_size; ++r) {
      auto raw = store.get(ready_keys[static_cast<size_t>(r)]);
      if (raw.empty() || raw[0] != '1') {
        all_rts = false;
      }
    }

    state->data_path_ready = all_rts && !state->links.empty();
    return state->data_path_ready ? std::move(state) : nullptr;
  }

  // Bidirectional double-buffered RDMA_WRITE_WITH_IMM exchange with `peer`.
  // Alternating `staging_recv[seq & 1]` with `kRecvSlots == 2` pre-posted recv
  // WRs guarantees zero UC recv-buffer overwrite across both multi-round chunks
  // and back-to-back calls (slot `s` cannot be rewritten until peer completes
  // copying slot `s`, replenishes its RQ, and sends slot `s ^ 1`).
  bool exchangeEqual(
      int peer,
      const void* send_buf,
      void* recv_buf,
      size_t nbytes,
      std::atomic<uint64_t>& rdma_direct_ops,
      std::atomic<uint64_t>& striped_ops) {
    if (!data_path_ready || links.empty() || nbytes == 0) {
      return false;
    }
    const auto& api = RdmaVerbsApi::instance();
    const int nstripes =
        ProcessGroupTB::selectStripeCount(nbytes, static_cast<int>(links.size()));
    const size_t max_round_bytes = kStagingBytes * static_cast<size_t>(nstripes);
    const auto* send_all = static_cast<const uint8_t*>(send_buf);
    auto* recv_all = static_cast<uint8_t*>(recv_buf);

    for (size_t round_off = 0; round_off < nbytes; round_off += max_round_bytes) {
      const size_t round_len = std::min(max_round_bytes, nbytes - round_off);
      const size_t stripe_chunk =
          (round_len + static_cast<size_t>(nstripes) - 1) / static_cast<size_t>(nstripes);

      int active_stripes = 0;
      size_t slots[kTBMaxStripes]{};
      for (int s = 0; s < nstripes; ++s) {
        const size_t off = static_cast<size_t>(s) * stripe_chunk;
        if (off >= round_len) break;
        const size_t len = std::min(stripe_chunk, round_len - off);
        auto& link = links[static_cast<size_t>(s)];
        const size_t slot = static_cast<size_t>(
            link.peer_seq[static_cast<size_t>(peer)]++ & (kRecvSlots - 1));
        slots[s] = slot;

        std::memcpy(link.staging_send, send_all + round_off + off, len);

        TbIbvSge sge{};
        sge.addr = reinterpret_cast<uint64_t>(link.staging_send);
        sge.length = static_cast<uint32_t>(len);
        sge.lkey = link.send_mr->lkey;

        TbIbvSendWr swr{};
        swr.wr_id = static_cast<uint64_t>(s);
        swr.sg_list = &sge;
        swr.num_sge = 1;
        swr.opcode = static_cast<decltype(swr.opcode)>(kIbvWrRdmaWriteWithImm);
        swr.send_flags = kIbvSendSignaled;
        swr.imm_data = static_cast<uint32_t>(len);
        swr.wr.rdma.remote_addr =
            link.peer_remote_addr[static_cast<size_t>(peer)][slot];
        swr.wr.rdma.rkey = link.peer_rkey[static_cast<size_t>(peer)][slot];

        TbIbvSendWr* bad_swr = nullptr;
        if (api.postSend(link.peer_qps[static_cast<size_t>(peer)], &swr, &bad_swr) != 0) {
          data_path_ready = false;
          return false;
        }
        ++active_stripes;
      }

      for (int s = 0; s < active_stripes; ++s) {
        const size_t off = static_cast<size_t>(s) * stripe_chunk;
        const size_t len = std::min(stripe_chunk, round_len - off);
        auto& link = links[static_cast<size_t>(s)];
        TbIbvQp* qp = link.peer_qps[static_cast<size_t>(peer)];

        TbIbvWc swc{};
        uint32_t polls = 0;
        for (;;) {
          const int n = api.pollCq(link.send_cq, 1, &swc);
          if (n > 0) break;
          if (n < 0) {
            data_path_ready = false;
            return false;
          }
          if ((++polls % kStallCheckPolls) == 0 && !checkQpHealthy(api, qp)) {
            data_path_ready = false;
            return false;
          }
          cpuRelax();
        }
        if (swc.status != 0) {
          data_path_ready = false;
          return false;
        }

        TbIbvWc rwc{};
        polls = 0;
        for (;;) {
          const int n = api.pollCq(link.recv_cq, 1, &rwc);
          if (n > 0) break;
          if (n < 0) {
            data_path_ready = false;
            return false;
          }
          if ((++polls % kStallCheckPolls) == 0 && !checkQpHealthy(api, qp)) {
            data_path_ready = false;
            return false;
          }
          cpuRelax();
        }
        if (rwc.status != 0) {
          data_path_ready = false;
          return false;
        }

        std::memcpy(recv_all + round_off + off, link.staging_recv[slots[s]], len);

        // Replenish RQ back to kRecvSlots after copying out of staging_recv[slot].
        TbIbvRecvWr rwr{};
        rwr.wr_id = static_cast<uint64_t>(s);
        TbIbvRecvWr* bad_rwr = nullptr;
        if (api.postRecv(qp, &rwr, &bad_rwr) != 0) {
          data_path_ready = false;
          return false;
        }
      }
    }

    rdma_direct_ops.fetch_add(1, std::memory_order_relaxed);
    if (nstripes > 1) {
      striped_ops.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// WorkTB (adaptive spin-then-sleep fast path for sub-microsecond handoff)
// ---------------------------------------------------------------------------

WorkTB::WorkTB(std::string op_name, std::vector<Tensor> outputs)
    : op_name_(std::move(op_name)), outputs_(std::move(outputs)) {}

bool WorkTB::wait(int64_t timeout_ms) {
  if (completed_fast_.load(std::memory_order_acquire)) {
    if (!has_error_.load(std::memory_order_acquire)) {
      return true;
    }
  } else if (timeout_ms != 0) {
    const int64_t budget = spinBudgetUs();
    if (budget > 0) {
      const int64_t eff_budget =
          timeout_ms > 0 ? std::min<int64_t>(budget, timeout_ms * 1000) : budget;
      const int64_t t0 = nowUs();
      uint32_t iter = 0;
      while (!completed_fast_.load(std::memory_order_acquire)) {
        cpuRelax();
        if ((++iter & 31u) == 0 && (nowUs() - t0) >= eff_budget) {
          break;
        }
      }
      if (completed_fast_.load(std::memory_order_acquire) &&
          !has_error_.load(std::memory_order_acquire)) {
        return true;
      }
    }
  }

  std::unique_lock<std::mutex> lock(mutex_);
  if (timeout_ms < 0) {
    cv_.wait(lock, [this] { return completed_; });
  } else {
    if (!cv_.wait_for(
            lock,
            std::chrono::milliseconds(timeout_ms),
            [this] { return completed_; })) {
      return false;
    }
  }
  if (exception_) {
    std::rethrow_exception(exception_);
  }
  return true;
}

bool WorkTB::is_completed() const {
  return completed_fast_.load(std::memory_order_acquire);
}

void WorkTB::abort() {
  finishWithError(
      std::make_exception_ptr(std::runtime_error("WorkTB aborted")));
}

int WorkTB::source_rank() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return source_rank_;
}

void WorkTB::finish(int source_rank) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (completed_) return;
    source_rank_ = source_rank;
    has_error_.store(false, std::memory_order_relaxed);
    completed_ = true;
    completed_fast_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
}

void WorkTB::finishWithError(std::exception_ptr eptr) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (completed_) return;
    exception_ = std::move(eptr);
    has_error_.store(true, std::memory_order_release);
    completed_ = true;
    completed_fast_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
}

// ---------------------------------------------------------------------------
// ProcessGroupTB static helpers & lifecycle
// ---------------------------------------------------------------------------

bool ProcessGroupTB::isRdmaRuntimeAvailable() {
  const auto& api = RdmaVerbsApi::instance();
  if (!api.loaded()) {
    return false;
  }
  return !probeRdmaDeviceNames().empty();
}

std::vector<std::string> ProcessGroupTB::probeRdmaDeviceNames() {
  std::vector<std::string> names;
  const auto& api = RdmaVerbsApi::instance();
  if (!api.loaded()) {
    return names;
  }
  int count = 0;
  TbIbvDevice** devs = api.get_device_list(&count);
  if (!devs) {
    return names;
  }
  for (int i = 0; i < count; ++i) {
    if (!devs[i]) break;
    const char* raw = api.get_device_name(devs[i]);
    if (raw && raw[0]) {
      names.emplace_back(raw);
    }
  }
  api.free_device_list(devs);
  return names;
}

size_t ProcessGroupTB::pageAlignedSize(size_t nbytes) {
  if (nbytes == 0) {
    return kTBApplePageSize;
  }
  return ((nbytes + kTBApplePageSize - 1) / kTBApplePageSize) * kTBApplePageSize;
}

int ProcessGroupTB::selectStripeCount(size_t nbytes, int available_links) {
  const int links = std::max(1, std::min(available_links, kTBMaxStripes));
  if (nbytes < kTBRdmaStripeThresholdBytes) {
    return 1;
  }
  return links;
}

ProcessGroupTB::ProcessGroupTB(
    std::shared_ptr<Store> store,
    int rank,
    int size,
    TBOptions options)
    : store_(std::move(store)),
      rank_(rank),
      size_(size),
      options_(std::move(options)) {
  if (size_ <= 0 || rank_ < 0 || rank_ >= size_) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB: invalid rank/size (",
        rank_,
        "/",
        size_,
        ")");
  }
  if (size_ > 1 && !store_) {
    TP_THROW(ValueError, "ProcessGroupTB: Store is required when world_size > 1");
  }
  if (options_.group_name.empty()) {
    options_.group_name = "tb_default";
  }
  if (options_.timeout.count() <= 0) {
    options_.timeout = std::chrono::minutes(30);
  }
  coll_fds_.assign(static_cast<size_t>(size_), -1);
  p2p_fds_.assign(static_cast<size_t>(size_), -1);

  if (size_ > 1) {
    establishMesh();
    if (options_.transport != "tcp") {
      rdma_ = RdmaState::tryInit(
          *store_,
          options_.group_name,
          rank_,
          size_,
          options_.num_stripes,
          options_.timeout);
      if (options_.transport == "rdma" && !rdma_) {
        destroy();
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB: RDMA transport explicitly requested but "
            "librdma.dylib / active TB5 RDMA links are unavailable");
      }
    }
  }

  worker_ = std::thread(&ProcessGroupTB::workerLoop, this);
  p2p_send_worker_ = std::thread(&ProcessGroupTB::p2pSendLoop, this);
  p2p_recv_worker_ = std::thread(&ProcessGroupTB::p2pRecvLoop, this);
}

ProcessGroupTB::~ProcessGroupTB() {
  destroy();
}

void ProcessGroupTB::destroy() {
  if (destroyed_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    stop_ = true;
    queue_has_work_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> lock(p2p_send_q_mutex_);
  }
  {
    std::lock_guard<std::mutex> lock(p2p_recv_q_mutex_);
  }
  queue_cv_.notify_all();
  p2p_send_q_cv_.notify_all();
  p2p_recv_q_cv_.notify_all();
  for (int fd : coll_fds_) {
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
    }
  }
  for (int fd : p2p_fds_) {
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
    }
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  if (p2p_send_worker_.joinable()) {
    p2p_send_worker_.join();
  }
  if (p2p_recv_worker_.joinable()) {
    p2p_recv_worker_.join();
  }
  rdma_.reset();
  for (int& fd : coll_fds_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
  for (int& fd : p2p_fds_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
}

void ProcessGroupTB::setTimeout(std::chrono::milliseconds timeout) {
  if (timeout.count() < 0) {
    TP_THROW(ValueError, "ProcessGroupTB: timeout must be non-negative");
  }
  options_.timeout = timeout;
  for (int fd : coll_fds_) {
    if (fd >= 0) configureSocket(fd, timeout);
  }
  for (int fd : p2p_fds_) {
    if (fd >= 0) configureSocket(fd, timeout);
  }
}

std::string ProcessGroupTB::activeTransport() const {
  if (rdma_ && rdma_->data_path_ready) {
    return "tb_rdma";
  }
  return "tb_tcp";
}

bool ProcessGroupTB::rdmaAvailable() const {
  return rdma_ && rdma_->data_path_ready;
}

std::vector<std::string> ProcessGroupTB::rdmaDeviceNames() const {
  std::vector<std::string> out;
  if (rdma_) {
    out.reserve(rdma_->links.size());
    for (const auto& link : rdma_->links) {
      out.push_back(link.device_name);
    }
  }
  return out;
}

TBTransportStats ProcessGroupTB::getStats() const {
  TBTransportStats s;
  s.active_transport = activeTransport();
  s.all_reduces = stat_all_reduces_.load(std::memory_order_relaxed);
  s.p2p_sends = stat_p2p_sends_.load(std::memory_order_relaxed);
  s.p2p_recvs = stat_p2p_recvs_.load(std::memory_order_relaxed);
  s.bytes_sent = stat_bytes_sent_.load(std::memory_order_relaxed);
  s.bytes_received = stat_bytes_received_.load(std::memory_order_relaxed);
  s.rdma_direct_ops = stat_rdma_direct_ops_.load(std::memory_order_relaxed);
  s.striped_ops = stat_striped_ops_.load(std::memory_order_relaxed);
  return s;
}

// ---------------------------------------------------------------------------
// Full-Mesh Persistent Non-Blocking TCP Connection Setup via C++ Store
// ---------------------------------------------------------------------------

void ProcessGroupTB::establishMesh() {
  const std::string adv_host = resolveAdvertiseAddress(options_.interface_addr);
  const bool bind_loopback = (adv_host == "127.0.0.1" || adv_host == "localhost");

  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    TP_THROW(RuntimeError, "ProcessGroupTB: failed to create listening socket");
  }
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  struct sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  addr.sin_addr.s_addr = bind_loopback ? htonl(INADDR_LOOPBACK) : htonl(INADDR_ANY);
  bool bound_ok = false;
  if (!bind_loopback) {
    if (const char* port_env = std::getenv("TP_TB_PORT"); port_env && port_env[0]) {
      const long base_port = std::strtol(port_env, nullptr, 10);
      if (base_port > 0 && base_port < 65536) {
        for (int off = 0; off < 16; ++off) {
          const long cand = base_port + off;
          if (cand >= 65536) break;
          addr.sin_port = htons(static_cast<uint16_t>(cand));
          if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
            bound_ok = true;
            break;
          }
          if (errno != EADDRINUSE) {
            break;
          }
        }
      }
      if (!bound_ok) {
        addr.sin_port = 0;
      }
    }
  }
  if (!bound_ok &&
      ::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(listen_fd);
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: bind failed (errno=",
        err,
        ": ",
        std::strerror(err),
        ")");
  }
  if (::listen(listen_fd, std::max(16, size_ * 4)) != 0) {
    const int err = errno;
    ::close(listen_fd);
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: listen failed (errno=",
        err,
        ": ",
        std::strerror(err),
        ")");
  }
  struct sockaddr_in bound{};
  socklen_t bound_len = sizeof(bound);
  if (::getsockname(
          listen_fd, reinterpret_cast<struct sockaddr*>(&bound), &bound_len) != 0) {
    ::close(listen_fd);
    TP_THROW(RuntimeError, "ProcessGroupTB: getsockname failed");
  }
  const uint16_t listen_port = ntohs(bound.sin_port);

  std::string local_hostname;
#if !defined(_WIN32)
  {
    char hbuf[256] = {};
    if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0 && hbuf[0]) {
      local_hostname = hbuf;
    }
  }
#endif

  const std::string ep_prefix = "tb_mesh/" + options_.group_name + "/ep/";
  const std::string ep_val =
      adv_host + ":" + std::to_string(listen_port) + "|" + local_hostname;
  store_->set(
      ep_prefix + std::to_string(rank_),
      std::vector<uint8_t>(ep_val.begin(), ep_val.end()));

  // Only wait on peers we will actively connect to (`peer > rank_`); lower
  // ranks connect inbound to us, avoiding unnecessary Store waits/gets.
  std::vector<std::string> peer_keys;
  for (int r = rank_ + 1; r < size_; ++r) {
    peer_keys.push_back(ep_prefix + std::to_string(r));
  }
  if (!peer_keys.empty() && !store_->wait(peer_keys, options_.timeout)) {
    ::close(listen_fd);
    TP_THROW(
        RuntimeError,
        "ProcessGroupTB: timed out waiting for peer endpoints in store");
  }

  struct PeerEndpoint {
    std::string host;
    uint16_t port{0};
    std::string hostname;
  };
  std::vector<PeerEndpoint> endpoints(static_cast<size_t>(size_));
  for (int r = rank_ + 1; r < size_; ++r) {
    auto raw = store_->get(ep_prefix + std::to_string(r));
    std::string ep(raw.begin(), raw.end());
    std::string peer_hname;
    const auto bar = ep.find('|');
    if (bar != std::string::npos) {
      peer_hname = ep.substr(bar + 1);
      ep = ep.substr(0, bar);
    }
    const auto colon = ep.rfind(':');
    if (colon == std::string::npos) {
      ::close(listen_fd);
      TP_THROW(RuntimeError, "ProcessGroupTB: malformed peer endpoint ", ep);
    }
    endpoints[static_cast<size_t>(r)] = PeerEndpoint{
        ep.substr(0, colon),
        static_cast<uint16_t>(std::stoi(ep.substr(colon + 1))),
        std::move(peer_hname)};
  }

  const int expected_incoming = rank_ * 2;
  std::exception_ptr accept_err;
  std::thread accept_thread([&]() {
    try {
      const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
      int accepted = 0;
      while (accepted < expected_incoming) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupTB: timed out accepting incoming peer sockets");
        }
        const int rem_ms = static_cast<int>(
            std::min<int64_t>(
                1000,
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now)
                    .count()));
        struct pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr == 0) continue;
        if (pr < 0) {
          if (errno == EINTR) continue;
          TP_THROW(RuntimeError, "ProcessGroupTB: poll on listen socket failed");
        }
        int conn = ::accept(listen_fd, nullptr, nullptr);
        if (conn < 0) {
          if (errno == EINTR) continue;
          TP_THROW(RuntimeError, "ProcessGroupTB: accept failed");
        }
        configureSocket(conn, options_.timeout);
        MeshHandshake hs{};
        readExactBlocking(conn, &hs, sizeof(hs));
        const uint32_t magic = ntohl(hs.magic);
        const uint32_t peer = ntohl(hs.rank);
        const uint32_t channel = ntohl(hs.channel);
        if (magic != kMeshHandshakeMagic || peer >= static_cast<uint32_t>(size_) ||
            (channel != kChannelColl && channel != kChannelP2P)) {
          ::close(conn);
          TP_THROW(RuntimeError, "ProcessGroupTB: invalid peer handshake");
        }
        setNonBlocking(conn, true);
        if (channel == kChannelColl) {
          coll_fds_[peer] = conn;
        } else {
          p2p_fds_[peer] = conn;
        }
        ++accepted;
      }
    } catch (...) {
      accept_err = std::current_exception();
    }
  });

  std::exception_ptr connect_err;
  try {
    const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
    for (int peer = rank_ + 1; peer < size_; ++peer) {
      const auto& ep = endpoints[static_cast<size_t>(peer)];
      // Same-host peers always dial 127.0.0.1 directly instead of bouncing
      // through an advertised public/NAT/SSH-tunnel IP that may be unroutable
      // from inside the local container.
      const std::string connect_host =
          (!local_hostname.empty() && ep.hostname == local_hostname)
          ? std::string("127.0.0.1")
          : ep.host;
      const uint16_t port = ep.port;
      for (uint32_t ch : {kChannelColl, kChannelP2P}) {
        int fd = -1;
        while (true) {
          struct addrinfo hints{};
          hints.ai_family = AF_INET;
          hints.ai_socktype = SOCK_STREAM;
          struct addrinfo* res = nullptr;
          const std::string port_str = std::to_string(port);
          if (::getaddrinfo(connect_host.c_str(), port_str.c_str(), &hints, &res) == 0 && res) {
            fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (fd >= 0) {
              if (::connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
                ::freeaddrinfo(res);
                break;
              }
              ::close(fd);
              fd = -1;
            }
            ::freeaddrinfo(res);
          }
          if (std::chrono::steady_clock::now() >= deadline) {
            TP_THROW(
                RuntimeError,
                "ProcessGroupTB: rank ",
                rank_,
                " timed out connecting to rank ",
                peer,
                " at ",
                connect_host,
                ":",
                port);
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        configureSocket(fd, options_.timeout);
        MeshHandshake hs{};
        hs.magic = htonl(kMeshHandshakeMagic);
        hs.rank = htonl(static_cast<uint32_t>(rank_));
        hs.channel = htonl(ch);
        writeExactBlocking(fd, &hs, sizeof(hs));
        setNonBlocking(fd, true);
        if (ch == kChannelColl) {
          coll_fds_[static_cast<size_t>(peer)] = fd;
        } else {
          p2p_fds_[static_cast<size_t>(peer)] = fd;
        }
      }
    }
  } catch (...) {
    connect_err = std::current_exception();
  }

  if (accept_thread.joinable()) {
    accept_thread.join();
  }
  ::close(listen_fd);

  if (connect_err) {
    destroy();
    std::rethrow_exception(connect_err);
  }
  if (accept_err) {
    destroy();
    std::rethrow_exception(accept_err);
  }
}

// ---------------------------------------------------------------------------
// Ordered Collective Worker Loop (adaptive spin-then-sleep for <1us wakeup)
// ---------------------------------------------------------------------------

void ProcessGroupTB::workerLoop() {
  const int64_t spin_us = spinBudgetUs();
  for (;;) {
    QueueItem item;
    bool got = false;

    if (spin_us > 0 && !queue_has_work_.load(std::memory_order_acquire)) {
      const int64_t t0 = nowUs();
      uint32_t iter = 0;
      while (!queue_has_work_.load(std::memory_order_acquire)) {
        cpuRelax();
        if ((++iter & 31u) == 0 && (nowUs() - t0) >= spin_us) {
          break;
        }
      }
    }

    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      if (queue_.empty() && !stop_) {
        queue_cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
      }
      if (stop_ && queue_.empty()) {
        return;
      }
      item = std::move(queue_.front());
      queue_.pop_front();
      if (queue_.empty() && !stop_) {
        queue_has_work_.store(false, std::memory_order_release);
      }
      got = true;
    }
    if (got) {
      try {
        const int src_rank = item.fn();
        item.work->finish(src_rank);
      } catch (...) {
        item.work->finishWithError(std::current_exception());
      }
    }
  }
}

std::shared_ptr<WorkTB> ProcessGroupTB::enqueue(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkTB>(std::move(op_name), std::move(outputs));
  seq_.fetch_add(1, std::memory_order_relaxed);
  bool was_empty = false;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stop_) {
      TP_THROW(RuntimeError, "ProcessGroupTB has been destroyed");
    }
    was_empty = queue_.empty();
    queue_.push_back(QueueItem{work, std::move(fn)});
    queue_has_work_.store(true, std::memory_order_release);
  }
  if (was_empty) {
    queue_cv_.notify_one();
  }
  return work;
}

void ProcessGroupTB::p2pSendLoop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock<std::mutex> lock(p2p_send_q_mutex_);
      p2p_send_q_cv_.wait(lock, [this] {
        return destroyed_.load(std::memory_order_acquire) || !p2p_send_q_.empty();
      });
      if (destroyed_.load(std::memory_order_acquire) && p2p_send_q_.empty()) {
        return;
      }
      item = std::move(p2p_send_q_.front());
      p2p_send_q_.pop_front();
    }
    try {
      const int src_rank = item.fn();
      item.work->finish(src_rank);
    } catch (...) {
      item.work->finishWithError(std::current_exception());
    }
  }
}

void ProcessGroupTB::p2pRecvLoop() {
  for (;;) {
    QueueItem item;
    {
      std::unique_lock<std::mutex> lock(p2p_recv_q_mutex_);
      p2p_recv_q_cv_.wait(lock, [this] {
        return destroyed_.load(std::memory_order_acquire) || !p2p_recv_q_.empty();
      });
      if (destroyed_.load(std::memory_order_acquire) && p2p_recv_q_.empty()) {
        return;
      }
      item = std::move(p2p_recv_q_.front());
      p2p_recv_q_.pop_front();
    }
    try {
      const int src_rank = item.fn();
      item.work->finish(src_rank);
    } catch (...) {
      item.work->finishWithError(std::current_exception());
    }
  }
}

std::shared_ptr<WorkTB> ProcessGroupTB::enqueueP2PSend(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkTB>(std::move(op_name), std::move(outputs));
  {
    std::lock_guard<std::mutex> lock(p2p_send_q_mutex_);
    if (destroyed_.load(std::memory_order_acquire)) {
      TP_THROW(RuntimeError, "ProcessGroupTB has been destroyed");
    }
    p2p_send_q_.push_back(QueueItem{work, std::move(fn)});
  }
  p2p_send_q_cv_.notify_one();
  return work;
}

std::shared_ptr<WorkTB> ProcessGroupTB::enqueueP2PRecv(
    std::string op_name,
    std::vector<Tensor> outputs,
    std::function<int()> fn) {
  auto work = std::make_shared<WorkTB>(std::move(op_name), std::move(outputs));
  {
    std::lock_guard<std::mutex> lock(p2p_recv_q_mutex_);
    if (destroyed_.load(std::memory_order_acquire)) {
      TP_THROW(RuntimeError, "ProcessGroupTB has been destroyed");
    }
    p2p_recv_q_.push_back(QueueItem{work, std::move(fn)});
  }
  p2p_recv_q_cv_.notify_one();
  return work;
}

// ---------------------------------------------------------------------------
// Zero-Thread-Spawn Low-Level Collective & P2P Transport Primitives
// ---------------------------------------------------------------------------

void ProcessGroupTB::sendAllColl(int peer, const void* data, size_t nbytes) {
  if (nbytes == 0) return;
  writeExactNB(coll_fds_[static_cast<size_t>(peer)], data, nbytes, options_.timeout);
  stat_bytes_sent_.fetch_add(nbytes, std::memory_order_relaxed);
}

void ProcessGroupTB::recvAllColl(int peer, void* data, size_t nbytes) {
  if (nbytes == 0) return;
  readExactNB(coll_fds_[static_cast<size_t>(peer)], data, nbytes, options_.timeout);
  stat_bytes_received_.fetch_add(nbytes, std::memory_order_relaxed);
}

void ProcessGroupTB::sendRecvRingColl(
    int send_peer,
    const void* send_buf,
    size_t send_bytes,
    int recv_peer,
    void* recv_buf,
    size_t recv_bytes) {
  if (send_bytes == 0 && recv_bytes == 0) return;
  sendRecvPairNB(
      coll_fds_[static_cast<size_t>(send_peer)],
      send_buf,
      send_bytes,
      coll_fds_[static_cast<size_t>(recv_peer)],
      recv_buf,
      recv_bytes,
      options_.timeout);
  stat_bytes_sent_.fetch_add(send_bytes, std::memory_order_relaxed);
  stat_bytes_received_.fetch_add(recv_bytes, std::memory_order_relaxed);
}

void ProcessGroupTB::exchangeColl(
    int peer,
    const void* send_buf,
    size_t send_bytes,
    void* recv_buf,
    size_t recv_bytes) {
  if (send_bytes == 0 && recv_bytes == 0) {
    return;
  }
  if (rdma_ && send_bytes == recv_bytes && send_bytes > 0) {
    if (rdma_->exchangeEqual(
            peer,
            send_buf,
            recv_buf,
            send_bytes,
            stat_rdma_direct_ops_,
            stat_striped_ops_)) {
      stat_bytes_sent_.fetch_add(send_bytes, std::memory_order_relaxed);
      stat_bytes_received_.fetch_add(recv_bytes, std::memory_order_relaxed);
      return;
    }
  }

  const int fd = coll_fds_[static_cast<size_t>(peer)];
  sendRecvPairNB(fd, send_buf, send_bytes, fd, recv_buf, recv_bytes, options_.timeout);
  stat_bytes_sent_.fetch_add(send_bytes, std::memory_order_relaxed);
  stat_bytes_received_.fetch_add(recv_bytes, std::memory_order_relaxed);
  if (send_bytes >= kTBRdmaStripeThresholdBytes) {
    stat_striped_ops_.fetch_add(1, std::memory_order_relaxed);
  }
}

void ProcessGroupTB::exchangeManyColl(
    const std::vector<int>& peers,
    const std::vector<const void*>& send_bufs,
    const std::vector<size_t>& send_bytes,
    const std::vector<void*>& recv_bufs,
    const std::vector<size_t>& recv_bytes) {
  const size_t n = peers.size();
  if (n == 0) return;

  // When RDMA is active for a pairwise (n == 1) equal-size exchange, drive
  // RDMA directly. Multi-peer (W >= 3) simultaneous full-mesh exchanges use
  // the multiplexed non-blocking TCP mesh so StripeLink's shared staging_recv
  // and recv_cq are never contended across concurrent peers.
  if (rdma_ && n == 1 && send_bytes[0] > 0 && send_bytes[0] == recv_bytes[0]) {
    if (rdma_->exchangeEqual(
            peers[0],
            send_bufs[0],
            recv_bufs[0],
            send_bytes[0],
            stat_rdma_direct_ops_,
            stat_striped_ops_)) {
      stat_bytes_sent_.fetch_add(send_bytes[0], std::memory_order_relaxed);
      stat_bytes_received_.fetch_add(recv_bytes[0], std::memory_order_relaxed);
      return;
    }
  }

  // Zero-thread-spawn non-blocking multiplexed full-mesh exchange across all
  // peers simultaneously: fires all sends immediately and drains all recvs
  // with adaptive spin-then-poll.
  std::vector<size_t> sent(n, 0);
  std::vector<size_t> recvd(n, 0);
  std::vector<int> fds(n, -1);
  size_t total_send = 0;
  size_t total_recv = 0;
  for (size_t i = 0; i < n; ++i) {
    fds[i] = coll_fds_[static_cast<size_t>(peers[i])];
    total_send += send_bytes[i];
    total_recv += recv_bytes[i];
  }

  size_t done_send = 0;
  size_t done_recv = 0;
  const int64_t spin_us = spinBudgetUs();
  int64_t spin_start = 0;
  uint32_t idle_iters = 0;
  const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
  std::vector<struct pollfd> pfds(n);

  while (done_send < total_send || done_recv < total_recv) {
    bool progressed = false;

    for (size_t i = 0; i < n; ++i) {
      if (sent[i] < send_bytes[i]) {
        const auto* sp = static_cast<const uint8_t*>(send_bufs[i]) + sent[i];
        const ssize_t r = ::send(
            fds[i], sp, send_bytes[i] - sent[i], kSendFlags | MSG_DONTWAIT);
        if (r > 0) {
          sent[i] += static_cast<size_t>(r);
          done_send += static_cast<size_t>(r);
          progressed = true;
        } else if (r < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupTB: mesh send failed (errno=",
              errno,
              ": ",
              std::strerror(errno),
              ")");
        }
      }
    }

    for (size_t i = 0; i < n; ++i) {
      if (recvd[i] < recv_bytes[i]) {
        auto* rp = static_cast<uint8_t*>(recv_bufs[i]) + recvd[i];
        const ssize_t r = ::recv(fds[i], rp, recv_bytes[i] - recvd[i], MSG_DONTWAIT);
        if (r > 0) {
          recvd[i] += static_cast<size_t>(r);
          done_recv += static_cast<size_t>(r);
          progressed = true;
        } else if (r == 0) {
          TP_THROW(RuntimeError, "ProcessGroupTB: peer closed connection unexpectedly");
        } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupTB: mesh recv failed (errno=",
              errno,
              ": ",
              std::strerror(errno),
              ")");
        }
      }
    }

    if (progressed) {
      idle_iters = 0;
      spin_start = 0;
      continue;
    }
    if (done_send >= total_send && done_recv >= total_recv) {
      break;
    }

    if (spin_us > 0) {
      if (idle_iters == 0) {
        spin_start = nowUs();
      }
      ++idle_iters;
      if ((idle_iters & 31u) != 0 || (nowUs() - spin_start) < spin_us) {
        cpuRelax();
        continue;
      }
    }

    const auto now = std::chrono::steady_clock::now();
    if (options_.timeout.count() > 0 && now >= deadline) {
      TP_THROW(RuntimeError, "ProcessGroupTB: mesh exchange timed out");
    }
    int wait_ms = kPollSliceMs;
    if (options_.timeout.count() > 0) {
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                           deadline - now)
                           .count();
      wait_ms = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wait_ms, rem)));
    }

    nfds_t nfds = 0;
    for (size_t i = 0; i < n; ++i) {
      short ev = 0;
      if (sent[i] < send_bytes[i]) ev |= POLLOUT;
      if (recvd[i] < recv_bytes[i]) ev |= POLLIN;
      if (ev != 0) {
        pfds[nfds].fd = fds[i];
        pfds[nfds].events = ev;
        pfds[nfds].revents = 0;
        ++nfds;
      }
    }
    if (nfds > 0) {
      const int pr = ::poll(pfds.data(), nfds, wait_ms);
      if (pr < 0 && errno != EINTR) {
        TP_THROW(RuntimeError, "ProcessGroupTB: poll failed during mesh exchange");
      }
      for (nfds_t i = 0; i < nfds; ++i) {
        if (pfds[i].revents & (POLLERR | POLLNVAL)) {
          TP_THROW(RuntimeError, "ProcessGroupTB: socket error during mesh exchange");
        }
      }
    }
  }

  stat_bytes_sent_.fetch_add(total_send, std::memory_order_relaxed);
  stat_bytes_received_.fetch_add(total_recv, std::memory_order_relaxed);
}

void ProcessGroupTB::sendP2PImpl(
    int dst,
    uint32_t tag,
    const void* data,
    size_t nbytes) {
  std::lock_guard<std::mutex> lock(p2p_send_mutex_);
  const int fd = p2p_fds_[static_cast<size_t>(dst)];
  P2PFrameHeader hdr{};
  hdr.magic = htonl(kP2PFrameMagic);
  hdr.tag = htonl(tag);
  hdr.nbytes = static_cast<uint64_t>(nbytes);
  // Coalesce 16-byte frame header and tensor payload into one sendmsg() call
  // so TCP_NODELAY emits a single segment instead of two.
  writeVecExactNB(fd, &hdr, sizeof(hdr), data, nbytes, options_.timeout);
  stat_p2p_sends_.fetch_add(1, std::memory_order_relaxed);
  stat_bytes_sent_.fetch_add(nbytes, std::memory_order_relaxed);
}

int ProcessGroupTB::recvP2PImpl(int src, uint32_t tag, void* data, size_t nbytes) {
  std::lock_guard<std::mutex> lock(p2p_recv_mutex_);

  for (auto it = unexpected_p2p_.begin(); it != unexpected_p2p_.end(); ++it) {
    const bool rank_match = (src < 0 || it->src_rank == src);
    if (rank_match && it->tag == tag) {
      if (it->payload.size() != nbytes) {
        TP_THROW(
            RuntimeError,
            "ProcessGroupTB::recv: byte size mismatch (expected ",
            nbytes,
            ", got ",
            it->payload.size(),
            ")");
      }
      if (nbytes > 0) {
        std::memcpy(data, it->payload.data(), nbytes);
      }
      const int found_src = it->src_rank;
      unexpected_p2p_.erase(it);
      stat_p2p_recvs_.fetch_add(1, std::memory_order_relaxed);
      stat_bytes_received_.fetch_add(nbytes, std::memory_order_relaxed);
      return found_src;
    }
  }

  if (src >= 0) {
    const int fd = p2p_fds_[static_cast<size_t>(src)];
    for (;;) {
      P2PFrameHeader hdr{};
      readExactNB(fd, &hdr, sizeof(hdr), options_.timeout);
      if (ntohl(hdr.magic) != kP2PFrameMagic) {
        TP_THROW(RuntimeError, "ProcessGroupTB::recv: corrupt P2P frame header");
      }
      const uint32_t msg_tag = ntohl(hdr.tag);
      const size_t msg_bytes = static_cast<size_t>(hdr.nbytes);
      if (msg_tag == tag) {
        if (msg_bytes != nbytes) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupTB::recv: byte size mismatch (expected ",
              nbytes,
              ", got ",
              msg_bytes,
              ")");
        }
        if (nbytes > 0) {
          readExactNB(fd, data, nbytes, options_.timeout);
        }
        stat_p2p_recvs_.fetch_add(1, std::memory_order_relaxed);
        stat_bytes_received_.fetch_add(nbytes, std::memory_order_relaxed);
        return src;
      }
      PendingP2PMessage pending;
      pending.src_rank = src;
      pending.tag = msg_tag;
      pending.payload.resize(msg_bytes);
      if (msg_bytes > 0) {
        readExactNB(fd, pending.payload.data(), msg_bytes, options_.timeout);
      }
      unexpected_p2p_.push_back(std::move(pending));
    }
  }

  std::vector<struct pollfd> pfds;
  std::vector<int> ranks;
  for (int r = 0; r < size_; ++r) {
    if (r == rank_) continue;
    struct pollfd p{};
    p.fd = p2p_fds_[static_cast<size_t>(r)];
    p.events = POLLIN;
    pfds.push_back(p);
    ranks.push_back(r);
  }
  const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
  for (;;) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      TP_THROW(RuntimeError, "ProcessGroupTB::recvAnysource: timed out");
    }
    const int rem_ms = static_cast<int>(
        std::min<int64_t>(
            kPollSliceMs,
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                .count()));
    const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), std::max(1, rem_ms));
    if (pr == 0) continue;
    if (pr < 0) {
      if (errno == EINTR) continue;
      TP_THROW(RuntimeError, "ProcessGroupTB::recvAnysource: poll failed");
    }
    for (size_t i = 0; i < pfds.size(); ++i) {
      if (!(pfds[i].revents & POLLIN)) continue;
      const int peer = ranks[i];
      P2PFrameHeader hdr{};
      readExactNB(pfds[i].fd, &hdr, sizeof(hdr), options_.timeout);
      if (ntohl(hdr.magic) != kP2PFrameMagic) {
        TP_THROW(RuntimeError, "ProcessGroupTB::recvAnysource: corrupt frame header");
      }
      const uint32_t msg_tag = ntohl(hdr.tag);
      const size_t msg_bytes = static_cast<size_t>(hdr.nbytes);
      if (msg_tag == tag) {
        if (msg_bytes != nbytes) {
          TP_THROW(
              RuntimeError,
              "ProcessGroupTB::recvAnysource: byte size mismatch (expected ",
              nbytes,
              ", got ",
              msg_bytes,
              ")");
        }
        if (nbytes > 0) {
          readExactNB(pfds[i].fd, data, nbytes, options_.timeout);
        }
        stat_p2p_recvs_.fetch_add(1, std::memory_order_relaxed);
        stat_bytes_received_.fetch_add(nbytes, std::memory_order_relaxed);
        return peer;
      }
      PendingP2PMessage pending;
      pending.src_rank = peer;
      pending.tag = msg_tag;
      pending.payload.resize(msg_bytes);
      if (msg_bytes > 0) {
        readExactNB(pfds[i].fd, pending.payload.data(), msg_bytes, options_.timeout);
      }
      unexpected_p2p_.push_back(std::move(pending));
    }
  }
}

// ---------------------------------------------------------------------------
// Core Collective Algorithms
// ---------------------------------------------------------------------------

void ProcessGroupTB::doAllReduce(Tensor& tensor, const ReduceOp& op) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t elem_sz = elementSize(dtype);
  const size_t nbytes = numel * elem_sz;
  void* data = tensor.data_ptr();

  if (op.op() == ReduceOp::PREMUL_SUM) {
    scaleBufferInPlace(data, numel, dtype, extractPreMulFactor(op));
  }
  if (size_ == 1 || numel == 0) {
    return;
  }

  stat_all_reduces_.fetch_add(1, std::memory_order_relaxed);

  // Fast path 1: 2-Mac direct 1-hop exchange (<= 128 KiB / RDMA) and
  // Disjoint-Half ReduceScatter + AllGather (> 128 KiB over TCP).
  if (size_ == 2) {
    const int peer = 1 - rank_;

    // Small/medium payloads (<= 128 KiB, or RDMA path): single 1-hop exchange
    // into persistent scratch + NEON SIMD in-place reduction (zero malloc!).
    if (rdma_ || nbytes <= kTwoRankRsAgThresholdBytes || numel < 2) {
      if (scratch_recv_.size() < nbytes) {
        scratch_recv_.resize(nbytes);
      }
      exchangeColl(peer, data, nbytes, scratch_recv_.data(), nbytes);
      reducePairInPlace(data, scratch_recv_.data(), numel, dtype, op.op());
      if (op.op() == ReduceOp::AVG) {
        divideBufferByWorldSize(data, numel, dtype, 2);
      }
      return;
    }

    // Large payloads over TCP (> 128 KiB): Disjoint-Half 2-Rank ReduceScatter
    // + AllGather. Each rank transfers N/2 bytes per phase at full duplex
    // socket speed (zero chunk-lockstep stalls) and reduces only HALF of the
    // tensor in parallel with ARM64 NEON SIMD (2x less reduction work & L2
    // traffic), then receives peer's reduced half directly in place.
    const size_t half_elems =
        (numel >= 32) ? ((numel / 2) & ~size_t(15)) : (numel / 2);
    const size_t my_off = (rank_ == 0) ? 0 : half_elems;
    const size_t my_cnt = (rank_ == 0) ? half_elems : (numel - half_elems);
    const size_t peer_off = (rank_ == 0) ? half_elems : 0;
    const size_t peer_cnt = (rank_ == 0) ? (numel - half_elems) : half_elems;
    const size_t my_bytes = my_cnt * elem_sz;
    const size_t peer_bytes = peer_cnt * elem_sz;

    const int fd = coll_fds_[static_cast<size_t>(peer)];
    auto* base = static_cast<uint8_t*>(data);

    if (nbytes <= kTwoRankPipelinedThresholdBytes) {
      if (scratch_recv_.size() < my_bytes) {
        scratch_recv_.resize(my_bytes);
      }

      // Phase 1 (ReduceScatter): send peer's half while receiving our half.
      sendRecvPairNB(
          fd,
          base + peer_off * elem_sz,
          peer_bytes,
          fd,
          scratch_recv_.data(),
          my_bytes,
          options_.timeout);

      // Parallel NEON SIMD reduction on ONLY our half (2x less work per rank).
      reducePairInPlace(
          base + my_off * elem_sz, scratch_recv_.data(), my_cnt, dtype, op.op());
      if (op.op() == ReduceOp::AVG) {
        divideBufferByWorldSize(base + my_off * elem_sz, my_cnt, dtype, 2);
      }

      // Phase 2 (AllGather): send our reduced half while receiving peer's
      // reduced half directly into its final slice (zero extra copy).
      sendRecvPairNB(
          fd,
          base + my_off * elem_sz,
          my_bytes,
          fd,
          base + peer_off * elem_sz,
          peer_bytes,
          options_.timeout);
    } else {
      // Very large payloads (> 2 MiB): L2-cache-hot pipelined 2-IOV Disjoint-Half
      // ReduceScatter + AllGather. Keeps the receive staging buffer at 1 MiB
      // (resident in L2 cache so NEON runs at L2 bandwidth) and overlaps
      // AllGather of reduced block (b-1) with ReduceScatter of raw block (b).
      const size_t block_elems =
          std::max<size_t>(16, (kTwoRankL2BlockBytes / elem_sz) & ~size_t(15));
      const size_t max_half = std::max(my_cnt, peer_cnt);
      const size_t nblocks = (max_half + block_elems - 1) / block_elems;
      const size_t block_bytes_cap = block_elems * elem_sz;
      if (scratch_recv_.size() < block_bytes_cap) {
        scratch_recv_.resize(block_bytes_cap);
      }

      auto sliceOf = [&](size_t base_elem, size_t total_elems, size_t b)
          -> std::pair<size_t, size_t> {
        const size_t rel = b * block_elems;
        if (rel >= total_elems) return {base_elem + total_elems, 0};
        return {base_elem + rel, std::min(block_elems, total_elems - rel)};
      };

      // Block 0: ReduceScatter + L2-hot NEON reduction.
      const auto [m0_off, m0_cnt] = sliceOf(my_off, my_cnt, 0);
      const auto [p0_off, p0_cnt] = sliceOf(peer_off, peer_cnt, 0);
      sendRecvPairNB(
          fd,
          base + p0_off * elem_sz,
          p0_cnt * elem_sz,
          fd,
          scratch_recv_.data(),
          m0_cnt * elem_sz,
          options_.timeout);
      if (m0_cnt > 0) {
        reducePairInPlace(
            base + m0_off * elem_sz, scratch_recv_.data(), m0_cnt, dtype, op.op());
        if (op.op() == ReduceOp::AVG) {
          divideBufferByWorldSize(base + m0_off * elem_sz, m0_cnt, dtype, 2);
        }
      }

      // Blocks 1..nblocks-1: overlap AllGather(b-1) + ReduceScatter(b).
      for (size_t b = 1; b < nblocks; ++b) {
        const auto [mp_off, mp_cnt] = sliceOf(my_off, my_cnt, b - 1);
        const auto [pp_off, pp_cnt] = sliceOf(peer_off, peer_cnt, b - 1);
        const auto [mc_off, mc_cnt] = sliceOf(my_off, my_cnt, b);
        const auto [pc_off, pc_cnt] = sliceOf(peer_off, peer_cnt, b);
        sendRecvIov2NB(
            fd,
            base + mp_off * elem_sz,
            mp_cnt * elem_sz,
            base + pc_off * elem_sz,
            pc_cnt * elem_sz,
            base + pp_off * elem_sz,
            pp_cnt * elem_sz,
            scratch_recv_.data(),
            mc_cnt * elem_sz,
            options_.timeout);
        if (mc_cnt > 0) {
          reducePairInPlace(
              base + mc_off * elem_sz, scratch_recv_.data(), mc_cnt, dtype, op.op());
          if (op.op() == ReduceOp::AVG) {
            divideBufferByWorldSize(base + mc_off * elem_sz, mc_cnt, dtype, 2);
          }
        }
      }

      // Final block AllGather.
      const auto [ml_off, ml_cnt] = sliceOf(my_off, my_cnt, nblocks - 1);
      const auto [pl_off, pl_cnt] = sliceOf(peer_off, peer_cnt, nblocks - 1);
      sendRecvPairNB(
          fd,
          base + ml_off * elem_sz,
          ml_cnt * elem_sz,
          fd,
          base + pl_off * elem_sz,
          pl_cnt * elem_sz,
          options_.timeout);
    }

    stat_bytes_sent_.fetch_add(nbytes, std::memory_order_relaxed);
    stat_bytes_received_.fetch_add(nbytes, std::memory_order_relaxed);
    stat_striped_ops_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Fast path 2: Bandwidth-optimal pipelined chunked Ring AllReduce for large
  // N-Mac payloads (>= 256 KiB) across ALL dtypes (including FP16/BF16 with
  // NEON SIMD FP32-accumulated pair reduction).
  const bool use_ring =
      (nbytes >= kRingThresholdBytes) && (numel >= static_cast<size_t>(size_));
  if (use_ring) {
    const int next_peer = (rank_ + 1) % size_;
    const int prev_peer = (rank_ - 1 + size_) % size_;

    std::vector<size_t> chunk_offsets(static_cast<size_t>(size_));
    std::vector<size_t> chunk_numels(static_cast<size_t>(size_));
    const size_t base_n = numel / static_cast<size_t>(size_);
    const size_t rem = numel % static_cast<size_t>(size_);
    size_t cursor = 0;
    for (int r = 0; r < size_; ++r) {
      chunk_offsets[static_cast<size_t>(r)] = cursor;
      chunk_numels[static_cast<size_t>(r)] =
          base_n + (static_cast<size_t>(r) < rem ? 1 : 0);
      cursor += chunk_numels[static_cast<size_t>(r)];
    }

    auto* base_ptr = static_cast<uint8_t*>(data);
    const size_t sub_elems =
        std::max<size_t>(16, (kLargePayloadChunkBytes / elem_sz) & ~size_t(15));
    const size_t sub_bytes_cap = sub_elems * elem_sz;
    if (scratch_recv_.size() < sub_bytes_cap) {
      scratch_recv_.resize(sub_bytes_cap);
    }

    // Phase 1: Reduce-Scatter (W - 1 steps), chunked to stay L2-cache-hot.
    for (int step = 0; step < size_ - 1; ++step) {
      const int send_chunk = (rank_ - step + size_) % size_;
      const int recv_chunk = (rank_ - step - 1 + size_) % size_;
      const size_t s_base = chunk_offsets[static_cast<size_t>(send_chunk)];
      const size_t s_total = chunk_numels[static_cast<size_t>(send_chunk)];
      const size_t r_base = chunk_offsets[static_cast<size_t>(recv_chunk)];
      const size_t r_total = chunk_numels[static_cast<size_t>(recv_chunk)];

      size_t s_pos = 0;
      size_t r_pos = 0;
      while (s_pos < s_total || r_pos < r_total) {
        const size_t s_n = std::min(sub_elems, s_total - s_pos);
        const size_t r_n = std::min(sub_elems, r_total - r_pos);
        sendRecvRingColl(
            next_peer,
            base_ptr + (s_base + s_pos) * elem_sz,
            s_n * elem_sz,
            prev_peer,
            scratch_recv_.data(),
            r_n * elem_sz);
        if (r_n > 0) {
          reducePairInPlace(
              base_ptr + (r_base + r_pos) * elem_sz,
              scratch_recv_.data(),
              r_n,
              dtype,
              op.op());
        }
        s_pos += s_n;
        r_pos += r_n;
      }
    }

    // Phase 2: AllGather (W - 1 steps), zero-copy direct into destination slice.
    for (int step = 0; step < size_ - 1; ++step) {
      const int send_chunk = (rank_ - step + 1 + size_) % size_;
      const int recv_chunk = (rank_ - step + size_) % size_;
      const size_t s_off = chunk_offsets[static_cast<size_t>(send_chunk)] * elem_sz;
      const size_t s_bytes = chunk_numels[static_cast<size_t>(send_chunk)] * elem_sz;
      const size_t r_off = chunk_offsets[static_cast<size_t>(recv_chunk)] * elem_sz;
      const size_t r_bytes = chunk_numels[static_cast<size_t>(recv_chunk)] * elem_sz;

      sendRecvRingColl(
          next_peer,
          base_ptr + s_off,
          s_bytes,
          prev_peer,
          base_ptr + r_off,
          r_bytes);
    }

    if (op.op() == ReduceOp::AVG) {
      divideBufferByWorldSize(data, numel, dtype, size_);
    }
    return;
  }

  // Fast path 3: Full-mesh 1-RTT direct non-blocking exchange (beats Ring's
  // 2*(W-1) sequential hops for decode activations!) + deterministic NEON reduce.
  const size_t num_peers = static_cast<size_t>(size_ - 1);
  const size_t mesh_bytes = num_peers * nbytes;
  if (scratch_mesh_.size() < mesh_bytes) {
    scratch_mesh_.resize(mesh_bytes);
  }
  std::vector<int> peers;
  std::vector<const void*> send_bufs;
  std::vector<size_t> send_sizes;
  std::vector<void*> recv_bufs;
  std::vector<size_t> recv_sizes;
  peers.reserve(num_peers);
  send_bufs.reserve(num_peers);
  send_sizes.reserve(num_peers);
  recv_bufs.reserve(num_peers);
  recv_sizes.reserve(num_peers);

  std::vector<const void*> inputs(static_cast<size_t>(size_));
  size_t slot = 0;
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) {
      inputs[static_cast<size_t>(p)] = data;
      continue;
    }
    uint8_t* slot_ptr = scratch_mesh_.data() + slot * nbytes;
    peers.push_back(p);
    send_bufs.push_back(data);
    send_sizes.push_back(nbytes);
    recv_bufs.push_back(slot_ptr);
    recv_sizes.push_back(nbytes);
    inputs[static_cast<size_t>(p)] = slot_ptr;
    ++slot;
  }
  exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
  reduceManyDeterministic(data, inputs, numel, dtype, op, scratch_fp32_);
}

void ProcessGroupTB::doBroadcast(Tensor& tensor, int root_rank) {
  const size_t nbytes = tensorByteSize(tensor);
  if (size_ == 1 || nbytes == 0) {
    return;
  }
  void* data = tensor.data_ptr();

  const int rel = (rank_ - root_rank + size_) % size_;
  for (int step = 1; step < size_; step <<= 1) {
    if (rel < step) {
      const int dst_rel = rel + step;
      if (dst_rel < size_) {
        const int dst = (root_rank + dst_rel) % size_;
        sendAllColl(dst, data, nbytes);
      }
    } else if (rel < (step << 1)) {
      const int src_rel = rel - step;
      const int src = (root_rank + src_rel) % size_;
      recvAllColl(src, data, nbytes);
    }
  }
}

void ProcessGroupTB::doReduce(Tensor& tensor, int root_rank, const ReduceOp& op) {
  const size_t numel = static_cast<size_t>(tensor.numel());
  const DType dtype = tensor.dtype();
  const size_t nbytes = numel * elementSize(dtype);
  void* data = tensor.data_ptr();

  if (op.op() == ReduceOp::PREMUL_SUM) {
    scaleBufferInPlace(data, numel, dtype, extractPreMulFactor(op));
  }
  if (size_ == 1 || numel == 0) {
    return;
  }

  if (rank_ != root_rank) {
    sendAllColl(root_rank, data, nbytes);
    return;
  }

  const size_t num_peers = static_cast<size_t>(size_ - 1);
  if (scratch_mesh_.size() < num_peers * nbytes) {
    scratch_mesh_.resize(num_peers * nbytes);
  }
  std::vector<int> peers;
  std::vector<const void*> send_bufs(num_peers, nullptr);
  std::vector<size_t> send_sizes(num_peers, 0);
  std::vector<void*> recv_bufs;
  std::vector<size_t> recv_sizes(num_peers, nbytes);
  std::vector<const void*> inputs(static_cast<size_t>(size_));
  size_t slot = 0;
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) {
      inputs[static_cast<size_t>(p)] = data;
      continue;
    }
    uint8_t* ptr = scratch_mesh_.data() + slot * nbytes;
    peers.push_back(p);
    recv_bufs.push_back(ptr);
    inputs[static_cast<size_t>(p)] = ptr;
    ++slot;
  }
  exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
  reduceManyDeterministic(data, inputs, numel, dtype, op, scratch_fp32_);
}

void ProcessGroupTB::doAllGatherIntoTensor(Tensor& output, const Tensor& input) {
  const size_t chunk_bytes = tensorByteSize(input);
  if (chunk_bytes == 0) {
    return;
  }
  auto* out_ptr = static_cast<uint8_t*>(output.data_ptr());
  const auto* in_ptr = static_cast<const uint8_t*>(input.data_ptr());

  std::memcpy(
      out_ptr + static_cast<size_t>(rank_) * chunk_bytes, in_ptr, chunk_bytes);
  if (size_ == 1) {
    return;
  }

  if (size_ == 2) {
    const int peer = 1 - rank_;
    exchangeColl(
        peer,
        in_ptr,
        chunk_bytes,
        out_ptr + static_cast<size_t>(peer) * chunk_bytes,
        chunk_bytes);
    return;
  }

  // Small payloads: 1-RTT full-mesh exchange; large payloads: bandwidth-optimal ring.
  if (chunk_bytes * static_cast<size_t>(size_) < kRingThresholdBytes) {
    const size_t num_peers = static_cast<size_t>(size_ - 1);
    std::vector<int> peers;
    std::vector<const void*> send_bufs(num_peers, in_ptr);
    std::vector<size_t> send_sizes(num_peers, chunk_bytes);
    std::vector<void*> recv_bufs;
    std::vector<size_t> recv_sizes(num_peers, chunk_bytes);
    peers.reserve(num_peers);
    recv_bufs.reserve(num_peers);
    for (int p = 0; p < size_; ++p) {
      if (p == rank_) continue;
      peers.push_back(p);
      recv_bufs.push_back(out_ptr + static_cast<size_t>(p) * chunk_bytes);
    }
    exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
    return;
  }

  const int next_peer = (rank_ + 1) % size_;
  const int prev_peer = (rank_ - 1 + size_) % size_;
  for (int step = 0; step < size_ - 1; ++step) {
    const int send_idx = (rank_ - step + size_) % size_;
    const int recv_idx = (rank_ - step - 1 + size_) % size_;
    sendRecvRingColl(
        next_peer,
        out_ptr + static_cast<size_t>(send_idx) * chunk_bytes,
        chunk_bytes,
        prev_peer,
        out_ptr + static_cast<size_t>(recv_idx) * chunk_bytes,
        chunk_bytes);
  }
}

void ProcessGroupTB::doGatherSingle(
    Tensor& output,
    const Tensor& input,
    int root_rank) {
  const size_t chunk_bytes = tensorByteSize(input);
  if (chunk_bytes == 0) {
    return;
  }
  const auto* in_ptr = static_cast<const uint8_t*>(input.data_ptr());
  if (rank_ != root_rank) {
    sendAllColl(root_rank, in_ptr, chunk_bytes);
    return;
  }
  auto* out_ptr = static_cast<uint8_t*>(output.data_ptr());
  std::memcpy(
      out_ptr + static_cast<size_t>(rank_) * chunk_bytes, in_ptr, chunk_bytes);
  if (size_ == 1) return;

  const size_t num_peers = static_cast<size_t>(size_ - 1);
  std::vector<int> peers;
  std::vector<const void*> send_bufs(num_peers, nullptr);
  std::vector<size_t> send_sizes(num_peers, 0);
  std::vector<void*> recv_bufs;
  std::vector<size_t> recv_sizes(num_peers, chunk_bytes);
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    peers.push_back(p);
    recv_bufs.push_back(out_ptr + static_cast<size_t>(p) * chunk_bytes);
  }
  exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
}

void ProcessGroupTB::doScatter(
    Tensor& output,
    const std::vector<Tensor>& inputs,
    int root_rank) {
  const size_t chunk_bytes = tensorByteSize(output);
  if (chunk_bytes == 0) {
    return;
  }
  if (rank_ != root_rank) {
    recvAllColl(root_rank, output.data_ptr(), chunk_bytes);
    return;
  }
  std::memcpy(
      output.data_ptr(),
      inputs[static_cast<size_t>(rank_)].data_ptr(),
      chunk_bytes);
  if (size_ == 1) return;

  const size_t num_peers = static_cast<size_t>(size_ - 1);
  std::vector<int> peers;
  std::vector<const void*> send_bufs;
  std::vector<size_t> send_sizes(num_peers, chunk_bytes);
  std::vector<void*> recv_bufs(num_peers, nullptr);
  std::vector<size_t> recv_sizes(num_peers, 0);
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    peers.push_back(p);
    send_bufs.push_back(inputs[static_cast<size_t>(p)].data_ptr());
  }
  exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
}

void ProcessGroupTB::doReduceScatterTensor(
    Tensor& output,
    const Tensor& input,
    const ReduceOp& op) {
  const size_t chunk_numel = static_cast<size_t>(output.numel());
  const DType dtype = output.dtype();
  const size_t elem_sz = elementSize(dtype);
  const size_t chunk_bytes = chunk_numel * elem_sz;

  if (chunk_numel == 0) {
    return;
  }
  const auto* in_ptr = static_cast<const uint8_t*>(input.data_ptr());
  void* out_ptr = output.data_ptr();

  std::vector<uint8_t> scaled_input;
  const uint8_t* src_base = in_ptr;
  if (op.op() == ReduceOp::PREMUL_SUM) {
    const double factor = extractPreMulFactor(op);
    scaled_input.resize(static_cast<size_t>(size_) * chunk_bytes);
    std::memcpy(scaled_input.data(), in_ptr, scaled_input.size());
    scaleBufferInPlace(
        scaled_input.data(),
        static_cast<size_t>(size_) * chunk_numel,
        dtype,
        factor);
    src_base = scaled_input.data();
  }

  if (size_ == 1) {
    std::memcpy(out_ptr, src_base, chunk_bytes);
    return;
  }

  const size_t num_peers = static_cast<size_t>(size_ - 1);
  if (scratch_mesh_.size() < num_peers * chunk_bytes) {
    scratch_mesh_.resize(num_peers * chunk_bytes);
  }
  std::vector<int> peers;
  std::vector<const void*> send_bufs;
  std::vector<size_t> send_sizes(num_peers, chunk_bytes);
  std::vector<void*> recv_bufs;
  std::vector<size_t> recv_sizes(num_peers, chunk_bytes);
  std::vector<const void*> inputs(static_cast<size_t>(size_));

  size_t slot = 0;
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) {
      inputs[static_cast<size_t>(p)] =
          src_base + static_cast<size_t>(rank_) * chunk_bytes;
      continue;
    }
    uint8_t* rptr = scratch_mesh_.data() + slot * chunk_bytes;
    peers.push_back(p);
    send_bufs.push_back(src_base + static_cast<size_t>(p) * chunk_bytes);
    recv_bufs.push_back(rptr);
    inputs[static_cast<size_t>(p)] = rptr;
    ++slot;
  }
  exchangeManyColl(peers, send_bufs, send_sizes, recv_bufs, recv_sizes);
  reduceManyDeterministic(out_ptr, inputs, chunk_numel, dtype, op, scratch_fp32_);
}

void ProcessGroupTB::doAllToAllSingle(
    Tensor& output,
    const Tensor& input,
    const std::vector<int64_t>& output_counts,
    const std::vector<int64_t>& input_counts) {
  const size_t elem_sz = elementSize(input.dtype());

  std::vector<size_t> send_bytes(static_cast<size_t>(size_), 0);
  std::vector<size_t> recv_bytes(static_cast<size_t>(size_), 0);
  std::vector<size_t> send_off(static_cast<size_t>(size_), 0);
  std::vector<size_t> recv_off(static_cast<size_t>(size_), 0);

  if (input_counts.empty() && output_counts.empty()) {
    const size_t total = tensorByteSize(input);
    const size_t chunk = total / static_cast<size_t>(size_);
    for (int r = 0; r < size_; ++r) {
      send_bytes[static_cast<size_t>(r)] = chunk;
      recv_bytes[static_cast<size_t>(r)] = chunk;
      send_off[static_cast<size_t>(r)] = static_cast<size_t>(r) * chunk;
      recv_off[static_cast<size_t>(r)] = static_cast<size_t>(r) * chunk;
    }
  } else {
    const auto in_shape = input.shape();
    const auto out_shape = output.shape();
    const int64_t in_dim0 = in_shape.empty() ? 1 : in_shape[0];
    const int64_t out_dim0 = out_shape.empty() ? 1 : out_shape[0];
    const size_t in_row_bytes =
        in_dim0 > 0 ? (static_cast<size_t>(input.numel() / in_dim0) * elem_sz) : 0;
    const size_t out_row_bytes =
        out_dim0 > 0 ? (static_cast<size_t>(output.numel() / out_dim0) * elem_sz) : 0;
    size_t s_acc = 0;
    size_t r_acc = 0;
    for (int r = 0; r < size_; ++r) {
      send_off[static_cast<size_t>(r)] = s_acc;
      recv_off[static_cast<size_t>(r)] = r_acc;
      send_bytes[static_cast<size_t>(r)] =
          static_cast<size_t>(input_counts[static_cast<size_t>(r)]) * in_row_bytes;
      recv_bytes[static_cast<size_t>(r)] =
          static_cast<size_t>(output_counts[static_cast<size_t>(r)]) * out_row_bytes;
      s_acc += send_bytes[static_cast<size_t>(r)];
      r_acc += recv_bytes[static_cast<size_t>(r)];
    }
  }

  const auto* in_ptr = static_cast<const uint8_t*>(input.data_ptr());
  auto* out_ptr = static_cast<uint8_t*>(output.data_ptr());
  if (send_bytes[static_cast<size_t>(rank_)] > 0) {
    std::memcpy(
        out_ptr + recv_off[static_cast<size_t>(rank_)],
        in_ptr + send_off[static_cast<size_t>(rank_)],
        send_bytes[static_cast<size_t>(rank_)]);
  }
  if (size_ == 1) {
    return;
  }

  std::vector<int> peers;
  std::vector<const void*> sbufs;
  std::vector<size_t> ssizes;
  std::vector<void*> rbufs;
  std::vector<size_t> rsizes;
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    peers.push_back(p);
    sbufs.push_back(in_ptr + send_off[static_cast<size_t>(p)]);
    ssizes.push_back(send_bytes[static_cast<size_t>(p)]);
    rbufs.push_back(out_ptr + recv_off[static_cast<size_t>(p)]);
    rsizes.push_back(recv_bytes[static_cast<size_t>(p)]);
  }
  exchangeManyColl(peers, sbufs, ssizes, rbufs, rsizes);
}

void ProcessGroupTB::doAllToAll(
    std::vector<Tensor>& outputs,
    const std::vector<Tensor>& inputs) {
  const size_t self_bytes = tensorByteSize(inputs[static_cast<size_t>(rank_)]);
  if (self_bytes > 0) {
    std::memcpy(
        outputs[static_cast<size_t>(rank_)].data_ptr(),
        inputs[static_cast<size_t>(rank_)].data_ptr(),
        self_bytes);
  }
  if (size_ == 1) {
    return;
  }

  std::vector<int> peers;
  std::vector<const void*> sbufs;
  std::vector<size_t> ssizes;
  std::vector<void*> rbufs;
  std::vector<size_t> rsizes;
  for (int p = 0; p < size_; ++p) {
    if (p == rank_) continue;
    peers.push_back(p);
    sbufs.push_back(inputs[static_cast<size_t>(p)].data_ptr());
    ssizes.push_back(tensorByteSize(inputs[static_cast<size_t>(p)]));
    rbufs.push_back(outputs[static_cast<size_t>(p)].data_ptr());
    rsizes.push_back(tensorByteSize(outputs[static_cast<size_t>(p)]));
  }
  exchangeManyColl(peers, sbufs, ssizes, rbufs, rsizes);
}

void ProcessGroupTB::doBarrier() {
  if (size_ == 1) {
    return;
  }
  // Dissemination barrier: ceil(log2(W)) rounds of 1-byte simultaneous exchanges.
  uint8_t send_tok = 0xA5;
  uint8_t recv_tok = 0;
  for (int dist = 1; dist < size_; dist <<= 1) {
    const int dst = (rank_ + dist) % size_;
    const int src = (rank_ - dist + size_) % size_;
    if (dst == src) {
      exchangeColl(dst, &send_tok, 1, &recv_tok, 1);
    } else {
      sendRecvRingColl(dst, &send_tok, 1, src, &recv_tok, 1);
    }
  }
}

// ---------------------------------------------------------------------------
// Public Collective Entry Points (capture caller MPSStream fence before enqueue)
// ---------------------------------------------------------------------------

std::shared_ptr<WorkTB> ProcessGroupTB::broadcast(
    std::vector<Tensor>& tensors,
    int root_rank,
    int root_tensor,
    std::chrono::milliseconds /*timeout*/) {
  checkRankRange(root_rank, size_, "broadcast");
  if (tensors.size() != 1 || root_tensor != 0) {
    TP_THROW(ValueError, "ProcessGroupTB::broadcast expects a single tensor");
  }
  checkContiguousHostAccessible(tensors[0], "broadcast");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueue("broadcast", {t}, [this, t, root_rank, sf]() mutable -> int {
    waitStreamFence(sf);
    doBroadcast(t, root_rank);
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::allreduce(
    std::vector<Tensor>& tensors,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::allreduce expects a single tensor");
  }
  checkContiguousHostAccessible(tensors[0], "allreduce");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueue("allreduce", {t}, [this, t, op, sf]() mutable -> int {
    waitStreamFence(sf);
    doAllReduce(t, op);
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::allreduce_coalesced(
    std::vector<Tensor>& tensors,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  if (tensors.empty()) {
    TP_THROW(ValueError, "ProcessGroupTB::allreduce_coalesced requires non-empty tensors");
  }
  for (const auto& t : tensors) {
    checkContiguousHostAccessible(t, "allreduce_coalesced");
  }
  std::vector<Tensor> list = tensors;
  StreamFence sf = captureStreamFenceList(list);
  return enqueue("allreduce_coalesced", list, [this, list, op, sf]() mutable -> int {
    waitStreamFence(sf);
    for (auto& t : list) {
      doAllReduce(t, op);
    }
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::reduce(
    std::vector<Tensor>& tensors,
    int root_rank,
    int root_tensor,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  checkRankRange(root_rank, size_, "reduce");
  if (tensors.size() != 1 || root_tensor != 0) {
    TP_THROW(ValueError, "ProcessGroupTB::reduce expects a single tensor");
  }
  checkContiguousHostAccessible(tensors[0], "reduce");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueue("reduce", {t}, [this, t, root_rank, op, sf]() mutable -> int {
    waitStreamFence(sf);
    doReduce(t, root_rank, op);
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::allgather(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds /*timeout*/) {
  if (inputs.size() != 1 || outputs.size() != 1 ||
      outputs[0].size() != static_cast<size_t>(size_)) {
    TP_THROW(ValueError, "ProcessGroupTB::allgather invalid input/output list sizes");
  }
  checkContiguousHostAccessible(inputs[0], "allgather");
  for (const auto& out : outputs[0]) {
    checkContiguousHostAccessible(out, "allgather");
    if (out.dtype() != inputs[0].dtype() || out.numel() != inputs[0].numel()) {
      TP_THROW(ValueError, "ProcessGroupTB::allgather output dtype/size mismatch");
    }
  }
  Tensor in_t = inputs[0];
  std::vector<Tensor> out_list = outputs[0];
  StreamFence sf = captureStreamFence(in_t);
  StreamFence sf_out = captureStreamFenceList(out_list);
  return enqueue("allgather", out_list, [this, out_list, in_t, sf, sf_out]() mutable -> int {
    waitStreamFence(sf);
    waitStreamFence(sf_out);
    const size_t chunk_bytes = tensorByteSize(in_t);
    if (chunk_bytes == 0) return -1;
    std::memcpy(
        out_list[static_cast<size_t>(rank_)].data_ptr(),
        in_t.data_ptr(),
        chunk_bytes);
    if (size_ == 1) return -1;
    if (size_ == 2) {
      const int peer = 1 - rank_;
      exchangeColl(
          peer,
          in_t.data_ptr(),
          chunk_bytes,
          out_list[static_cast<size_t>(peer)].data_ptr(),
          chunk_bytes);
      return -1;
    }
    const int next_peer = (rank_ + 1) % size_;
    const int prev_peer = (rank_ - 1 + size_) % size_;
    for (int step = 0; step < size_ - 1; ++step) {
      const int send_idx = (rank_ - step + size_) % size_;
      const int recv_idx = (rank_ - step - 1 + size_) % size_;
      sendRecvRingColl(
          next_peer,
          out_list[static_cast<size_t>(send_idx)].data_ptr(),
          chunk_bytes,
          prev_peer,
          out_list[static_cast<size_t>(recv_idx)].data_ptr(),
          chunk_bytes);
    }
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::all_gather_into_tensor(
    Tensor& output,
    Tensor& input,
    std::chrono::milliseconds /*timeout*/) {
  checkContiguousHostAccessible(output, "all_gather_into_tensor");
  checkContiguousHostAccessible(input, "all_gather_into_tensor");
  if (output.dtype() != input.dtype()) {
    TP_THROW(ValueError, "ProcessGroupTB::all_gather_into_tensor dtype mismatch");
  }
  if (output.numel() != static_cast<int64_t>(size_) * input.numel()) {
    TP_THROW(ValueError, "ProcessGroupTB::all_gather_into_tensor size mismatch");
  }
  Tensor out_t = output;
  Tensor in_t = input;
  StreamFence sf_in = captureStreamFence(in_t);
  StreamFence sf_out = captureStreamFence(out_t);
  return enqueue(
      "all_gather_into_tensor",
      {out_t},
      [this, out_t, in_t, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        doAllGatherIntoTensor(out_t, in_t);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::allgather_coalesced(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds /*timeout*/) {
  if (outputs.size() != static_cast<size_t>(size_) || inputs.empty()) {
    TP_THROW(ValueError, "ProcessGroupTB::allgather_coalesced invalid dimensions");
  }
  const size_t n_tensors = inputs.size();
  for (size_t i = 0; i < n_tensors; ++i) {
    checkContiguousHostAccessible(inputs[i], "allgather_coalesced");
  }
  std::vector<Tensor> flat_outs;
  for (int r = 0; r < size_; ++r) {
    if (outputs[static_cast<size_t>(r)].size() != n_tensors) {
      TP_THROW(ValueError, "ProcessGroupTB::allgather_coalesced output list length mismatch");
    }
    for (size_t i = 0; i < n_tensors; ++i) {
      checkContiguousHostAccessible(
          outputs[static_cast<size_t>(r)][i], "allgather_coalesced");
      flat_outs.push_back(outputs[static_cast<size_t>(r)][i]);
    }
  }
  auto out_lists = outputs;
  auto in_list = inputs;
  StreamFence sf_in = captureStreamFenceList(in_list);
  StreamFence sf_out = captureStreamFenceList(flat_outs);
  return enqueue(
      "allgather_coalesced",
      std::move(flat_outs),
      [this, out_lists, in_list, n_tensors, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        for (size_t i = 0; i < n_tensors; ++i) {
          const size_t chunk_bytes = tensorByteSize(in_list[i]);
          if (chunk_bytes == 0) continue;
          std::memcpy(
              out_lists[static_cast<size_t>(rank_)][i].data_ptr(),
              in_list[i].data_ptr(),
              chunk_bytes);
          if (size_ == 1) continue;
          if (size_ == 2) {
            const int peer = 1 - rank_;
            exchangeColl(
                peer,
                in_list[i].data_ptr(),
                chunk_bytes,
                out_lists[static_cast<size_t>(peer)][i].data_ptr(),
                chunk_bytes);
            continue;
          }
          const int next_peer = (rank_ + 1) % size_;
          const int prev_peer = (rank_ - 1 + size_) % size_;
          for (int step = 0; step < size_ - 1; ++step) {
            const int send_idx = (rank_ - step + size_) % size_;
            const int recv_idx = (rank_ - step - 1 + size_) % size_;
            sendRecvRingColl(
                next_peer,
                out_lists[static_cast<size_t>(send_idx)][i].data_ptr(),
                chunk_bytes,
                prev_peer,
                out_lists[static_cast<size_t>(recv_idx)][i].data_ptr(),
                chunk_bytes);
          }
        }
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::all_gather_single_coalesced(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds /*timeout*/) {
  if (outputs.size() != inputs.size() || inputs.empty()) {
    TP_THROW(ValueError, "ProcessGroupTB::all_gather_single_coalesced length mismatch");
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    checkContiguousHostAccessible(outputs[i], "all_gather_single_coalesced");
    checkContiguousHostAccessible(inputs[i], "all_gather_single_coalesced");
  }
  auto outs = outputs;
  auto ins = inputs;
  StreamFence sf_in = captureStreamFenceList(ins);
  StreamFence sf_out = captureStreamFenceList(outs);
  return enqueue(
      "all_gather_single_coalesced",
      outs,
      [this, outs, ins, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        for (size_t i = 0; i < ins.size(); ++i) {
          doAllGatherIntoTensor(outs[i], ins[i]);
        }
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::gather(
    std::vector<std::vector<Tensor>>& outputs,
    std::vector<Tensor>& inputs,
    int root_rank,
    std::chrono::milliseconds /*timeout*/) {
  checkRankRange(root_rank, size_, "gather");
  if (inputs.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::gather expects a single input tensor");
  }
  checkContiguousHostAccessible(inputs[0], "gather");
  std::vector<Tensor> out_list;
  if (rank_ == root_rank) {
    if (outputs.size() != 1 || outputs[0].size() != static_cast<size_t>(size_)) {
      TP_THROW(ValueError, "ProcessGroupTB::gather invalid output list on root");
    }
    for (const auto& o : outputs[0]) {
      checkContiguousHostAccessible(o, "gather");
    }
    out_list = outputs[0];
  }
  Tensor in_t = inputs[0];
  StreamFence sf_in = captureStreamFence(in_t);
  StreamFence sf_out = captureStreamFenceList(out_list);
  return enqueue(
      "gather",
      out_list,
      [this, out_list, in_t, root_rank, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        const size_t chunk_bytes = tensorByteSize(in_t);
        if (chunk_bytes == 0) return -1;
        if (rank_ != root_rank) {
          sendAllColl(root_rank, in_t.data_ptr(), chunk_bytes);
          return -1;
        }
        std::memcpy(
            out_list[static_cast<size_t>(rank_)].data_ptr(),
            in_t.data_ptr(),
            chunk_bytes);
        if (size_ == 1) return -1;
        const size_t num_peers = static_cast<size_t>(size_ - 1);
        std::vector<int> peers;
        std::vector<const void*> sbufs(num_peers, nullptr);
        std::vector<size_t> ssizes(num_peers, 0);
        std::vector<void*> rbufs;
        std::vector<size_t> rsizes(num_peers, chunk_bytes);
        for (int p = 0; p < size_; ++p) {
          if (p == rank_) continue;
          peers.push_back(p);
          rbufs.push_back(out_list[static_cast<size_t>(p)].data_ptr());
        }
        exchangeManyColl(peers, sbufs, ssizes, rbufs, rsizes);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::gather_single(
    Tensor& output,
    Tensor& input,
    int root_rank,
    std::chrono::milliseconds /*timeout*/) {
  checkRankRange(root_rank, size_, "gather_single");
  checkContiguousHostAccessible(input, "gather_single");
  if (rank_ == root_rank) {
    checkContiguousHostAccessible(output, "gather_single");
  }
  Tensor out_t = output;
  Tensor in_t = input;
  std::vector<Tensor> outs;
  if (rank_ == root_rank) outs.push_back(out_t);
  StreamFence sf_in = captureStreamFence(in_t);
  StreamFence sf_out = (rank_ == root_rank) ? captureStreamFence(out_t) : StreamFence{};
  return enqueue(
      "gather_single",
      std::move(outs),
      [this, out_t, in_t, root_rank, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        doGatherSingle(out_t, in_t, root_rank);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::scatter(
    std::vector<Tensor>& outputs,
    std::vector<std::vector<Tensor>>& inputs,
    int root_rank,
    std::chrono::milliseconds /*timeout*/) {
  checkRankRange(root_rank, size_, "scatter");
  if (outputs.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::scatter expects a single output tensor");
  }
  checkContiguousHostAccessible(outputs[0], "scatter");
  std::vector<Tensor> in_list;
  if (rank_ == root_rank) {
    if (inputs.size() != 1 || inputs[0].size() != static_cast<size_t>(size_)) {
      TP_THROW(ValueError, "ProcessGroupTB::scatter invalid input list on root");
    }
    for (const auto& t : inputs[0]) {
      checkContiguousHostAccessible(t, "scatter");
    }
    in_list = inputs[0];
  }
  Tensor out_t = outputs[0];
  StreamFence sf_out = captureStreamFence(out_t);
  StreamFence sf_in = captureStreamFenceList(in_list);
  return enqueue(
      "scatter",
      {out_t},
      [this, out_t, in_list, root_rank, sf_out, sf_in]() mutable -> int {
        waitStreamFence(sf_out);
        waitStreamFence(sf_in);
        doScatter(out_t, in_list, root_rank);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::reduce_scatter(
    std::vector<Tensor>& outputs,
    std::vector<std::vector<Tensor>>& inputs,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  if (outputs.size() != 1 || inputs.size() != 1 ||
      inputs[0].size() != static_cast<size_t>(size_)) {
    TP_THROW(ValueError, "ProcessGroupTB::reduce_scatter invalid list dimensions");
  }
  checkContiguousHostAccessible(outputs[0], "reduce_scatter");
  for (const auto& t : inputs[0]) {
    checkContiguousHostAccessible(t, "reduce_scatter");
  }
  Tensor out_t = outputs[0];
  std::vector<Tensor> in_list = inputs[0];
  StreamFence sf_out = captureStreamFence(out_t);
  StreamFence sf_in = captureStreamFenceList(in_list);
  return enqueue(
      "reduce_scatter",
      {out_t},
      [this, out_t, in_list, op, sf_out, sf_in]() mutable -> int {
        waitStreamFence(sf_out);
        waitStreamFence(sf_in);
        const size_t chunk_numel = static_cast<size_t>(out_t.numel());
        const DType dtype = out_t.dtype();
        const size_t chunk_bytes = chunk_numel * elementSize(dtype);
        if (chunk_numel == 0) return -1;

        const bool premul = (op.op() == ReduceOp::PREMUL_SUM);
        const double factor = premul ? extractPreMulFactor(op) : 1.0;
        std::vector<std::vector<uint8_t>> scaled_chunks;
        std::vector<const void*> local_ptrs(static_cast<size_t>(size_));
        if (premul) {
          scaled_chunks.resize(static_cast<size_t>(size_));
          for (int p = 0; p < size_; ++p) {
            scaled_chunks[static_cast<size_t>(p)].resize(chunk_bytes);
            std::memcpy(
                scaled_chunks[static_cast<size_t>(p)].data(),
                in_list[static_cast<size_t>(p)].data_ptr(),
                chunk_bytes);
            scaleBufferInPlace(
                scaled_chunks[static_cast<size_t>(p)].data(),
                chunk_numel,
                dtype,
                factor);
            local_ptrs[static_cast<size_t>(p)] =
                scaled_chunks[static_cast<size_t>(p)].data();
          }
        } else {
          for (int p = 0; p < size_; ++p) {
            local_ptrs[static_cast<size_t>(p)] =
                in_list[static_cast<size_t>(p)].data_ptr();
          }
        }
        if (size_ == 1) {
          std::memcpy(out_t.data_ptr(), local_ptrs[0], chunk_bytes);
          return -1;
        }

        const size_t num_peers = static_cast<size_t>(size_ - 1);
        if (scratch_mesh_.size() < num_peers * chunk_bytes) {
          scratch_mesh_.resize(num_peers * chunk_bytes);
        }
        std::vector<int> peers;
        std::vector<const void*> sbufs;
        std::vector<size_t> ssizes(num_peers, chunk_bytes);
        std::vector<void*> rbufs;
        std::vector<size_t> rsizes(num_peers, chunk_bytes);
        std::vector<const void*> ptrs(static_cast<size_t>(size_));
        size_t slot = 0;
        for (int p = 0; p < size_; ++p) {
          if (p == rank_) {
            ptrs[static_cast<size_t>(p)] = local_ptrs[static_cast<size_t>(rank_)];
            continue;
          }
          uint8_t* rptr = scratch_mesh_.data() + slot * chunk_bytes;
          peers.push_back(p);
          sbufs.push_back(local_ptrs[static_cast<size_t>(p)]);
          rbufs.push_back(rptr);
          ptrs[static_cast<size_t>(p)] = rptr;
          ++slot;
        }
        exchangeManyColl(peers, sbufs, ssizes, rbufs, rsizes);
        reduceManyDeterministic(
            out_t.data_ptr(), ptrs, chunk_numel, dtype, op, scratch_fp32_);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::reduce_scatter_tensor(
    Tensor& output,
    Tensor& input,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  checkContiguousHostAccessible(output, "reduce_scatter_tensor");
  checkContiguousHostAccessible(input, "reduce_scatter_tensor");
  if (output.dtype() != input.dtype()) {
    TP_THROW(ValueError, "ProcessGroupTB::reduce_scatter_tensor dtype mismatch");
  }
  if (input.numel() != static_cast<int64_t>(size_) * output.numel()) {
    TP_THROW(ValueError, "ProcessGroupTB::reduce_scatter_tensor size mismatch");
  }
  Tensor out_t = output;
  Tensor in_t = input;
  StreamFence sf_in = captureStreamFence(in_t);
  StreamFence sf_out = captureStreamFence(out_t);
  return enqueue(
      "reduce_scatter_tensor",
      {out_t},
      [this, out_t, in_t, op, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        doReduceScatterTensor(out_t, in_t, op);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::reduce_scatter_single_coalesced(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    ReduceOp op,
    std::chrono::milliseconds /*timeout*/) {
  if (outputs.size() != inputs.size() || inputs.empty()) {
    TP_THROW(ValueError, "ProcessGroupTB::reduce_scatter_single_coalesced length mismatch");
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    checkContiguousHostAccessible(outputs[i], "reduce_scatter_single_coalesced");
    checkContiguousHostAccessible(inputs[i], "reduce_scatter_single_coalesced");
  }
  auto outs = outputs;
  auto ins = inputs;
  StreamFence sf_in = captureStreamFenceList(ins);
  StreamFence sf_out = captureStreamFenceList(outs);
  return enqueue(
      "reduce_scatter_single_coalesced",
      outs,
      [this, outs, ins, op, sf_in, sf_out]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        for (size_t i = 0; i < ins.size(); ++i) {
          doReduceScatterTensor(outs[i], ins[i], op);
        }
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::all_to_all_single(
    Tensor& output,
    Tensor& input,
    std::vector<int64_t> output_counts,
    std::vector<int64_t> input_counts,
    std::chrono::milliseconds /*timeout*/) {
  checkContiguousHostAccessible(output, "all_to_all_single");
  checkContiguousHostAccessible(input, "all_to_all_single");
  if (output.dtype() != input.dtype()) {
    TP_THROW(ValueError, "ProcessGroupTB::all_to_all_single dtype mismatch");
  }
  if (output_counts.empty() != input_counts.empty()) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB::all_to_all_single: output_counts and input_counts must "
        "both be empty or both specified");
  }
  if (!input_counts.empty() &&
      (input_counts.size() != static_cast<size_t>(size_) ||
       output_counts.size() != static_cast<size_t>(size_))) {
    TP_THROW(
        ValueError,
        "ProcessGroupTB::all_to_all_single: split sizes must match world_size");
  }
  Tensor out_t = output;
  Tensor in_t = input;
  StreamFence sf_in = captureStreamFence(in_t);
  StreamFence sf_out = captureStreamFence(out_t);
  return enqueue(
      "all_to_all_single",
      {out_t},
      [this,
       out_t,
       in_t,
       sf_in,
       sf_out,
       oc = std::move(output_counts),
       ic = std::move(input_counts)]() mutable -> int {
        waitStreamFence(sf_in);
        waitStreamFence(sf_out);
        doAllToAllSingle(out_t, in_t, oc, ic);
        return -1;
      });
}

std::shared_ptr<WorkTB> ProcessGroupTB::alltoall(
    std::vector<Tensor>& outputs,
    std::vector<Tensor>& inputs,
    std::chrono::milliseconds /*timeout*/) {
  if (outputs.size() != static_cast<size_t>(size_) ||
      inputs.size() != static_cast<size_t>(size_)) {
    TP_THROW(ValueError, "ProcessGroupTB::alltoall list sizes must match world_size");
  }
  for (int r = 0; r < size_; ++r) {
    checkContiguousHostAccessible(outputs[static_cast<size_t>(r)], "alltoall");
    checkContiguousHostAccessible(inputs[static_cast<size_t>(r)], "alltoall");
  }
  auto outs = outputs;
  auto ins = inputs;
  StreamFence sf_in = captureStreamFenceList(ins);
  StreamFence sf_out = captureStreamFenceList(outs);
  return enqueue("alltoall", outs, [this, outs, ins, sf_in, sf_out]() mutable -> int {
    waitStreamFence(sf_in);
    waitStreamFence(sf_out);
    doAllToAll(outs, ins);
    return -1;
  });
}

std::shared_ptr<WorkTB> ProcessGroupTB::send(
    std::vector<Tensor>& tensors,
    int dst,
    int tag) {
  checkRankRange(dst, size_, "send");
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::send expects a single tensor");
  }
  if (dst == rank_) {
    TP_THROW(ValueError, "ProcessGroupTB::send cannot target current rank");
  }
  checkContiguousHostAccessible(tensors[0], "send");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueueP2PSend("send", {t}, [this, t, dst, tag, sf]() -> int {
    waitStreamFence(sf);
    sendP2PImpl(dst, static_cast<uint32_t>(tag), t.data_ptr(), tensorByteSize(t));
    return -1;
  });
}

void ProcessGroupTB::sendSync(const Tensor& tensor, int dst, int tag) {
  checkRankRange(dst, size_, "sendSync");
  if (dst == rank_) {
    TP_THROW(ValueError, "ProcessGroupTB::sendSync cannot target current rank");
  }
  checkContiguousHostAccessible(tensor, "sendSync");
  syncTensorDirect(tensor);
  sendP2PImpl(
      dst, static_cast<uint32_t>(tag), tensor.data_ptr(), tensorByteSize(tensor));
}

std::shared_ptr<WorkTB> ProcessGroupTB::recv(
    std::vector<Tensor>& tensors,
    int src,
    int tag) {
  checkRankRange(src, size_, "recv");
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::recv expects a single tensor");
  }
  if (src == rank_) {
    TP_THROW(ValueError, "ProcessGroupTB::recv cannot receive from current rank");
  }
  checkContiguousHostAccessible(tensors[0], "recv");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueueP2PRecv("recv", {t}, [this, t, src, tag, sf]() mutable -> int {
    waitStreamFence(sf);
    return recvP2PImpl(
        src, static_cast<uint32_t>(tag), t.data_ptr(), tensorByteSize(t));
  });
}

int ProcessGroupTB::recvSync(Tensor& tensor, int src, int tag) {
  checkRankRange(src, size_, "recvSync");
  if (src == rank_) {
    TP_THROW(ValueError, "ProcessGroupTB::recvSync cannot receive from current rank");
  }
  checkContiguousHostAccessible(tensor, "recvSync");
  syncTensorDirect(tensor);
  return recvP2PImpl(
      src, static_cast<uint32_t>(tag), tensor.data_ptr(), tensorByteSize(tensor));
}

std::shared_ptr<WorkTB> ProcessGroupTB::recvAnysource(
    std::vector<Tensor>& tensors,
    int tag) {
  if (tensors.size() != 1) {
    TP_THROW(ValueError, "ProcessGroupTB::recvAnysource expects a single tensor");
  }
  if (size_ <= 1) {
    TP_THROW(ValueError, "ProcessGroupTB::recvAnysource requires world_size > 1");
  }
  checkContiguousHostAccessible(tensors[0], "recvAnysource");
  Tensor t = tensors[0];
  StreamFence sf = captureStreamFence(t);
  return enqueueP2PRecv("recv_anysource", {t}, [this, t, tag, sf]() mutable -> int {
    waitStreamFence(sf);
    return recvP2PImpl(
        -1, static_cast<uint32_t>(tag), t.data_ptr(), tensorByteSize(t));
  });
}

int ProcessGroupTB::recvAnysourceSync(Tensor& tensor, int tag) {
  if (size_ <= 1) {
    TP_THROW(ValueError, "ProcessGroupTB::recvAnysourceSync requires world_size > 1");
  }
  checkContiguousHostAccessible(tensor, "recvAnysourceSync");
  syncTensorDirect(tensor);
  return recvP2PImpl(
      -1, static_cast<uint32_t>(tag), tensor.data_ptr(), tensorByteSize(tensor));
}

std::shared_ptr<WorkTB> ProcessGroupTB::barrier(
    std::chrono::milliseconds /*timeout*/) {
  return enqueue("barrier", {}, [this]() -> int {
    doBarrier();
    return -1;
  });
}

void ProcessGroupTB::barrierSync(std::chrono::milliseconds timeout) {
  auto work = barrier(timeout);
  work->wait(timeout.count() < 0 ? -1 : timeout.count());
}

void ProcessGroupTB::monitoredBarrier(
    std::chrono::milliseconds timeout,
    bool wait_all_ranks) {
  if (size_ == 1) {
    return;
  }
  const auto eff_timeout = timeout.count() < 0 ? options_.timeout : timeout;
  const uint64_t seq = mon_barrier_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  const std::string prefix =
      "tb_monbar/" + options_.group_name + "/" + std::to_string(seq) + "/r";
  store_->set(prefix + std::to_string(rank_), {'1'});
  std::vector<std::string> keys;
  keys.reserve(static_cast<size_t>(size_));
  for (int r = 0; r < size_; ++r) {
    keys.push_back(prefix + std::to_string(r));
  }
  if (rank_ == 0 || wait_all_ranks) {
    if (!store_->wait(keys, eff_timeout)) {
      TP_THROW(
          RuntimeError,
          "ProcessGroupTB::monitoredBarrier: timed out waiting for peer ranks");
    }
  }
  barrierSync(eff_timeout);
}

} // namespace distributed
} // namespace tensorplay
