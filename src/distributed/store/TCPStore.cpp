#include "store/TCPStore.h"

#if defined(_WIN32)
// windows.h first: winnt.h refuses to compile without an architecture
// target, which the toolchain headers only set up through this include.
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
// winerror.h defines ERROR as a macro; the Status::ERROR enumerator below
// would expand through it.
#undef ERROR
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "Exception.h"

namespace tensorplay {
namespace distributed {

#if defined(_WIN32)
// Winsock2 keeps the BSD-socket call shapes; only the type spellings and
// process-wide initialization differ. Descriptors stay `int` (SOCKET values
// fit and INVALID_SOCKET maps to -1), so every call site keeps its shape.
namespace {

using Ssize = int;

void winsock_init() {
  static const bool ready = [] {
    WSADATA data{};
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
  }();
  (void)ready;
}

int close_socket(int fd) { return closesocket(fd); }

constexpr int kMsgNoSignal = 0;  // no SIGPIPE semantics on Windows
constexpr int kShutdownBoth = SD_BOTH;

#else
namespace {

using Ssize = ssize_t;

void winsock_init() {}
int close_socket(int fd) { return ::close(fd); }

#if defined(MSG_NOSIGNAL)
constexpr int kMsgNoSignal = MSG_NOSIGNAL;
#else
constexpr int kMsgNoSignal = 0;
#endif
constexpr int kShutdownBoth = SHUT_RDWR;

#endif

} // namespace

namespace {

// Wire protocol. Every exchange is one request followed by one reply:
//   request: [u8 opcode][u32 keyLen][key][payload]
//   reply:   [u8 status][payload]
// Status 0 marks success; 1 signals a failed lookup; 2 signals a decode
// error. Payloads are length-prefixed the same way.
enum class Op : uint8_t {
  SET = 0,
  GET = 1,
  ADD = 2,
  HAS = 3,
  CAS = 4,
  DEL = 5,
  CHECK = 6,
  NUMKEYS = 7,
};

enum class Status : uint8_t {
  OK = 0,
  NOT_FOUND = 1,
  ERROR = 2,
};

// Socket API shims: Winsock's setsockopt/send/recv take char-typed buffers
// and unsigned descriptor widths; the call sites below stay written against
// the POSIX shapes and route through these overloads.
#if defined(_WIN32)
int socket_setsockopt(int fd, int level, int optname, const void* optval,
                      socklen_t optlen) {
  return ::setsockopt(fd, level, optname,
                      static_cast<const char*>(optval),
                      static_cast<int>(optlen));
}
int socket_send(int fd, const void* buf, size_t len, int flags) {
  return ::send(fd, static_cast<const char*>(buf),
                static_cast<int>(len), flags);
}
int socket_recv(int fd, void* buf, size_t len, int flags) {
  return ::recv(fd, static_cast<char*>(buf), static_cast<int>(len), flags);
}
#else
int socket_setsockopt(int fd, int level, int optname, const void* optval,
                      socklen_t optlen) {
  return ::setsockopt(fd, level, optname, optval, optlen);
}
int socket_send(int fd, const void* buf, size_t len, int flags) {
  return ::send(fd, buf, len, flags);
}
int socket_recv(int fd, void* buf, size_t len, int flags) {
  return ::recv(fd, buf, len, flags);
}
#endif

bool setSocketTimeout(
    int fd,
    const std::chrono::milliseconds& timeout) {
  if (timeout.count() < 0) {
    return true;
  }
  // On POSIX, timeval{0, 0} disables SO_RCVTIMEO/SO_SNDTIMEO (infinite wait).
  // Callers check expired deadlines before calling here; clamp positive or
  // zero durations to at least 1ms so a socket timeout never becomes infinite.
  const int64_t clamped_ms = std::max<int64_t>(1, timeout.count());
  struct timeval value{};
  using Seconds = decltype(value.tv_sec);
  const int64_t seconds = clamped_ms / 1000;
  value.tv_sec = static_cast<Seconds>(std::min<int64_t>(
      seconds, static_cast<int64_t>(std::numeric_limits<Seconds>::max())));
  value.tv_usec = static_cast<decltype(value.tv_usec)>(
      (clamped_ms % 1000) * 1000);
  return socket_setsockopt(
             fd,
             SOL_SOCKET,
             SO_RCVTIMEO,
             &value,
             sizeof(value)) == 0 &&
      socket_setsockopt(
             fd,
             SOL_SOCKET,
             SO_SNDTIMEO,
             &value,
             sizeof(value)) == 0;
}

bool sendAll(int fd, const void* buf, size_t len) {
  const auto* bytes = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < len) {
    Ssize n = socket_send(fd, bytes + sent, len - sent, kMsgNoSignal);
    if (n < 0) {
#if !defined(_WIN32)
      if (errno == EINTR) {
        continue;
      }
#endif
      return false;
    }
    if (n == 0) {
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool sendFrame(int fd, const void* buf, size_t len) {
  TP_CHECK(
      len <= std::numeric_limits<uint32_t>::max(),
      "TCPStore: frame is too large");
  const uint32_t size = static_cast<uint32_t>(len);
  return sendAll(fd, &size, sizeof(size)) && sendAll(fd, buf, len);
}

bool recvAll(int fd, void* buf, size_t len) {
  auto* bytes = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < len) {
    Ssize n = socket_recv(fd, bytes + got, len - got, 0);
    if (n < 0) {
#if !defined(_WIN32)
      if (errno == EINTR) {
        continue;
      }
#endif
      return false;
    }
    if (n == 0) {
      return false;
    }
    got += static_cast<size_t>(n);
  }
  return true;
}

struct AddrInfoDeleter {
  void operator()(struct addrinfo* ptr) const noexcept {
    if (ptr != nullptr) {
      ::freeaddrinfo(ptr);
    }
  }
};

using AddrInfoPtr = std::unique_ptr<struct addrinfo, AddrInfoDeleter>;

AddrInfoPtr resolveAddress(const std::string& host, uint16_t port) {
  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICSERV;
  const std::string node = host.empty() ? "127.0.0.1" : host;
  const std::string service = std::to_string(port);
  struct addrinfo* raw = nullptr;
  if (::getaddrinfo(node.c_str(), service.c_str(), &hints, &raw) != 0 ||
      raw == nullptr) {
    return nullptr;
  }
  return AddrInfoPtr(raw);
}

uint16_t boundSocketPort(int fd) {
  struct sockaddr_storage bound{};
  socklen_t boundLen = sizeof(bound);
  TP_CHECK(
      ::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound),
                    &boundLen) == 0,
      "TCPStore server: getsockname failed");
  if (bound.ss_family == AF_INET) {
    return ntohs(reinterpret_cast<const struct sockaddr_in*>(&bound)->sin_port);
  }
  if (bound.ss_family == AF_INET6) {
    return ntohs(
        reinterpret_cast<const struct sockaddr_in6*>(&bound)->sin6_port);
  }
  TP_THROW(RuntimeError, "TCPStore server: unsupported address family");
}

bool recvFrame(int fd, std::vector<uint8_t>* out) {
  uint32_t size = 0;
  if (!recvAll(fd, &size, sizeof(size))) {
    return false;
  }
  if (size > std::vector<uint8_t>().max_size()) {
    return false;
  }
  out->assign(size, 0);
  return size == 0 || recvAll(fd, out->data(), size);
}

bool recvKey(int fd, std::string* key) {
  uint32_t keyLen = 0;
  if (!recvAll(fd, &keyLen, sizeof(keyLen))) {
    return false;
  }
  if (keyLen > std::string().max_size()) {
    return false;
  }
  std::string bytes(keyLen, '\0');
  if (keyLen > 0 && !recvAll(fd, bytes.data(), keyLen)) {
    return false;
  }
  *key = std::move(bytes);
  return true;
}

std::vector<uint8_t> i64Bytes(int64_t v) {
  return std::vector<uint8_t>(
      reinterpret_cast<const uint8_t*>(&v),
      reinterpret_cast<const uint8_t*>(&v) + sizeof(int64_t));
}

int64_t bytesI64(const std::vector<uint8_t>& bytes) {
  int64_t v = 0;
  if (bytes.size() == sizeof(int64_t)) {
    std::memcpy(&v, bytes.data(), sizeof(int64_t));
  }
  return v;
}

int64_t checkedAdd(int64_t left, int64_t right) {
  if ((right > 0 && left > std::numeric_limits<int64_t>::max() - right) ||
      (right < 0 && left < std::numeric_limits<int64_t>::min() - right)) {
    TP_THROW(RuntimeError, "TCPStore: counter overflow");
  }
  return left + right;
}

std::vector<uint8_t> packKeys(const std::vector<std::string>& keys) {
  std::vector<uint8_t> blob;
  for (const auto& key : keys) {
    TP_CHECK(
        key.size() <= std::numeric_limits<uint32_t>::max(),
        "TCPStore: key is too large");
    const uint32_t len = static_cast<uint32_t>(key.size());
    const auto* lenBytes = reinterpret_cast<const uint8_t*>(&len);
    blob.insert(blob.end(), lenBytes, lenBytes + sizeof(len));
    blob.insert(blob.end(), key.begin(), key.end());
  }
  return blob;
}

bool unpackKeys(
    const std::vector<uint8_t>& blob,
    std::vector<std::string>* keys) {
  keys->clear();
  size_t offset = 0;
  while (offset <= blob.size() &&
         blob.size() - offset >= sizeof(uint32_t)) {
    uint32_t len = 0;
    std::memcpy(&len, blob.data() + offset, sizeof(len));
    offset += sizeof(len);
    if (len > blob.size() - offset) {
      return false;
    }
    keys->emplace_back(blob.begin() + offset, blob.begin() + offset + len);
    offset += len;
  }
  return offset == blob.size();
}

std::vector<uint8_t> strBytes(const std::string& s) {
  return std::vector<uint8_t>(s.begin(), s.end());
}

} // namespace

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

class TCPStore::Server {
 public:
  Server(std::string host, uint16_t requestedPort);

  ~Server() {
    stop();
  }

  uint16_t port() const {
    return port_;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) {
        return;
      }
      stop_ = true;
      // Unblocks per-connection handlers so their threads can finish.
      for (int fd : conns_) {
        ::shutdown(fd, kShutdownBoth);
      }
    }
    if (listenFd_ >= 0) {
      ::shutdown(listenFd_, kShutdownBoth);
      close_socket(listenFd_);
      listenFd_ = -1;
    }
    if (acceptThread_.joinable()) {
      acceptThread_.join();
    }
    // Wait until every detached connection handler has exited so no thread
    // still references Server after destruction.
    std::unique_lock<std::mutex> lock(mutex_);
    handlersCv_.wait(lock, [this] { return activeHandlers_ == 0; });
  }

 private:
  struct Request {
    Op op;
    std::string key;
    std::vector<uint8_t> value;
    std::vector<uint8_t> expected;
    std::vector<std::string> keys;
  };

  bool readRequest(int fd, Request* request);
  void handleConnection(int fd);
  void acceptLoop();

  std::map<std::string, std::vector<uint8_t>> data_;
  std::mutex mutex_;
  std::condition_variable handlersCv_;
  std::set<int> conns_;
  size_t activeHandlers_{0};
  int listenFd_{-1};
  uint16_t port_{0};
  std::thread acceptThread_;
  bool stop_{false};
};

TCPStore::Server::Server(std::string host, uint16_t requestedPort) {
  winsock_init();
  AddrInfoPtr addrs = resolveAddress(host, requestedPort);
  TP_CHECK(addrs != nullptr, "TCPStore server: cannot resolve host");

  int boundFd = -1;
  for (struct addrinfo* rp = addrs.get(); rp != nullptr; rp = rp->ai_next) {
    if (rp->ai_family != AF_INET && rp->ai_family != AF_INET6) {
      continue;
    }
    int fd = static_cast<int>(
        ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol));
    if (fd < 0) {
      continue;
    }
    int reuse = 1;
    socket_setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(fd, rp->ai_addr, static_cast<socklen_t>(rp->ai_addrlen)) == 0 &&
        ::listen(fd, SOMAXCONN) == 0) {
      boundFd = fd;
      break;
    }
    close_socket(fd);
  }
  TP_CHECK(boundFd >= 0, "TCPStore server: bind/listen failed");
  listenFd_ = boundFd;
  port_ = boundSocketPort(listenFd_);

  acceptThread_ = std::thread(&Server::acceptLoop, this);
}

bool TCPStore::Server::readRequest(int fd, Request* request) {
  uint8_t opByte = 0;
  if (!recvAll(fd, &opByte, sizeof(opByte))) {
    return false;
  }
  request->op = static_cast<Op>(opByte);
  if (!recvKey(fd, &request->key)) {
    return false;
  }
  switch (request->op) {
    case Op::SET:
      return recvFrame(fd, &request->value);
    case Op::CAS:
      return recvFrame(fd, &request->expected) &&
          recvFrame(fd, &request->value);
    case Op::ADD:
      return recvFrame(fd, &request->value) &&
          request->value.size() == sizeof(int64_t);
    case Op::CHECK: {
      std::vector<uint8_t> blob;
      if (!recvFrame(fd, &blob)) {
        return false;
      }
      return unpackKeys(blob, &request->keys);
    }
    case Op::GET:
    case Op::HAS:
    case Op::DEL:
    case Op::NUMKEYS:
      return true;
  }
  return false;
}

void TCPStore::Server::handleConnection(int fd) {
  int one = 1;
  socket_setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  socket_setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_) {
      close_socket(fd);
      return;
    }
    conns_.insert(fd);
  }
  for (;;) {
    Request request;
    if (!readRequest(fd, &request)) {
      break;
    }
    const uint8_t ok = static_cast<uint8_t>(Status::OK);
    const uint8_t notFound = static_cast<uint8_t>(Status::NOT_FOUND);
    switch (request.op) {
      case Op::SET: {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          data_[request.key] = std::move(request.value);
        }
        sendAll(fd, &ok, 1);
        break;
      }
      case Op::GET: {
        bool found = false;
        std::vector<uint8_t> value;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          auto it = data_.find(request.key);
          if (it != data_.end()) {
            found = true;
            value = it->second;
          }
        }
        if (!found) {
          sendAll(fd, &notFound, 1);
          break;
        }
        sendAll(fd, &ok, 1);
        sendFrame(fd, value.data(), value.size());
        break;
      }
      case Op::ADD: {
        bool overflow = false;
        std::string text;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          // Counters are stored as decimal ASCII text, matching the set/get
          // representation clients observe.
          int64_t current = 0;
          auto it = data_.find(request.key);
          if (it != data_.end()) {
            try {
              current = std::stoll(
                  std::string(it->second.begin(), it->second.end()));
            } catch (const std::exception&) {
              current = 0;
            }
          }
          int64_t updated = 0;
          try {
            updated = checkedAdd(current, bytesI64(request.value));
          } catch (const std::exception&) {
            overflow = true;
          }
          if (!overflow) {
            text = std::to_string(updated);
            data_[request.key] = std::vector<uint8_t>(text.begin(), text.end());
          }
        }
        if (overflow) {
          const uint8_t error = static_cast<uint8_t>(Status::ERROR);
          sendAll(fd, &error, 1);
          break;
        }
        sendAll(fd, &ok, 1);
        sendFrame(fd, text.data(), text.size());
        break;
      }
      case Op::HAS: {
        uint8_t present = notFound;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          present = data_.count(request.key) > 0 ? ok : notFound;
        }
        sendAll(fd, &present, 1);
        break;
      }
      case Op::CAS: {
        std::vector<uint8_t> current;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          auto it = data_.find(request.key);
          if (it != data_.end()) {
            current = it->second;
          }
          if (current == request.expected) {
            data_[request.key] = std::move(request.value);
          }
        }
        sendAll(fd, &ok, 1);
        sendFrame(fd, current.data(), current.size());
        break;
      }
      case Op::DEL: {
        uint8_t removed = notFound;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          removed = data_.erase(request.key) > 0 ? ok : notFound;
        }
        sendAll(fd, &removed, 1);
        break;
      }
      case Op::CHECK: {
        bool allPresent = true;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (const auto& key : request.keys) {
            if (data_.find(key) == data_.end()) {
              allPresent = false;
              break;
            }
          }
        }
        sendAll(fd, &ok, 1);
        const uint8_t flag = allPresent ? ok : notFound;
        sendAll(fd, &flag, 1);
        break;
      }
      case Op::NUMKEYS: {
        int64_t count = 0;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          count = static_cast<int64_t>(data_.size());
        }
        sendAll(fd, &ok, 1);
        const auto payload = i64Bytes(count);
        sendFrame(fd, payload.data(), payload.size());
        break;
      }
      default:
        close_socket(fd);
        {
          std::lock_guard<std::mutex> lock(mutex_);
          conns_.erase(fd);
        }
        return;
    }
  }
  close_socket(fd);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    conns_.erase(fd);
  }
}

void TCPStore::Server::acceptLoop() {
  while (true) {
    int fd = static_cast<int>(::accept(listenFd_, nullptr, nullptr));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) {
        if (fd >= 0) {
          close_socket(fd);
        }
        return;
      }
    }
    if (fd < 0) {
#if !defined(_WIN32)
      if (errno == EINTR) {
        continue;
      }
#endif
      return;
    }
    // Detached per-connection threads are reaped by the OS immediately on
    // completion while `activeHandlers_` lets stop() wait until every live
    // handler has exited before Server is destroyed.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) {
        close_socket(fd);
        continue;
      }
      ++activeHandlers_;
    }
    try {
      std::thread([this, fd]() {
        struct HandlerGuard {
          Server* srv;
          ~HandlerGuard() {
            std::lock_guard<std::mutex> lock(srv->mutex_);
            if (--srv->activeHandlers_ == 0) {
              srv->handlersCv_.notify_all();
            }
          }
        } guard{this};
        handleConnection(fd);
      }).detach();
    } catch (...) {
      close_socket(fd);
      std::lock_guard<std::mutex> lock(mutex_);
      if (--activeHandlers_ == 0) {
        handlersCv_.notify_all();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Client-side store
// ---------------------------------------------------------------------------

TCPStore::TCPStore(
    std::string host,
    uint16_t port,
    bool isServer,
    std::chrono::milliseconds timeout)
    : Store(timeout), host_(std::move(host)), port_(port),
      isServer_(isServer) {
  if (isServer_) {
    startServer();
  }
}

TCPStore::~TCPStore() {
  server_.reset();
}

void TCPStore::startServer() {
  server_ = std::make_shared<Server>(host_, port_);
  port_ = server_->port();
}

class TCPStoreClientHelper {
  // Connection-per-request: rendezvous traffic is low-rate, and this keeps
  // error handling free of reconnect state machines.
 public:
  static int connect(
      const std::string& host,
      uint16_t port,
      const std::chrono::milliseconds& timeout) {
    const bool hasDeadline = timeout.count() >= 0;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
      int fd = attemptConnect(host, port);
      if (fd >= 0) {
        return fd;
      }
      const auto now = std::chrono::steady_clock::now();
      if (hasDeadline && now >= deadline) {
        TP_CHECK(
            false,
            "TCPStore: could not connect to ",
            host,
            ":",
            port);
      }
      auto delay = std::chrono::milliseconds(50);
      if (hasDeadline) {
        const auto remaining = std::chrono::duration_cast<
            std::chrono::milliseconds>(deadline - now);
        if (remaining <= std::chrono::milliseconds(0)) {
          TP_CHECK(
              false,
              "TCPStore: could not connect to ",
              host,
              ":",
              port);
        }
        delay = std::min(delay, remaining);
      }
      std::this_thread::sleep_for(delay);
    }
  }

  static int attemptConnect(const std::string& host, uint16_t port) {
    winsock_init();
    AddrInfoPtr addrs = resolveAddress(host, port);
    if (!addrs) {
      return -1;
    }
    for (struct addrinfo* rp = addrs.get(); rp != nullptr; rp = rp->ai_next) {
      if (rp->ai_family != AF_INET && rp->ai_family != AF_INET6) {
        continue;
      }
      int fd = static_cast<int>(
          ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol));
      if (fd < 0) {
        continue;
      }
      if (::connect(
              fd, rp->ai_addr, static_cast<socklen_t>(rp->ai_addrlen)) == 0) {
        int one = 1;
        socket_setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
        socket_setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        return fd;
      }
      close_socket(fd);
    }
    return -1;
  }
};

namespace {

// Builds one request on the wire and consumes the reply. The payload
// follows the opcode: SET/CAS carry values, ADD an integer, CHECK the
// packed key list.
template <typename ConsumeReply>
bool exchange(
    const std::string& host,
    uint16_t port,
    const std::chrono::milliseconds& timeout,
    Op op,
    const std::string& key,
    const std::vector<uint8_t>& value,
    const std::vector<uint8_t>& expected,
    const std::vector<std::string>& extraKeys,
    ConsumeReply&& consumeReply) {
  const auto start = std::chrono::steady_clock::now();
  int fd = TCPStoreClientHelper::connect(host, port, timeout);
  if (fd < 0) {
    return false;
  }
  std::chrono::milliseconds remaining(-1);
  if (timeout.count() >= 0) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    if (elapsed >= timeout) {
      close_socket(fd);
      return false;
    }
    remaining = timeout - elapsed;
  }
  if (!setSocketTimeout(fd, remaining)) {
    close_socket(fd);
    return false;
  }
  const uint8_t opByte = static_cast<uint8_t>(op);
  bool ok = sendAll(fd, &opByte, 1) && sendFrame(fd, key.data(), key.size());
  if (ok && op == Op::SET) {
    ok = sendFrame(fd, value.data(), value.size());
  } else if (ok && op == Op::CAS) {
    ok = sendFrame(fd, expected.data(), expected.size()) &&
        sendFrame(fd, value.data(), value.size());
  } else if (ok && op == Op::ADD) {
    const auto bytes = i64Bytes(bytesI64(value));
    ok = sendFrame(fd, bytes.data(), bytes.size());
  } else if (ok && op == Op::CHECK) {
    const auto blob = packKeys(extraKeys);
    ok = sendFrame(fd, blob.data(), blob.size());
  }
  uint8_t status = 0;
  if (ok) {
    ok = recvAll(fd, &status, 1);
  }
  if (ok) {
    ok = consumeReply(fd, static_cast<Status>(status));
  }
  close_socket(fd);
  return ok;
}

} // namespace

void TCPStore::set(
    const std::string& key,
    const std::vector<uint8_t>& value) {
  bool ok = exchange(
      host_, port_, timeout_, Op::SET, key, value, {}, {},
      [](int, Status status) { return status == Status::OK; });
  TP_CHECK(ok, "TCPStore set: request failed");
}

std::vector<uint8_t> TCPStore::get(const std::string& key) {
  std::vector<uint8_t> value;
  bool ok = exchange(
      host_, port_, timeout_, Op::GET, key, {}, {}, {},
      [&](int fd, Status status) {
        if (status == Status::NOT_FOUND) {
          return true;
        }
        return status == Status::OK && recvFrame(fd, &value);
      });
  TP_CHECK(ok, "TCPStore get: request failed");
  return value;
}

int64_t TCPStore::add(const std::string& key, int64_t value) {
  int64_t updated = 0;
  bool ok = exchange(
      host_, port_, timeout_, Op::ADD, key, i64Bytes(value), {}, {},
      [&](int fd, Status status) {
        if (status != Status::OK) {
          return false;
        }
        std::vector<uint8_t> bytes;
        if (!recvFrame(fd, &bytes)) {
          return false;
        }
        try {
          const std::string text(bytes.begin(), bytes.end());
          size_t parsed = 0;
          updated = std::stoll(text, &parsed);
          return parsed == text.size();
        } catch (const std::exception&) {
          return false;
        }
      });
  TP_CHECK(ok, "TCPStore add: request failed");
  return updated;
}

bool TCPStore::deleteKey(const std::string& key) {
  bool removed = false;
  bool ok = exchange(
      host_, port_, timeout_, Op::DEL, key, {}, {}, {},
      [&](int, Status status) {
        removed = status == Status::OK;
        return status == Status::OK || status == Status::NOT_FOUND;
      });
  TP_CHECK(ok, "TCPStore delete: request failed");
  return removed;
}

std::vector<uint8_t> TCPStore::compareSet(
    const std::string& key,
    const std::vector<uint8_t>& expectedValue,
    const std::vector<uint8_t>& desiredValue) {
  std::vector<uint8_t> current;
  bool ok = exchange(
      host_, port_, timeout_, Op::CAS, key, desiredValue, expectedValue, {},
      [&](int fd, Status status) {
        if (status != Status::OK) {
          return false;
        }
        return recvFrame(fd, &current);
      });
  TP_CHECK(ok, "TCPStore compareSet: request failed");
  return current;
}

bool TCPStore::check(const std::vector<std::string>& keys) {
  bool allPresent = false;
  bool ok = exchange(
      host_, port_, timeout_, Op::CHECK, "", {}, {}, keys,
      [&](int fd, Status status) {
        if (status != Status::OK) {
          return false;
        }
        uint8_t flag = 0;
        if (!recvAll(fd, &flag, 1)) {
          return false;
        }
        allPresent = flag == static_cast<uint8_t>(Status::OK);
        return flag == static_cast<uint8_t>(Status::OK) ||
            flag == static_cast<uint8_t>(Status::NOT_FOUND);
      });
  TP_CHECK(ok, "TCPStore check: request failed");
  return allPresent;
}

int64_t TCPStore::getNumKeys() {
  int64_t count = 0;
  bool ok = exchange(
      host_, port_, timeout_, Op::NUMKEYS, "", {}, {}, {},
      [&](int fd, Status status) {
        if (status != Status::OK) {
          return false;
        }
        std::vector<uint8_t> bytes;
        if (!recvFrame(fd, &bytes) || bytes.size() != sizeof(int64_t)) {
          return false;
        }
        count = bytesI64(bytes);
        return true;
      });
  TP_CHECK(ok, "TCPStore numKeys: request failed");
  return count;
}

} // namespace distributed
} // namespace tensorplay
