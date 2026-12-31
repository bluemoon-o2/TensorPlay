#include "HeteroRdmaTransport.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <Exception.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(__linux__) && __has_include(<infiniband/verbs.h>)
#define TP_HAS_LINUX_IBVERBS_HEADER 1
#include <infiniband/verbs.h>
#ifdef ibv_query_port
#undef ibv_query_port
#endif
#ifdef ibv_reg_mr
#undef ibv_reg_mr
#endif
#else
#define TP_HAS_LINUX_IBVERBS_HEADER 0
#endif

namespace tensorplay {
namespace distributed {

namespace {

std::string toLower(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

void storeSetStr(
    const std::shared_ptr<Store>& store,
    const std::string& key,
    const std::string& val) {
  std::vector<uint8_t> bytes(val.begin(), val.end());
  store->set(key, bytes);
}

#if defined(__linux__) || TP_HAS_LINUX_IBVERBS_HEADER
std::string storeGetStr(
    const std::shared_ptr<Store>& store,
    const std::string& key,
    std::chrono::milliseconds timeout) {
  (void)store->wait({key}, timeout);
  const auto bytes = store->get(key);
  return std::string(bytes.begin(), bytes.end());
}
#endif

#if defined(__linux__) || TP_HAS_LINUX_IBVERBS_HEADER
std::string hexEncode(const void* data, size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  const auto* p = static_cast<const uint8_t*>(data);
  std::string out(len * 2, '\0');
  for (size_t i = 0; i < len; ++i) {
    out[2 * i] = kHex[(p[i] >> 4) & 0x0F];
    out[2 * i + 1] = kHex[p[i] & 0x0F];
  }
  return out;
}

std::vector<uint8_t> hexDecode(const std::string& hex) {
  std::vector<uint8_t> out;
  if (hex.size() % 2 != 0) return out;
  out.resize(hex.size() / 2);
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return 0;
  };
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<uint8_t>((nibble(hex[2 * i]) << 4) |
                                  nibble(hex[2 * i + 1]));
  }
  return out;
}
#endif

// ---------------------------------------------------------------------------
// Minimal ABI-stable UCX (libucp.so.0) dynamic loader (zero compile header dep)
// ---------------------------------------------------------------------------

#if defined(__linux__)
struct UcxDynApi {
  using ucp_context_h = void*;
  using ucp_worker_h = void*;
  using ucp_ep_h = void*;
  using ucp_mem_h = void*;
  using ucp_rkey_h = void*;
  using ucp_config_t = void;
  using ucp_address_t = void;
  using ucp_tag_t = uint64_t;
  using ucs_status_t = int8_t;
  using ucs_status_ptr_t = void*;

  static constexpr int8_t kUcsOk = 0;
  static constexpr int8_t kUcsInProgress = 1;

  // ucp_params_t (ABI stable across UCX 1.9 - 1.18+)
  struct ucp_params_t {
    uint64_t field_mask{0};
    uint64_t features{0};
    size_t request_size{0};
    void (*request_init)(void*){nullptr};
    void (*request_cleanup)(void*){nullptr};
    uint64_t tag_sender_mask{0};
    int mt_workers_shared{0};
    size_t estimated_num_eps{0};
    size_t estimated_num_ppn{0};
    const char* name{nullptr};
  };
  static constexpr uint64_t kParamFeatures = 1ULL << 0;
  static constexpr uint64_t kParamMtWorkersShared = 1ULL << 5;
  static constexpr uint64_t kParamEstNumEps = 1ULL << 6;
  static constexpr uint64_t kFeatureTag = 1ULL << 0;
  static constexpr uint64_t kFeatureRma = 1ULL << 1;
  static constexpr uint64_t kFeatureWakeup = 1ULL << 4;

  struct ucp_worker_params_t {
    uint64_t field_mask{0};
    int thread_mode{0}; // UCS_THREAD_MODE_MULTI = 2
    uint64_t cpu_mask[16]{};
    unsigned events{0};
    void* user_data{nullptr};
    unsigned event_fd{0};
    uint64_t flags{0};
    const char* name{nullptr};
    uint64_t am_alignment{0};
    uint64_t client_id{0};
  };
  static constexpr uint64_t kWorkerParamThreadMode = 1ULL << 0;
  static constexpr int kUcsThreadModeMulti = 2;

  struct ucp_ep_params_t {
    uint64_t field_mask{0};
    const ucp_address_t* address{nullptr};
    int err_mode{0};
    void (*err_handler_cb)(void*, ucp_ep_h, ucs_status_t){nullptr};
    void* err_handler_arg{nullptr};
    void* user_data{nullptr};
    unsigned flags{0};
    const void* sockaddr_addr{nullptr};
    uint32_t sockaddr_len{0};
    void* conn_request{nullptr};
    const char* name{nullptr};
    const void* local_sockaddr_addr{nullptr};
    uint32_t local_sockaddr_len{0};
  };
  static constexpr uint64_t kEpParamRemoteAddress = 1ULL << 0;

  struct ucp_mem_map_params_t {
    uint64_t field_mask{0};
    void* address{nullptr};
    size_t length{0};
    unsigned flags{0};
    unsigned prot{0};
    int memory_type{0};
    int exported_memh_buffer_type{0};
  };
  static constexpr uint64_t kMemMapAddress = 1ULL << 0;
  static constexpr uint64_t kMemMapLength = 1ULL << 1;

  struct ucp_request_param_t {
    uint64_t op_attr_mask{0};
    uint32_t flags{0};
    void* request{nullptr};
    void* cb{nullptr};
    size_t datatype{0};
    void* user_data{nullptr};
    void* recv_info{nullptr};
    int memory_type{0};
    ucp_mem_h memh{nullptr};
  };

  using GetVersionFn = void (*)(unsigned*, unsigned*);
  using ConfigReadFn = ucs_status_t (*)(const char*, const char*, ucp_config_t**);
  using ConfigReleaseFn = void (*)(ucp_config_t*);
  using InitVersionFn = ucs_status_t (*)(
      unsigned, unsigned, const ucp_params_t*, const ucp_config_t*, ucp_context_h*);
  using CleanupFn = void (*)(ucp_context_h);
  using WorkerCreateFn =
      ucs_status_t (*)(ucp_context_h, const ucp_worker_params_t*, ucp_worker_h*);
  using WorkerDestroyFn = void (*)(ucp_worker_h);
  using WorkerGetAddrFn =
      ucs_status_t (*)(ucp_worker_h, ucp_address_t**, size_t*);
  using WorkerReleaseAddrFn = void (*)(ucp_worker_h, ucp_address_t*);
  using WorkerProgressFn = unsigned (*)(ucp_worker_h);
  using EpCreateFn =
      ucs_status_t (*)(ucp_worker_h, const ucp_ep_params_t*, ucp_ep_h*);
  using EpCloseNbxFn = ucs_status_ptr_t (*)(ucp_ep_h, const ucp_request_param_t*);
  using TagSendNbxFn = ucs_status_ptr_t (*)(
      ucp_ep_h, const void*, size_t, ucp_tag_t, const ucp_request_param_t*);
  using TagRecvNbxFn = ucs_status_ptr_t (*)(
      ucp_worker_h, void*, size_t, ucp_tag_t, ucp_tag_t, const ucp_request_param_t*);
  using MemMapFn =
      ucs_status_t (*)(ucp_context_h, const ucp_mem_map_params_t*, ucp_mem_h*);
  using MemUnmapFn = ucs_status_t (*)(ucp_context_h, ucp_mem_h);
  using RkeyPackFn =
      ucs_status_t (*)(ucp_context_h, ucp_mem_h, void**, size_t*);
  using RkeyBufReleaseFn = void (*)(void*);
  using EpRkeyUnpackFn = ucs_status_t (*)(ucp_ep_h, const void*, ucp_rkey_h*);
  using RkeyDestroyFn = void (*)(ucp_rkey_h);
  using PutNbxFn = ucs_status_ptr_t (*)(
      ucp_ep_h, const void*, size_t, uint64_t, ucp_rkey_h, const ucp_request_param_t*);
  using EpFlushNbxFn = ucs_status_ptr_t (*)(ucp_ep_h, const ucp_request_param_t*);
  using ReqCheckStatusFn = ucs_status_t (*)(void*);
  using ReqFreeFn = void (*)(void*);

  void* handle{nullptr};
  GetVersionFn get_version{nullptr};
  ConfigReadFn config_read{nullptr};
  ConfigReleaseFn config_release{nullptr};
  InitVersionFn init_version{nullptr};
  CleanupFn cleanup{nullptr};
  WorkerCreateFn worker_create{nullptr};
  WorkerDestroyFn worker_destroy{nullptr};
  WorkerGetAddrFn worker_get_address{nullptr};
  WorkerReleaseAddrFn worker_release_address{nullptr};
  WorkerProgressFn worker_progress{nullptr};
  EpCreateFn ep_create{nullptr};
  EpCloseNbxFn ep_close_nbx{nullptr};
  TagSendNbxFn tag_send_nbx{nullptr};
  TagRecvNbxFn tag_recv_nbx{nullptr};
  MemMapFn mem_map{nullptr};
  MemUnmapFn mem_unmap{nullptr};
  RkeyPackFn rkey_pack{nullptr};
  RkeyBufReleaseFn rkey_buffer_release{nullptr};
  EpRkeyUnpackFn ep_rkey_unpack{nullptr};
  RkeyDestroyFn rkey_destroy{nullptr};
  PutNbxFn put_nbx{nullptr};
  EpFlushNbxFn ep_flush_nbx{nullptr};
  ReqCheckStatusFn request_check_status{nullptr};
  ReqFreeFn request_free{nullptr};

  static bool isPtr(ucs_status_ptr_t p) {
    return reinterpret_cast<uintptr_t>(p) > 0 &&
        reinterpret_cast<uintptr_t>(p) < static_cast<uintptr_t>(-4095LL);
  }
  static bool isErr(ucs_status_ptr_t p) {
    return reinterpret_cast<intptr_t>(p) < 0 &&
        reinterpret_cast<intptr_t>(p) >= -4095;
  }

  bool load() {
    handle = ::dlopen("libucp.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
      handle = ::dlopen("libucp.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!handle) return false;
#define LOAD_UCP(field, sym)                                                   \
  field = reinterpret_cast<decltype(field)>(::dlsym(handle, #sym));            \
  if (!field) {                                                                \
    unload();                                                                  \
    return false;                                                              \
  }
    LOAD_UCP(get_version, ucp_get_version);
    LOAD_UCP(config_read, ucp_config_read);
    LOAD_UCP(config_release, ucp_config_release);
    LOAD_UCP(init_version, ucp_init_version);
    LOAD_UCP(cleanup, ucp_cleanup);
    LOAD_UCP(worker_create, ucp_worker_create);
    LOAD_UCP(worker_destroy, ucp_worker_destroy);
    LOAD_UCP(worker_get_address, ucp_worker_get_address);
    LOAD_UCP(worker_release_address, ucp_worker_release_address);
    LOAD_UCP(worker_progress, ucp_worker_progress);
    LOAD_UCP(ep_create, ucp_ep_create);
    LOAD_UCP(ep_close_nbx, ucp_ep_close_nbx);
    LOAD_UCP(tag_send_nbx, ucp_tag_send_nbx);
    LOAD_UCP(tag_recv_nbx, ucp_tag_recv_nbx);
    LOAD_UCP(mem_map, ucp_mem_map);
    LOAD_UCP(mem_unmap, ucp_mem_unmap);
    LOAD_UCP(rkey_pack, ucp_rkey_pack);
    LOAD_UCP(rkey_buffer_release, ucp_rkey_buffer_release);
    LOAD_UCP(ep_rkey_unpack, ucp_ep_rkey_unpack);
    LOAD_UCP(rkey_destroy, ucp_rkey_destroy);
    LOAD_UCP(put_nbx, ucp_put_nbx);
    LOAD_UCP(ep_flush_nbx, ucp_ep_flush_nbx);
    LOAD_UCP(request_check_status, ucp_request_check_status);
    LOAD_UCP(request_free, ucp_request_free);
#undef LOAD_UCP
    return true;
  }

  void unload() {
    if (handle) {
      ::dlclose(handle);
      handle = nullptr;
    }
  }
  ~UcxDynApi() {
    unload();
  }
};
#endif

// ---------------------------------------------------------------------------
// Linux libibverbs.so.1 dynamic loader (RC QP + GPUDirect DMA-BUF + RDMA_WRITE)
// ---------------------------------------------------------------------------

#if TP_HAS_LINUX_IBVERBS_HEADER
struct LinuxIbvApi {
  using GetDevListFn = struct ibv_device** (*)(int*);
  using FreeDevListFn = void (*)(struct ibv_device**);
  using GetDevNameFn = const char* (*)(struct ibv_device*);
  using OpenDevFn = struct ibv_context* (*)(struct ibv_device*);
  using CloseDevFn = int (*)(struct ibv_context*);
  using AllocPdFn = struct ibv_pd* (*)(struct ibv_context*);
  using DeallocPdFn = int (*)(struct ibv_pd*);
  using CreateCqFn = struct ibv_cq* (*)(
      struct ibv_context*, int, void*, struct ibv_comp_channel*, int);
  using DestroyCqFn = int (*)(struct ibv_cq*);
  using CreateQpFn =
      struct ibv_qp* (*)(struct ibv_pd*, struct ibv_qp_init_attr*);
  using DestroyQpFn = int (*)(struct ibv_qp*);
  using ModifyQpFn = int (*)(struct ibv_qp*, struct ibv_qp_attr*, int);
  using QueryPortCompatFn =
      int (*)(struct ibv_context*, uint8_t, struct _compat_ibv_port_attr*);
  using QueryGidFn =
      int (*)(struct ibv_context*, uint8_t, int, union ibv_gid*);
  using RegMrFn = struct ibv_mr* (*)(struct ibv_pd*, void*, size_t, int);
  using RegDmaBufMrFn = struct ibv_mr* (*)(
      struct ibv_pd*, uint64_t, size_t, uint64_t, int, int);
  using DeregMrFn = int (*)(struct ibv_mr*);

  void* handle{nullptr};
  GetDevListFn get_device_list{nullptr};
  FreeDevListFn free_device_list{nullptr};
  GetDevNameFn get_device_name{nullptr};
  OpenDevFn open_device{nullptr};
  CloseDevFn close_device{nullptr};
  AllocPdFn alloc_pd{nullptr};
  DeallocPdFn dealloc_pd{nullptr};
  CreateCqFn create_cq{nullptr};
  DestroyCqFn destroy_cq{nullptr};
  CreateQpFn create_qp{nullptr};
  DestroyQpFn destroy_qp{nullptr};
  ModifyQpFn modify_qp{nullptr};
  QueryPortCompatFn query_port_compat{nullptr};
  QueryGidFn query_gid{nullptr};
  RegMrFn reg_mr{nullptr};
  RegDmaBufMrFn reg_dmabuf_mr{nullptr};
  DeregMrFn dereg_mr{nullptr};

  bool load() {
    handle = ::dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) handle = ::dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) return false;
#define LOAD_IBV(field, sym)                                                   \
  field = reinterpret_cast<decltype(field)>(::dlsym(handle, #sym));            \
  if (!field) {                                                                \
    unload();                                                                  \
    return false;                                                              \
  }
    LOAD_IBV(get_device_list, ibv_get_device_list);
    LOAD_IBV(free_device_list, ibv_free_device_list);
    LOAD_IBV(get_device_name, ibv_get_device_name);
    LOAD_IBV(open_device, ibv_open_device);
    LOAD_IBV(close_device, ibv_close_device);
    LOAD_IBV(alloc_pd, ibv_alloc_pd);
    LOAD_IBV(dealloc_pd, ibv_dealloc_pd);
    LOAD_IBV(create_cq, ibv_create_cq);
    LOAD_IBV(destroy_cq, ibv_destroy_cq);
    LOAD_IBV(create_qp, ibv_create_qp);
    LOAD_IBV(destroy_qp, ibv_destroy_qp);
    LOAD_IBV(modify_qp, ibv_modify_qp);
    LOAD_IBV(query_port_compat, ibv_query_port);
    LOAD_IBV(query_gid, ibv_query_gid);
    LOAD_IBV(reg_mr, ibv_reg_mr);
    LOAD_IBV(dereg_mr, ibv_dereg_mr);
#undef LOAD_IBV
    // Optional kernel >= 5.12 DMA-BUF GPUDirect RDMA registration verb.
    reg_dmabuf_mr = reinterpret_cast<RegDmaBufMrFn>(
        ::dlsym(handle, "ibv_reg_dmabuf_mr"));
    return true;
  }

  void unload() {
    if (handle) {
      ::dlclose(handle);
      handle = nullptr;
    }
  }

  int queryPort(
      struct ibv_context* ctx,
      uint8_t port_num,
      struct ibv_port_attr* attr) const {
    std::memset(attr, 0, sizeof(*attr));
    return query_port_compat(
        ctx, port_num, reinterpret_cast<struct _compat_ibv_port_attr*>(attr));
  }

  ~LinuxIbvApi() {
    unload();
  }
};

struct IbQpWireInfo {
  uint32_t qpn{0};
  uint32_t psn{0};
  uint16_t lid{0};
  uint8_t port_num{1};
  uint8_t gid_index{0};
  uint8_t mtu{IBV_MTU_4096};
  uint8_t pad[3]{};
  uint8_t gid[16]{};
};
#endif

} // namespace

struct HeteroRdmaTransport::Impl {
  std::shared_ptr<Store> store;
  int rank{0};
  int size{1};
  std::string group_name;
  std::chrono::milliseconds timeout{std::chrono::seconds(30)};

  std::string provider{"none"};
  std::string device_name;
  bool active{false};
  bool gpudirect_enabled{false};

  mutable std::mutex mu;
  uint64_t next_handle_id{1};
  std::unordered_map<uint64_t, LocalRegisteredBuffer> buffers;

  std::atomic<uint64_t> stat_onesided_puts{0};
  std::atomic<uint64_t> stat_bytes_onesided_put{0};
  std::atomic<uint64_t> stat_bytes_gpudirect{0};

#if defined(__linux__)
  // UCX state
  UcxDynApi ucx;
  UcxDynApi::ucp_context_h ucp_ctx{nullptr};
  UcxDynApi::ucp_worker_h ucp_worker{nullptr};
  std::vector<UcxDynApi::ucp_ep_h> ucp_eps;
#endif

#if TP_HAS_LINUX_IBVERBS_HEADER
  // IB/RoCEv2 RC QP state
  LinuxIbvApi ibv;
  struct ibv_context* ib_ctx{nullptr};
  struct ibv_pd* ib_pd{nullptr};
  struct ibv_cq* ib_cq{nullptr};
  uint8_t ib_port{1};
  uint8_t ib_gid_index{0};
  uint16_t ib_lid{0};
  enum ibv_mtu ib_mtu{IBV_MTU_4096};
  union ibv_gid ib_gid{};
  std::vector<struct ibv_qp*> peer_qps;
  // Pre-allocated small staging buffer for 2-sided send/recv control & chunks.
  static constexpr size_t kIbStagingBytes = 1024 * 1024;
  std::vector<uint8_t> ib_send_buf;
  std::vector<uint8_t> ib_recv_buf;
  struct ibv_mr* ib_send_mr{nullptr};
  struct ibv_mr* ib_recv_mr{nullptr};
#endif

  bool tryInitUcx() {
#if defined(__linux__)
    if (!ucx.load()) return false;
    unsigned major = 0, minor = 0;
    ucx.get_version(&major, &minor);
    UcxDynApi::ucp_config_t* cfg = nullptr;
    if (ucx.config_read(nullptr, nullptr, &cfg) != UcxDynApi::kUcsOk) {
      return false;
    }
    UcxDynApi::ucp_params_t params{};
    params.field_mask = UcxDynApi::kParamFeatures |
        UcxDynApi::kParamMtWorkersShared | UcxDynApi::kParamEstNumEps;
    params.features = UcxDynApi::kFeatureTag | UcxDynApi::kFeatureRma;
    params.mt_workers_shared = 1;
    params.estimated_num_eps = static_cast<size_t>(std::max(1, size));
    const auto st = ucx.init_version(major, minor, &params, cfg, &ucp_ctx);
    ucx.config_release(cfg);
    if (st != UcxDynApi::kUcsOk || !ucp_ctx) {
      return false;
    }

    UcxDynApi::ucp_worker_params_t wparams{};
    wparams.field_mask = UcxDynApi::kWorkerParamThreadMode;
    wparams.thread_mode = UcxDynApi::kUcsThreadModeMulti;
    if (ucx.worker_create(ucp_ctx, &wparams, &ucp_worker) !=
            UcxDynApi::kUcsOk ||
        !ucp_worker) {
      ucx.cleanup(ucp_ctx);
      ucp_ctx = nullptr;
      return false;
    }

    UcxDynApi::ucp_address_t* my_addr = nullptr;
    size_t my_addr_len = 0;
    if (ucx.worker_get_address(ucp_worker, &my_addr, &my_addr_len) !=
        UcxDynApi::kUcsOk) {
      shutdownUcx();
      return false;
    }
    const std::string key_pfx = "hetero_rdma/ucx/" + group_name + "/";
    storeSetStr(
        store, key_pfx + std::to_string(rank), hexEncode(my_addr, my_addr_len));
    ucx.worker_release_address(ucp_worker, my_addr);

    ucp_eps.assign(static_cast<size_t>(size), nullptr);
    for (int r = 0; r < size; ++r) {
      if (r == rank) continue;
      const std::string peer_hex =
          storeGetStr(store, key_pfx + std::to_string(r), timeout);
      auto peer_addr = hexDecode(peer_hex);
      if (peer_addr.empty()) {
        shutdownUcx();
        return false;
      }
      UcxDynApi::ucp_ep_params_t eparams{};
      eparams.field_mask = UcxDynApi::kEpParamRemoteAddress;
      eparams.address = peer_addr.data();
      if (ucx.ep_create(ucp_worker, &eparams, &ucp_eps[static_cast<size_t>(r)]) !=
          UcxDynApi::kUcsOk) {
        shutdownUcx();
        return false;
      }
    }

    provider = "ucx";
    device_name = "ucp_" + std::to_string(major) + "." + std::to_string(minor);
    active = true;
    gpudirect_enabled = true; // UCX handles CUDA/ROCm/IB GPUDirect natively.
    return true;
#else
    return false;
#endif
  }

  void shutdownUcx() {
#if defined(__linux__)
    for (auto& ep : ucp_eps) {
      if (ep && ucx.ep_close_nbx) {
        UcxDynApi::ucp_request_param_t p{};
        auto* req = ucx.ep_close_nbx(ep, &p);
        if (UcxDynApi::isPtr(req)) {
          while (ucx.request_check_status(req) == UcxDynApi::kUcsInProgress) {
            ucx.worker_progress(ucp_worker);
          }
          ucx.request_free(req);
        }
        ep = nullptr;
      }
    }
    ucp_eps.clear();
    if (ucp_worker) {
      ucx.worker_destroy(ucp_worker);
      ucp_worker = nullptr;
    }
    if (ucp_ctx) {
      ucx.cleanup(ucp_ctx);
      ucp_ctx = nullptr;
    }
#endif
  }

  bool tryInitIbVerbs() {
#if TP_HAS_LINUX_IBVERBS_HEADER
    if (!ibv.load()) return false;
    int ndevs = 0;
    struct ibv_device** devs = ibv.get_device_list(&ndevs);
    if (!devs || ndevs <= 0) {
      if (devs) ibv.free_device_list(devs);
      return false;
    }

    const char* env_hca = std::getenv("TP_HETERO_IB_HCA");
    struct ibv_device* chosen = nullptr;
    uint8_t chosen_port = 1;
    struct ibv_port_attr chosen_attr{};
    for (int i = 0; i < ndevs; ++i) {
      const char* dname = ibv.get_device_name(devs[i]);
      if (env_hca && env_hca[0] && dname && std::strcmp(env_hca, dname) != 0) {
        continue;
      }
      struct ibv_context* ctx = ibv.open_device(devs[i]);
      if (!ctx) continue;
      bool found_port = false;
      for (uint8_t p = 1; p <= 2; ++p) {
        struct ibv_port_attr pattr{};
        if (ibv.queryPort(ctx, p, &pattr) == 0 &&
            pattr.state == IBV_PORT_ACTIVE) {
          chosen = devs[i];
          chosen_port = p;
          chosen_attr = pattr;
          ib_ctx = ctx;
          device_name = dname ? dname : "ib0";
          found_port = true;
          break;
        }
      }
      if (found_port) break;
      ibv.close_device(ctx);
    }
    ibv.free_device_list(devs);
    if (!chosen || !ib_ctx) {
      return false;
    }

    ib_port = chosen_port;
    ib_lid = chosen_attr.lid;
    ib_mtu = chosen_attr.active_mtu ? chosen_attr.active_mtu : IBV_MTU_1024;
    // Scan GID table for valid IPv4-mapped RoCEv2 or non-zero IB GID.
    ib_gid_index = 0;
    std::memset(&ib_gid, 0, sizeof(ib_gid));
    const int gid_tbl = std::min<int>(chosen_attr.gid_tbl_len, 16);
    for (int g = 0; g < gid_tbl; ++g) {
      union ibv_gid cand{};
      if (ibv.query_gid(ib_ctx, ib_port, g, &cand) == 0) {
        const bool is_v4_mapped = (cand.raw[10] == 0xff && cand.raw[11] == 0xff);
        const bool non_zero =
            (cand.global.subnet_prefix != 0 || cand.global.interface_id != 0);
        if (is_v4_mapped) {
          ib_gid = cand;
          ib_gid_index = static_cast<uint8_t>(g);
          break;
        }
        if (non_zero && ib_gid.global.interface_id == 0 &&
            ib_gid.global.subnet_prefix == 0) {
          ib_gid = cand;
          ib_gid_index = static_cast<uint8_t>(g);
        }
      }
    }

    ib_pd = ibv.alloc_pd(ib_ctx);
    ib_cq = ib_pd ? ibv.create_cq(ib_ctx, 256, nullptr, nullptr, 0) : nullptr;
    if (!ib_pd || !ib_cq) {
      shutdownIb();
      return false;
    }

    ib_send_buf.resize(kIbStagingBytes);
    ib_recv_buf.resize(kIbStagingBytes);
    constexpr int kAccess = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
        IBV_ACCESS_REMOTE_READ;
    ib_send_mr = ibv.reg_mr(ib_pd, ib_send_buf.data(), kIbStagingBytes, kAccess);
    ib_recv_mr = ibv.reg_mr(ib_pd, ib_recv_buf.data(), kIbStagingBytes, kAccess);
    if (!ib_send_mr || !ib_recv_mr) {
      shutdownIb();
      return false;
    }

    // Create one RC QP per peer and transition RESET -> INIT -> RTR -> RTS.
    peer_qps.assign(static_cast<size_t>(size), nullptr);
    const std::string key_pfx = "hetero_rdma/ib/" + group_name + "/";
    std::vector<IbQpWireInfo> local_infos(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
      if (r == rank) continue;
      struct ibv_qp_init_attr qia{};
      qia.send_cq = ib_cq;
      qia.recv_cq = ib_cq;
      qia.qp_type = IBV_QPT_RC;
      qia.cap.max_send_wr = 64;
      qia.cap.max_recv_wr = 64;
      qia.cap.max_send_sge = 4;
      qia.cap.max_recv_sge = 4;
      struct ibv_qp* qp = ibv.create_qp(ib_pd, &qia);
      if (!qp) {
        shutdownIb();
        return false;
      }
      struct ibv_qp_attr init_attr{};
      init_attr.qp_state = IBV_QPS_INIT;
      init_attr.pkey_index = 0;
      init_attr.port_num = ib_port;
      init_attr.qp_access_flags = kAccess;
      if (ibv.modify_qp(
              qp,
              &init_attr,
              IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                  IBV_QP_ACCESS_FLAGS) != 0) {
        ibv.destroy_qp(qp);
        shutdownIb();
        return false;
      }
      peer_qps[static_cast<size_t>(r)] = qp;

      IbQpWireInfo info{};
      info.qpn = qp->qp_num;
      info.psn = static_cast<uint32_t>((rank * 997 + r * 31 + 17) & 0xFFFFFFu);
      info.lid = ib_lid;
      info.port_num = ib_port;
      info.gid_index = ib_gid_index;
      info.mtu = static_cast<uint8_t>(ib_mtu);
      std::memcpy(info.gid, ib_gid.raw, 16);
      local_infos[static_cast<size_t>(r)] = info;

      storeSetStr(
          store,
          key_pfx + std::to_string(rank) + "_to_" + std::to_string(r),
          hexEncode(&info, sizeof(info)));
    }

    for (int r = 0; r < size; ++r) {
      if (r == rank) continue;
      const std::string peer_hex = storeGetStr(
          store,
          key_pfx + std::to_string(r) + "_to_" + std::to_string(rank),
          timeout);
      auto bytes = hexDecode(peer_hex);
      if (bytes.size() != sizeof(IbQpWireInfo)) {
        shutdownIb();
        return false;
      }
      IbQpWireInfo peer{};
      std::memcpy(&peer, bytes.data(), sizeof(peer));
      struct ibv_qp* qp = peer_qps[static_cast<size_t>(r)];

      struct ibv_qp_attr rtr{};
      rtr.qp_state = IBV_QPS_RTR;
      rtr.path_mtu = static_cast<enum ibv_mtu>(
          std::min<uint8_t>(peer.mtu, static_cast<uint8_t>(ib_mtu)));
      rtr.dest_qp_num = peer.qpn;
      rtr.rq_psn = peer.psn;
      rtr.max_dest_rd_atomic = 4;
      rtr.min_rnr_timer = 12;
      rtr.ah_attr.dlid = peer.lid;
      rtr.ah_attr.sl = 0;
      rtr.ah_attr.src_path_bits = 0;
      rtr.ah_attr.port_num = ib_port;
      if (peer.lid == 0) {
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.grh.hop_limit = 64;
        rtr.ah_attr.grh.sgid_index = ib_gid_index;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, peer.gid, 16);
      }
      if (ibv.modify_qp(
              qp,
              &rtr,
              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                  IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                  IBV_QP_MIN_RNR_TIMER) != 0) {
        shutdownIb();
        return false;
      }

      struct ibv_qp_attr rts{};
      rts.qp_state = IBV_QPS_RTS;
      rts.timeout = 14;
      rts.retry_cnt = 7;
      rts.rnr_retry = 7;
      rts.sq_psn = local_infos[static_cast<size_t>(r)].psn;
      rts.max_rd_atomic = 4;
      if (ibv.modify_qp(
              qp,
              &rts,
              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                  IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) !=
          0) {
        shutdownIb();
        return false;
      }
    }

    provider = "ibverbs_rc";
    active = true;
    gpudirect_enabled = (ibv.reg_dmabuf_mr != nullptr);
    return true;
#else
    return false;
#endif
  }

  void shutdownIb() {
#if TP_HAS_LINUX_IBVERBS_HEADER
    for (auto& qp : peer_qps) {
      if (qp) {
        ibv.destroy_qp(qp);
        qp = nullptr;
      }
    }
    peer_qps.clear();
    if (ib_send_mr) {
      ibv.dereg_mr(ib_send_mr);
      ib_send_mr = nullptr;
    }
    if (ib_recv_mr) {
      ibv.dereg_mr(ib_recv_mr);
      ib_recv_mr = nullptr;
    }
    if (ib_cq) {
      ibv.destroy_cq(ib_cq);
      ib_cq = nullptr;
    }
    if (ib_pd) {
      ibv.dealloc_pd(ib_pd);
      ib_pd = nullptr;
    }
    if (ib_ctx) {
      ibv.close_device(ib_ctx);
      ib_ctx = nullptr;
    }
#endif
  }

#if TP_HAS_LINUX_IBVERBS_HEADER
  bool pollCompletion(uint64_t expected_wr_id, uint32_t* out_imm = nullptr) {
    struct ibv_wc wc{};
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      const int n = ib_ctx->ops.poll_cq(ib_cq, 1, &wc);
      if (n < 0) return false;
      if (n > 0) {
        if (wc.status != IBV_WC_SUCCESS) return false;
        if (wc.wr_id == expected_wr_id) {
          if (out_imm && (wc.wc_flags & IBV_WC_WITH_IMM)) {
            *out_imm = wc.imm_data;
          }
          return true;
        }
      }
      if (std::chrono::steady_clock::now() > deadline) {
        return false;
      }
      std::this_thread::yield();
    }
  }
#endif

  void deregisterAll() {
    std::lock_guard<std::mutex> lock(mu);
    for (auto& kv : buffers) {
      auto& b = kv.second;
      (void)b;
#if TP_HAS_LINUX_IBVERBS_HEADER
      if (b.ibv_mr && ib_pd) {
        ibv.dereg_mr(static_cast<struct ibv_mr*>(b.ibv_mr));
        b.ibv_mr = nullptr;
      }
#endif
#if defined(__linux__)
      if (b.ucp_memh && ucp_ctx) {
        ucx.mem_unmap(ucp_ctx, b.ucp_memh);
        b.ucp_memh = nullptr;
      }
      if (b.dmabuf_fd >= 0) {
        ::close(b.dmabuf_fd);
        b.dmabuf_fd = -1;
      }
#endif
    }
    buffers.clear();
  }

  void shutdownAll() {
    active = false;
    deregisterAll();
    shutdownUcx();
    shutdownIb();
    provider = "none";
  }
};

uint32_t HeteroRdmaTransport::probeLocalMask(
    const std::string& requested_provider) {
  std::string req = toLower(requested_provider);
  if (const char* env = std::getenv("TP_HETERO_RDMA_PROVIDER"); env && env[0]) {
    req = toLower(env);
  }
  if (req == "off" || req == "none" || req == "disabled") {
    return 0;
  }
  uint32_t local_mask = 0;
#if defined(__linux__)
  if (req == "auto" || req == "ucx") {
    UcxDynApi probe_ucx;
    if (probe_ucx.load()) {
      local_mask |= 1u << 0;
    }
  }
#endif
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (req == "auto" || req == "ib" || req == "ibverbs" || req == "rdma") {
    LinuxIbvApi probe_ib;
    if (probe_ib.load()) {
      int nd = 0;
      struct ibv_device** devs = probe_ib.get_device_list(&nd);
      bool active_port = false;
      for (int i = 0; devs && i < nd && !active_port; ++i) {
        if (struct ibv_context* ctx = probe_ib.open_device(devs[i])) {
          for (uint8_t p = 1; p <= 2; ++p) {
            struct ibv_port_attr pa{};
            if (probe_ib.queryPort(ctx, p, &pa) == 0 &&
                pa.state == IBV_PORT_ACTIVE) {
              active_port = true;
              break;
            }
          }
          probe_ib.close_device(ctx);
        }
      }
      if (devs) probe_ib.free_device_list(devs);
      if (active_port) {
        local_mask |= 1u << 1;
      }
    }
  }
#endif
  return local_mask;
}

HeteroRdmaTransport::HeteroRdmaTransport(
    std::shared_ptr<Store> store,
    int rank,
    int size,
    const std::string& group_name,
    const std::string& requested_provider,
    std::chrono::milliseconds timeout,
    int64_t prenegotiated_common_mask)
    : impl_(std::make_unique<Impl>()) {
  impl_->store = std::move(store);
  impl_->rank = rank;
  impl_->size = size;
  impl_->group_name = group_name;
  impl_->timeout = timeout;

  if (!impl_->store || size <= 1) {
    return;
  }

  std::string req = toLower(requested_provider);
  if (const char* env = std::getenv("TP_HETERO_RDMA_PROVIDER"); env && env[0]) {
    req = toLower(env);
  }
  if (req == "off" || req == "none" || req == "disabled") {
    return;
  }

  uint32_t common_mask = 0;
  if (prenegotiated_common_mask >= 0) {
    common_mask = static_cast<uint32_t>(prenegotiated_common_mask);
  } else {
    const uint32_t local_mask = probeLocalMask(req);
    const std::string cap_pfx = "hetero_rdma/cap/" + group_name + "/";
    storeSetStr(
        impl_->store, cap_pfx + std::to_string(rank), std::to_string(local_mask));
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(size));
    for (int r = 0; r < size; ++r) {
      if (r != rank) keys.push_back(cap_pfx + std::to_string(r));
    }
    if (!keys.empty()) {
      (void)impl_->store->wait(keys, timeout);
    }
    common_mask = local_mask;
    for (int r = 0; r < size; ++r) {
      if (r == rank) continue;
      const auto raw = impl_->store->get(cap_pfx + std::to_string(r));
      const std::string s(raw.begin(), raw.end());
      common_mask &= static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 10));
    }
  }

  // Prefer IB/RoCEv2 RC QP when active HCA exists (deterministic GPUDirect RDMA
  // control), or UCX when available across all ranks.
  if ((req == "ib" || req == "ibverbs" || req == "rdma") &&
      (common_mask & (1u << 1))) {
    impl_->tryInitIbVerbs();
  } else if (req == "ucx" && (common_mask & (1u << 0))) {
    impl_->tryInitUcx();
  } else if (req == "auto") {
    if (common_mask & (1u << 1)) {
      if (!impl_->tryInitIbVerbs() && (common_mask & (1u << 0))) {
        impl_->tryInitUcx();
      }
    } else if (common_mask & (1u << 0)) {
      impl_->tryInitUcx();
    }
  }
}

HeteroRdmaTransport::~HeteroRdmaTransport() {
  shutdown();
}

bool HeteroRdmaTransport::isActive() const noexcept {
  return impl_ && impl_->active;
}

std::string HeteroRdmaTransport::providerName() const {
  return impl_ ? impl_->provider : "none";
}

RdmaDataPlaneStats HeteroRdmaTransport::stats() const {
  RdmaDataPlaneStats st;
  if (!impl_) return st;
  st.provider = impl_->provider;
  st.device_name = impl_->device_name;
  st.active = impl_->active;
  st.gpudirect_rdma_enabled = impl_->gpudirect_enabled;
  st.onesided_puts = impl_->stat_onesided_puts.load(std::memory_order_relaxed);
  st.bytes_onesided_put =
      impl_->stat_bytes_onesided_put.load(std::memory_order_relaxed);
  st.bytes_gpudirect_rdma =
      impl_->stat_bytes_gpudirect.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(impl_->mu);
  st.registered_buffers = impl_->buffers.size();
  return st;
}

uint64_t HeteroRdmaTransport::registerBuffer(
    void* ptr,
    size_t nbytes,
    const Device& dev,
    RemoteBufferDescriptor* out_desc) {
  if (!ptr || nbytes == 0) {
    return 0;
  }
  LocalRegisteredBuffer buf;
  buf.ptr = ptr;
  buf.length = nbytes;
  buf.is_device_memory = !dev.is_cpu() && !dev.is_mps();
  buf.desc.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  buf.desc.length = static_cast<uint64_t>(nbytes);

#if TP_HAS_LINUX_IBVERBS_HEADER
  if (impl_->active && impl_->provider == "ibverbs_rc" && impl_->ib_pd) {
    constexpr int kAccess = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
        IBV_ACCESS_REMOTE_READ;
    struct ibv_mr* mr = nullptr;
    if (buf.is_device_memory) {
      // Path 1: Kernel DMA-BUF GPUDirect RDMA via HeteroDeviceAdapterV1.
      const auto* adapter = getHeteroDeviceAdapterForDevice(dev);
      if (adapter && adapter->export_dmabuf_fd && impl_->ibv.reg_dmabuf_mr) {
        int fd = -1;
        uint64_t off = 0;
        if (adapter->export_dmabuf_fd(ptr, nbytes, &fd, &off) == 0 && fd >= 0) {
          mr = impl_->ibv.reg_dmabuf_mr(
              impl_->ib_pd,
              off,
              nbytes,
              static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)),
              fd,
              kAccess);
          if (mr) {
            buf.dmabuf_fd = fd;
            buf.gpudirect_mr = true;
          } else {
            ::close(fd);
          }
        }
      }
      // Path 2: nvidia-peermem / vendor peer-mem direct ibv_reg_mr on device ptr.
      if (!mr) {
        mr = impl_->ibv.reg_mr(impl_->ib_pd, ptr, nbytes, kAccess);
        if (mr) {
          buf.gpudirect_mr = true;
        }
      }
    } else {
      mr = impl_->ibv.reg_mr(impl_->ib_pd, ptr, nbytes, kAccess);
    }
    if (mr) {
      buf.ibv_mr = mr;
      buf.desc.rkey = mr->rkey;
      if (buf.gpudirect_mr) {
        buf.desc.flags |= 1u << 0;
        impl_->gpudirect_enabled = true;
      }
    }
  }
#endif

#if defined(__linux__)
  if (impl_->active && impl_->provider == "ucx" && impl_->ucp_ctx) {
    UcxDynApi::ucp_mem_map_params_t mp{};
    mp.field_mask = UcxDynApi::kMemMapAddress | UcxDynApi::kMemMapLength;
    mp.address = ptr;
    mp.length = nbytes;
    UcxDynApi::ucp_mem_h memh = nullptr;
    if (impl_->ucx.mem_map(impl_->ucp_ctx, &mp, &memh) == UcxDynApi::kUcsOk &&
        memh) {
      buf.ucp_memh = memh;
      void* rkey_buf = nullptr;
      size_t rkey_sz = 0;
      if (impl_->ucx.rkey_pack(impl_->ucp_ctx, memh, &rkey_buf, &rkey_sz) ==
              UcxDynApi::kUcsOk &&
          rkey_buf && rkey_sz > 0) {
        buf.desc.ucx_rkey_bytes.assign(
            static_cast<const uint8_t*>(rkey_buf),
            static_cast<const uint8_t*>(rkey_buf) + rkey_sz);
        buf.desc.flags |= 1u << 1;
        impl_->ucx.rkey_buffer_release(rkey_buf);
      }
      if (buf.is_device_memory) {
        buf.gpudirect_mr = true;
        buf.desc.flags |= 1u << 0;
      }
    }
  }
#endif

  std::lock_guard<std::mutex> lock(impl_->mu);
  const uint64_t id = impl_->next_handle_id++;
  buf.handle_id = id;
  if (out_desc) {
    *out_desc = buf.desc;
  }
  impl_->buffers.emplace(id, std::move(buf));
  return id;
}

void HeteroRdmaTransport::deregisterBuffer(uint64_t handle_id) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto it = impl_->buffers.find(handle_id);
  if (it == impl_->buffers.end()) return;
  auto& b = it->second;
  (void)b;
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (b.ibv_mr && impl_->ib_pd) {
    impl_->ibv.dereg_mr(static_cast<struct ibv_mr*>(b.ibv_mr));
    b.ibv_mr = nullptr;
  }
#endif
#if defined(__linux__)
  if (b.ucp_memh && impl_->ucp_ctx) {
    impl_->ucx.mem_unmap(impl_->ucp_ctx, b.ucp_memh);
    b.ucp_memh = nullptr;
  }
  if (b.dmabuf_fd >= 0) {
    ::close(b.dmabuf_fd);
    b.dmabuf_fd = -1;
  }
#endif
  impl_->buffers.erase(it);
}

bool HeteroRdmaTransport::getRegisteredDescriptor(
    uint64_t handle_id,
    RemoteBufferDescriptor* out_desc) const {
  if (!out_desc) return false;
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto it = impl_->buffers.find(handle_id);
  if (it == impl_->buffers.end()) return false;
  *out_desc = it->second.desc;
  return true;
}

bool HeteroRdmaTransport::sendBytes(
    int dst_rank,
    uint64_t tag,
    const void* buf,
    size_t nbytes) {
  if (!impl_ || !impl_->active || dst_rank < 0 || dst_rank >= impl_->size) {
    return false;
  }
#if defined(__linux__)
  if (impl_->provider == "ucx") {
    auto ep = impl_->ucp_eps[static_cast<size_t>(dst_rank)];
    if (!ep) return false;
    UcxDynApi::ucp_request_param_t rp{};
    auto* req = impl_->ucx.tag_send_nbx(ep, buf, nbytes, tag, &rp);
    if (UcxDynApi::isErr(req)) return false;
    if (UcxDynApi::isPtr(req)) {
      while (impl_->ucx.request_check_status(req) == UcxDynApi::kUcsInProgress) {
        impl_->ucx.worker_progress(impl_->ucp_worker);
      }
      const bool ok =
          impl_->ucx.request_check_status(req) == UcxDynApi::kUcsOk;
      impl_->ucx.request_free(req);
      return ok;
    }
    return true;
  }
#endif
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (impl_->provider == "ibverbs_rc") {
    auto* qp = impl_->peer_qps[static_cast<size_t>(dst_rank)];
    if (!qp || !impl_->ib_send_mr) return false;
    const auto* src = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes || (nbytes == 0 && off == 0)) {
      const size_t chunk = std::min(nbytes - off, Impl::kIbStagingBytes);
      if (chunk > 0) {
        std::memcpy(impl_->ib_send_buf.data(), src + off, chunk);
      }
      struct ibv_sge sge{};
      sge.addr = reinterpret_cast<uintptr_t>(impl_->ib_send_buf.data());
      sge.length = static_cast<uint32_t>(chunk);
      sge.lkey = impl_->ib_send_mr->lkey;
      struct ibv_send_wr wr{};
      wr.wr_id = 0x100000ULL + (tag & 0xFFFFFu);
      wr.sg_list = &sge;
      wr.num_sge = chunk > 0 ? 1 : 0;
      wr.opcode = IBV_WR_SEND;
      wr.send_flags = IBV_SEND_SIGNALED;
      struct ibv_send_wr* bad = nullptr;
      if (impl_->ib_ctx->ops.post_send(qp, &wr, &bad) != 0) return false;
      if (!impl_->pollCompletion(wr.wr_id)) return false;
      off += chunk;
      if (nbytes == 0) break;
    }
    return true;
  }
#endif
  (void)tag;
  (void)buf;
  (void)nbytes;
  return false;
}

bool HeteroRdmaTransport::recvBytes(
    int src_rank,
    uint64_t tag,
    void* buf,
    size_t nbytes) {
  if (!impl_ || !impl_->active || src_rank < 0 || src_rank >= impl_->size) {
    return false;
  }
#if defined(__linux__)
  if (impl_->provider == "ucx") {
    UcxDynApi::ucp_request_param_t rp{};
    auto* req = impl_->ucx.tag_recv_nbx(
        impl_->ucp_worker, buf, nbytes, tag, ~uint64_t(0), &rp);
    if (UcxDynApi::isErr(req)) return false;
    if (UcxDynApi::isPtr(req)) {
      while (impl_->ucx.request_check_status(req) == UcxDynApi::kUcsInProgress) {
        impl_->ucx.worker_progress(impl_->ucp_worker);
      }
      const bool ok =
          impl_->ucx.request_check_status(req) == UcxDynApi::kUcsOk;
      impl_->ucx.request_free(req);
      return ok;
    }
    return true;
  }
#endif
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (impl_->provider == "ibverbs_rc") {
    auto* qp = impl_->peer_qps[static_cast<size_t>(src_rank)];
    if (!qp || !impl_->ib_recv_mr) return false;
    auto* dst = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < nbytes || (nbytes == 0 && off == 0)) {
      const size_t chunk = std::min(nbytes - off, Impl::kIbStagingBytes);
      struct ibv_sge sge{};
      sge.addr = reinterpret_cast<uintptr_t>(impl_->ib_recv_buf.data());
      sge.length = static_cast<uint32_t>(chunk);
      sge.lkey = impl_->ib_recv_mr->lkey;
      struct ibv_recv_wr rwr{};
      rwr.wr_id = 0x200000ULL + (tag & 0xFFFFFu);
      rwr.sg_list = &sge;
      rwr.num_sge = chunk > 0 ? 1 : 0;
      struct ibv_recv_wr* bad = nullptr;
      if (impl_->ib_ctx->ops.post_recv(qp, &rwr, &bad) != 0) return false;
      if (!impl_->pollCompletion(rwr.wr_id)) return false;
      if (chunk > 0) {
        std::memcpy(dst + off, impl_->ib_recv_buf.data(), chunk);
      }
      off += chunk;
      if (nbytes == 0) break;
    }
    return true;
  }
#endif
  (void)tag;
  (void)buf;
  (void)nbytes;
  return false;
}

bool HeteroRdmaTransport::putBatch(
    int dst_rank,
    const std::vector<PutSegment>& segments,
    uint32_t imm_tag) {
  if (!impl_ || !impl_->active || segments.empty() || dst_rank < 0 ||
      dst_rank >= impl_->size) {
    return false;
  }
#if defined(__linux__)
  if (impl_->provider == "ucx") {
    auto ep = impl_->ucp_eps[static_cast<size_t>(dst_rank)];
    if (!ep) return false;
    uint64_t total_bytes = 0;
    uint64_t gd_bytes = 0;
    for (const auto& seg : segments) {
      LocalRegisteredBuffer lbuf;
      {
        std::lock_guard<std::mutex> lock(impl_->mu);
        auto it = impl_->buffers.find(seg.local_handle);
        if (it == impl_->buffers.end()) return false;
        lbuf = it->second;
      }
      if (seg.remote_desc.ucx_rkey_bytes.empty()) return false;
      UcxDynApi::ucp_rkey_h rkey = nullptr;
      if (impl_->ucx.ep_rkey_unpack(
              ep, seg.remote_desc.ucx_rkey_bytes.data(), &rkey) !=
          UcxDynApi::kUcsOk) {
        return false;
      }
      UcxDynApi::ucp_request_param_t rp{};
      const void* src_addr =
          static_cast<const uint8_t*>(lbuf.ptr) + seg.local_offset;
      auto* req = impl_->ucx.put_nbx(
          ep,
          src_addr,
          seg.length,
          seg.remote_desc.addr + seg.remote_offset,
          rkey,
          &rp);
      if (UcxDynApi::isErr(req)) {
        impl_->ucx.rkey_destroy(rkey);
        return false;
      }
      if (UcxDynApi::isPtr(req)) {
        while (impl_->ucx.request_check_status(req) ==
               UcxDynApi::kUcsInProgress) {
          impl_->ucx.worker_progress(impl_->ucp_worker);
        }
        impl_->ucx.request_free(req);
      }
      impl_->ucx.rkey_destroy(rkey);
      total_bytes += seg.length;
      if (lbuf.gpudirect_mr) gd_bytes += seg.length;
    }
    UcxDynApi::ucp_request_param_t fp{};
    auto* freq = impl_->ucx.ep_flush_nbx(ep, &fp);
    if (UcxDynApi::isPtr(freq)) {
      while (impl_->ucx.request_check_status(freq) ==
             UcxDynApi::kUcsInProgress) {
        impl_->ucx.worker_progress(impl_->ucp_worker);
      }
      impl_->ucx.request_free(freq);
    }
    // Send 4-byte completion signal with imm_tag so remote knows PUT batch landed.
    if (!sendBytes(dst_rank, 0x80000000ULL | imm_tag, &imm_tag, sizeof(imm_tag))) {
      return false;
    }
    impl_->stat_onesided_puts.fetch_add(1, std::memory_order_relaxed);
    impl_->stat_bytes_onesided_put.fetch_add(
        total_bytes, std::memory_order_relaxed);
    impl_->stat_bytes_gpudirect.fetch_add(gd_bytes, std::memory_order_relaxed);
    return true;
  }
#endif
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (impl_->provider == "ibverbs_rc") {
    auto* qp = impl_->peer_qps[static_cast<size_t>(dst_rank)];
    if (!qp) return false;
    const size_t n = segments.size();
    std::vector<struct ibv_sge> sges(n);
    std::vector<struct ibv_send_wr> wrs(n);
    uint64_t total_bytes = 0;
    uint64_t gd_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
      LocalRegisteredBuffer lbuf;
      {
        std::lock_guard<std::mutex> lock(impl_->mu);
        auto it = impl_->buffers.find(segments[i].local_handle);
        if (it == impl_->buffers.end() || !it->second.ibv_mr) return false;
        lbuf = it->second;
      }
      auto* mr = static_cast<struct ibv_mr*>(lbuf.ibv_mr);
      sges[i].addr = reinterpret_cast<uintptr_t>(lbuf.ptr) +
          segments[i].local_offset;
      sges[i].length = static_cast<uint32_t>(segments[i].length);
      sges[i].lkey = mr->lkey;

      std::memset(&wrs[i], 0, sizeof(wrs[i]));
      wrs[i].wr_id = 0x300000ULL + i;
      wrs[i].next = (i + 1 < n) ? &wrs[i + 1] : nullptr;
      wrs[i].sg_list = &sges[i];
      wrs[i].num_sge = 1;
      wrs[i].wr.rdma.remote_addr =
          segments[i].remote_desc.addr + segments[i].remote_offset;
      wrs[i].wr.rdma.rkey = segments[i].remote_desc.rkey;
      if (i + 1 == n) {
        wrs[i].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wrs[i].imm_data = imm_tag;
        wrs[i].send_flags = IBV_SEND_SIGNALED;
      } else {
        wrs[i].opcode = IBV_WR_RDMA_WRITE;
        wrs[i].send_flags = 0;
      }
      total_bytes += segments[i].length;
      if (lbuf.gpudirect_mr) gd_bytes += segments[i].length;
    }
    struct ibv_send_wr* bad = nullptr;
    if (impl_->ib_ctx->ops.post_send(qp, &wrs[0], &bad) != 0) {
      return false;
    }
    if (!impl_->pollCompletion(wrs[n - 1].wr_id)) {
      return false;
    }
    impl_->stat_onesided_puts.fetch_add(1, std::memory_order_relaxed);
    impl_->stat_bytes_onesided_put.fetch_add(
        total_bytes, std::memory_order_relaxed);
    impl_->stat_bytes_gpudirect.fetch_add(gd_bytes, std::memory_order_relaxed);
    return true;
  }
#endif
  (void)imm_tag;
  return false;
}

bool HeteroRdmaTransport::waitPutImm(int src_rank, uint32_t expected_imm_tag) {
  if (!impl_ || !impl_->active || src_rank < 0 || src_rank >= impl_->size) {
    return false;
  }
#if defined(__linux__)
  if (impl_->provider == "ucx") {
    uint32_t got = 0;
    return recvBytes(src_rank, 0x80000000ULL | expected_imm_tag, &got, sizeof(got)) &&
        got == expected_imm_tag;
  }
#endif
#if TP_HAS_LINUX_IBVERBS_HEADER
  if (impl_->provider == "ibverbs_rc") {
    auto* qp = impl_->peer_qps[static_cast<size_t>(src_rank)];
    if (!qp) return false;
    struct ibv_recv_wr rwr{};
    rwr.wr_id = 0x400000ULL | expected_imm_tag;
    rwr.sg_list = nullptr;
    rwr.num_sge = 0;
    struct ibv_recv_wr* bad = nullptr;
    if (impl_->ib_ctx->ops.post_recv(qp, &rwr, &bad) != 0) return false;
    uint32_t imm = 0;
    if (!impl_->pollCompletion(rwr.wr_id, &imm)) return false;
    return imm == expected_imm_tag;
  }
#endif
  return false;
}

void HeteroRdmaTransport::shutdown() {
  if (impl_) {
    impl_->shutdownAll();
  }
}

} // namespace distributed
} // namespace tensorplay
