// Python bindings for the CPU process-group backends (gloo transport and
// MPI), exposed next to the NCCL communicator surface.

#include <pybind11/chrono.h>
#include <pybind11/gil.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "python_bindings.h"

#ifdef USE_P10D_GLOO
#include "gloo/ProcessGroupGloo.h"
#endif
#ifdef USE_P10D_MPI
#include "mpi/ProcessGroupMPI.h"
#endif
#ifdef TP_USE_TB
#include "tb/ProcessGroupTB.h"
#endif
#ifdef TP_USE_HETERO
#include "hetero/ProcessGroupHetero.h"
#endif
#include "Types.h"
#include "store/FileStore.h"
#include "store/HashStore.h"
#include "store/PrefixStore.h"
#include "store/TCPStore.h"

namespace py = pybind11;
using namespace tensorplay;
using tensorplay::distributed::FileStore;
#ifdef USE_P10D_GLOO
using tensorplay::distributed::GlooOptions;
using tensorplay::distributed::GlooWork;
using tensorplay::distributed::ProcessGroupGloo;
#endif
#ifdef USE_P10D_MPI
using tensorplay::distributed::ProcessGroupMPI;
#endif
#ifdef TP_USE_TB
using tensorplay::distributed::ProcessGroupTB;
using tensorplay::distributed::TBOptions;
using tensorplay::distributed::TBTransportStats;
using tensorplay::distributed::WorkTB;
#endif
#ifdef TP_USE_HETERO
using tensorplay::distributed::HeteroDeviceAdapterInfo;
using tensorplay::distributed::HeteroNativeStats;
using tensorplay::distributed::HeteroOptions;
using tensorplay::distributed::HeteroTopologyInfo;
using tensorplay::distributed::HeteroWireCodec;
using tensorplay::distributed::PeerHealthInfo;
using tensorplay::distributed::ProcessGroupHetero;
using tensorplay::distributed::RdmaUcxCapabilities;
using tensorplay::distributed::RemoteBufferDescriptor;
using tensorplay::distributed::WorkHetero;
#endif
using tensorplay::distributed::HashStore;
using tensorplay::distributed::PrefixStore;
using tensorplay::distributed::ReduceOp;
using tensorplay::distributed::Store;
using tensorplay::distributed::TCPStore;
using tensorplay::distributed::Tensor;
using tensorplay::distributed::AllToAllOptions;
using tensorplay::distributed::AllgatherOptions;
using tensorplay::distributed::AllreduceCoalescedOptions;
using tensorplay::distributed::AllreduceOptions;
using tensorplay::distributed::BarrierOptions;
using tensorplay::distributed::BroadcastOptions;
using tensorplay::distributed::GatherOptions;
using tensorplay::distributed::ReduceOptions;
using tensorplay::distributed::ReduceScatterOptions;
using tensorplay::distributed::ScatterOptions;

namespace {

std::chrono::milliseconds toTimeout(int64_t timeout_ms) {
  return timeout_ms < 0 ? std::chrono::milliseconds(-1)
                        : std::chrono::milliseconds(timeout_ms);
}

std::vector<uint8_t> toBytes(const py::bytes& value) {
  const char* data = nullptr;
  Py_ssize_t size = 0;
  if (PyBytes_AsStringAndSize(value.ptr(), const_cast<char**>(&data), &size) != 0) {
    TP_THROW(RuntimeError, "store: expected a bytes value");
  }
  return std::vector<uint8_t>(data, data + size);
}

py::bytes fromBytes(const std::vector<uint8_t>& value) {
  return py::bytes(reinterpret_cast<const char*>(value.data()),
                   static_cast<Py_ssize_t>(value.size()));
}

// Python-facing `get` blocks for the key the way the pure-Python store did:
// poll until present or the timeout expires, then either return the value
// or surface the failure. The polling loop runs without the GIL so other
// Python threads (e.g. the one publishing the key) can make progress.
std::vector<uint8_t> waitOrThrow(
    Store& store,
    const std::string& key,
    int64_t timeout_ms) {
  const auto timeout = toTimeout(timeout_ms);
  if (timeout < std::chrono::milliseconds(0)) {
    py::gil_scoped_release release;
    return store.get(key);
  }
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  {
    py::gil_scoped_release release;
    for (;;) {
      if (store.check({key})) {
        return store.get(key);
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  TP_THROW(RuntimeError, "store: timed out waiting for key ", key);
}

// Sleep granularity for the polling loops exposed through Python, where a
// timed-out wait reports failure instead of throwing.
constexpr auto kStorePollInterval = std::chrono::milliseconds(10);

#ifdef USE_P10D_GLOO
void bindWork(py::module_& dist) {
  py::class_<GlooWork, std::shared_ptr<GlooWork>>(dist, "GlooWork")
      .def("wait",
           [](GlooWork& work, int64_t timeout_ms) {
             py::gil_scoped_release release;
             return work.wait(timeout_ms);
           },
           py::arg("timeout_ms") = -1)
      .def("abort", [](GlooWork& work) {
        py::gil_scoped_release release;
        work.abort();
      })
      .def("is_completed", &GlooWork::is_completed)
      .def("source_rank", &GlooWork::source_rank)
      .def("op_name", [](const GlooWork& work) { return work.op_name(); })
      .def("result", [](GlooWork& work) { return work.result(); });
}
#endif

// Binds the key/value stores. Values cross the boundary as `bytes`; the
// Python layer keeps its seconds-based timeout convention, so the store
// methods take milliseconds and the Python shims convert. Operations are
// declared once on the `Store` base; subclasses add constructors and any
// store-specific surface.
void bindStores(py::module_& dist) {
  py::class_<Store, std::shared_ptr<Store>>(dist, "Store")
      .def("set",
           [](Store& store, const std::string& key, const py::bytes& v) {
             auto data = toBytes(v);
             py::gil_scoped_release release;
             store.set(key, data);
           },
           py::arg("key"), py::arg("value"))
      .def("get",
           [](Store& store,
              const std::string& key,
              int64_t timeout_ms) -> py::bytes {
             return fromBytes(waitOrThrow(store, key, timeout_ms));
           },
           py::arg("key"), py::arg("timeout_ms") = -1)
      .def("add",
           [](Store& store, const std::string& key, int64_t amount) {
             py::gil_scoped_release release;
             return store.add(key, amount);
           })
      .def("compare_and_swap",
           [](Store& store,
              const std::string& key,
              const py::bytes& expected,
              const py::bytes& value) {
             auto expected_bytes = toBytes(expected);
             auto value_bytes = toBytes(value);
             std::vector<uint8_t> current;
             {
               py::gil_scoped_release release;
               current = store.compareSet(key, expected_bytes, value_bytes);
             }
             return py::make_tuple(
                 current == expected_bytes, fromBytes(current));
           })
      .def("compare_set",
           [](Store& store,
              const std::string& key,
              const py::bytes& expected,
              const py::bytes& value) {
             auto expected_bytes = toBytes(expected);
             auto value_bytes = toBytes(value);
             std::vector<uint8_t> current;
             {
               py::gil_scoped_release release;
               current = store.compareSet(key, expected_bytes, value_bytes);
             }
             return current == expected_bytes ? value : fromBytes(current);
           })
      .def("has", [](Store& store, const std::string& key) {
        py::gil_scoped_release release;
        return store.check({key});
      })
      .def("delete_key", [](Store& store, const std::string& key) {
        py::gil_scoped_release release;
        return store.deleteKey(key);
      })
      .def("wait",
           [](Store& store,
              const std::vector<std::string>& keys,
              int64_t timeout_ms) {
             bool done = false;
             {
               py::gil_scoped_release release;
               done = timeout_ms < 0
                   ? store.wait(keys)
                   : store.wait(keys, std::chrono::milliseconds(timeout_ms));
             }
             return done;
           },
           py::arg("keys"), py::arg("timeout_ms") = -1)
      .def("num_keys", &Store::getNumKeys,
           py::call_guard<py::gil_scoped_release>());

  py::class_<FileStore, std::shared_ptr<FileStore>, Store>(
      dist, "FileStore")
      .def(
          py::init([](const std::string& path) {
            return std::make_shared<FileStore>(path);
          }),
          py::arg("file_name"));

  py::class_<HashStore, std::shared_ptr<HashStore>, Store>(dist, "HashStore")
      .def(py::init<>());

  py::class_<TCPStore, std::shared_ptr<TCPStore>, Store>(dist, "TCPStore")
      .def(
          py::init([](const std::string& host,
                      int port,
                      bool is_master,
                      int64_t timeout_ms) {
            py::gil_scoped_release release;
            return std::make_shared<TCPStore>(
                host,
                static_cast<uint16_t>(port),
                is_master,
                timeout_ms < 0 ? Store::kDefaultTimeout
                               : std::chrono::milliseconds(timeout_ms));
          }),
          py::arg("host_name"),
          py::arg("port") = 0,
          py::arg("is_master") = false,
          py::arg("timeout_ms") = -1)
      .def("host", &TCPStore::host)
      .def("port", &TCPStore::port)
      .def("stop", &TCPStore::stop);

  py::class_<PrefixStore, std::shared_ptr<PrefixStore>, Store>(
      dist, "PrefixStore")
      .def(
          py::init([](const std::string& prefix, std::shared_ptr<Store> s) {
            return std::make_shared<PrefixStore>(prefix, std::move(s));
          }),
          py::arg("prefix"), py::arg("store"));
}

void bindOptions(py::module_& dist) {
  auto reduce_op = py::class_<ReduceOp>(dist, "ReduceOp")
      .def(py::init<>())
      .def(py::init<ReduceOp::RedOpType>())
      .def(py::init<int>())
      .def_readwrite("op", &ReduceOp::op_)
      .def(
          "__eq__",
          [](const ReduceOp& self, ReduceOp::RedOpType other) {
            return self == other;
          })
      .def(
          "__eq__",
          [](const ReduceOp& self, const ReduceOp& other) {
            return self == other;
          })
      .def(
          "__eq__",
          [](const ReduceOp&, py::object) { return false; })
      .def(
          "__hash__",
          [](const ReduceOp& self) {
            return static_cast<std::size_t>(self.op_);
          })
      .def(
          "__copy__",
          [](const ReduceOp& self) { return ReduceOp(self); })
      .def(
          "__deepcopy__",
          [](const ReduceOp& self, const py::dict&) { return ReduceOp(self); })
      .def(py::pickle(
          [](const ReduceOp& self) -> py::tuple {
            if (self.op_ != ReduceOp::PREMUL_SUM) {
              return py::make_tuple(self.op_, py::none());
            }
            if (!self.supplement_) {
              TP_THROW(RuntimeError, "Invalid PREMUL_SUM reduction operation");
            }
            const auto* supplement =
                dynamic_cast<const tensorplay::distributed::PreMulSumSupplement*>(
                    self.supplement_.get());
            if (supplement == nullptr) {
              TP_THROW(RuntimeError, "Invalid PREMUL_SUM reduction operation");
            }
            if (supplement->tensor_factor.has_value()) {
              return py::make_tuple(self.op_, *supplement->tensor_factor);
            }
            return py::make_tuple(self.op_, supplement->double_factor);
          },
          [](const py::tuple& state) {
            if (state.size() != 2) {
              TP_THROW(ValueError, "Invalid reduction operation state");
            }
            const auto op = state[0].cast<ReduceOp::RedOpType>();
            if (op != ReduceOp::PREMUL_SUM) {
              return ReduceOp(op);
            }
            const py::handle factor = state[1];
            if (py::isinstance<py::float_>(factor) ||
                py::isinstance<py::int_>(factor)) {
              return tensorplay::distributed::makePreMulSum(
                  factor.cast<double>());
            }
            return tensorplay::distributed::makePreMulSum(factor.cast<Tensor>());
          }))
      .def_property_readonly(
          "factor",
          [](const ReduceOp& self) -> py::object {
            if (self.op_ != ReduceOp::PREMUL_SUM || !self.supplement_) {
              TP_THROW(
                  ValueError,
                  "Only PREMUL_SUM reduction operations have a factor");
            }
            const auto* supplement =
                dynamic_cast<const tensorplay::distributed::PreMulSumSupplement*>(
                    self.supplement_.get());
            if (supplement == nullptr) {
              TP_THROW(RuntimeError, "Invalid PREMUL_SUM reduction operation");
            }
            if (supplement->tensor_factor.has_value()) {
              return py::cast(*supplement->tensor_factor);
            }
            return py::cast(supplement->double_factor);
          });

  py::enum_<ReduceOp::RedOpType>(reduce_op, "RedOpType")
      .value("SUM", ReduceOp::SUM)
      .value("AVG", ReduceOp::AVG)
      .value("PRODUCT", ReduceOp::PRODUCT)
      .value("PROD", ReduceOp::PRODUCT)
      .value("MIN", ReduceOp::MIN)
      .value("MAX", ReduceOp::MAX)
      .value("BAND", ReduceOp::BAND)
      .value("BOR", ReduceOp::BOR)
      .value("BXOR", ReduceOp::BXOR)
      .value("PREMUL_SUM", ReduceOp::PREMUL_SUM)
      .value("UNUSED", ReduceOp::UNUSED)
      .export_values()
      .def(
          "__call__",
          [](ReduceOp::RedOpType op, const py::object& factor) {
            if (op != ReduceOp::PREMUL_SUM) {
              TP_THROW(
                  ValueError,
                  "Only PREMUL_SUM supports a scaling factor");
            }
            if (py::isinstance<py::float_>(factor) ||
                py::isinstance<py::int_>(factor)) {
              return tensorplay::distributed::makePreMulSum(
                  factor.cast<double>());
            }
            return tensorplay::distributed::makePreMulSum(factor.cast<Tensor>());
          },
          py::arg("factor"));

  reduce_op
      .def("__int__", [](const ReduceOp& op) { return static_cast<int>(op); })
      .def("__index__", [](const ReduceOp& op) { return static_cast<int>(op); })
      .def("__repr__", [](const ReduceOp& op) {
        return std::string("ReduceOp(") + std::to_string(static_cast<int>(op)) +
            ")";
      });
  py::implicitly_convertible<ReduceOp::RedOpType, ReduceOp>();
  py::implicitly_convertible<int, ReduceOp>();

  dist.def(
      "_make_p10d_premul_sum",
      &tensorplay::distributed::makePreMulSum<double>,
      py::arg("factor").noconvert(),
      py::return_value_policy::copy);
  dist.def(
      "_make_p10d_premul_sum",
      &tensorplay::distributed::makePreMulSum<Tensor>,
      py::arg("factor").noconvert(),
      py::return_value_policy::copy);

  py::class_<BroadcastOptions>(dist, "BroadcastOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &BroadcastOptions::rootRank)
      .def_readwrite("rootTensor", &BroadcastOptions::rootTensor)
      .def_readwrite("timeout", &BroadcastOptions::timeout)
      .def_readwrite("asyncOp", &BroadcastOptions::asyncOp);

  py::class_<AllreduceOptions>(dist, "AllreduceOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &AllreduceOptions::reduceOp)
      .def_readwrite("timeout", &AllreduceOptions::timeout)
      .def_readwrite("asyncOp", &AllreduceOptions::asyncOp)
      .def_readwrite("sparseIndices", &AllreduceOptions::sparseIndices);

  py::class_<AllreduceCoalescedOptions, AllreduceOptions>(
      dist, "AllreduceCoalescedOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &AllreduceCoalescedOptions::reduceOp)
      .def_readwrite("timeout", &AllreduceCoalescedOptions::timeout)
      .def_readwrite("asyncOp", &AllreduceCoalescedOptions::asyncOp);

  py::class_<ReduceOptions>(dist, "ReduceOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &ReduceOptions::reduceOp)
      .def_readwrite("rootRank", &ReduceOptions::rootRank)
      .def_readwrite("rootTensor", &ReduceOptions::rootTensor)
      .def_readwrite("timeout", &ReduceOptions::timeout)
      .def_readwrite("asyncOp", &ReduceOptions::asyncOp);

  py::class_<AllgatherOptions>(dist, "AllgatherOptions")
      .def(py::init<>())
      .def_readwrite("timeout", &AllgatherOptions::timeout)
      .def_readwrite("asyncOp", &AllgatherOptions::asyncOp);

  py::class_<GatherOptions>(dist, "GatherOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &GatherOptions::rootRank)
      .def_readwrite("timeout", &GatherOptions::timeout)
      .def_readwrite("asyncOp", &GatherOptions::asyncOp);

  py::class_<ScatterOptions>(dist, "ScatterOptions")
      .def(py::init<>())
      .def_readwrite("rootRank", &ScatterOptions::rootRank)
      .def_readwrite("timeout", &ScatterOptions::timeout)
      .def_readwrite("asyncOp", &ScatterOptions::asyncOp);

  py::class_<ReduceScatterOptions>(dist, "ReduceScatterOptions")
      .def(py::init<>())
      .def_readwrite("reduceOp", &ReduceScatterOptions::reduceOp)
      .def_readwrite("timeout", &ReduceScatterOptions::timeout)
      .def_readwrite("asyncOp", &ReduceScatterOptions::asyncOp);

  py::class_<AllToAllOptions>(dist, "AllToAllOptions")
      .def(py::init<>())
      .def_readwrite("timeout", &AllToAllOptions::timeout)
      .def_readwrite("asyncOp", &AllToAllOptions::asyncOp);

  py::class_<BarrierOptions>(dist, "BarrierOptions")
      .def(py::init<>())
      .def_readwrite("device_ids", &BarrierOptions::device_ids)
      .def_readwrite("timeout", &BarrierOptions::timeout)
      .def_readwrite("device", &BarrierOptions::device)
      .def_readwrite("asyncOp", &BarrierOptions::asyncOp);
}

#ifdef USE_P10D_GLOO
void bindGloo(py::module_& dist) {
  py::class_<GlooOptions>(
      dist, "GlooOptions")
      .def(py::init<>())
      .def_property(
          "timeout_ms",
          [](const GlooOptions& options) {
            return options.timeout.count();
          },
          [](GlooOptions& options, int64_t timeout_ms) {
            options.timeout = std::chrono::milliseconds(timeout_ms);
          })
      .def_readwrite("threads", &GlooOptions::threads)
      .def_readwrite("group_name", &GlooOptions::group_name)
      .def_readwrite(
          "global_ranks_in_group", &GlooOptions::global_ranks_in_group)
      .def(
          "add_device",
          [](GlooOptions& options,
             std::shared_ptr<::gloo::transport::Device> device) {
            options.devices.push_back(std::move(device));
          });

  py::class_<
      ::gloo::transport::Device,
      std::shared_ptr<::gloo::transport::Device>>(dist, "GlooDevice");

  auto process_group =
      py::class_<ProcessGroupGloo, std::shared_ptr<ProcessGroupGloo>>(
      dist, "ProcessGroupGloo")
      .def_static(
          "create_device",
          [](const std::string& hostname, const std::string& interface) {
            if (!hostname.empty()) {
              return ProcessGroupGloo::createDeviceForHostname(hostname);
            }
            if (!interface.empty()) {
              return ProcessGroupGloo::createDeviceForInterface(interface);
            }
            TP_THROW(
                ValueError, "Specify either `hostname` or `interface`.");
          },
          py::arg("hostname") = "", py::arg("interface") = "")
      .def_static(
          "create_default_device",
          [](bool lazy_init) {
            return ProcessGroupGloo::createDefaultDevice(lazy_init);
          },
          py::arg("lazy_init") = false)
      .def(
          py::init([](std::shared_ptr<Store> store,
                      int rank,
                      int size,
                      GlooOptions options) {
            return std::make_shared<ProcessGroupGloo>(
                std::move(store), rank, size, std::move(options));
          }),
          py::arg("store"),
          py::arg("rank"),
          py::arg("size"),
          py::arg("options"))
      .def("rank", &ProcessGroupGloo::getRank)
      .def("size", &ProcessGroupGloo::getSize)
      .def("group_name", [](const ProcessGroupGloo& pg) {
        return pg.groupName();
      })
      .def(
          "set_timeout",
          [](ProcessGroupGloo& pg, int64_t timeout_ms) {
            pg.setTimeout(std::chrono::milliseconds(timeout_ms));
          })
      .def(
          "sequence_number",
          [](ProcessGroupGloo& pg) { return pg.getSequenceNumberForGroup(); })
      .def(
          "broadcast",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             int root_rank,
             int root_tensor,
             int64_t timeout_ms) {
            return pg.broadcast(
                tensors, root_rank, root_tensor, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("root_rank"),
          py::arg("root_tensor") = 0,
          py::arg("timeout_ms") = -1)
      .def(
          "allreduce",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.allreduce(tensors, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "allreduce_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.allreduce_coalesced(tensors, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             int root_rank,
             ReduceOp op,
             int root_tensor,
             int64_t timeout_ms) {
            return pg.reduce(
                tensors, root_rank, root_tensor, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("root_rank"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("root_tensor") = 0,
          py::arg("timeout_ms") = -1)
      .def(
          "allgather",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.allgather(outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             int64_t timeout_ms) {
            return pg.all_gather_into_tensor(output, input, toTimeout(timeout_ms));
          },
          py::arg("output"), py::arg("input"), py::arg("timeout_ms") = -1)
      .def(
          "all_gather_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             int64_t timeout_ms) {
            return pg.all_gather_single(output, input, toTimeout(timeout_ms));
          },
          py::arg("output"), py::arg("input"), py::arg("timeout_ms") = -1)
      .def(
          "allgather_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.allgather_coalesced(
                outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.all_gather_single_coalesced(
                outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("outputs"), py::arg("inputs"), py::arg("timeout_ms") = -1)
      .def(
          "gather",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int root_rank,
             int64_t timeout_ms) {
            return pg.gather(outputs, inputs, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "gather_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             int root_rank,
             int64_t timeout_ms) {
            return pg.gather_single(
                output, input, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "scatter",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             int root_rank,
             int64_t timeout_ms) {
            return pg.scatter(outputs, inputs, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter(outputs, inputs, op, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_tensor(output, input, op, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_single(
                output, input, op, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_single_coalesced(
                outputs, inputs, op, toTimeout(timeout_ms));
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "all_to_all_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             int64_t timeout_ms) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("timeout_ms") = -1)
      .def(
          "alltoall",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.alltoall(outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "send",
          [](ProcessGroupGloo& pg, std::vector<Tensor>& tensors, int dst, int tag) {
            return pg.send(tensors, dst, tag);
          },
          py::arg("tensors"), py::arg("dst"), py::arg("tag"))
      .def(
          "send_sync",
          [](ProcessGroupGloo& pg, const Tensor& tensor, int dst, int tag) {
            py::gil_scoped_release release;
            pg.sendSync(tensor, dst, tag);
          },
          py::arg("tensor"), py::arg("dst"), py::arg("tag"))
      .def(
          "recv",
          [](ProcessGroupGloo& pg, std::vector<Tensor>& tensors, int src, int tag) {
            return pg.recv(tensors, src, tag);
          },
          py::arg("tensors"), py::arg("src"), py::arg("tag"))
      .def(
          "recv_sync",
          [](ProcessGroupGloo& pg, Tensor& tensor, int src, int tag) {
            py::gil_scoped_release release;
            return pg.recvSync(tensor, src, tag);
          },
          py::arg("tensor"), py::arg("src"), py::arg("tag"))
      .def(
          "recv_anysource",
          [](ProcessGroupGloo& pg, std::vector<Tensor>& tensors, int tag) {
            return pg.recvAnysource(tensors, tag);
          },
          py::arg("tensors"), py::arg("tag"))
      .def(
          "recv_anysource_sync",
          [](ProcessGroupGloo& pg, Tensor& tensor, int tag) {
            py::gil_scoped_release release;
            return pg.recvAnysourceSync(tensor, tag);
          },
          py::arg("tensor"), py::arg("tag"))
      .def(
          "barrier",
          [](ProcessGroupGloo& pg, int64_t timeout_ms) {
            return pg.barrier(toTimeout(timeout_ms));
          },
          py::arg("timeout_ms") = -1)
      .def(
          "barrier_sync",
          [](ProcessGroupGloo& pg, int64_t timeout_ms) {
            py::gil_scoped_release release;
            pg.barrierSync(toTimeout(timeout_ms));
          },
          py::arg("timeout_ms") = -1)
      .def(
          "monitored_barrier",
          [](ProcessGroupGloo& pg, int64_t timeout_ms, bool wait_all_ranks) {
            py::gil_scoped_release release;
            pg.monitoredBarrier(toTimeout(timeout_ms), wait_all_ranks);
          },
          py::arg("timeout_ms") = -1,
          py::arg("wait_all_ranks") = false);

  process_group
      .def(
          "broadcast",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             const BroadcastOptions& options) {
            return pg.broadcast(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = BroadcastOptions{})
      .def(
          "allreduce",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_sparse",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce_sparse(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             const AllreduceCoalescedOptions& options) {
            return pg.allreduce_coalesced(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceCoalescedOptions{})
      .def(
          "reduce",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& tensors,
             const ReduceOptions& options) {
            return pg.reduce(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = ReduceOptions{})
      .def(
          "allgather",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "allgather_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather_coalesced(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.all_gather_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_into_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "gather",
          [](ProcessGroupGloo& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const GatherOptions& options) {
            return pg.gather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = GatherOptions{})
      .def(
          "gather_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             const GatherOptions& options) {
            return pg.gather_single(
                output, input, options.rootRank, options.timeout);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = GatherOptions{})
      .def(
          "scatter",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ScatterOptions& options) {
            return pg.scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ScatterOptions{})
      .def(
          "reduce_scatter",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "all_to_all_single",
          [](ProcessGroupGloo& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             const AllToAllOptions& options) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("options") = AllToAllOptions{})
      .def(
          "alltoall",
          [](ProcessGroupGloo& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllToAllOptions& options) {
            return pg.alltoall(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllToAllOptions{})
      .def(
          "barrier",
          [](ProcessGroupGloo& pg, const BarrierOptions& options) {
            return pg.barrier(options);
          },
          py::arg("options") = BarrierOptions{});
}
#endif // USE_P10D_GLOO

#ifdef TP_USE_TB
void bindTB(py::module_& dist) {
  py::class_<WorkTB, std::shared_ptr<WorkTB>>(dist, "WorkTB")
      .def(
          "wait",
          [](WorkTB& work, int64_t timeout_ms) {
            py::gil_scoped_release release;
            return work.wait(timeout_ms);
          },
          py::arg("timeout_ms") = -1)
      .def(
          "abort",
          [](WorkTB& work) {
            py::gil_scoped_release release;
            work.abort();
          })
      .def("is_completed", &WorkTB::is_completed)
      .def("source_rank", &WorkTB::source_rank)
      .def("op_name", [](const WorkTB& work) { return work.op_name(); })
      .def("result", [](WorkTB& work) { return work.result(); });

  py::class_<TBOptions>(dist, "TBOptions")
      .def(py::init<>())
      .def_property(
          "timeout_ms",
          [](const TBOptions& options) { return options.timeout.count(); },
          [](TBOptions& options, int64_t timeout_ms) {
            options.timeout = std::chrono::milliseconds(timeout_ms);
          })
      .def_readwrite("group_name", &TBOptions::group_name)
      .def_readwrite("transport", &TBOptions::transport)
      .def_readwrite("interface_addr", &TBOptions::interface_addr)
      .def_readwrite("num_stripes", &TBOptions::num_stripes);

  py::class_<TBTransportStats>(dist, "TBTransportStats")
      .def_readonly("active_transport", &TBTransportStats::active_transport)
      .def_readonly("all_reduces", &TBTransportStats::all_reduces)
      .def_readonly("p2p_sends", &TBTransportStats::p2p_sends)
      .def_readonly("p2p_recvs", &TBTransportStats::p2p_recvs)
      .def_readonly("bytes_sent", &TBTransportStats::bytes_sent)
      .def_readonly("bytes_received", &TBTransportStats::bytes_received)
      .def_readonly("rdma_direct_ops", &TBTransportStats::rdma_direct_ops)
      .def_readonly("striped_ops", &TBTransportStats::striped_ops);

  auto pg_tb =
      py::class_<ProcessGroupTB, std::shared_ptr<ProcessGroupTB>>(
          dist, "ProcessGroupTB")
          .def(
              py::init([](std::shared_ptr<Store> store,
                          int rank,
                          int size,
                          TBOptions options) {
                py::gil_scoped_release release;
                return std::make_shared<ProcessGroupTB>(
                    std::move(store), rank, size, std::move(options));
              }),
              py::arg("store"),
              py::arg("rank"),
              py::arg("size"),
              py::arg("options") = TBOptions{})
          .def_static(
              "is_rdma_available", &ProcessGroupTB::isRdmaRuntimeAvailable)
          .def_static(
              "probe_rdma_devices", &ProcessGroupTB::probeRdmaDeviceNames)
          .def_static(
              "page_aligned_size",
              &ProcessGroupTB::pageAlignedSize,
              py::arg("nbytes"))
          .def_static(
              "select_stripe_count",
              &ProcessGroupTB::selectStripeCount,
              py::arg("nbytes"),
              py::arg("available_links"))
          .def("rank", &ProcessGroupTB::getRank)
          .def("size", &ProcessGroupTB::getSize)
          .def("group_name", [](const ProcessGroupTB& pg) { return pg.groupName(); })
          .def(
              "set_timeout",
              [](ProcessGroupTB& pg, int64_t timeout_ms) {
                pg.setTimeout(std::chrono::milliseconds(timeout_ms));
              },
              py::arg("timeout_ms"))
          .def("sequence_number", &ProcessGroupTB::getSequenceNumberForGroup)
          .def("active_transport", &ProcessGroupTB::activeTransport)
          .def("rdma_available", &ProcessGroupTB::rdmaAvailable)
          .def("rdma_device_names", &ProcessGroupTB::rdmaDeviceNames)
          .def("stats", &ProcessGroupTB::getStats)
          .def(
              "destroy",
              [](ProcessGroupTB& pg) {
                py::gil_scoped_release release;
                pg.destroy();
              })
          .def(
              "broadcast",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 int root_rank,
                 int root_tensor,
                 int64_t timeout_ms) {
                return pg.broadcast(
                    tensors, root_rank, root_tensor, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("root_rank"),
              py::arg("root_tensor") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "allreduce",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.allreduce(tensors, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "allreduce_coalesced",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.allreduce_coalesced(tensors, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 int root_rank,
                 ReduceOp op,
                 int root_tensor,
                 int64_t timeout_ms) {
                return pg.reduce(
                    tensors, root_rank, root_tensor, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("root_rank"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("root_tensor") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "allgather",
              [](ProcessGroupTB& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.allgather(outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_into_tensor",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 int64_t timeout_ms) {
                return pg.all_gather_into_tensor(
                    output, input, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_single",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 int64_t timeout_ms) {
                return pg.all_gather_single(output, input, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("timeout_ms") = -1)
          .def(
              "allgather_coalesced",
              [](ProcessGroupTB& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.allgather_coalesced(
                    outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_single_coalesced",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.all_gather_single_coalesced(
                    outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("timeout_ms") = -1)
          .def(
              "gather",
              [](ProcessGroupTB& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.gather(
                    outputs, inputs, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "gather_single",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.gather_single(
                    output, input, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "scatter",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<std::vector<Tensor>>& inputs,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.scatter(
                    outputs, inputs, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_lists"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<std::vector<Tensor>>& inputs,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter(
                    outputs, inputs, op, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_lists"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_tensor",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_tensor(
                    output, input, op, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_single",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_single(
                    output, input, op, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_single_coalesced",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_single_coalesced(
                    outputs, inputs, op, toTimeout(timeout_ms));
              },
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "all_to_all_single",
              [](ProcessGroupTB& pg,
                 Tensor& output,
                 Tensor& input,
                 std::vector<int64_t> output_counts,
                 std::vector<int64_t> input_counts,
                 int64_t timeout_ms) {
                return pg.all_to_all_single(
                    output,
                    input,
                    std::move(output_counts),
                    std::move(input_counts),
                    toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("output_counts") = std::vector<int64_t>{},
              py::arg("input_counts") = std::vector<int64_t>{},
              py::arg("timeout_ms") = -1)
          .def(
              "alltoall",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.alltoall(outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "send",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 int dst,
                 int tag) { return pg.send(tensors, dst, tag); },
              py::arg("tensors"),
              py::arg("dst"),
              py::arg("tag"))
          .def(
              "send_sync",
              [](ProcessGroupTB& pg, const Tensor& tensor, int dst, int tag) {
                py::gil_scoped_release release;
                pg.sendSync(tensor, dst, tag);
              },
              py::arg("tensor"),
              py::arg("dst"),
              py::arg("tag"))
          .def(
              "recv",
              [](ProcessGroupTB& pg,
                 std::vector<Tensor>& tensors,
                 int src,
                 int tag) { return pg.recv(tensors, src, tag); },
              py::arg("tensors"),
              py::arg("src"),
              py::arg("tag"))
          .def(
              "recv_sync",
              [](ProcessGroupTB& pg, Tensor& tensor, int src, int tag) {
                py::gil_scoped_release release;
                return pg.recvSync(tensor, src, tag);
              },
              py::arg("tensor"),
              py::arg("src"),
              py::arg("tag"))
          .def(
              "recv_anysource",
              [](ProcessGroupTB& pg, std::vector<Tensor>& tensors, int tag) {
                return pg.recvAnysource(tensors, tag);
              },
              py::arg("tensors"),
              py::arg("tag"))
          .def(
              "recv_anysource_sync",
              [](ProcessGroupTB& pg, Tensor& tensor, int tag) {
                py::gil_scoped_release release;
                return pg.recvAnysourceSync(tensor, tag);
              },
              py::arg("tensor"),
              py::arg("tag"))
          .def(
              "barrier",
              [](ProcessGroupTB& pg, int64_t timeout_ms) {
                return pg.barrier(toTimeout(timeout_ms));
              },
              py::arg("timeout_ms") = -1)
          .def(
              "barrier_sync",
              [](ProcessGroupTB& pg, int64_t timeout_ms) {
                py::gil_scoped_release release;
                pg.barrierSync(toTimeout(timeout_ms));
              },
              py::arg("timeout_ms") = -1)
          .def(
              "monitored_barrier",
              [](ProcessGroupTB& pg, int64_t timeout_ms, bool wait_all_ranks) {
                py::gil_scoped_release release;
                pg.monitoredBarrier(toTimeout(timeout_ms), wait_all_ranks);
              },
              py::arg("timeout_ms") = -1,
              py::arg("wait_all_ranks") = false);

  pg_tb
      .def(
          "broadcast",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& tensors,
             const BroadcastOptions& options) {
            return pg.broadcast(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = BroadcastOptions{})
      .def(
          "allreduce",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_coalesced",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& tensors,
             const AllreduceCoalescedOptions& options) {
            return pg.allreduce_coalesced(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceCoalescedOptions{})
      .def(
          "reduce",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& tensors,
             const ReduceOptions& options) {
            return pg.reduce(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = ReduceOptions{})
      .def(
          "allgather",
          [](ProcessGroupTB& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_into_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "allgather_coalesced",
          [](ProcessGroupTB& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather_coalesced(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.all_gather_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "gather",
          [](ProcessGroupTB& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const GatherOptions& options) {
            return pg.gather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = GatherOptions{})
      .def(
          "gather_single",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             const GatherOptions& options) {
            return pg.gather_single(
                output, input, static_cast<int>(options.rootRank), options.timeout);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = GatherOptions{})
      .def(
          "scatter",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ScatterOptions& options) {
            return pg.scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ScatterOptions{})
      .def(
          "reduce_scatter",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "all_to_all_single",
          [](ProcessGroupTB& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             const AllToAllOptions& options) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("options") = AllToAllOptions{})
      .def(
          "alltoall",
          [](ProcessGroupTB& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllToAllOptions& options) {
            return pg.alltoall(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllToAllOptions{})
      .def(
          "barrier",
          [](ProcessGroupTB& pg, const BarrierOptions& options) {
            return pg.barrier(options);
          },
          py::arg("options") = BarrierOptions{});
}
#endif // TP_USE_TB

#ifdef TP_USE_HETERO
void bindHetero(py::module_& dist) {
  py::enum_<HeteroWireCodec>(dist, "HeteroWireCodec")
      .value("NONE", HeteroWireCodec::NONE)
      .value("INT8_BLOCK", HeteroWireCodec::INT8_BLOCK)
      .value("FP8_E4M3", HeteroWireCodec::FP8_E4M3)
      .value("AUTO", HeteroWireCodec::AUTO);

  py::class_<WorkHetero, std::shared_ptr<WorkHetero>>(dist, "WorkHetero")
      .def(
          "wait",
          [](WorkHetero& work, int64_t timeout_ms) {
            py::gil_scoped_release release;
            return work.wait(timeout_ms);
          },
          py::arg("timeout_ms") = -1)
      .def(
          "abort",
          [](WorkHetero& work) {
            py::gil_scoped_release release;
            work.abort();
          })
      .def("is_completed", &WorkHetero::is_completed)
      .def("source_rank", &WorkHetero::source_rank)
      .def("op_name", [](const WorkHetero& work) { return work.op_name(); })
      .def("result", [](WorkHetero& work) { return work.result(); });

  py::class_<HeteroOptions>(dist, "HeteroOptions")
      .def(py::init<>())
      .def_property(
          "timeout_ms",
          [](const HeteroOptions& opts) { return opts.timeout.count(); },
          [](HeteroOptions& opts, int64_t timeout_ms) {
            opts.timeout = std::chrono::milliseconds(timeout_ms);
          })
      .def_readwrite("group_name", &HeteroOptions::group_name)
      .def_readwrite("transport", &HeteroOptions::transport)
      .def_readwrite("interface_addr", &HeteroOptions::interface_addr)
      .def_readwrite("chunk_bytes", &HeteroOptions::chunk_bytes)
      .def_readwrite("wire_codec", &HeteroOptions::wire_codec)
      .def_readwrite("compress_allreduce", &HeteroOptions::compress_allreduce)
      .def_readwrite("use_pinned_staging", &HeteroOptions::use_pinned_staging)
      .def_readwrite("local_device", &HeteroOptions::local_device)
      .def_readwrite("enable_rdma_probe", &HeteroOptions::enable_rdma_probe)
      .def_readwrite("enable_hierarchical", &HeteroOptions::enable_hierarchical)
      .def_readwrite("rdma_provider", &HeteroOptions::rdma_provider);

  py::class_<HeteroNativeStats>(dist, "HeteroNativeStats")
      .def_readonly("active_transport", &HeteroNativeStats::active_transport)
      .def_readonly("active_codec", &HeteroNativeStats::active_codec)
      .def_readonly("link_rtt_ms", &HeteroNativeStats::link_rtt_ms)
      .def_readonly("link_bw_mbps", &HeteroNativeStats::link_bw_mbps)
      .def_readonly("collectives", &HeteroNativeStats::collectives)
      .def_readonly("pipeline_chunks", &HeteroNativeStats::pipeline_chunks)
      .def_readonly("bytes_staged_d2h", &HeteroNativeStats::bytes_staged_d2h)
      .def_readonly("bytes_staged_h2d", &HeteroNativeStats::bytes_staged_h2d)
      .def_readonly(
          "pinned_staging_hits", &HeteroNativeStats::pinned_staging_hits)
      .def_readonly("bytes_wire_raw", &HeteroNativeStats::bytes_wire_raw)
      .def_readonly(
          "bytes_wire_compressed", &HeteroNativeStats::bytes_wire_compressed)
      .def_readonly("kv_transfers", &HeteroNativeStats::kv_transfers)
      .def_readonly(
          "rdma_ucx_available", &HeteroNativeStats::rdma_ucx_available)
      .def_readonly("rdma_devices", &HeteroNativeStats::rdma_devices)
      .def_readonly(
          "hierarchical_active", &HeteroNativeStats::hierarchical_active)
      .def_readonly(
          "num_vendor_domains", &HeteroNativeStats::num_vendor_domains)
      .def_readonly("domain_device", &HeteroNativeStats::domain_device)
      .def_readonly("domain_size", &HeteroNativeStats::domain_size)
      .def_readonly("is_domain_leader", &HeteroNativeStats::is_domain_leader)
      .def_readonly(
          "rdma_data_plane_provider",
          &HeteroNativeStats::rdma_data_plane_provider)
      .def_readonly(
          "gpudirect_rdma_active", &HeteroNativeStats::gpudirect_rdma_active)
      .def_readonly("intra_collectives", &HeteroNativeStats::intra_collectives)
      .def_readonly("c2c_collectives", &HeteroNativeStats::c2c_collectives)
      .def_readonly("onesided_kv_puts", &HeteroNativeStats::onesided_kv_puts)
      .def_readonly("bytes_onesided_kv", &HeteroNativeStats::bytes_onesided_kv)
      .def_readonly(
          "bytes_gpudirect_rdma", &HeteroNativeStats::bytes_gpudirect_rdma);

  auto adaptersToList = [](const std::vector<HeteroDeviceAdapterInfo>& list) {
    py::list out;
    for (const auto& a : list) {
      py::dict d;
      d["device_family"] = a.device_family;
      d["native_ccl_backend"] = a.native_ccl_backend;
      d["capabilities"] = a.capabilities;
      d["async_dma"] = a.async_dma;
      d["unified_memory"] = a.unified_memory;
      d["pinned_host_alloc"] = a.pinned_host_alloc;
      d["gpudirect_rdma"] = a.gpudirect_rdma;
      d["dmabuf_export"] = a.dmabuf_export;
      d["device_put_signal"] = a.device_put_signal;
      out.append(std::move(d));
    }
    return out;
  };

  auto topoToDict = [](const HeteroTopologyInfo& t) {
    py::dict d;
    d["rank"] = t.rank;
    d["world_size"] = t.world_size;
    d["local_device"] = t.local_device;
    d["rank_devices"] = t.rank_devices;
    d["domain_id"] = t.domain_id;
    d["num_domains"] = t.num_domains;
    d["domain_device"] = t.domain_device;
    d["domain_ranks"] = t.domain_ranks;
    d["domain_local_rank"] = t.domain_local_rank;
    d["domain_leader"] = t.domain_leader;
    d["is_domain_leader"] = t.is_domain_leader;
    d["leader_ranks"] = t.leader_ranks;
    d["preferred_intra_backend"] = t.preferred_intra_backend;
    d["hierarchical_active"] = t.hierarchical_active;
    return d;
  };

  dist.def("list_hetero_device_adapters", [adaptersToList]() {
    std::vector<HeteroDeviceAdapterInfo> list;
    {
      py::gil_scoped_release release;
      list = ProcessGroupHetero::listDeviceAdapters();
    }
    return adaptersToList(list);
  });

  auto capsToDict = [](const RdmaUcxCapabilities& c) {
    py::dict d;
    d["available"] = c.available;
    d["ibverbs_loaded"] = c.ibverbs_loaded;
    d["ucx_loaded"] = c.ucx_loaded;
    d["active_provider"] = c.active_provider;
    d["devices"] = c.devices;
    return d;
  };

  dist.def(
      "probe_rdma_ucx_capabilities",
      [capsToDict]() {
        RdmaUcxCapabilities caps;
        {
          py::gil_scoped_release release;
          caps = tensorplay::distributed::probeRdmaUcxCapabilities();
        }
        return capsToDict(caps);
      });

  auto toCodec = [](const py::object& obj) -> HeteroWireCodec {
    if (py::isinstance<HeteroWireCodec>(obj)) {
      return obj.cast<HeteroWireCodec>();
    }
    if (py::isinstance<py::str>(obj)) {
      return tensorplay::distributed::parseWireCodec(obj.cast<std::string>());
    }
    if (py::isinstance<py::int_>(obj)) {
      const int val = obj.cast<int>();
      if (val < 0 || val > 3) {
        TP_THROW(ValueError, "Invalid HeteroWireCodec value: ", val);
      }
      return static_cast<HeteroWireCodec>(val);
    }
    TP_THROW(
        TypeError,
        "wire_codec must be a HeteroWireCodec, str ('off'|'int8'|'fp8'|'auto'), or int");
  };

  auto pg_hetero =
      py::class_<ProcessGroupHetero, std::shared_ptr<ProcessGroupHetero>>(
          dist, "ProcessGroupHetero")
          .def(
              py::init([](std::shared_ptr<Store> store,
                          int rank,
                          int size,
                          HeteroOptions options) {
                py::gil_scoped_release release;
                return std::make_shared<ProcessGroupHetero>(
                    std::move(store), rank, size, std::move(options));
              }),
              py::arg("store"),
              py::arg("rank"),
              py::arg("size"),
              py::arg("options") = HeteroOptions{})
          .def_static(
              "probe_rdma_ucx_capabilities",
              [capsToDict]() {
                RdmaUcxCapabilities caps;
                {
                  py::gil_scoped_release release;
                  caps = ProcessGroupHetero::probeRdmaUcxCapabilities();
                }
                return capsToDict(caps);
              })
          .def_static(
              "list_device_adapters",
              [adaptersToList]() {
                std::vector<HeteroDeviceAdapterInfo> list;
                {
                  py::gil_scoped_release release;
                  list = ProcessGroupHetero::listDeviceAdapters();
                }
                return adaptersToList(list);
              })
          .def(
              "topology",
              [topoToDict](const ProcessGroupHetero& pg) {
                return topoToDict(pg.topology());
              })
          .def(
              "kv_register_buffer",
              [](ProcessGroupHetero& pg, const tensorplay::Tensor& tensor) {
                RemoteBufferDescriptor desc{};
                uint64_t handle = 0;
                {
                  py::gil_scoped_release release;
                  handle = pg.kvRegisterBuffer(tensor, &desc);
                }
                py::dict out;
                out["handle"] = handle;
                out["addr"] = desc.addr;
                out["length"] = desc.length;
                out["rkey"] = desc.rkey;
                out["gpudirect"] = (desc.flags & 1u) != 0;
                out["has_ucx_rkey"] = (desc.flags & 2u) != 0;
                return out;
              },
              py::arg("tensor"))
          .def(
              "kv_deregister_buffer",
              [](ProcessGroupHetero& pg, uint64_t handle) {
                py::gil_scoped_release release;
                pg.kvDeregisterBuffer(handle);
              },
              py::arg("handle"))
          .def(
              "kv_put_batch",
              [toCodec](
                  ProcessGroupHetero& pg,
                  std::vector<tensorplay::Tensor> src_tensors,
                  int dst,
                  int tag,
                  const py::object& codec) {
                HeteroWireCodec c = toCodec(codec);
                py::gil_scoped_release release;
                return pg.kvPutBatch(src_tensors, dst, tag, c);
              },
              py::arg("src_tensors"),
              py::arg("dst"),
              py::arg("tag") = 0,
              py::arg("codec") = "auto")
          .def(
              "kv_recv_batch",
              [](ProcessGroupHetero& pg,
                 std::vector<tensorplay::Tensor> dst_tensors,
                 int src,
                 int tag) {
                py::gil_scoped_release release;
                return pg.kvRecvBatch(dst_tensors, src, tag);
              },
              py::arg("dst_tensors"),
              py::arg("src"),
              py::arg("tag") = 0)
          .def(
              "c2c_allreduce",
              [](ProcessGroupHetero& pg,
                 std::vector<tensorplay::Tensor> tensors,
                 int op,
                 int64_t timeout_ms) {
                const auto to = timeout_ms > 0
                    ? std::chrono::milliseconds(timeout_ms)
                    : tensorplay::distributed::kUnsetTimeout;
                py::gil_scoped_release release;
                return pg.c2cAllReduce(
                    tensors, static_cast<ReduceOp::RedOpType>(op), to);
              },
              py::arg("tensors"),
              py::arg("op") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "c2c_broadcast",
              [](ProcessGroupHetero& pg,
                 std::vector<tensorplay::Tensor> tensors,
                 int root_domain_idx,
                 int64_t timeout_ms) {
                const auto to = timeout_ms > 0
                    ? std::chrono::milliseconds(timeout_ms)
                    : tensorplay::distributed::kUnsetTimeout;
                py::gil_scoped_release release;
                return pg.c2cBroadcast(tensors, root_domain_idx, to);
              },
              py::arg("tensors"),
              py::arg("root_domain_idx") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "c2c_reduce",
              [](ProcessGroupHetero& pg,
                 std::vector<tensorplay::Tensor> tensors,
                 int root_domain_idx,
                 int op,
                 int64_t timeout_ms) {
                const auto to = timeout_ms > 0
                    ? std::chrono::milliseconds(timeout_ms)
                    : tensorplay::distributed::kUnsetTimeout;
                py::gil_scoped_release release;
                return pg.c2cReduce(
                    tensors,
                    root_domain_idx,
                    static_cast<ReduceOp::RedOpType>(op),
                    to);
              },
              py::arg("tensors"),
              py::arg("root_domain_idx") = 0,
              py::arg("op") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "c2c_all_gather_single",
              [](ProcessGroupHetero& pg,
                 tensorplay::Tensor output,
                 tensorplay::Tensor input,
                 int64_t timeout_ms) {
                const auto to = timeout_ms > 0
                    ? std::chrono::milliseconds(timeout_ms)
                    : tensorplay::distributed::kUnsetTimeout;
                py::gil_scoped_release release;
                return pg.c2cAllGatherSingle(output, input, to);
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("timeout_ms") = -1)
          .def(
              "c2c_barrier",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                const auto to = timeout_ms > 0
                    ? std::chrono::milliseconds(timeout_ms)
                    : tensorplay::distributed::kUnsetTimeout;
                py::gil_scoped_release release;
                return pg.c2cBarrier(to);
              },
              py::arg("timeout_ms") = -1)
          .def("rank", &ProcessGroupHetero::getRank)
          .def("size", &ProcessGroupHetero::getSize)
          .def(
              "group_name",
              [](const ProcessGroupHetero& pg) { return pg.groupName(); })
          .def(
              "set_timeout",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                pg.setTimeout(std::chrono::milliseconds(timeout_ms));
              },
              py::arg("timeout_ms"))
          .def(
              "sequence_number",
              &ProcessGroupHetero::getSequenceNumberForGroup)
          .def("active_transport", &ProcessGroupHetero::activeTransport)
          .def("active_codec", &ProcessGroupHetero::activeCodec)
          .def("wire_codec", &ProcessGroupHetero::wireCodec)
          .def(
              "set_wire_codec",
              [toCodec](ProcessGroupHetero& pg, const py::object& codec) {
                pg.setWireCodec(toCodec(codec));
              },
              py::arg("codec"))
          .def("chunk_bytes", &ProcessGroupHetero::chunkBytes)
          .def(
              "set_chunk_bytes",
              &ProcessGroupHetero::setChunkBytes,
              py::arg("chunk_bytes"))
          .def("compress_allreduce", &ProcessGroupHetero::compressAllreduce)
          .def(
              "set_compress_allreduce",
              &ProcessGroupHetero::setCompressAllreduce,
              py::arg("enable"))
          .def("stats", &ProcessGroupHetero::getStats)
          .def(
              "check_health",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                py::gil_scoped_release release;
                return pg.checkHealth(timeout_ms);
              },
              py::arg("timeout_ms") = 5000)
          .def(
              "peer_liveness",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                std::unordered_map<int, PeerHealthInfo> peers;
                {
                  py::gil_scoped_release release;
                  peers = pg.peerLiveness(timeout_ms);
                }
                py::dict out;
                for (const auto& kv : peers) {
                  py::dict info;
                  info["alive"] = kv.second.alive;
                  info["device"] = kv.second.device;
                  info["rtt_ms"] = kv.second.rtt_ms;
                  out[py::int_(kv.first)] = std::move(info);
                }
                return out;
              },
              py::arg("timeout_ms") = 5000)
          .def(
              "kv_send",
              [toCodec](
                  ProcessGroupHetero& pg,
                  Tensor& k_cache,
                  Tensor& v_cache,
                  int dst,
                  int tag,
                  const py::object& codec) {
                return pg.kvSend(k_cache, v_cache, dst, tag, toCodec(codec));
              },
              py::arg("k_cache"),
              py::arg("v_cache"),
              py::arg("dst"),
              py::arg("tag") = 0,
              py::arg("codec") = py::cast(HeteroWireCodec::AUTO))
          .def(
              "kv_recv",
              [](ProcessGroupHetero& pg,
                 Tensor& k_cache,
                 Tensor& v_cache,
                 int src,
                 int tag) { return pg.kvRecv(k_cache, v_cache, src, tag); },
              py::arg("k_cache"),
              py::arg("v_cache"),
              py::arg("src"),
              py::arg("tag") = 0)
          .def(
              "destroy",
              [](ProcessGroupHetero& pg) {
                py::gil_scoped_release release;
                pg.destroy();
              })
          .def(
              "broadcast",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 int root_rank,
                 int root_tensor,
                 int64_t timeout_ms) {
                return pg.broadcast(
                    tensors, root_rank, root_tensor, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("root_rank"),
              py::arg("root_tensor") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "allreduce",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.allreduce(tensors, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "allreduce_coalesced",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.allreduce_coalesced(
                    tensors, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 int root_rank,
                 ReduceOp op,
                 int root_tensor,
                 int64_t timeout_ms) {
                return pg.reduce(
                    tensors, root_rank, root_tensor, op, toTimeout(timeout_ms));
              },
              py::arg("tensors"),
              py::arg("root_rank"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("root_tensor") = 0,
              py::arg("timeout_ms") = -1)
          .def(
              "allgather",
              [](ProcessGroupHetero& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.allgather(outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_into_tensor",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 int64_t timeout_ms) {
                return pg.all_gather_into_tensor(
                    output, input, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_single",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 int64_t timeout_ms) {
                return pg.all_gather_single(
                    output, input, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("timeout_ms") = -1)
          .def(
              "allgather_coalesced",
              [](ProcessGroupHetero& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.allgather_coalesced(
                    outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "all_gather_single_coalesced",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.all_gather_single_coalesced(
                    outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("timeout_ms") = -1)
          .def(
              "gather",
              [](ProcessGroupHetero& pg,
                 std::vector<std::vector<Tensor>>& outputs,
                 std::vector<Tensor>& inputs,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.gather(
                    outputs, inputs, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_lists"),
              py::arg("input_tensor_list"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "gather_single",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.gather_single(
                    output, input, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "scatter",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<std::vector<Tensor>>& inputs,
                 int root_rank,
                 int64_t timeout_ms) {
                return pg.scatter(
                    outputs, inputs, root_rank, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_lists"),
              py::arg("root_rank"),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<std::vector<Tensor>>& inputs,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter(
                    outputs, inputs, op, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_lists"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_tensor",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_tensor(
                    output, input, op, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_single",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_single(
                    output, input, op, toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "reduce_scatter_single_coalesced",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 ReduceOp op,
                 int64_t timeout_ms) {
                return pg.reduce_scatter_single_coalesced(
                    outputs, inputs, op, toTimeout(timeout_ms));
              },
              py::arg("outputs"),
              py::arg("inputs"),
              py::arg("op") = ReduceOp(ReduceOp::SUM),
              py::arg("timeout_ms") = -1)
          .def(
              "all_to_all_single",
              [](ProcessGroupHetero& pg,
                 Tensor& output,
                 Tensor& input,
                 std::vector<int64_t> output_counts,
                 std::vector<int64_t> input_counts,
                 int64_t timeout_ms) {
                return pg.all_to_all_single(
                    output,
                    input,
                    std::move(output_counts),
                    std::move(input_counts),
                    toTimeout(timeout_ms));
              },
              py::arg("output"),
              py::arg("input"),
              py::arg("output_counts") = std::vector<int64_t>{},
              py::arg("input_counts") = std::vector<int64_t>{},
              py::arg("timeout_ms") = -1)
          .def(
              "alltoall",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& outputs,
                 std::vector<Tensor>& inputs,
                 int64_t timeout_ms) {
                return pg.alltoall(outputs, inputs, toTimeout(timeout_ms));
              },
              py::arg("output_tensor_list"),
              py::arg("input_tensor_list"),
              py::arg("timeout_ms") = -1)
          .def(
              "send",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 int dst,
                 int tag) { return pg.send(tensors, dst, tag); },
              py::arg("tensors"),
              py::arg("dst"),
              py::arg("tag"))
          .def(
              "send_sync",
              [](ProcessGroupHetero& pg, const Tensor& tensor, int dst, int tag) {
                py::gil_scoped_release release;
                pg.sendSync(tensor, dst, tag);
              },
              py::arg("tensor"),
              py::arg("dst"),
              py::arg("tag"))
          .def(
              "recv",
              [](ProcessGroupHetero& pg,
                 std::vector<Tensor>& tensors,
                 int src,
                 int tag) { return pg.recv(tensors, src, tag); },
              py::arg("tensors"),
              py::arg("src"),
              py::arg("tag"))
          .def(
              "recv_sync",
              [](ProcessGroupHetero& pg, Tensor& tensor, int src, int tag) {
                py::gil_scoped_release release;
                return pg.recvSync(tensor, src, tag);
              },
              py::arg("tensor"),
              py::arg("src"),
              py::arg("tag"))
          .def(
              "recv_anysource",
              [](ProcessGroupHetero& pg, std::vector<Tensor>& tensors, int tag) {
                return pg.recvAnysource(tensors, tag);
              },
              py::arg("tensors"),
              py::arg("tag"))
          .def(
              "recv_anysource_sync",
              [](ProcessGroupHetero& pg, Tensor& tensor, int tag) {
                py::gil_scoped_release release;
                return pg.recvAnysourceSync(tensor, tag);
              },
              py::arg("tensor"),
              py::arg("tag"))
          .def(
              "barrier",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                return pg.barrier(toTimeout(timeout_ms));
              },
              py::arg("timeout_ms") = -1)
          .def(
              "barrier_sync",
              [](ProcessGroupHetero& pg, int64_t timeout_ms) {
                py::gil_scoped_release release;
                pg.barrierSync(toTimeout(timeout_ms));
              },
              py::arg("timeout_ms") = -1)
          .def(
              "monitored_barrier",
              [](ProcessGroupHetero& pg, int64_t timeout_ms, bool wait_all_ranks) {
                py::gil_scoped_release release;
                pg.monitoredBarrier(toTimeout(timeout_ms), wait_all_ranks);
              },
              py::arg("timeout_ms") = -1,
              py::arg("wait_all_ranks") = false);

  pg_hetero
      .def(
          "broadcast",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& tensors,
             const BroadcastOptions& options) {
            return pg.broadcast(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = BroadcastOptions{})
      .def(
          "allreduce",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_coalesced",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& tensors,
             const AllreduceCoalescedOptions& options) {
            return pg.allreduce_coalesced(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceCoalescedOptions{})
      .def(
          "reduce",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& tensors,
             const ReduceOptions& options) {
            return pg.reduce(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = ReduceOptions{})
      .def(
          "allgather",
          [](ProcessGroupHetero& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_into_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "allgather_coalesced",
          [](ProcessGroupHetero& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather_coalesced(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.all_gather_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "gather",
          [](ProcessGroupHetero& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const GatherOptions& options) {
            return pg.gather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = GatherOptions{})
      .def(
          "gather_single",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             const GatherOptions& options) {
            return pg.gather_single(
                output, input, static_cast<int>(options.rootRank), options.timeout);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = GatherOptions{})
      .def(
          "scatter",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ScatterOptions& options) {
            return pg.scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ScatterOptions{})
      .def(
          "reduce_scatter",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "all_to_all_single",
          [](ProcessGroupHetero& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             const AllToAllOptions& options) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("options") = AllToAllOptions{})
      .def(
          "alltoall",
          [](ProcessGroupHetero& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllToAllOptions& options) {
            return pg.alltoall(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllToAllOptions{})
      .def(
          "barrier",
          [](ProcessGroupHetero& pg, const BarrierOptions& options) {
            return pg.barrier(options);
          },
          py::arg("options") = BarrierOptions{});
}
#endif // TP_USE_HETERO

void bindMPI(py::module_& dist) {
#ifdef USE_P10D_MPI
  auto process_group =
      py::class_<ProcessGroupMPI, std::shared_ptr<ProcessGroupMPI>>(
      dist, "ProcessGroupMPI")
      .def_static(
          "create",
          [](std::vector<int> ranks) {
            return ProcessGroupMPI::createProcessGroupMPI(std::move(ranks));
          },
          py::arg("ranks") = std::vector<int>{})
      .def("rank", &ProcessGroupMPI::getRank)
      .def("size", &ProcessGroupMPI::getSize)
      .def(
          "broadcast",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             int root_rank,
             int64_t timeout_ms) {
            return pg.broadcast(tensors, root_rank, toTimeout(timeout_ms));
          },
          py::arg("tensors"), py::arg("root_rank"), py::arg("timeout_ms") = -1)
      .def(
          "allreduce",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.allreduce(tensors, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "allreduce_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.allreduce_coalesced(tensors, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             int root_rank,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce(tensors, root_rank, op, toTimeout(timeout_ms));
          },
          py::arg("tensors"),
          py::arg("root_rank"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "allgather",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.allgather(outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             int64_t timeout_ms) {
            return pg.all_gather_into_tensor(output, input, toTimeout(timeout_ms));
          },
          py::arg("output"), py::arg("input"), py::arg("timeout_ms") = -1)
      .def(
          "all_gather_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             int64_t timeout_ms) {
            return pg.all_gather_single(output, input, toTimeout(timeout_ms));
          },
          py::arg("output"), py::arg("input"), py::arg("timeout_ms") = -1)
      .def(
          "allgather_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.allgather_coalesced(
                outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.all_gather_single_coalesced(
                outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("outputs"), py::arg("inputs"), py::arg("timeout_ms") = -1)
      .def(
          "gather",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             int root_rank,
             int64_t timeout_ms) {
            return pg.gather(outputs, inputs, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "gather_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             int root_rank,
             int64_t timeout_ms) {
            return pg.gather_single(
                output, input, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "scatter",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             int root_rank,
             int64_t timeout_ms) {
            return pg.scatter(outputs, inputs, root_rank, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("root_rank"),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter(outputs, inputs, op, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_tensor(output, input, op, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_single(
                output, input, op, toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             ReduceOp op,
             int64_t timeout_ms) {
            return pg.reduce_scatter_single_coalesced(
                outputs, inputs, op, toTimeout(timeout_ms));
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("op") = ReduceOp(ReduceOp::SUM),
          py::arg("timeout_ms") = -1)
      .def(
          "all_to_all_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             int64_t timeout_ms) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                toTimeout(timeout_ms));
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("timeout_ms") = -1)
      .def(
          "alltoall",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             int64_t timeout_ms) {
            return pg.alltoall(outputs, inputs, toTimeout(timeout_ms));
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("timeout_ms") = -1)
      .def(
          "send",
          [](ProcessGroupMPI& pg, std::vector<Tensor>& tensors, int dst, int tag) {
            return pg.send(tensors, dst, tag);
          },
          py::arg("tensors"), py::arg("dst"), py::arg("tag"))
      .def(
          "recv",
          [](ProcessGroupMPI& pg, std::vector<Tensor>& tensors, int src, int tag) {
            return pg.recv(tensors, src, tag);
          },
          py::arg("tensors"), py::arg("src"), py::arg("tag"))
      .def(
          "recv_anysource",
          [](ProcessGroupMPI& pg, std::vector<Tensor>& tensors, int tag) {
            return pg.recvAnysource(tensors, tag);
          },
          py::arg("tensors"), py::arg("tag"))
      .def(
          "barrier",
          [](ProcessGroupMPI& pg, int64_t timeout_ms) {
            return pg.barrier(toTimeout(timeout_ms));
          },
          py::arg("timeout_ms") = -1);

  process_group
      .def(
          "broadcast",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             const BroadcastOptions& options) {
            return pg.broadcast(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = BroadcastOptions{})
      .def(
          "allreduce",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_sparse",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             const AllreduceOptions& options) {
            return pg.allreduce_sparse(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = AllreduceOptions{})
      .def(
          "allreduce_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             const AllreduceCoalescedOptions& options) {
            return pg.allreduce_coalesced(tensors, options);
          },
          py::arg("tensors"),
          py::arg("options") = AllreduceCoalescedOptions{})
      .def(
          "reduce",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& tensors,
             const ReduceOptions& options) {
            return pg.reduce(tensors, options);
          },
          py::arg("tensors"), py::arg("options") = ReduceOptions{})
      .def(
          "allgather",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "allgather_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.allgather_coalesced(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_single_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllgatherOptions& options) {
            return pg.all_gather_single_coalesced(outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "all_gather_into_tensor",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             const AllgatherOptions& options) {
            return pg.all_gather_into_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = AllgatherOptions{})
      .def(
          "gather",
          [](ProcessGroupMPI& pg,
             std::vector<std::vector<Tensor>>& outputs,
             std::vector<Tensor>& inputs,
             const GatherOptions& options) {
            return pg.gather(outputs, inputs, options);
          },
          py::arg("output_tensor_lists"),
          py::arg("input_tensor_list"),
          py::arg("options") = GatherOptions{})
      .def(
          "gather_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             const GatherOptions& options) {
            return pg.gather_single(
                output, input, options.rootRank, options.timeout);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = GatherOptions{})
      .def(
          "scatter",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ScatterOptions& options) {
            return pg.scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ScatterOptions{})
      .def(
          "reduce_scatter",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<std::vector<Tensor>>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_lists"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_tensor",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_tensor(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single(output, input, options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "reduce_scatter_single_coalesced",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const ReduceScatterOptions& options) {
            return pg.reduce_scatter_single_coalesced(
                outputs, inputs, options);
          },
          py::arg("outputs"),
          py::arg("inputs"),
          py::arg("options") = ReduceScatterOptions{})
      .def(
          "all_to_all_single",
          [](ProcessGroupMPI& pg,
             Tensor& output,
             Tensor& input,
             std::vector<int64_t> output_counts,
             std::vector<int64_t> input_counts,
             const AllToAllOptions& options) {
            return pg.all_to_all_single(
                output,
                input,
                std::move(output_counts),
                std::move(input_counts),
                options);
          },
          py::arg("output"),
          py::arg("input"),
          py::arg("output_counts") = std::vector<int64_t>{},
          py::arg("input_counts") = std::vector<int64_t>{},
          py::arg("options") = AllToAllOptions{})
      .def(
          "alltoall",
          [](ProcessGroupMPI& pg,
             std::vector<Tensor>& outputs,
             std::vector<Tensor>& inputs,
             const AllToAllOptions& options) {
            return pg.alltoall(outputs, inputs, options);
          },
          py::arg("output_tensor_list"),
          py::arg("input_tensor_list"),
          py::arg("options") = AllToAllOptions{})
      .def(
          "barrier",
          [](ProcessGroupMPI& pg, const BarrierOptions& options) {
            return pg.barrier(options);
          },
          py::arg("options") = BarrierOptions{});
#else
#ifdef USE_P10D_GLOO
  struct UnavailableProcessGroupMPI {};
  py::class_<UnavailableProcessGroupMPI, std::shared_ptr<UnavailableProcessGroupMPI>>(
      dist, "ProcessGroupMPI")
      .def_static(
          "create",
          [](std::vector<int> ranks) -> std::shared_ptr<UnavailableProcessGroupMPI> {
            (void)ranks;
            TP_THROW(
                RuntimeError,
                "Distributed package doesn't have MPI built in. MPI is only "
                "included if the package is built on a host that has MPI "
                "installed.");
          },
          py::arg("ranks") = std::vector<int>{});
#else
  (void)dist;
#endif
#endif
}

} // namespace

namespace tensorplay {
namespace distributed {

void init_gloo_bindings(py::module_& dist);
void init_mpi_bindings(py::module_& dist);

void init_gloo_bindings(py::module_& dist) {
  bindStores(dist);
  bindOptions(dist);
#ifdef USE_P10D_GLOO
  bindWork(dist);
  bindGloo(dist);
#endif
#ifdef TP_USE_TB
  bindTB(dist);
#endif
#ifdef TP_USE_HETERO
  bindHetero(dist);
#endif
}

void init_mpi_bindings(py::module_& dist) {
  bindMPI(dist);
}

} // namespace distributed
} // namespace tensorplay
