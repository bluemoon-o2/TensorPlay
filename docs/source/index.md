% TensorPlay documentation master file.
% You can adapt this file completely to your liking, but it should at least
% contain the root `toctree` directive.

TensorPlay documentation
===================================

TensorPlay is a next-generation, full-stack deep learning framework for CPUs, GPUs, and accelerators — combining a lock-free 128-bit dispatcher and C11 Stable ABI (`p10`), an explicit lock-free DAG autograd engine (`tpx`), a native C++20 `GraphCore` IR & PEP 523 frame evaluation frontend (`tensorplay.graph`, `tp.compiler.eval_frame`, `PyDict_Watch` 34 ns guards, and multi-subgraph `tp.compiler.graph_break()`), the **Stax** compiler (`tp.compile` with Triton / CuTeDSL fusion, `max-autotune`, CUDA Graph Trees, dynamic & unbacked shapes, and native CUDA C++ wrapper codegen), VMM paged & prefix KV serving (`VMMPagedCache` / `VMMPrefixCache`), and native LLM, SNN, quantum, and interpretability (`lumen`) stacks.

Features described in this documentation are classified by release status:

**Stable (API-Stable):**
These features will be maintained long-term and there should generally be no major performance limitations or gaps in documentation. We also expect to maintain backwards compatibility (although breaking changes can happen and notice will be given one release ahead of time).

**Unstable (API-Unstable):**
Encompasses all features that are under active development where APIs may change based on user feedback, requisite performance improvements or because coverage across operators is not yet complete.
The APIs and performance characteristics of these features may change.

```{toctree}
:maxdepth: 2

guide/index
tensorplay
tensor_attributes
tensor_view
meta
storage
type_info
size
deterministic
dlpack
complex_numbers
quantum
snn
autograd
nn
nn.functional
nn.init
nn.attention
optim
foreach
cuda
backends
cuda.tunable
accelerator
amp
linalg
fft
special
signal
sparse
random
data
checkpoint
futures
hub
multiprocessing
library
overrides
distributed
distributed.device_mesh
distributed.tensor
distributed.tensor.parallel
distributed.fsdp
distributed.checkpoint
distributed.elastic
distributed.rpc
distributed.pipelining
distributed.optim
distributed.nn
distributed.autograd
distributed.algorithms
ddp_comm_hooks
distributions
func
profiler
monitor
nested
masked
testing
serialization
onnx
package
export
graph
compiler
quantization
pruning
environment-variables
notes/index
_stax
stax
vision
audio
viz
```

## Indices and tables

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
