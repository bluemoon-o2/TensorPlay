% TensorPlay documentation master file.
% You can adapt this file completely to your liking, but it should at least
% contain the root `toctree` directive.

TensorPlay documentation
===================================

TensorPlay is a full-stack deep learning framework for CPUs, GPUs, and
accelerators. It combines a lock-free 128-bit dispatcher and C11 Stable ABI
(`p10`), an explicit lock-free DAG autograd engine (`tpx`), a native C++20
`GraphCore` IR and PEP 523 frame evaluation frontend (`tensorplay.graph`,
`tp.compiler.eval_frame`, `PyDict_Watch` sub-microsecond guards, and
multi-subgraph `tp.compiler.graph_break()`), the **Stax Gen-3** compiler
(`tp.compile` with multi-DSL lowering, `dynamic=True` symbolic shapes, `B>=1`
batched subgraphs, CUDA Graph Trees, and zero-Python `.play v2` C11 edge
archives), Layer 0 canonical primitives (`tensorplay.ops.mega`), unified
`tp.accelerator.Graph()` capture/replay, VMM and portable slab KV serving
(`VMMPagedCache` / `VMMPrefixCache` / `SlabPagedCache`), an in-process compiled
`GraphRuntime` (`tensorplay.serve`), Hub v2 TOML `tensorplay.vision`, and
native LLM, SNN, quantum, and interpretability (`lumen`) stacks.

## Where to start

- **New to TensorPlay?** Start with {doc}`guide/index` for a hands-on sequence
  from tensors and autograd to training, compilation, and deployment.
- **Looking up an API?** Jump directly to the grouped reference sections below
  (core tensors, `nn` & `optim`, compiler & `.play` export, accelerators &
  serving, or domain suites).
- **Understanding internals or porting a backend?** Read {doc}`notes/index`
  for design semantics on autograd, CUDA, broadcasting, reproducibility,
  kernel writers, and `PrivateUse1` backend bring-up.

## Release status

Features described in this documentation are classified by release status:

**Stable (API-Stable):**
These features will be maintained long-term and there should generally be no
major performance limitations or gaps in documentation. We also expect to
maintain backwards compatibility (although breaking changes can happen and
notice will be given one release ahead of time).

**Unstable (API-Unstable):**
Encompasses all features that are under active development where APIs may
change based on user feedback, requisite performance improvements or because
coverage across operators is not yet complete. The APIs and performance
characteristics of these features may change.

```{toctree}
:maxdepth: 2
:caption: Getting Started & Tutorials

guide/index
```

```{toctree}
:maxdepth: 2
:caption: Core Tensors, Autograd & Numerics

tensorplay
tensor_attributes
tensor_view
storage
size
type_info
meta
autograd
func
linalg
fft
special
signal
distributions
sparse
nested
masked
complex_numbers
random
deterministic
dlpack
```

```{toctree}
:maxdepth: 2
:caption: Neural Networks, Attention & Optimization

nn
nn.functional
nn.init
nn.attention
optim
foreach
amp
data
checkpoint
quantization
pruning
hub
```

```{toctree}
:maxdepth: 2
:caption: Compiler, GraphCore & Export

compiler
stax
graph
export
onnx
serialization
package
_stax
```

```{toctree}
:maxdepth: 2
:caption: Accelerators, Distributed & Serving

accelerator
cuda
cuda.tunable
backends
serve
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
multiprocessing
futures
```

```{toctree}
:maxdepth: 2
:caption: Domain Suites: Vision, Audio, Quantum & SNN

vision
audio
quantum
snn
viz
```

```{toctree}
:maxdepth: 2
:caption: Internals, Extending & Architecture Notes

notes/index
library
overrides
profiler
monitor
testing
environment-variables
```

## Indices and tables

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
