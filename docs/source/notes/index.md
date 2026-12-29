(developer-notes)=
# Developer Notes

These architectural notes explain *why* TensorPlay behaves the way it does:
autograd graph mechanics, numerical guarantees, accelerator execution models,
compiler kernel-writer selection, distributed training internals, and extension
contracts.

% Sibling note pages are enumerated here; the glob form no longer works
% under MyST because it resolves before the markdown files are known.
```{toctree}
:maxdepth: 1

amp_examples
autograd
backends
broadcasting
codegen_writers
cuda
ddp
extending
faq
gradcheck
modules
multiprocessing
numerical_accuracy
out
randomness
serialization
```

## Notes by topic

### Core execution, autograd & modules

| Note | Summary |
| --- | --- |
| {doc}`autograd` | How the DAG autograd engine records history, frees saved tensors, handles in-place ops, and runs multi-threaded backward passes. |
| {doc}`modules` | Design contract of `nn.Module`: parameters, persistent vs non-persistent buffers, hooks, state dicts, and initialization. |
| {doc}`broadcasting` | NumPy-compatible broadcasting rules, shape alignment, and common pitfalls with implicit dimension expansion. |
| {doc}`out` | Contract for `out=` destination tensors: resizing rules, stride preservation, and autograd restrictions. |
| {doc}`gradcheck` | How `gradcheck` and `gradgradcheck` validate real, complex, and higher-order derivatives (including `fast_mode=True`). |

### Precision, reproducibility & serialization

| Note | Summary |
| --- | --- |
| {doc}`amp_examples` | Practical mixed-precision training recipes combining `tensorplay.autocast` and `tensorplay.amp.GradScaler`. |
| {doc}`numerical_accuracy` | IEEE 754 floating-point non-associativity, TF32/BF16/FP16 trade-offs, and cross-backend tolerance expectations. |
| {doc}`randomness` | Sources of nondeterminism across CPU/GPU kernels, RNG seeding, and configuring deterministic algorithms. |
| {doc}`serialization` | How `.mega` checkpoints serialize tensors and Python containers safely, and how serialized artifacts load across environments. |

### Accelerators, distributed & concurrency

| Note | Summary |
| --- | --- |
| {doc}`cuda` | Asynchronous CUDA execution model, stream ordering, caching allocator behavior, and pinning/OOM diagnostics. |
| {doc}`ddp` | Internal architecture of `DistributedDataParallel`: gradient buckets, overlap of communication and backward pass, and hooks. |
| {doc}`multiprocessing` | Best practices for sharing tensor memory across processes via `tensorplay.multiprocessing` queues and pools. |

### Compilers, extending & troubleshooting

| Note | Summary |
| --- | --- |
| {doc}`codegen_writers` | How compiled graph regions select and invoke device kernel writers while keeping host orchestration uniform. |
| {doc}`backends` | Step-by-step guide to bringing up an out-of-tree `PrivateUse1` accelerator backend with custom dispatch keys, autograd, and naming. |
| {doc}`extending` | The four extension points in TensorPlay: custom autograd functions, native C++/GPU operators, custom `nn.Module`s, and tensor subclasses. |
| {doc}`faq` | Answers to common runtime issues including GPU out-of-memory errors, accidental graph retention, and data-loading bottlenecks. |
