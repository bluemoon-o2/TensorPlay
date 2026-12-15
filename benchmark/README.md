# ResNet classification benchmark

`benchmark_resnet_classification.py` trains a reference-framework ResNet-18 and a
TensorPlay ResNet-18 on the animal dataset in `test/data`. Both runs use the
same initial state, ImageNet normalization, deterministic epoch order,
optimizer settings, and batch size. The script reports train/evaluate/test
accuracy and training throughput for both frameworks.

It then copies the final reference state into a fresh TensorPlay model and runs
the same test batches through both models. This strict check compares logits
with `allclose` and requires identical Top-1 predictions; it is the accuracy
correctness gate. Inference p50/p95 latency and images/s are measured on
preprocessed batches and the TensorPlay/reference throughput ratio is printed.
The default `--device all` run does the complete comparison once on CPU and
once on CUDA. It also compares the reference compiled training path
with `tensorplay.compile(backend="stax", fullgraph=True, strict_native=True)`.
Compiled training follows the same public boundary as the reference: only the
model is compiled; loss, `backward()`, and SGD remain outside. The report
records the first-step compile cost, steady training throughput, and whether
the backward path is compiled or TensorPlay eager autograd. If Stax cannot
lower the graph to its native executor or Triton, the compiled result is marked
unavailable instead of falling back to the Python `GraphModule` executor.

The complete run is intentionally compute-heavy:

```bash
python benchmark/benchmark_resnet_classification.py \
  --data-root test/data \
  --epochs 10 \
  --image-size 224 \
  --batch-size 32 \
  --threads 8 \
  --json-out benchmark/results/resnet18.json
```

For a wiring/correctness smoke test, use one epoch and smaller inputs:

```bash
python benchmark/benchmark_resnet_classification.py \
  --device all \
  --epochs 1 --image-size 32 --batch-size 16 --threads 2 \
  --warmup 1 --repeats 1 \
  --json-out /tmp/resnet18-smoke.json
```

Use `--device cpu` or `--device cuda` to isolate one device. Use
`--no-compile` when only eager training/inference comparison is needed. Use
`--compiled-training-epochs 0` to keep compiled inference while skipping the
extra compiled-training run.

The training timer includes image decode and preprocessing so it reflects
the end-to-end classification loop. The separate inference timer excludes
filesystem work to make the model performance comparison reproducible.

## Dispatcher lookup

Build the local runtime first. On Linux, use a C++20 compiler and an installed
reference package with a compatible C++ ABI. Run from the repository root.

```bash
ref=$(python -c 'from importlib.util import find_spec; print(next(iter(find_spec("torch").submodule_search_locations)))')
c++ -O3 -DNDEBUG -std=c++20 -pthread -Ip10/include -Itpx/include -Ibuild/generated \
  -isystem "$ref/include" benchmark/bench_dispatch_lookup.cpp \
  -L"$PWD/tensorplay/lib" -Wl,-rpath,"$PWD/tensorplay/lib" -lp10 \
  -L"$ref/lib" -Wl,-rpath,"$ref/lib" -ltorch_cpu -lc10 -o /tmp/bench-dispatch
/tmp/bench-dispatch 9 131072
```

The arguments set the number of rounds and lookups per worker. Each row
reports median wall time divided by total lookups across all workers. The
four-worker rows measure aggregate throughput. The benchmark checks handle
names before timing and alternates the order of the two runtimes. It measures
name lookup alone. Graphs that cache their handles skip this work.

## Static graph matrix

Use the same interpreter, device and thread count for both runtimes. Check
the recorded `extension` path when testing an in-tree build. An editable
installation can route extension imports to a different build.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python benchmark/bench_stax_matrix.py --device cuda --cold \
  --warmup 15 --iterations 120 --rounds 12 --json-out /tmp/stax-cuda.json
PYTHONPATH=. python benchmark/bench_stax_matrix.py --device cpu --cold \
  --warmup 15 --iterations 50 --rounds 12 --json-out /tmp/stax-cpu.json
```

Each cold row starts a new process with empty compiler cache directories.
Timing starts after input creation and device initialization. The first
result includes wrapper creation, lazy compilation, execution and device
synchronization. Both compilers run in the same worker, with the first
compiler alternating by row. Omit `--cold` to reuse caches across rows.

Two independent batches must agree on shape, dtype and values. The timed
loop rotates through both compiled functions and the local eager function.
The speed ratios divide the comparison time by the Stax time, so values
above one favor Stax. Check `codegen` to distinguish a bound native call
from generated loop code. These small regions do not model training or
whole-network throughput.
