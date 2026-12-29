```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

# tensorplay.random

`tensorplay.random` controls TensorPlay's CPU random number generator (RNG)
state, scoped RNG isolation ({func}`~tensorplay.random.fork_rng`), and
thread-safe sampling inside `DataLoader` thread workers
({func}`~tensorplay.random.thread_safe_generator`).

## Mental Model & RNG Architecture

Every random CPU operation (`tp.rand`, `tp.randn`, `tp.randint`, dropout,
weight initialization) draws from a `tensorplay.Generator`. Unless you pass an
explicit `generator=` argument, CPU operations use the process-global
{func}`~tensorplay.random.default_generator`.

- **Seeding**:
  - {func}`~tensorplay.random.manual_seed` sets the CPU default generator to a
    deterministic 64-bit seed.
  - {func}`~tensorplay.random.seed` reseeds the CPU default generator with a
    fresh non-deterministic seed and returns that seed.
  - {func}`~tensorplay.random.initial_seed` returns the seed currently
    associated with the default CPU generator.
- **State snapshots**:
  - {func}`~tensorplay.random.get_rng_state` returns a `uint8` (`ByteTensor`)
    snapshot of the default CPU generator's internal state.
  - {func}`~tensorplay.random.set_rng_state` restores a previously captured
    `uint8` state tensor so subsequent draws replay identically.
- **Scoped isolation (`fork_rng`)**:
  - {func}`~tensorplay.random.fork_rng` saves the CPU RNG state and the RNG
    state of each explicitly listed CUDA device on entry, then restores all of
    them on exit — ensuring random draws inside the `with` block do not shift
    the outer stream.
- **Thread-worker safety (`thread_safe_generator`)**:
  - Inside a `DataLoader` thread worker (`worker_method == "thread"`),
    {func}`~tensorplay.random.thread_safe_generator` returns that worker's
    thread-local `Generator`. In the main process or multiprocess workers, it
    returns `None`, causing tensor ops to use the default global RNG.

## Examples

### Reproducible seeding and state snapshots

```python
import tensorplay as tp
import tensorplay.random as tpr

tpr.manual_seed(42)
state = tpr.get_rng_state()

sample_a = tp.randn(4)
tpr.set_rng_state(state)
sample_b = tp.randn(4)

assert tp.equal(sample_a, sample_b)
```

### Isolating random operations with `fork_rng`

Always pass `devices` explicitly — use `devices=[]` to fork only the CPU
generator, or a list of CUDA device indices (e.g., `devices=[0]`) to include
accelerators:

```python
import tensorplay as tp
import tensorplay.random as tpr

tpr.manual_seed(1234)
before = tp.randn(3)

# Re-seed to compare outer stream with and without a forked block
tpr.manual_seed(1234)
_ = tp.randn(3)
with tpr.fork_rng(devices=[]):
    tpr.manual_seed(999)
    _ = tp.randn(100)  # does not advance outer CPU RNG state
after = tp.randn(3)
```

### Thread-safe sampling inside transforms and datasets

```python
import tensorplay as tp
from tensorplay.random import thread_safe_generator

def random_jitter(x: tp.Tensor) -> tp.Tensor:
    gen = thread_safe_generator()
    noise = tp.randn(x.shape, generator=gen) * 0.01
    return x + noise
```

## Trade-offs, Caveats & Failure Modes

- **`fork_rng(devices=None)` raises `RuntimeError`**: Calling `fork_rng()`
  without an explicit `devices` argument is intentionally disallowed so callers
  do not accidentally fork every visible CUDA device. Pass `devices=[]` for
  CPU-only forking, or `devices=[0, 1]` to specify GPU indices explicitly.
  Pass `enabled=False` to turn `fork_rng` into a zero-overhead no-op context.
- **CPU vs accelerator RNG scopes**: Functions in `tensorplay.random` operate
  on the CPU `default_generator`. To seed or snapshot accelerator RNGs
  portably across CUDA, ROCm, MetaX, MPS, and `PrivateUse1` devices, use
  `tp.accelerator.random` ({doc}`accelerator`) or `tp.cuda.manual_seed_all`
  ({doc}`cuda`).
- **Deterministic seeds do not guarantee bitwise cross-device identity**:
  CPU and GPU kernels use different parallel reduction orders and PRNG
  algorithms. See {doc}`notes/randomness` and {doc}`deterministic` for
  end-to-end reproducibility controls.

## Random Generator

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.random.manual_seed
    tensorplay.random.seed
    tensorplay.random.initial_seed
    tensorplay.random.get_rng_state
    tensorplay.random.set_rng_state
    tensorplay.random.fork_rng
    tensorplay.random.thread_safe_generator
    tensorplay.random.default_generator
```

## See Also

- {doc}`notes/randomness` — full reproducibility checklist across CPU, GPU, and `DataLoader`
- {doc}`deterministic` — enabling deterministic kernel selection
- {doc}`accelerator` — device-agnostic accelerator RNG (`tp.accelerator.random`)
