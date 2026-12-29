```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

# tensorplay.futures

`tensorplay.futures` provides TensorPlay's native C++ asynchronous completion
primitive, {class}`~tensorplay.futures.Future`, together with fan-in helpers
{func}`~tensorplay.futures.collect_all` and {func}`~tensorplay.futures.wait_all`.
Unlike {class}`python:concurrent.futures.Future`, `tensorplay.futures.Future`
is backed directly by a C++ state machine (`tensorplay._C.Future`) designed for
low-overhead asynchronous tensor operations across distributed RPC
({doc}`distributed.rpc`), asynchronous `ProcessGroup` collectives
({doc}`distributed`), and DDP communication hooks ({doc}`ddp_comm_hooks`).

## Mental Model & Lifecycle

A {class}`~tensorplay.futures.Future` represents a single-assignment slot that
starts **pending** and transitions once to **completed** (either with a value
or with an exception):

1. **Create**: `fut = tp.futures.Future(devices=None)` allocates a pending
   future. If `devices` is provided (for example `[0]` or
   `[tp.device("cuda:0")]`), every entry must share the same device type and
   carry an explicit device index.
2. **Complete (once)**: A producer calls `fut.set_result(value)` or
   `fut.set_exception(exc)`. Attempting to complete the same `Future` a second
   time raises `RuntimeError`.
3. **Compose**: Consumers attach non-blocking continuations with
   `fut.then(callback)` (which returns a new chained `Future`) or side-effect
   listeners with `fut.add_done_callback(callback)`. If `fut` is already
   complete when a callback is attached, the callback runs immediately.
4. **Synchronize / Read**:
   - `fut.done()` / `fut.is_done()` check completion without blocking.
   - `fut.wait()` blocks until completion and returns the resolved value (or
     re-raises the stored exception).
   - `fut.value()` returns the value immediately if complete, or raises
     `RuntimeError("Future has not completed yet.")` if still pending.

## Examples

### Chaining transformations with `then()`

```python
import tensorplay as tp
from tensorplay.futures import Future

fut: Future[tp.Tensor] = Future()
doubled = fut.then(lambda f: f.value() * 2)
summed = doubled.then(lambda f: f.value().sum())

assert not summed.done()
fut.set_result(tp.tensor([1.0, 2.0, 3.0]))

assert summed.done()
print(summed.wait())  # tensor(12.)
```

### Fan-in with `collect_all()` and `wait_all()`

Use {func}`~tensorplay.futures.collect_all` to combine multiple futures into a
single `Future` without blocking the caller, or
{func}`~tensorplay.futures.wait_all` to block until every future completes and
collect their values in input order:

```python
import tensorplay as tp
from tensorplay.futures import Future, collect_all, wait_all

f1, f2 = Future(), Future()
combined = collect_all([f1, f2])

f1.set_result(tp.tensor([1.0, 2.0]))
f2.set_result(tp.tensor([3.0, 4.0]))

# collect_all resolves to the list of completed Future objects
completed_futures = combined.wait()
assert all(f.done() for f in completed_futures)

# wait_all resolves directly to the unwrapped values in input order
t1, t2 = wait_all([f1, f2])
print(t1 + t2)  # tensor([4., 6.])
```

### Propagating failures with `set_exception()`

```python
from tensorplay.futures import Future

fut = Future()
fut.set_exception(ValueError("remote worker timed out"))

try:
    fut.wait()
except ValueError as err:
    print("caught:", err)
```

## Trade-offs, Caveats & Failure Modes

- **Single completion invariant**: Calling `set_result()` or `set_exception()`
  on an already-completed `Future` raises `RuntimeError`.
- **`set_exception()` type check**: `set_exception(result)` requires an
  instance of `Exception` (not a `BaseException` subclass such as
  `KeyboardInterrupt` or a non-exception object); passing anything else raises
  `AssertionError`.
- **Exception handling in `add_done_callback()` vs `then()`**: Exceptions
  raised inside `add_done_callback()` are caught and logged to `stderr` rather
  than propagated to the caller. Use `then()` whenever a callback failure
  should propagate into a downstream `Future` and surface on `.wait()`.
- **Homogeneous indexed `devices`**: Passing mixed device types (e.g., CPU and
  CUDA) or unindexed devices (e.g., `tp.device("cuda")` without an index) to
  `Future(devices=...)` raises `ValueError`.
- **Not serializable**: `Future` objects cannot be pickled or sent across
  process boundaries (`__reduce__` raises `RuntimeError`); wait for the value
  first or pass tensors over {doc}`multiprocessing` / {doc}`distributed.rpc`.

## API Reference

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.futures.Future
    tensorplay.futures.collect_all
    tensorplay.futures.wait_all
```

## See Also

- {doc}`distributed.rpc` — remote execution APIs returning `Future` handles
- {doc}`ddp_comm_hooks` — asynchronous gradient reduction hooks built on `Future.then`
- {doc}`distributed` — collective communication and async work handles
