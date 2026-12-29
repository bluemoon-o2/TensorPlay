# tensorplay.monitor

`tensorplay.monitor` provides lightweight, low-overhead C++ telemetry
primitives (`tensorplay._C._monitor`) for production training and serving
instrumentation. Metrics flow through a global event-handler registry so
applications can emit structured events, aggregate fixed-window statistics
without blocking the GIL, and forward summaries to TensorBoard or custom
logging sinks.

## Architecture & Lifecycle

The monitoring stack consists of three cooperating pieces:

1. **Structured Events ({class}`~tensorplay.monitor.Event`)**:
   An `Event(name, timestamp, data)` carries a string identifier, a POSIX epoch
   timestamp (`float`), and a typed scalar dictionary
   (`dict[str, str | float | int | bool]`). Call
   {func}`~tensorplay.monitor.log_event` to dispatch an event synchronously to
   every registered handler.
2. **Handler Registry**:
   {func}`~tensorplay.monitor.register_event_handler` registers any Python
   callable taking an `Event` and returns an integer `handle`. Pass that handle
   to {func}`~tensorplay.monitor.unregister_event_handler` during teardown.
   {class}`~tensorplay.monitor.TensorboardEventHandler` is a built-in handler
   that filters for `event.name == STAT_EVENT` (`"tensorplay.monitor.Stat"`)
   and calls `writer.add_scalar(key, value, walltime=event.timestamp)` for each
   aggregated metric.
3. **Windowed Statistics ({class}`~tensorplay.monitor.Stat`)**:
   `Stat(name, aggregations, window_size, max_samples=...)` maintains a
   mutex-protected sliding window of `(arrival_time, value)` pairs in C++.
   `add(value)`, `count()`, and `get()` release the Python GIL while updating
   or summarizing samples:
   - `aggregations` accepts values from {class}`~tensorplay.monitor.Aggregation`
     (also exported as top-level module constants `VALUE`, `MEAN`, `COUNT`,
     `SUM`, `MAX`, and `MIN`).
   - `window_size` is a {class}`python:datetime.timedelta` (converted to
     milliseconds in C++).
   - `get()` prunes expired samples and returns a `list[StatResult]`, where
     each {class}`~tensorplay.monitor.StatResult` exposes `.name`, `.type`
     (`Aggregation`), and `.value` (`float`).
   - **Lazy window export**: When `add()` observes that the previous window has
     elapsed (`last_sample_time < now - window_size`), or when the `Stat`
     object is destroyed, it flushes the completed window as a `STAT_EVENT`
     whose `data` keys are formatted as `f"{name}.{AGGREGATION}"` (for example
     `"step_loss.MEAN"` and `"step_loss.MAX"`).

## Examples

### Tracking windowed training statistics with a custom handler

```python
import datetime
import tensorplay.monitor as monitor

captured = []
handle = monitor.register_event_handler(lambda event: captured.append(event))

try:
    loss_stat = monitor.Stat(
        "train.loss",
        [monitor.Aggregation.MEAN, monitor.Aggregation.MAX, monitor.Aggregation.COUNT],
        datetime.timedelta(seconds=10),
        max_samples=10_000,
    )
    for step_loss in (1.2, 0.9, 0.7):
        loss_stat.add(step_loss)

    # Inspect live window summaries without waiting for window rollover
    for res in loss_stat.get():
        print(res.name, res.type, res.value)

    # Deleting the Stat flushes the active window to registered handlers
    del loss_stat
finally:
    monitor.unregister_event_handler(handle)

assert captured and captured[-1].name == monitor.STAT_EVENT
print(captured[-1].data)
```

### Emitting custom events and forwarding to TensorBoard

```python
import time
import tensorplay.monitor as monitor

class SimpleWriter:
    def add_scalar(self, tag: str, value: float, walltime: float | None = None):
        print(f"[TB] {tag}={value:.4f} (t={walltime})")

tb_handle = monitor.register_event_handler(
    monitor.TensorboardEventHandler(SimpleWriter())
)
try:
    event = monitor.Event(
        name=monitor.STAT_EVENT,
        timestamp=time.time(),
        data={"throughput.MEAN": 1240.5},
    )
    monitor.log_event(event)
finally:
    monitor.unregister_event_handler(tb_handle)
```

## Trade-offs, Caveats & Failure Modes

- **Handlers run inline under the GIL**: Event callbacks execute synchronously
  on the thread that triggers `log_event()` or a `Stat` window rollover. Keep
  handlers fast and non-blocking (enqueue to a background thread or ring buffer
  instead of performing network or disk I/O inline).
- **Always unregister handlers**: Registered callbacks are stored in a
  process-wide C++ registry. Wrap registration in `try` / `finally` with
  `unregister_event_handler(handle)` to prevent leaking references or emitting
  duplicate callbacks across tests and runs.
- **Lazy flush semantics (no background timer thread)**: `Stat` does not spawn
  a background polling thread. A finished window is exported either on the next
  `add()` after `window_size` has elapsed or when the `Stat` instance is
  garbage-collected.
- **Bounded sample cap (`max_samples`)**: Once a window reaches `max_samples`,
  additional `add()` calls in that window are silently ignored until the window
  prunes or rolls over. Size `max_samples` to match your expected step rate per
  window.
- **Supported `Event.data` scalar types**: Event payload values must be `str`,
  `float`, `int`, or `bool`; passing tensors or arbitrary Python objects raises
  `TypeError`. Extract scalars with `.item()` before logging.

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.monitor.Aggregation
    tensorplay.monitor.Event
    tensorplay.monitor.Stat
    tensorplay.monitor.StatResult
    tensorplay.monitor.TensorboardEventHandler
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.monitor.log_event
    tensorplay.monitor.register_event_handler
    tensorplay.monitor.unregister_event_handler
```

## Data

In addition to {data}`~tensorplay.monitor.STAT_EVENT`, the module exports the
{class}`~tensorplay.monitor.Aggregation` enum members `VALUE`, `MEAN`, `COUNT`,
`SUM`, `MAX`, and `MIN` at top level.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.monitor.STAT_EVENT
```

## See Also

- {doc}`profiler` — operator-level CPU/GPU execution profiling and trace export
- {doc}`distributed.elastic` — fault-tolerant distributed training lifecycle
