"""CUDA IPC across independently initialized processes on the same host."""

import contextlib
import gc
import sys

import pytest

import tensorplay as tp
import tensorplay.multiprocessing as mp
from tensorplay.multiprocessing.reductions import reduce_tensor


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not tp.version.cuda or not tp.cuda.is_available(),
    reason="Requires Linux and CUDA",
)


def _receive(pipe):
    assert pipe.poll(60), "Timed out waiting for the IPC peer"
    return pipe.recv()


@contextlib.contextmanager
def _peer(target, *args, method="spawn"):
    ctx = mp.get_context(method)
    parent, child = ctx.Pipe()
    process = ctx.Process(target=target, args=(child, *args))
    process.start()
    child.close()
    try:
        yield parent
        process.join(60)
        assert process.exitcode == 0
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
            process.join(10)


def _event_peer(pipe, event):
    assert event.device == tp.device("cuda:0")
    assert event.query()
    pipe.send("ready")
    assert _receive(pipe) == "recorded"
    stream = tp.cuda.Stream()
    event.wait(stream)
    stream.synchronize()
    assert event.query()
    with tp.cuda.stream(stream):
        tp.cuda._sleep(500_000_000)
        event.record()
    pipe.send("recorded")
    assert _receive(pipe) == "done"


def test_ipc_event_shared_before_first_record():
    with tp.cuda.device(0):
        event = tp.cuda.Event(interprocess=True)
        assert event.device is None
        with _peer(_event_peer, event) as pipe:
            assert _receive(pipe) == "ready"
            assert event.device == tp.device("cuda:0")
            tp.cuda._sleep(100_000_000)
            event.record()
            pipe.send("recorded")
            assert _receive(pipe) == "recorded"
            assert not event.query()
            event.synchronize()
            assert event.query()
            pipe.send("done")


def test_ipc_event_validation():
    with pytest.raises(RuntimeError, match="interprocess"):
        tp.cuda.Event().ipc_handle()
    event = tp.cuda.Event(interprocess=True)
    handle = event.ipc_handle()
    assert isinstance(handle, bytes)
    assert event.query()
    for bad in (b"", handle[:-1], handle + b"x"):
        with pytest.raises(RuntimeError, match="handle size"):
            tp.cuda.Event.from_ipc_handle(0, bad)
    with pytest.raises(ValueError, match="cuda device"):
        tp.cuda.Event.from_ipc_handle("cpu", handle)


def _fork_peer(pipe):
    try:
        tp.cuda.current_device()
    except RuntimeError as err:
        pipe.send(str(err))
    else:
        pipe.send(None)


def test_initialized_runtime_rejects_forked_child():
    tp.cuda.current_device()
    with _peer(_fork_peer, method="fork") as pipe:
        assert "forked subprocess" in _receive(pipe)


def _view_peer(pipe):
    base, view, scalar, expanded, empty, param = _receive(pipe)
    assert base.device == tp.device("cuda:0") and base.is_shared()
    assert view.untyped_storage().data_ptr() == base.data_ptr()
    assert view.untyped_storage().nbytes() == 24 * 4
    assert not view.untyped_storage().resizable()
    assert view.storage_offset() == 7
    assert view.stride() == (2, 6)
    assert view.tolist() == [[7, 13, 19], [9, 15, 21], [11, 17, 23]]
    assert scalar.shape == () and scalar.item() == 7
    assert expanded.stride() == (0,) and expanded.tolist() == [7] * 5
    assert tuple(empty.shape) == (3, 0) and empty.dtype == tp.bfloat16
    assert empty.device == base.device and empty.requires_grad
    assert isinstance(param, tp.nn.Parameter) and param.is_leaf and param.requires_grad
    (param * 2).sum().backward()
    assert param.grad.tolist() == [2.0, 2.0]
    with pytest.raises(RuntimeError, match="resizable"):
        view.untyped_storage().resize_(4096)
    with pytest.raises(RuntimeError, match="received from another process"):
        reduce_tensor(view.detach())
    del base
    view.add_(10)
    assert scalar.item() == 17
    assert expanded.tolist() == [17] * 5
    tp.cuda.synchronize()
    pipe.send("updated")


def test_ipc_strided_views_share_the_original_bytes():
    with _peer(_view_peer) as pipe:
        base = tp.arange(24, device="cuda:0", dtype=tp.int32).reshape(4, 6)
        view = base[1:, 1::2].t()
        scalar = base[1, 1]
        empty = tp.empty((3, 0), dtype=tp.bfloat16, device="cuda:0", requires_grad=True)
        param = tp.nn.Parameter(tp.ones(2, device="cuda:0"))
        pipe.send((base, view, scalar, scalar.expand(5), empty, param))
        assert _receive(pipe) == "updated"
        assert base.tolist() == [
            [0, 1, 2, 3, 4, 5],
            [6, 17, 8, 19, 10, 21],
            [12, 23, 14, 25, 16, 27],
            [18, 29, 20, 31, 22, 33],
        ]
    tp.cuda.ipc_collect()


def _split_peer(pipe):
    x, y = _receive(pipe)
    assert x.untyped_storage().nbytes() == y.untyped_storage().nbytes() == 4096
    assert y.data_ptr() - x.data_ptr() == 4096
    assert x[0].item() == 11 and y[0].item() == 22
    del x
    y.fill_(33)
    tp.cuda.synchronize()
    pipe.send("updated")


def test_two_storages_in_one_cached_segment():
    tp.cuda.synchronize()
    tp.cuda.empty_cache()
    block = tp.empty(4096, dtype=tp.float32, device="cuda")
    address = block.data_ptr()
    del block
    x = tp.empty(1024, dtype=tp.int32, device="cuda")
    y = tp.empty(2048, dtype=tp.float16, device="cuda")
    assert (x.data_ptr(), y.data_ptr()) == (address, address + 4096)
    x.fill_(11)
    y.fill_(22)
    with _peer(_split_peer) as pipe:
        pipe.send((x, y))
        assert _receive(pipe) == "updated"
        assert x[-1].item() == 11 and y[-1].item() == 33
    tp.cuda.ipc_collect()


def _queue_peer(pipe, queue):
    pipe.send("ready")
    assert _receive(pipe) == "read"
    tensor = queue.get(timeout=60)
    assert tensor[0].item() == 123
    alias = tensor.narrow(0, 0, 1)
    del tensor
    pipe.send("holding")
    assert _receive(pipe) == "release"
    side = tp.cuda.Stream()
    with tp.cuda.stream(side):
        tp.cuda._sleep(100_000_000)
        alias.add_(1)
        finished = side.record_event()
    del alias
    gc.collect()
    assert finished.query()
    pipe.send("released")


def test_queue_feeder_preserves_stream_order_and_block_lifetime():
    queue = mp.get_context("spawn").Queue()
    with _peer(_queue_peer, queue) as pipe:
        assert _receive(pipe) == "ready"
        tp.cuda.ipc_collect()
        tp.cuda.empty_cache()
        gc.collect()
        before = tp.cuda.memory_allocated()
        stream = tp.cuda.Stream()
        with tp.cuda.stream(stream):
            tensor = tp.zeros(1 << 20, device="cuda", dtype=tp.float32)
            address = tensor.data_ptr()
            tp.cuda._sleep(300_000_000)
            tensor.fill_(123)
        queue.put(tensor)
        del tensor
        queue.close()
        queue.join_thread()
        tp.cuda.ipc_collect()
        pipe.send("read")
        assert _receive(pipe) == "holding"
        tp.cuda.ipc_collect()
        with tp.cuda.stream(stream):
            replacement = tp.zeros(1 << 20, device="cuda")
            assert replacement.data_ptr() != address
            del replacement
        pipe.send("release")
        assert _receive(pipe) == "released"
        tp.cuda.ipc_collect()
        assert tp.cuda.memory_allocated() <= before


def test_ipc_ticket_validation_and_cancellation():
    tensor = tp.ones(2, device="cuda")
    storage = tensor.untyped_storage()
    with pytest.raises(RuntimeError, match="consumer"):
        storage._share_cuda_(0)
    with pytest.raises(RuntimeError, match="non-leaf"):
        reduce_tensor(tensor.requires_grad_() * 2)
    token = storage._share_cuda_()
    try:
        with pytest.raises(RuntimeError, match="exporting process"):
            tp._C.UntypedStorage._new_shared_cuda(0, token)
        with pytest.raises(RuntimeError, match="Invalid CUDA IPC ticket"):
            tp._C.UntypedStorage._new_shared_cuda(0, "../invalid")
    finally:
        tp._C._cuda._cancel_ipc_export(token)
    with pytest.raises(RuntimeError, match="open CUDA IPC ticket"):
        tp._C.UntypedStorage._new_shared_cuda(0, token)
