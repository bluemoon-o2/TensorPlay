"""CUDA IPC across independently initialized processes on the same host."""

import contextlib
import sys

import pytest

import tensorplay as tp
import tensorplay.multiprocessing as mp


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
