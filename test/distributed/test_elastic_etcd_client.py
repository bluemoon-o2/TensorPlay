"""etcd v3 gateway client: real-server semantics and cross-process rendezvous.

The real-server tests need an etcd endpoint. Set ``TP_ETCD_ENDPOINT`` to
``host:port`` (for example ``127.0.0.1:2379``) to run them; they are skipped
otherwise so the default suite stays self-contained.
"""

import multiprocessing
import os
import threading
import time

import pytest

from tensorplay.distributed.elastic.rendezvous import etcd_client
from tensorplay.distributed.elastic.rendezvous.etcd_rendezvous_backend import (
    create_backend,
)
from tensorplay.distributed.elastic.rendezvous.api import RendezvousParameters
from tensorplay.distributed.elastic.rendezvous.etcd_store import EtcdStore


def _endpoint():
    value = os.environ.get("TP_ETCD_ENDPOINT", "")
    if not value:
        pytest.skip("set TP_ETCD_ENDPOINT=host:port to run real etcd tests")
    host, _, port = value.rpartition(":")
    return host, int(port)


@pytest.fixture()
def client():
    host, port = _endpoint()
    instance = etcd_client.create_client(host, port, read_timeout=10)
    instance.probe()
    return instance


def _key(name):
    return f"/tp/test/etcd-client/{name}-{os.getpid()}-{time.monotonic_ns()}"


# --- client selection ------------------------------------------------------


def test_the_default_client_is_the_v3_gateway_client():
    assert isinstance(etcd_client.create_client("localhost", 2379), etcd_client.Etcd3HttpClient)


def test_the_in_memory_stub_must_be_opted_into(monkeypatch):
    from tensorplay.distributed.elastic.rendezvous import _etcd_stub

    monkeypatch.setenv("TP_ELASTIC_ETCD_IN_MEMORY", "1")
    assert isinstance(etcd_client.create_client("localhost", 2379), _etcd_stub.Client)
    # The stub is only a test helper; it must not be the default.
    monkeypatch.delenv("TP_ELASTIC_ETCD_IN_MEMORY")
    assert isinstance(etcd_client.create_client("localhost", 2379), etcd_client.Etcd3HttpClient)


def test_backend_creation_does_not_require_a_server():
    params = RendezvousParameters("etcd", "host:2379", "run", min_nodes=1, max_nodes=2)
    backend, store = create_backend(params)
    assert isinstance(backend._client, etcd_client.Etcd3HttpClient)
    assert store.prefix == "/tp/elastic/store/"


# --- real server: values and compare-and-swap ------------------------------


def test_values_round_trip(client):
    key = _key("round-trip")
    assert client.write(key, "value").value == "value"
    assert client.get(key).value == "value"
    assert client.read(key).modifiedIndex == client.get(key).modifiedIndex
    with pytest.raises(etcd_client.EtcdKeyNotFound):
        client.get(_key("missing"))


def test_put_if_absent_only_wins_once(client):
    key = _key("absent")
    first = client.write(key, "one", prevExist=False)
    assert first.value == "one"
    with pytest.raises(etcd_client.EtcdAlreadyExist):
        client.write(key, "two", prevExist=False)
    assert client.get(key).value == "one"


def test_write_requires_an_existing_key(client):
    key = _key("exist")
    with pytest.raises(etcd_client.EtcdKeyNotFound):
        client.write(key, "value", prevExist=True)
    client.write(key, "value")
    assert client.write(key, "next", prevExist=True).value == "next"


def test_compare_and_swap_by_mod_revision(client):
    key = _key("cas")
    first = client.write(key, "v1")
    second = client.write(key, "v2", prevIndex=first.modifiedIndex)
    assert second.value == "v2"
    with pytest.raises(etcd_client.EtcdCompareFailed):
        client.write(key, "v3", prevIndex=first.modifiedIndex)


def test_test_and_set_compares_the_value(client):
    key = _key("tas")
    client.write(key, "old")
    assert client.test_and_set(key, "new", "old").value == "new"
    with pytest.raises(etcd_client.EtcdCompareFailed):
        client.test_and_set(key, "newer", "old")


def test_ttl_expires_the_key(client):
    key = _key("ttl")
    client.write(key, "short", ttl=1)
    assert client.get(key).value == "short"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            client.get(key)
            time.sleep(0.2)
        except etcd_client.EtcdKeyNotFound:
            break
    else:
        pytest.fail("key with a 1s TTL did not expire")
    with pytest.raises(etcd_client.EtcdKeyNotFound):
        client.refresh(key, ttl=1)


def test_refresh_keeps_the_key_alive(client):
    key = _key("refresh")
    client.write(key, "kept", ttl=2)
    for _ in range(4):
        time.sleep(0.7)
        client.refresh(key, ttl=2)
        assert client.get(key).value == "kept"


def test_watch_wakes_on_a_change(client):
    key = _key("watch")
    client.write(key, "before")
    baseline = client.get(key).modifiedIndex
    threading.Timer(0.3, lambda: client.write(key, "after")).start()
    result = client.watch(key, index=baseline, timeout=10)
    assert result.value == "after"


def test_watch_times_out(client):
    key = _key("watch-timeout")
    client.write(key, "still")
    with pytest.raises(etcd_client.EtcdWatchTimedOut):
        client.watch(key, index=client.get(key).modifiedIndex, timeout=0.3)


# --- real server: cross-process store --------------------------------------


def _increment_worker(host, port, name, iterations, queue):
    client = etcd_client.create_client(host, port, read_timeout=15)
    store = EtcdStore(client, f"/tp/test/etcd-store/{name}")
    for _ in range(iterations):
        store.add("counter", 1)
    store.set("done", b"1")
    queue.put(1)


def test_store_add_is_atomic_across_processes():
    host, port = _endpoint()
    name = f"run-{os.getpid()}-{time.monotonic_ns()}"
    queue = multiprocessing.get_context("spawn").Queue()
    processes = [
        multiprocessing.get_context("spawn").Process(
            target=_increment_worker, args=(host, port, name, 50, queue)
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(120)
        assert process.exitcode == 0, process.exitcode
    assert queue.get(timeout=5) == 1 and queue.get(timeout=5) == 1

    store = EtcdStore(etcd_client.create_client(host, port), f"/tp/test/etcd-store/{name}")
    assert int(store.get("counter")) == 100

def test_rendezvous_backend_state_is_shared_between_clients():
    host, port = _endpoint()
    run_id = f"run-{os.getpid()}-{time.monotonic_ns()}"
    first = etcd_client.create_client(host, port, read_timeout=10)
    second = etcd_client.create_client(host, port, read_timeout=10)
    from tensorplay.distributed.elastic.rendezvous.etcd_rendezvous_backend import (
        EtcdRendezvousBackend,
    )

    writer = EtcdRendezvousBackend(first, run_id, key_prefix="/tp/test/rdzv")
    reader = EtcdRendezvousBackend(second, run_id, key_prefix="/tp/test/rdzv")
    assert writer.get_state() is None

    state, token = writer.set_state(b"state-1")
    assert state == b"state-1"
    assert reader.get_state() == (b"state-1", token)

    state, next_token = reader.set_state(b"state-2", token)
    assert state == b"state-2" and next_token > token
    assert writer.get_state() == (b"state-2", next_token)


def test_server_helper_starts_a_reachable_etcd(tmp_path):
    binary = os.environ.get("TORCHELASTIC_ETCD_BINARY_PATH")
    if not binary:
        pytest.skip("set TORCHELASTIC_ETCD_BINARY_PATH to an etcd binary")
    from tensorplay.distributed.elastic.rendezvous.etcd_server import EtcdServer

    server = EtcdServer(str(tmp_path))
    server.start(timeout=30)
    try:
        client = server.get_client()
        client.write("/tp/server-helper/probe", "yes")
        assert client.get("/tp/server-helper/probe").value == "yes"
    finally:
        server.stop()
