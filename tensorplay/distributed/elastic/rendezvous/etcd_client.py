"""etcd v3 client for the elastic rendezvous, without extra dependencies.

The elastic rendezvous historically used ``python-etcd``, which only speaks
the v2 API (removed from etcd 3.4+), and silently fell back to an in-process
dictionary when the package was missing. That fallback made ``etcd://``
look functional while every rank kept its own private state.

This module talks to the etcd v3 gRPC-gateway (HTTP + JSON) instead, so it
works against current etcd servers with only the standard library. It exposes
the small python-etcd-shaped surface that :class:`EtcdStore` and the
rendezvous backends rely on: ``read/write/test_and_set/refresh/watch``.

The in-memory stub in ``_etcd_stub`` is still used by tests, but only when a
caller constructs it explicitly or sets ``TP_ELASTIC_ETCD_IN_MEMORY=1``.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from base64 import b64decode, b64encode
from dataclasses import dataclass
from typing import Any


__all__ = [
    "Etcd3HttpClient",
    "EtcdAlreadyExist",
    "EtcdCompareFailed",
    "EtcdEventIndexCleared",
    "EtcdException",
    "EtcdKeyNotFound",
    "EtcdResult",
    "EtcdWatchTimedOut",
    "create_client",
]


class EtcdException(Exception):
    """Base class for etcd client errors."""


class EtcdAlreadyExist(EtcdException):
    pass


class EtcdCompareFailed(EtcdException):
    pass


class EtcdKeyNotFound(EtcdException):
    pass


class EtcdWatchTimedOut(EtcdException):
    pass


class EtcdEventIndexCleared(EtcdException):
    pass


@dataclass
class EtcdResult:
    key: str
    value: str | None
    etcd_index: int
    modifiedIndex: int
    createdIndex: int
    dir: bool = False
    ttl: int | None = None
    children: list["EtcdResult"] | None = None

    @property
    def value_bytes(self) -> bytes:
        return (self.value or "").encode()


def _b64(value: str) -> str:
    return b64encode(value.encode()).decode()


def _b64_bytes(raw: bytes) -> str:
    return b64encode(raw).decode()


def _unb64(value: str) -> str:
    return b64decode(value.encode()).decode()


def _prefix_end(prefix: str) -> bytes:
    """Exclusive range end for every key starting with ``prefix``."""
    raw = bytearray(prefix.encode())
    raw[-1] = (raw[-1] + 1) % 256
    return bytes(raw)


class Etcd3HttpClient:
    """Minimal etcd v3 client over the HTTP JSON gateway.

    ``host``/``port`` point at the client endpoint (the same port gRPC uses;
    the gateway listens there by default). Authentication and TLS are not
    configured by the rendezvous parameters, so plain HTTP is used.
    """

    def __init__(self, host: str = "localhost", port: int = 2379, read_timeout: float = 60.0):
        self.host = host
        self.port = int(port)
        self.read_timeout = float(read_timeout)
        self.machines = [f"{host}:{port}"]
        self._base = f"http://{host}:{port}"
        self._leases: dict[str, str] = {}
        self._lock = threading.RLock()

    @property
    def version(self) -> str:
        return "etcd3-http"

    # -- transport ---------------------------------------------------------

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode()
        request = urllib.request.Request(
            self._base + path,
            data=data,
            headers={"Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.read_timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise EtcdException(f"etcd {path} failed: HTTP {error.code} {detail}") from error
        except (urllib.error.URLError, socket.timeout, OSError) as error:
            raise EtcdException(f"etcd {path} failed: {error}") from error
        return json.loads(body.decode() or "{}")

    def probe(self) -> None:
        """Round-trip to the server; used to wait for it to come up."""
        self._post("/v3/maintenance/status", {})

    # -- leases ------------------------------------------------------------

    def _grant(self, ttl: int) -> str:
        response = self._post("/v3/lease/grant", {"TTL": str(int(ttl))})
        lease = response.get("ID")
        if lease is None:
            raise EtcdException("etcd lease grant did not return an ID")
        return str(lease)

    def _revoke(self, lease: str) -> None:
        try:
            self._post("/v3/lease/revoke", {"ID": str(lease)})
        except EtcdException:
            pass

    def _track_lease(self, key: str, lease: str | None) -> None:
        with self._lock:
            old = self._leases.get(key)
            if lease is None:
                self._leases.pop(key, None)
            else:
                self._leases[key] = lease
        if old is not None and old != lease:
            self._revoke(old)

    # -- reads -------------------------------------------------------------

    @staticmethod
    def _result(key: str, kv: dict[str, Any], revision: int) -> EtcdResult:
        created = int(kv.get("create_revision", revision))
        modified = int(kv.get("mod_revision", revision))
        raw = kv.get("value", "")
        return EtcdResult(
            key=key,
            value=_unb64(raw) if raw else "",
            etcd_index=int(revision),
            modifiedIndex=modified,
            createdIndex=created,
        )

    def _description(self, key: str, response: dict[str, Any], kv: dict[str, Any]) -> EtcdResult:
        header = response.get("header", {})
        revision = int(header.get("revision", kv.get("mod_revision", 0)))
        return self._result(key, kv, revision)

    def read(self, key: str) -> EtcdResult:
        return self.get(key)

    def get(self, key: str) -> EtcdResult:
        response = self._post("/v3/kv/range", {"key": _b64(key)})
        children = [
            kv for kv in response.get("kvs", []) if _unb64(kv.get("key", "")) == key
        ]
        if children:
            return self._description(key, response, children[0])

        prefix = key.rstrip("/") + "/"
        listing = self._post(
            "/v3/kv/range", {"key": _b64(prefix), "range_end": _b64_bytes(_prefix_end(prefix))}
        )
        found = []
        revision = int(listing.get("header", {}).get("revision", 0))
        for kv in listing.get("kvs", []):
            child = _unb64(kv["key"])
            if "/" in child[len(prefix):].rstrip("/"):
                continue
            found.append(self._result(child, kv, revision))
        if found:
            return EtcdResult(
                key=key,
                value=None,
                etcd_index=revision,
                modifiedIndex=revision,
                createdIndex=revision,
                dir=True,
                children=found,
            )
        raise EtcdKeyNotFound(key)

    # -- writes ------------------------------------------------------------

    def write(
        self,
        key: str,
        value: Any = None,
        ttl: int | None = None,
        prevExist: bool | None = None,
        prevIndex: int | None = None,
        dir: bool = False,
        **kwargs: Any,
    ) -> EtcdResult:
        payload_value = "" if value is None else str(value)
        compare: list[dict[str, Any]] = []
        if prevIndex is not None:
            compare.append(
                {
                    "key": _b64(key),
                    "target": "MOD",
                    "mod_revision": str(int(prevIndex)),
                    "result": "EQUAL",
                }
            )
        elif prevExist is False:
            compare.append(
                {"key": _b64(key), "target": "CREATE", "create_revision": "0", "result": "EQUAL"}
            )
        elif prevExist is True:
            compare.append({"key": _b64(key), "target": "VERSION", "version": "0", "result": "NOT_EQUAL"})

        with self._lock:
            lease = self._grant(ttl) if ttl else None
            put: dict[str, Any] = {"key": _b64(key), "value": _b64(payload_value)}
            if lease is not None:
                put["lease"] = lease
            try:
                if compare:
                    response = self._post(
                        "/v3/kv/txn",
                        {
                            "compare": compare,
                            "success": [{"request_put": put}],
                            "failure": [],
                        },
                    )
                    if not response.get("succeeded"):
                        if prevExist is False:
                            raise EtcdAlreadyExist(key)
                        if prevExist is True:
                            raise EtcdKeyNotFound(key)
                        raise EtcdCompareFailed(key)
                else:
                    self._post("/v3/kv/put", put)
            except Exception:
                if lease is not None:
                    self._revoke(lease)
                raise
            self._track_lease(key, lease)
        return self.get(key)

    def set(self, key: str, value: Any = None, ttl: int | None = None, **kwargs: Any) -> EtcdResult:
        return self.write(key, value, ttl=ttl, **kwargs)

    def update(self, result: EtcdResult, **kwargs: Any) -> EtcdResult:
        return self.write(
            result.key, result.value, ttl=result.ttl, prevIndex=result.modifiedIndex
        )

    def test_and_set(
        self, key: str, value: Any, prev_value: Any, ttl: int | None = None
    ) -> EtcdResult:
        if prev_value is None:
            compare = [
                {"key": _b64(key), "target": "CREATE", "create_revision": "0", "result": "EQUAL"}
            ]
        else:
            compare = [
                {
                    "key": _b64(key),
                    "target": "VALUE",
                    "value": _b64(str(prev_value)),
                    "result": "EQUAL",
                }
            ]
        payload_value = "" if value is None else str(value)
        with self._lock:
            lease = self._grant(ttl) if ttl else None
            put: dict[str, Any] = {"key": _b64(key), "value": _b64(payload_value)}
            if lease is not None:
                put["lease"] = lease
            try:
                response = self._post(
                    "/v3/kv/txn",
                    {"compare": compare, "success": [{"request_put": put}], "failure": []},
                )
                if not response.get("succeeded"):
                    raise EtcdCompareFailed(key)
            except Exception:
                if lease is not None:
                    self._revoke(lease)
                raise
            self._track_lease(key, lease)
        return self.get(key)

    def refresh(self, key: str, ttl: int | None = None) -> EtcdResult:
        current = self.get(key)
        return self.write(key, current.value, ttl=ttl)

    def delete(self, key: str, recursive: bool = False, dir: bool = False) -> None:
        payload: dict[str, Any] = {"key": _b64(key)}
        if recursive or dir:
            payload["range_end"] = _b64_bytes(_prefix_end(key.rstrip("/") + "/"))
        self._post("/v3/kv/deleterange", payload)

    # -- watch -------------------------------------------------------------

    def watch(
        self, key: str, index: int = 0, timeout: float | None = None, **kwargs: Any
    ) -> EtcdResult:
        """Block until ``key`` changes after ``index`` (or raise on timeout).

        Implemented as a short-interval poll: the gateway's watch endpoint is
        a streaming RPC, and the rendezvous only needs change notification.
        """
        deadline = time.monotonic() + (
            self.read_timeout if timeout is None else max(0.0, float(timeout))
        )
        target = int(index)
        while True:
            try:
                current = self.get(key)
                if current.modifiedIndex > target:
                    return current
            except EtcdKeyNotFound:
                return EtcdResult(key, None, 0, 0, 0)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EtcdWatchTimedOut(key)
            time.sleep(min(remaining, 0.05))


def create_client(
    host: str = "localhost", port: int = 2379, read_timeout: float = 60.0
):
    """Return a real etcd v3 client, or the explicit in-memory stub.

    The stub is opt-in (``TP_ELASTIC_ETCD_IN_MEMORY=1``) because it is
    process-local: using it implicitly for a multi-node rendezvous silently
    splits state between ranks.
    """
    if os.environ.get("TP_ELASTIC_ETCD_IN_MEMORY") == "1":
        from . import _etcd_stub

        return _etcd_stub.Client(host, port, read_timeout=read_timeout)
    return Etcd3HttpClient(host, port, read_timeout=read_timeout)