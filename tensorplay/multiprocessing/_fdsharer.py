"""Descriptor sharing between processes over persistent local connections.

Handing a file descriptor to another process requires an out-of-band channel:
the descriptor travels as ``SCM_RIGHTS`` ancillary data on a local socket. A
one-shot channel pays for a fresh connection and the authentication handshake
of every message, which costs on the order of two hundred microseconds and
dwarfs the descriptor transfer itself (a single request/reply round trip costs
a few microseconds).

This module keeps one channel per peer: the sending process publishes a
``(address, key)`` handle with the pickled message, and the receiving process
connects to that address once and reuses the connection for every later
transfer to the same peer. Descriptors offered for transfer are duplicated at
registration time, so the sender's own descriptor can be closed immediately.

The listener lives in the Linux abstract socket namespace, so it is released by
the kernel when the owning process exits and leaves no socket file behind.
"""

import errno
import os
import signal
import struct
import sys
import threading
import time
import uuid

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    _resource = None

from multiprocessing import process as _mp_process
from multiprocessing.connection import Client, Listener
from multiprocessing.reduction import recv_handle, send_handle

__all__ = ["SharedFd"]

# Request frame: transfer key followed by the receiving process id. A fixed
# binary frame keeps the request byte-for-byte on the wire, so no pickling
# machinery runs on either side of the hand-off.
_REQUEST = struct.Struct("=Ii")

# Registry of descriptors offered to peers, keyed by the handle published in the
# message. Each entry holds the duplicated descriptor until a peer takes it.
_pending = {}
# Connections to peers, keyed by their listener address.
_clients = {}
# Re-entrant lock so GC-triggered local cancellation never self-deadlocks.
_lock = threading.RLock()
# Serialises request/reply pairs, since a connection is shared by every thread
# of the receiving process.
_transfer_lock = threading.Lock()
# Remote cancel handles deferred when GC runs while _transfer_lock is held.
_deferred_remote_cancels = []
_listener = None
_address = None
_key = 0

if sys.platform == "linux":
    os.register_at_fork(after_in_child=lambda: _after_fork())


def _peer_authkey():
    return _mp_process.current_process().authkey


def _new_address():
    return "\0tensorplay-fd-sharer-" + str(os.getpid()) + "-" + uuid.uuid4().hex


def _ensure_listener():
    """Create this process's listener on first use."""
    global _listener, _address
    if _listener is not None:
        return
    _listener = Listener(
        _new_address(), authkey=_peer_authkey(), backlog=128
    )
    _address = _listener.address
    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()


def _accept_loop():
    # Signals belong to the thread that can handle them; keeping them off this
    # background thread leaves KeyboardInterrupt delivery to the main thread.
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
    while True:
        try:
            conn = _listener.accept()
        except (OSError, EOFError):
            return
        thread = threading.Thread(target=_serve_connection, args=(conn,), daemon=True)
        thread.start()


def _max_pending_fds():
    """Cap pending descriptors well below the process soft FD limit."""
    limit = 4096
    if _resource is not None:
        try:
            soft, _ = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            if soft and soft > 0:
                limit = min(limit, max(64, int(soft) // 4))
        except (OSError, ValueError):
            pass
    return limit


def _evict_pending_locked(target_size):
    """Pop oldest pending entries down to *target_size*; return close callbacks."""
    to_close = []
    if len(_pending) <= target_size:
        return to_close
    drop_count = len(_pending) - target_size
    stale_keys = list(_pending.keys())[:drop_count]
    for stale_key in stale_keys:
        entry = _pending.pop(stale_key, None)
        if entry is not None:
            to_close.append(entry[1])
    return to_close


def _serve_connection(conn):
    """Answer transfer and cancel requests on one peer connection until close."""
    try:
        while True:
            request = conn.recv_bytes()
            if not request:
                return
            key, destination_pid = _REQUEST.unpack(request)
            with _lock:
                entry = _pending.pop(key, None)
            if destination_pid <= 0:
                # Peer dropped an unconsumed SharedFd without detaching it.
                if entry is not None:
                    entry[1]()
                continue
            if entry is None:
                return
            send, close, _ts = entry
            try:
                send(conn, destination_pid)
            finally:
                close()
    except (EOFError, OSError, ValueError, struct.error):
        # The peer closed the connection or it broke mid-request.
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def register(fd):
    """Duplicate *fd* and return the handle a peer uses to take the duplicate."""
    cap = _max_pending_fds()
    to_close = []
    with _lock:
        if len(_pending) >= cap:
            to_close = _evict_pending_locked(max(cap // 2, 1))
    for close_fn in to_close:
        close_fn()

    try:
        new_fd = os.dup(fd)
    except OSError as exc:
        if exc.errno not in (errno.EMFILE, errno.ENFILE):
            raise
        with _lock:
            to_close = _evict_pending_locked(len(_pending) // 2)
        if not to_close:
            raise
        for close_fn in to_close:
            close_fn()
        new_fd = os.dup(fd)

    def send(conn, destination_pid):
        send_handle(conn, new_fd, destination_pid)

    def close():
        try:
            os.close(new_fd)
        except OSError:
            pass

    global _key
    try:
        with _lock:
            _ensure_listener()
            _key += 1
            _pending[_key] = (send, close, time.monotonic())
            return (_address, _key)
    except BaseException:
        close()
        raise


def _send_cancel_locked(handle):
    """Send a remote cancel request while holding *_transfer_lock*."""
    address, key = handle
    request = _REQUEST.pack(key, 0)
    try:
        conn = _connection(address)
    except (OSError, EOFError):
        return
    try:
        conn.send_bytes(request)
    except (BrokenPipeError, ConnectionResetError, EOFError, OSError):
        _drop_connection(address, conn)


def _flush_deferred_cancels_locked():
    """Drain deferred remote cancel handles while holding *_transfer_lock*."""
    while True:
        with _lock:
            if not _deferred_remote_cancels:
                return
            batch = list(_deferred_remote_cancels)
            _deferred_remote_cancels.clear()
        for handle in batch:
            _send_cancel_locked(handle)


def _cancel_remote(handle):
    """Ask the owning peer to close an unconsumed descriptor handle."""
    if not _transfer_lock.acquire(blocking=False):
        with _lock:
            _deferred_remote_cancels.append(handle)
        return
    try:
        _flush_deferred_cancels_locked()
        _send_cancel_locked(handle)
    finally:
        _transfer_lock.release()


def cancel(handle):
    """Close and drop an unconsumed pending descriptor locally or on its owner."""
    address, key = handle
    with _lock:
        is_local = address == _address
        entry = _pending.pop(key, None) if is_local else None
    if is_local:
        if entry is not None:
            entry[1]()
        return
    _cancel_remote(handle)


def _connection(address):
    """Return the cached connection to *address*, connecting on first use."""
    with _lock:
        conn = _clients.get(address)
    if conn is not None:
        return conn
    conn = Client(address, authkey=_peer_authkey())
    with _lock:
        existing = _clients.setdefault(address, conn)
        if existing is not conn:
            conn.close()
            return existing
    return conn


def _drop_connection(address, conn):
    with _lock:
        if _clients.get(address) is conn:
            del _clients[address]
    try:
        conn.close()
    except OSError:
        pass


def detach(handle):
    """Take the descriptor identified by *handle* from its owning process."""
    address, key = handle
    request = _REQUEST.pack(key, os.getpid())
    with _transfer_lock:
        _flush_deferred_cancels_locked()
        conn = _connection(address)
        try:
            conn.send_bytes(request)
        except (BrokenPipeError, ConnectionResetError, EOFError, OSError):
            # The cached connection went stale before the request left; asking
            # again on a fresh connection is safe because nothing was consumed.
            _drop_connection(address, conn)
            conn = _connection(address)
            conn.send_bytes(request)
        try:
            return recv_handle(conn)
        except BaseException:
            _drop_connection(address, conn)
            raise


class SharedFd:
    """Picklable wrapper around a descriptor offered to another process.

    The wrapper itself only carries the handle; ``detach`` retrieves the
    descriptor and may be called once.
    """

    def __init__(self, fd):
        self._id = register(fd)
        self._owner_pid = os.getpid()
        self._pickled = False

    def __getstate__(self):
        self._pickled = True
        return (self._id, self._owner_pid)

    def __setstate__(self, state):
        self._id, self._owner_pid = state
        self._pickled = False

    def detach(self):
        ident, self._id = self._id, None
        if ident is None:
            raise RuntimeError("descriptor handle already detached")
        return detach(ident)

    def close(self):
        """Release an unconsumed pending descriptor without detaching it."""
        ident, self._id = self._id, None
        if ident is not None:
            cancel(ident)

    def __del__(self):
        ident = getattr(self, "_id", None)
        if ident is not None and not getattr(self, "_pickled", False):
            self._id = None
            try:
                cancel(ident)
            except Exception:
                pass


def _after_fork():
    """Drop state inherited from the parent; it belongs to the parent's peers."""
    global _listener, _address, _key, _lock, _transfer_lock
    for _send, close, _ts in _pending.values():
        close()
    _pending.clear()
    _deferred_remote_cancels.clear()
    for conn in _clients.values():
        try:
            conn.close()
        except OSError:
            pass
    _clients.clear()
    if _listener is not None:
        try:
            _listener.close()
        except OSError:
            pass
    _listener = None
    _address = None
    _key = 0
    # A lock inherited while another thread held it can never be released.
    _lock = threading.RLock()
    _transfer_lock = threading.Lock()