"""Two-rank GPU transport. Requires CuPy on the participating GPU hosts.

Same-node IPC requires both tasks to see *both* GPUs. In particular,
``srun --gpus-per-task`` commonly masks the peer. Allocate two GPUs with
``--gres=gpu:h100:2`` and launch two tasks with ``--gpu-bind=none`` and a
CUDA_VISIBLE_DEVICES covering both; select SLURM_LOCALID in each process.
TCP is the fallback and also works between nodes. Operations on a Link should
be called in the same collective order on both ranks; concurrent user calls
other than sendrecv's internal workers are not supported. NCCL receives follow
sender order: unmatched tags are staged on device, up to capacity bytes.
"""
import base64
import collections
import json
import os
import queue
import socket
import struct
import subprocess
import threading
import time

import numpy as np

_CHUNK = 8 << 20
_MAX_HEADER = 1 << 20


class LinkError(RuntimeError):
    pass


def _read_exact(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise LinkError('peer closed connection')
        view = view[count:]
    return data


def _write_frame(sock, obj):
    data = json.dumps(obj, separators=(',', ':')).encode()
    if len(data) > _MAX_HEADER:
        raise LinkError('header too large')
    sock.sendall(struct.pack('!I', len(data)) + data)


def _read_frame(sock):
    n = struct.unpack('!I', _read_exact(sock, 4))[0]
    if n > _MAX_HEADER:
        raise LinkError('invalid header length')
    return json.loads(_read_exact(sock, n))


def _pieces(n, size):
    if size <= 0:
        raise ValueError('piece size must be positive')
    for offset in range(0, n, size):
        yield offset, min(size, n - offset)


def _exchange(sock, rank, value):
    if rank == 0:
        _write_frame(sock, value)
        return _read_frame(sock)
    other = _read_frame(sock)
    _write_frame(sock, value)
    return other


def _host_default():
    if os.environ.get('EDC_LINK_HOST'):
        return os.environ['EDC_LINK_HOST']
    nodes = os.environ.get('SLURM_JOB_NODELIST')
    if nodes:
        return subprocess.check_output(['scontrol', 'show', 'hostnames', nodes], text=True).splitlines()[0]
    return '127.0.0.1'


def _connect(host, port, timeout=120):
    end = time.monotonic() + timeout
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError:
            if time.monotonic() >= end:
                raise
            time.sleep(.2)


def _bus(cp, dev):
    b = cp.cuda.runtime.deviceGetPCIBusId(dev)
    return b.decode() if isinstance(b, bytes) else str(b)


def _find_device(cp, bus):
    for i in range(cp.cuda.runtime.getDeviceCount()):
        if _bus(cp, i).lower() == bus.lower():
            return i
    return None


class Link:
    @classmethod
    def open(cls, rank=None, peer_host=None, port=None, device=None,
             backend='auto', capacity=1 << 28, streams=1, *, _cupy=None,
             _fake_ipc=None):
        if rank is None:
            rank = int(os.environ.get('SLURM_PROCID', '0'))
        if rank not in (0, 1) or backend not in ('auto', 'ipc', 'nccl', 'tcp'):
            raise ValueError('rank must be 0 or 1; backend must be auto, ipc, nccl, or tcp')
        if capacity < 2 or streams < 1:
            raise ValueError('capacity must be >= 2 and streams >= 1')
        if _cupy is None:
            import cupy as _cupy
        cp = _cupy
        obj = cls()
        obj.cp, obj.rank, obj.capacity = cp, rank, int(capacity)
        obj._fake_ipc = _fake_ipc
        obj._sockets = []
        listener = None
        try:
            port = int(port if port is not None else os.environ.get('EDC_LINK_PORT', 47200 + int(os.environ.get('SLURM_JOB_ID', '0')) % 1000))
            host = peer_host or _host_default()
            if rank == 0:
                listener = socket.socket()
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(('', port))
                listener.listen(streams + 1)
                listener.settimeout(120)
                ctrl, _ = listener.accept()
                ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # headers and acks are small: no Nagle delay (40 ms per message)
            else:
                ctrl = _connect(host, port)
            ctrl.settimeout(None)
            obj.ctrl = ctrl
            obj._sockets.append(ctrl)
            # CUDA_VISIBLE_DEVICES restricted to one device means local index 0.
            if device is None:
                device = int(os.environ.get('SLURM_LOCALID', '0')) if cp.cuda.runtime.getDeviceCount() > 1 else 0
            obj.device = int(device)
            cp.cuda.Device(obj.device).use()
            local = {'host': socket.gethostname(), 'pid': os.getpid(), 'device': obj.device,
                     'pci_bus_id': _bus(cp, obj.device), 'streams': streams,
                     'capacity': obj.capacity, 'requested': backend}
            peer = _exchange(ctrl, rank, local)
            if peer['streams'] != streams:
                raise LinkError('stream count mismatch')
            same = local['host'] == peer['host']
            peer_dev = _find_device(cp, peer['pci_bus_id']) if same else None
            visible = peer_dev is not None and peer_dev != obj.device
            access_error = None
            try:
                can = bool(visible and cp.cuda.runtime.deviceCanAccessPeer(obj.device, peer_dev))
            except Exception as e:
                can = False
                access_error = str(e)
            check = {'visible': visible, 'peer_access': can}
            other_check = _exchange(ctrl, rank, check)
            reasons = []
            if not same: reasons.append('different hosts')
            if same and not visible: reasons.append('peer GPU is not visible or is the same device')
            if same and visible and not can: reasons.append('CUDA peer access unavailable' + (': ' + access_error if access_error else ''))
            if not other_check['peer_access']: reasons.append('peer cannot access this GPU')
            requested = {backend, peer['requested']} - {'auto'}
            if len(requested) > 1:
                raise LinkError('conflicting backend requests')
            choice = next(iter(requested), 'auto')
            want = choice in ('auto', 'ipc') and same and can and other_check['peer_access']
            if backend == 'tcp' or peer['requested'] == 'tcp': reasons.append('TCP explicitly requested')
            obj._recv_buffer = obj._remote_ptr = None
            ipc_error = None
            if want:
                try:
                    if _fake_ipc is not None:
                        obj._recv_buffer, handle = _fake_ipc.allocate(rank, obj.capacity)
                    else:
                        try:
                            cp.cuda.runtime.deviceEnablePeerAccess(peer_dev)
                        except Exception as e:
                            # CUDA reports already enabled as an error on some versions.
                            if 'already' not in str(e).lower(): raise
                        obj._recv_buffer = cp.empty(obj.capacity, dtype=cp.uint8)
                        handle = base64.b64encode(bytes(cp.cuda.runtime.ipcGetMemHandle(obj._recv_buffer.data.ptr))).decode()
                    prep = {'ok': True, 'handle': handle}
                except Exception as e:
                    prep = {'ok': False, 'error': str(e)}
                other_prep = _exchange(ctrl, rank, prep)
                try:
                    if prep['ok'] and other_prep['ok']:
                        if _fake_ipc is not None:
                            obj._remote_ptr = _fake_ipc.open(other_prep['handle'])
                        else:
                            handle = base64.b64decode(other_prep['handle'])
                            ptr = cp.cuda.runtime.ipcOpenMemHandle(handle, 1)
                            obj._ipc_raw = ptr
                            mem = cp.cuda.UnownedMemory(ptr, peer['capacity'], obj)
                            obj._remote_ptr = cp.cuda.MemoryPointer(mem, 0)
                    else:
                        raise LinkError('allocation/export failed: local=%s peer=%s' % (prep.get('error'), other_prep.get('error')))
                    opened = {'ok': True}
                except Exception as e:
                    opened = {'ok': False, 'error': str(e)}
                other_opened = _exchange(ctrl, rank, opened)
                if not opened['ok'] or not other_opened['ok']:
                    ipc_error = 'IPC setup failed: local=%s peer=%s' % (opened.get('error'), other_opened.get('error'))
                    reasons.append(ipc_error)
                else:
                    obj.backend = 'ipc'
                    obj._half = min(obj.capacity, int(peer['capacity'])) // 2
            if not want or ipc_error:
                if choice == 'ipc':
                    raise LinkError(ipc_error or 'IPC unavailable: ' + '; '.join(reasons))
                obj.backend = None
            nccl = None
            nccl_error = None
            if choice in ('auto', 'nccl') and obj.backend != 'ipc':
                try:
                    nccl = getattr(cp.cuda, 'nccl', None)
                    if nccl is None:              # cupy does not import the submodule with cupy.cuda
                        import importlib
                        nccl = importlib.import_module(cp.__name__ + '.cuda.nccl')
                    if not nccl.available:
                        raise RuntimeError('cupy.cuda.nccl.available is False')
                    version = nccl.get_version()
                except Exception as e:
                    nccl_error = ('NCCL unavailable: %s; check that LD_LIBRARY_PATH includes '
                                  'the directory of libnccl.so.2' % e)
                    version = None
                availability = _exchange(ctrl, rank, {'ok': nccl_error is None, 'error': nccl_error, 'version': version})
                if nccl_error or not availability['ok']:
                    reasons.append(nccl_error or ('peer ' + availability['error']))
                    if choice == 'nccl': raise LinkError(reasons[-1])
                else:
                    if rank == 0:
                        raw_uid = nccl.get_unique_id()
                        uid = bytes((v & 255 for v in raw_uid))
                        _write_frame(ctrl, {'uid': base64.b64encode(uid).decode()})
                    else:
                        uid = base64.b64decode(_read_frame(ctrl)['uid'])
                    try:
                        obj._comm = nccl.NcclCommunicator(2, uid, rank)
                    except TypeError:
                        obj._comm = nccl.NcclCommunicator(2, tuple(uid), rank)
                    obj._nccl = nccl
                    obj._nccl_stream = cp.cuda.Stream(non_blocking=True)
                    obj.backend = 'nccl'
            if obj.backend is None:
                obj.backend = 'tcp'
            obj.info = {'backend': obj.backend, 'reasons': reasons or ['same host, mutual visibility and peer access'],
                        'local': local, 'peer': peer, 'local_peer_check': check,
                        'peer_check': other_check, 'port': port, 'streams': streams,
                        'nccl_version': version if obj.backend == 'nccl' else None}
            obj.data = []
            if obj.backend == 'tcp':
                for i in range(streams):
                    if rank == 0:
                        s, _ = listener.accept()
                    else:
                        s = _connect(host, port)
                    s.settimeout(None)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    obj.data.append(s)
                    obj._sockets.append(s)
            obj._write_lock = threading.Lock()
            obj._send_lock = threading.Lock()
            obj._recv_lock = threading.Lock()
            obj._inbox = queue.Queue()
            obj._acks = queue.Queue()
            obj._collectives = queue.Queue(); obj._pieces_q = queue.Queue()
            obj._pending = collections.defaultdict(collections.deque)
            obj._staged_bytes = 0
            obj._failure = None
            obj._closed = False
            obj._reader = threading.Thread(target=obj._control_reader, daemon=True)
            obj._reader.start()
            return obj
        except Exception:
            for s in obj._sockets:
                s.close()
            raise
        finally:
            if listener is not None:
                listener.close()

    def _control_reader(self):
        try:
            while True:
                h = _read_frame(self.ctrl)
                kind = h.get('kind')
                if kind == 'error':
                    raise LinkError('peer error: ' + h.get('message', 'unknown'))
                if kind == 'close':
                    raise LinkError('peer closed link')
                target = {'message': self._inbox, 'ack': self._acks, 'piece': self._pieces_q,   # IPC piece notices apart
                          'collective': self._collectives}.get(kind)                           # from reductions/barriers
                if target is None:
                    raise LinkError('invalid control message: %r' % kind)
                target.put(h)
        except Exception as e:
            self._failure = e
            if hasattr(self, '_comm') and not getattr(self, '_closed', False):
                try: self._comm.abort()
                except Exception: pass
            for q in (self._inbox, self._acks, self._collectives, self._pieces_q):
                q.put(e)
            # Wake socket send/receive when the peer fails.
            for s in getattr(self, 'data', []):
                try: s.shutdown(socket.SHUT_RDWR)
                except OSError: pass

    def _header(self, h):
        if self._failure:
            raise LinkError(str(self._failure))
        with self._write_lock:
            _write_frame(self.ctrl, h)

    def _get(self, q):
        value = q.get()
        if isinstance(value, Exception):
            raise LinkError(str(value)) from value
        return value

    def _fail(self, e):
        if hasattr(self, '_comm'):
            try: self._comm.abort()
            except Exception: pass
        try:
            with self._write_lock:
                _write_frame(self.ctrl, {'kind': 'error', 'message': str(e)})
        except Exception:
            pass
        for s in getattr(self, 'data', []):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass

    def _guard(self, fn, *args):
        try:
            self.cp.cuda.Device(self.device).use()
            return fn(*args)
        except OSError as e:          # the peer failed and closed first: a broken or reset connection is a link failure
            self._fail(e)
            raise LinkError('connection to the peer lost: %s' % e) from e
        except Exception as e:
            self._fail(e)
            raise

    def send(self, x, tag=0):
        return self._guard(self._send, x, tag)

    def _send(self, x, tag):
        with self._send_lock:
            cp = self.cp
            x = cp.asarray(x)
            if not x.flags.c_contiguous:
                x = cp.ascontiguousarray(x)
            if x.dtype.hasobject or x.dtype.fields is not None:
                raise ValueError('object and structured dtypes are unsupported')
            n = int(x.nbytes)
            header = {'kind': 'message', 'tag': tag, 'dtype': x.dtype.str,
                      'shape': list(x.shape), 'nbytes': n}
            self._header(header)
            if self.backend == 'ipc':
                outstanding = collections.deque()
                for i, (off, size) in enumerate(_pieces(n, self._half)):
                    half = i % 2
                    if len(outstanding) == 2:
                        ack = self._get(self._acks)
                        if ack.get('half') != outstanding.popleft(): raise LinkError('invalid IPC ack')
                    if self._fake_ipc is not None:
                        self._remote_ptr[half*self._half:half*self._half+size] = x.view(np.uint8).reshape(-1)[off:off+size]
                    else:
                        cp.cuda.runtime.memcpyAsync(self._remote_ptr.ptr + half*self._half,
                                                    x.data.ptr + off, size, cp.cuda.runtime.memcpyDeviceToDevice, 0)
                        cp.cuda.Stream.null.synchronize()
                    self._header({'kind': 'piece', 'type': 'piece', 'half': half, 'size': size})
                    outstanding.append(half)
                while outstanding:
                    ack = self._get(self._acks)
                    if ack.get('half') != outstanding.popleft(): raise LinkError('invalid IPC ack')
            elif self.backend == 'nccl':
                self._nccl_transfer(x, True)
                self._nccl_stream.synchronize()
            else:
                self._tcp_send(x, n)

    def _pinned(self, size):
        if self._fake_ipc is not None or self.cp is np:
            return np.empty(size, dtype=np.uint8)
        mem = self.cp.cuda.alloc_pinned_memory(size)
        return np.frombuffer(mem, dtype=np.uint8, count=size)

    def _tcp_send(self, x, n):
        # One worker per stream; two pinned buffers per stream bound the
        # producer/socket pipeline even when the peer is slow.
        free = queue.Queue()
        for _ in range(2 * len(self.data)): free.put(self._pinned(min(_CHUNK, max(n, 1))))
        queues = [queue.Queue() for _ in self.data]
        errors = []
        def worker(sock, work):
            try:
                while True:
                    item = work.get()
                    if item is None: return
                    buf, size = item
                    sock.sendall(memoryview(buf)[:size])
                    free.put(buf)
            except Exception as e:
                errors.append(e)
                self._fail(e)
                free.put(None)
        threads = [threading.Thread(target=worker, args=(sock, q), daemon=True)
                   for sock, q in zip(self.data, queues)]
        for t in threads: t.start()
        try:
            for i, (off, size) in enumerate(_pieces(n, _CHUNK)):
                buf = free.get()
                if buf is None or errors: raise LinkError('TCP send failed: %s' % errors)
                if self.cp is np or self._fake_ipc is not None:
                    buf[:size] = x.view(np.uint8).reshape(-1)[off:off+size]
                else:
                    self.cp.cuda.runtime.memcpy(buf.ctypes.data, x.data.ptr + off, size, self.cp.cuda.runtime.memcpyDeviceToHost)
                queues[i % len(queues)].put((buf, size))
        except Exception as e:
            self._fail(e)
            raise
        finally:
            for q in queues: q.put(None)
            for t in threads: t.join()
        if errors: raise LinkError('TCP send failed: %s' % errors[0])

    def recv(self, tag=0, out=None):
        return self._guard(self._recv, tag, out)

    def _recv(self, tag, out):
        with self._recv_lock:
            while not self._pending[tag]:
                h = self._get(self._inbox)
                dtype = np.dtype(h['dtype']); shape = tuple(h['shape'])
                if dtype.hasobject or dtype.fields is not None or any(d < 0 for d in shape) or int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != h['nbytes']:
                    raise LinkError('invalid message metadata')
                if self.backend == 'nccl' and h['tag'] != tag and self._staged_bytes + h['nbytes'] > self.capacity:
                    raise LinkError('NCCL staging limit exceeded (%d bytes)' % self.capacity)
                arr = self.cp.empty(shape, dtype=dtype)
                if self.backend == 'ipc':
                    for off, size in _pieces(h['nbytes'], self._half):
                        piece = self._get(self._pieces_q)
                        if piece.get('type') != 'piece' or piece.get('size') != size: raise LinkError('invalid IPC piece')
                        half = piece['half']
                        if half not in (0, 1): raise LinkError('invalid IPC half')
                        if self._fake_ipc is not None:
                            arr.view(np.uint8).reshape(-1)[off:off+size] = self._recv_buffer[half*self._half:half*self._half+size]
                        else:
                            self.cp.cuda.runtime.memcpyAsync(arr.data.ptr + off, self._recv_buffer.data.ptr + half*self._half, size, self.cp.cuda.runtime.memcpyDeviceToDevice, 0)
                            self.cp.cuda.Stream.null.synchronize()
                        self._header({'kind': 'ack', 'half': half})
                elif self.backend == 'nccl':
                    self._nccl_transfer(arr, False)
                    self._nccl_stream.synchronize()
                else:
                    self._tcp_recv(arr, h['nbytes'])
                self._pending[h['tag']].append(arr)
                if self.backend == 'nccl': self._staged_bytes += arr.nbytes
            arr = self._pending[tag].popleft()
            if self.backend == 'nccl': self._staged_bytes -= arr.nbytes
            if out is not None:
                if out.shape != arr.shape or out.dtype != arr.dtype: raise ValueError('out shape/dtype mismatch')
                out[...] = arr
                return out
            return arr

    def _tcp_recv(self, arr, n):
        free, ready = queue.Queue(), queue.Queue()
        for _ in range(2 * len(self.data)): free.put(self._pinned(min(_CHUNK, max(n, 1))))
        pieces = list(_pieces(n, _CHUNK))
        stop = threading.Event()
        def worker(index, sock):
            try:
                for off, size in pieces[index::len(self.data)]:
                    buf = free.get()
                    if buf is None or stop.is_set(): return
                    view = memoryview(buf)[:size]
                    while view:
                        count = sock.recv_into(view)
                        if not count: raise LinkError('peer closed data connection')
                        view = view[count:]
                    ready.put((buf, off, size))
            except Exception as e:
                stop.set()
                self._fail(e)
                ready.put(e)
            finally:
                ready.put(None)
        threads = [threading.Thread(target=worker, args=(i, sock), daemon=True)
                   for i, sock in enumerate(self.data)]
        for t in threads: t.start()
        done = 0
        try:
            while done < len(threads):
                item = ready.get()
                if item is None:
                    done += 1
                    continue
                if isinstance(item, Exception): raise item
                buf, off, size = item
                if self.cp is np or self._fake_ipc is not None:
                    arr.view(np.uint8).reshape(-1)[off:off+size] = buf[:size]
                else:
                    self.cp.cuda.runtime.memcpy(arr.data.ptr + off, buf.ctypes.data, size, self.cp.cuda.runtime.memcpyHostToDevice)
                free.put(buf)
        except Exception as e:
            stop.set()
            self._fail(e)
            raise
        finally:
            for _ in threads: free.put(None)
            for t in threads: t.join()

    def _nccl_transfer(self, arr, sending, ready=False):
        # Byte transfers preserve every supported dtype and avoid count/type mismatch.
        ptr = arr.data.ptr if hasattr(arr.data, 'ptr') else arr.ctypes.data
        if sending and not ready:
            self.cp.cuda.get_current_stream().synchronize()
        method = self._comm.send if sending else self._comm.recv
        method(ptr, int(arr.nbytes), self._nccl.NCCL_UINT8, 1 - self.rank, self._nccl_stream.ptr)

    def _nccl_sendrecv(self, x, tag, out):
        with self._send_lock, self._recv_lock:
            x = self.cp.asarray(x)
            if not x.flags.c_contiguous: x = self.cp.ascontiguousarray(x)
            if x.dtype.hasobject or x.dtype.fields is not None:
                raise ValueError('object and structured dtypes are unsupported')
            self._header({'kind': 'message', 'tag': tag, 'dtype': x.dtype.str,
                          'shape': list(x.shape), 'nbytes': int(x.nbytes), 'sendrecv': True})
            # Drain earlier headers before grouping the current bidirectional step.
            # sendrecv is collective, so both peers' new headers are now in flight.
            while True:
                h = self._get(self._inbox)
                dtype, shape = np.dtype(h['dtype']), tuple(h['shape'])
                if dtype.hasobject or dtype.fields is not None or any(d < 0 for d in shape) or int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != h['nbytes']:
                    raise LinkError('invalid message metadata')
                # The peer's sendrecv header is identified by a protocol marker.
                if h.get('sendrecv'):
                    break
                if self._staged_bytes + h['nbytes'] > self.capacity:
                    raise LinkError('NCCL staging limit exceeded (%d bytes)' % self.capacity)
                arr = self.cp.empty(shape, dtype=dtype)
                self._nccl_transfer(arr, False)
                self._nccl_stream.synchronize()
                self._pending[h['tag']].append(arr)
                self._staged_bytes += arr.nbytes
            if h['tag'] != tag or self._pending[tag]:
                if self._staged_bytes + h['nbytes'] > self.capacity:
                    raise LinkError('NCCL staging limit exceeded (%d bytes)' % self.capacity)
            arr = self.cp.empty(shape, dtype=dtype)
            self.cp.cuda.get_current_stream().synchronize()
            self._nccl.groupStart()
            try:
                self._nccl_transfer(x, True, ready=True)
                self._nccl_transfer(arr, False)
            finally:
                self._nccl.groupEnd()
            self._nccl_stream.synchronize()
            self._pending[h['tag']].append(arr)
            self._staged_bytes += arr.nbytes
            if not self._pending[tag]:
                raise LinkError('sendrecv peer tag mismatch')
            arr = self._pending[tag].popleft()
            self._staged_bytes -= arr.nbytes
            if out is not None:
                if out.shape != arr.shape or out.dtype != arr.dtype: raise ValueError('out shape/dtype mismatch')
                out[...] = arr
                return out
            return arr

    def sendrecv(self, x, tag=0, out=None):
        if self.backend == 'nccl':
            return self._guard(self._nccl_sendrecv, x, tag, out)
        errors = []
        def send_worker():
            try: self.send(x, tag)
            except Exception as e: errors.append(e)
        t = threading.Thread(target=send_worker, daemon=True); t.start()
        try:
            result = self.recv(tag, out)
        finally:
            t.join()
        if errors: raise errors[0]
        return result

    def exchange(self, sends, recvs):
        """Collective bulk exchange of preallocated device slices: every array in sends goes to the peer, every array
        in recvs is filled in place, both in list order (the peer's recvs must match these sends one by one in
        size, and the reverse).  The data must be ready on the device (the caller synchronises its streams first).
        NCCL: one group of raw sends and receives straight from and into the given memory, no headers and no staging.
        Other backends: one sendrecv of the concatenated pieces (staged)."""
        def impl():
            if self.backend == 'nccl':
                with self._send_lock, self._recv_lock:
                    self._nccl.groupStart()
                    try:
                        for x in sends:
                            if x.nbytes: self._nccl_transfer(x, True, ready=True)
                        for y in recvs:
                            if y.nbytes: self._nccl_transfer(y, False)
                    finally:
                        self._nccl.groupEnd()
                    self._nccl_stream.synchronize()
                return
            cp = self.cp
            x = cp.concatenate([s.reshape(-1).view(cp.uint8) for s in sends]) if sends else cp.zeros(0, cp.uint8)
            tot = sum(int(y.nbytes) for y in recvs)
            out = cp.empty(tot, cp.uint8)
            if x.nbytes or tot:
                self._sendrecv_unguarded(x, out)
            o = 0
            for y in recvs:
                n = int(y.nbytes)
                y.reshape(-1).view(cp.uint8)[...] = out[o:o + n]; o += n
        return self._guard(impl)

    def _sendrecv_unguarded(self, x, out):
        errors = []
        def send_worker():
            try: self._send(x, 31)
            except Exception as e: errors.append(e)
        t = threading.Thread(target=send_worker, daemon=True); t.start()
        try:
            self._recv(31, out)
        finally:
            t.join()
        if errors: raise errors[0]

    def allreduce(self, value, op='sum'):
        def impl():
            if op != 'sum': raise ValueError('only sum is supported')
            a = np.asarray(value)
            if a.dtype.kind not in 'biufc' or a.nbytes > 65536: raise ValueError('allreduce requires a small numeric value')
            payload = {'kind': 'collective', 'type': 'reduce', 'dtype': a.dtype.str,
                       'shape': list(a.shape), 'data': base64.b64encode(a.tobytes()).decode()}
            self._header(payload)
            peer = self._get(self._collectives)
            if peer.get('type') != 'reduce':
                raise LinkError('allreduce: the peer is in another collective')
            b = np.frombuffer(base64.b64decode(peer['data']), dtype=np.dtype(peer['dtype'])).reshape(peer['shape'])
            # Numeric types are promoted (a float on one rank and an int 0 on the other add as floats); shapes must
            # broadcast.  Both ranks compute the same promoted sum in the same order, so the result is identical on both.
            try:
                lo, hi = (a, b) if self.rank == 0 else (b, a)
                result = np.add(lo, hi, dtype=np.result_type(a.dtype, b.dtype))
            except ValueError as e:
                raise LinkError('allreduce shape mismatch: %s vs %s' % (list(a.shape), peer['shape'])) from e
            return result.item() if result.ndim == 0 else result
        return self._guard(impl)

    def bcast(self, value=None, root=0):
        """The root's small numeric value (or array) on both ranks; the other rank's argument is ignored."""
        def impl():
            payload = {'kind': 'collective', 'type': 'bcast', 'root': root}
            if self.rank == root:
                b = np.asarray(value)
                if b.dtype.kind not in 'biufc' or b.nbytes > 65536: raise ValueError('bcast requires a small numeric value')
                payload.update(dtype=b.dtype.str, shape=list(b.shape), data=base64.b64encode(b.tobytes()).decode())
            self._header(payload)
            peer = self._get(self._collectives)
            if peer.get('type') != 'bcast' or peer.get('root') != root:
                raise LinkError('bcast: the peer is in another collective or names another root')
            src = payload if self.rank == root else peer
            r = np.frombuffer(base64.b64decode(src['data']), dtype=np.dtype(src['dtype'])).reshape(src['shape']).copy()
            return r.item() if r.ndim == 0 else r
        return self._guard(impl)

    def barrier(self):
        def impl():
            self._header({'kind': 'collective', 'type': 'barrier'})
            if self._get(self._collectives).get('type') != 'barrier': raise LinkError('collective order mismatch')
        return self._guard(impl)

    def close(self):
        if self._closed: return
        self._closed = True
        try: self._header({'kind': 'close'})
        except Exception: pass
        for s in self._sockets:
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass
            s.close()
        self._reader.join(timeout=2)
        if hasattr(self, '_comm'):
            try: self._comm.destroy()
            except Exception: pass
        if hasattr(self, '_ipc_raw'):
            self.cp.cuda.runtime.ipcCloseMemHandle(self._ipc_raw)


class CardGroup:
    """One NCCL communicator over the cards of both processes of a Link (several cards per process).

    owner[g] is the Link rank of the process that holds card g, device[g] its local device there (any value for the
    peer's cards).  Card g is NCCL rank g.  The unique id goes through link.bcast.  exchange() moves many slices
    between cards of the two processes in one NCCL group; transfers between cards of one process are the caller's
    (peer copies are faster and need no communicator).
    """

    def __init__(self, link, owner, device, priority=None):
        cp = self.cp = link.cp
        self.link, self.P = link, len(owner)
        self.owner = [int(o) for o in owner]
        self.local = [g for g in range(self.P) if self.owner[g] == link.rank]
        self.device = {g: int(device[g]) for g in self.local}
        nccl = getattr(cp.cuda, 'nccl', None)
        if nccl is None:
            import importlib
            nccl = importlib.import_module(cp.__name__ + '.cuda.nccl')
        self._nccl = nccl
        uid = nccl.get_unique_id() if link.rank == 0 else None
        raw = np.asarray([v & 255 for v in uid], np.uint8) if uid is not None else None
        raw = link.bcast(raw, root=0)
        uid = bytes(np.asarray(raw, np.uint8).tolist())
        self.comm, self.stream = {}, {}
        nccl.groupStart()
        try:
            for g in self.local:
                with cp.cuda.Device(self.device[g]):
                    try:
                        self.comm[g] = nccl.NcclCommunicator(self.P, uid, g)
                    except TypeError:
                        self.comm[g] = nccl.NcclCommunicator(self.P, tuple(uid), g)
        finally:
            nccl.groupEnd()
        for g in self.local:
            with cp.cuda.Device(self.device[g]):
                if priority == 'high':
                    lo, hi = cp.cuda.runtime.deviceGetStreamPriorityRange()
                    self.stream[g] = cp.cuda.Stream(non_blocking=True, priority=hi)
                else:
                    self.stream[g] = cp.cuda.Stream(non_blocking=True)
        link.barrier()

    def exchange(self, items):
        """items: (src card, dst card, device array) in the same order on both processes; the array is sent when src is
        local and received into (in place) when dst is local.  Pairs with both cards local are not allowed."""
        nccl, cp = self._nccl, self.cp
        def impl():
            nccl.groupStart()
            try:
                for g, h, a in items:
                    if not a.nbytes:
                        continue
                    if g in self.comm:
                        assert h not in self.comm, 'both cards local: use a peer copy'
                        with cp.cuda.Device(self.device[g]):
                            self.comm[g].send(a.data.ptr, int(a.nbytes), nccl.NCCL_UINT8, h, self.stream[g].ptr)
                    elif h in self.comm:
                        with cp.cuda.Device(self.device[h]):
                            self.comm[h].recv(a.data.ptr, int(a.nbytes), nccl.NCCL_UINT8, g, self.stream[h].ptr)
            finally:
                nccl.groupEnd()
            for g in self.local:
                self.stream[g].synchronize()
        return self.link._guard(impl)

    def close(self):
        for c in self.comm.values():
            try: c.destroy()
            except Exception: pass
        self.comm = {}
