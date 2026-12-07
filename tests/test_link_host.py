"""Protocol tests without a GPU; run with .venv/bin/python -m unittest discover -s tests -p test_link_host.py."""
import ctypes
import socket
import queue
from unittest.mock import patch
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import edc.link as edc_link


class FakeRuntime:
    def __init__(self): self.local = threading.local()
    def getDeviceCount(self): return 2
    def deviceGetPCIBusId(self, i): return ('0000:%02x:00.0' % i).encode()
    def deviceCanAccessPeer(self, i, j): return i != j


class FakeDevice:
    runtime = None
    def __init__(self, i): self.i = i
    def use(self): self.runtime.local.device = self.i


class FakeCuda:
    runtime = FakeRuntime()
    Device = FakeDevice
FakeDevice.runtime = FakeCuda.runtime


class FakeCupy:
    cuda = FakeCuda
    uint8 = np.uint8
    asarray = staticmethod(np.asarray)
    ascontiguousarray = staticmethod(np.ascontiguousarray)
    empty = staticmethod(np.empty)
    zeros = staticmethod(np.zeros)
    concatenate = staticmethod(np.concatenate)


class FakeStream:
    local = threading.local()
    def __init__(self, non_blocking=False):
        self.ptr = id(self)
        self.pending = []
        FakeNCCL.streams[self.ptr] = self
    def synchronize(self):
        while self.pending:
            self.pending.pop(0)()


class FakeNCCL:
    available = True
    NCCL_UINT8 = 1
    streams = {}
    local = threading.local()
    queues = [queue.Queue(), queue.Queue()]
    @staticmethod
    def get_unique_id(): return b'fake-id'
    @staticmethod
    def get_version(): return 23206
    @classmethod
    def groupStart(cls): cls.local.ops = []
    @classmethod
    def groupEnd(cls):
        ops, cls.local.ops = cls.local.ops, None
        for op in ops: op()
    class NcclCommunicator:
        def __init__(self, size, uid, rank): self.rank = rank
        def send(self, ptr, count, dtype, peer, stream):
            assert dtype == FakeNCCL.NCCL_UINT8
            def op(): FakeNCCL.queues[peer].put(ctypes.string_at(ptr, count))
            if getattr(FakeNCCL.local, 'ops', None) is not None: FakeNCCL.local.ops.append(op)
            else: op()
        def recv(self, ptr, count, dtype, peer, stream):
            assert dtype == FakeNCCL.NCCL_UINT8
            def post():
                def copy():
                    data = FakeNCCL.queues[self.rank].get(timeout=5)
                    if len(data) != count: raise ValueError('NCCL count mismatch')
                    ctypes.memmove(ptr, data, count)
                FakeNCCL.streams[stream].pending.append(copy)
            if getattr(FakeNCCL.local, 'ops', None) is not None: FakeNCCL.local.ops.append(post)
            else: post()
        def destroy(self): pass
        def abort(self): pass


FakeCuda.nccl = FakeNCCL
FakeCuda.Stream = FakeStream
FakeCuda.get_current_stream = staticmethod(lambda: FakeStream())


class SharedIPC:
    def __init__(self): self.buffers = {}
    def allocate(self, rank, capacity):
        self.buffers[rank] = np.empty(capacity, dtype=np.uint8)
        return self.buffers[rank], str(rank)
    def open(self, handle): return self.buffers[int(handle)]


def pair(fn, backend='tcp', streams=1, capacity=32):
    FakeNCCL.queues = [queue.Queue(), queue.Queue()]
    FakeNCCL.streams = {}
    # The sandbox may prohibit AF_INET bind; socketpairs exercise the same
    # byte-stream protocol without needing an externally accessible listener.
    pairs = [socket.socketpair() for _ in range(streams + 1)]
    accepted = queue.Queue()
    clients = queue.Queue()
    class Wrapped:
        def __init__(self, sock): self.sock = sock
        def setsockopt(self, *args): pass  # TCP_NODELAY does not apply to AF_UNIX
        def __getattr__(self, name): return getattr(self.sock, name)
    for server, client in pairs:
        accepted.put(Wrapped(server)); clients.put(Wrapped(client))
    class Listener:
        def setsockopt(self, *args): pass
        def bind(self, *args): pass
        def listen(self, *args): pass
        def settimeout(self, *args): pass
        def accept(self): return accepted.get(timeout=5), None
        def close(self): pass
    ipc = SharedIPC() if backend == 'ipc' else None
    def run(rank):
        link = edc_link.Link.open(rank, '127.0.0.1', 12345, rank, backend,
                                  capacity, streams, _cupy=FakeCupy, _fake_ipc=ipc)
        if backend == 'tcp': link._fake_ipc = object()  # host staging
        try: return fn(link, rank)
        finally: link.close()
    with patch.object(edc_link.socket, 'socket', side_effect=Listener), \
         patch.object(edc_link, '_connect', side_effect=lambda *args: clients.get(timeout=5)):
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                a, b = [pool.submit(run, rank) for rank in (0, 1)]
                return a.result(timeout=20), b.result(timeout=20)
        finally:
            for server, client in pairs:
                server.close()
                client.close()


class LinkHostTests(unittest.TestCase):
    def test_framing_and_pieces(self):
        a, b = socket.socketpair()
        try:
            edc_link._write_frame(a, {'tag': 7, 'shape': [2, 3]})
            self.assertEqual(edc_link._read_frame(b), {'tag': 7, 'shape': [2, 3]})
        finally: a.close(); b.close()
        self.assertEqual(list(edc_link._pieces(35, 16)), [(0, 16), (16, 16), (32, 3)])
        self.assertEqual(list(edc_link._pieces(0, 16)), [])

    def test_tcp_sendrecv_and_collectives(self):
        def exercise(link, rank):
            x = np.arange(101, dtype=np.float64) + rank * 1000
            # Fake backend uses NumPy directly for data; fake device only for open.
            link.cp = FakeCupy
            link._fake_ipc = object()  # select host staging path
            out = np.empty_like(x)
            self.assertIs(link.sendrecv(x, 11, out), out)
            np.testing.assert_array_equal(out, np.arange(101) + (1-rank)*1000)
            self.assertEqual(link.allreduce(float(rank + 1)), 3.0)
            np.testing.assert_array_equal(link.allreduce(np.array([rank, 2])), [1, 4])
            # mixed numeric types are promoted (a float broadcast from one rank, an int 0 from the other)
            self.assertEqual(link.allreduce(2.5 if rank == 0 else 0), 2.5)
            self.assertEqual(link.bcast(7.25 if rank == 0 else None, root=0), 7.25)
            np.testing.assert_array_equal(link.bcast(np.array([1, 2, 3]) if rank == 1 else None, root=1), [1, 2, 3])
            link.barrier()
            return link.info['backend']
        with patch.object(edc_link, '_CHUNK', 31):
            self.assertEqual(pair(exercise, streams=2), ('tcp', 'tcp'))

    def test_ipc_double_buffer(self):
        def exercise(link, rank):
            x = np.arange(83, dtype=np.uint8) + rank
            np.testing.assert_array_equal(link.sendrecv(x, tag=5), np.arange(83, dtype=np.uint8) + 1-rank)
            link.barrier()
            return link.info['backend']
        self.assertEqual(pair(exercise, backend='ipc'), ('ipc', 'ipc'))

    def test_tag_order(self):
        def exercise(link, rank):
            if rank == 0:
                link.send(np.array([10]), tag=1)
                link.send(np.array([20]), tag=2)
                link.barrier()
            else:
                np.testing.assert_array_equal(link.recv(tag=2), [20])
                np.testing.assert_array_equal(link.recv(tag=1), [10])
                link.barrier()
            return True
        self.assertEqual(pair(exercise), (True, True))

    def test_nccl_order_and_types(self):
        def exercise(link, rank):
            values = [np.array([1+2j, 3-4j], dtype=np.complex128),
                      np.arange(6, dtype=np.int64)[::2],
                      np.array([1.25, 3.5], dtype=np.float32)]
            if rank == 0:
                for i, value in enumerate(values): link.send(value, i)
            else:
                for i in (2, 0, 1): np.testing.assert_array_equal(link.recv(i), values[i])
            link.barrier()
            self.assertEqual(link.info['nccl_version'], 23206)
            return True
        self.assertEqual(pair(exercise, backend='nccl', capacity=128), (True, True))

    def test_nccl_sendrecv(self):
        def exercise(link, rank):
            if rank == 0: link.send(np.array([42], dtype=np.int64), 9)
            x = np.array([rank + 1j], dtype=np.complex128)
            out = np.empty_like(x)
            self.assertIs(link.sendrecv(x, 5, out), out)
            np.testing.assert_array_equal(out, [1-rank + 1j])
            if rank == 1: np.testing.assert_array_equal(link.recv(9), [42])
            link.barrier()
            return True
        self.assertEqual(pair(exercise, backend='nccl'), (True, True))

    def test_exchange_slices(self):
        # pieces of different sizes and types, one empty piece, received in place into slices of one buffer
        def exercise(link, rank):
            if link.backend != 'nccl':
                link.cp = FakeCupy
                link._fake_ipc = object()
            a = np.arange(7, dtype=np.float64) + 100 * rank
            b = np.arange(5, dtype=np.int64) * (rank + 2)
            buf = np.full(20, -1.0)
            ib = np.zeros(5, dtype=np.int64)
            link.exchange([a, b[:0], b], [buf[3:10], ib[:0], ib])
            np.testing.assert_array_equal(buf[3:10], np.arange(7) + 100 * (1 - rank))
            np.testing.assert_array_equal(buf[:3], -1.0)
            np.testing.assert_array_equal(buf[10:], -1.0)
            np.testing.assert_array_equal(ib, np.arange(5) * (3 - rank))
            link.barrier()
            return True
        self.assertEqual(pair(exercise, backend='nccl', capacity=256), (True, True))
        self.assertEqual(pair(exercise), (True, True))

    def test_nccl_legacy_tuple_uid(self):
        def exercise(link, rank):
            link.barrier()
            return link.info['backend']
        with patch.object(FakeNCCL, 'get_unique_id', return_value=(0, -1, 127)):
            self.assertEqual(pair(exercise, backend='nccl'), ('nccl', 'nccl'))

    def test_nccl_staging_limit_error(self):
        def exercise(link, rank):
            if rank == 0:
                link.send(np.arange(8, dtype=np.int64), 1)
                with self.assertRaises(edc_link.LinkError): link.barrier()
            else:
                with self.assertRaisesRegex(edc_link.LinkError, 'staging limit'): link.recv(2)
            return True
        self.assertEqual(pair(exercise, backend='nccl'), (True, True))

    def test_auto_nccl_availability(self):
        def exercise(link, rank):
            link.barrier()
            return link.info
        with patch.object(FakeRuntime, 'deviceCanAccessPeer', return_value=False):
            with patch.object(FakeNCCL, 'available', True):
                a, b = pair(exercise, backend='auto')
                self.assertEqual((a['backend'], b['backend']), ('nccl', 'nccl'))
            with patch.object(FakeNCCL, 'available', False):
                a, b = pair(exercise, backend='auto')
                self.assertEqual((a['backend'], b['backend']), ('tcp', 'tcp'))
                self.assertIn('LD_LIBRARY_PATH', ' '.join(a['reasons']))

    def test_error_reaches_peer(self):
        def exercise(link, rank):
            if rank == 0:
                with self.assertRaises(ValueError): link.allreduce(1, op='bad')
            else:
                with self.assertRaises(edc_link.LinkError): link.barrier()
            return True
        self.assertEqual(pair(exercise), (True, True))


if __name__ == '__main__': unittest.main()
