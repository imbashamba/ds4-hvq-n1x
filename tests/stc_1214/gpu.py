"""Single-stream bindings for the bounded 1214 diagnostic."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

d = Path(__file__).resolve().parents[2] / "target/stc-test"
dllpath = Path(os.environ["CUDA_PATH"]) / "bin/arm64"
cookie = os.add_dll_directory(str(dllpath))
lib = C.CDLL(str(d / "stc.dll"))
rust = C.CDLL(str(d / "codec.dll"))
cuda = C.CDLL(str(dllpath / "cudart64_13.dll"))
if not __debug__:
    raise RuntimeError("Keep tensor shape assertions enabled")
P = C.c_void_p
rust.stc_open.argtypes = [C.c_wchar_p, C.c_size_t]
rust.stc_open.restype = P
rust.stc_close.argtypes = [P]
rust.stc_close.restype = None
rust.stc_tables.restype = None


def ptr(x):
    return P(x.ctypes.data) if x is not None else None


def ck(e):
    if e:
        raise RuntimeError(f"cuda error {e}")


def available():
    free = C.c_size_t()
    total = C.c_size_t()
    ck(cuda.cudaMemGetInfo(C.byref(free), C.byref(total)))
    return free.value / 2**30


def host():
    buf = (C.c_uint64 * 8)()
    buf[0] = 64
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(buf)):
        raise C.WinError()
    return buf[2] / 2**30


def guard():
    if host() < 2 or available() < 4:
        raise RuntimeError(f"low memory {host()} {available()}")


def alloc(n):
    a = P()
    ck(cuda.cudaMalloc(C.byref(a), C.c_size_t(n)))
    return a


def free(a):
    ck(cuda.cudaFree(a))


def put(a, x, off=0):
    assert x.flags.c_contiguous
    ck(cuda.cudaMemcpy(P(a.value + off), ptr(x), C.c_size_t(x.nbytes), 1))


def upload(x):
    a = alloc(x.nbytes)
    put(a, x)
    return a


def get(a, n, dtype="f4"):
    x = np.empty(n, dtype)
    ck(cuda.cudaMemcpy(ptr(x), a, C.c_size_t(x.nbytes), 2))
    return x


t = np.empty(512, np.uint32)
sign = np.empty(512, "f4")
rust.stc_tables(ptr(t), ptr(sign))
ck(lib.configure(ptr(t), ptr(sign)))
err = upload(np.zeros(1, np.int32))


def status():
    code = get(err, 1, "i4")[0]
    if code:
        raise ValueError(f"bad rans state {code}")


xbuf = alloc(65536 * 4)
ybuf = alloc(150000 * 4)
tmp = alloc(400000 * 4)


def unpack(slot, scale):
    n, w = slot.shape
    assert w in (57, 95) and 0 < n <= 1048576
    assert scale.shape == (n,) and scale.dtype == np.float16 and slot.dtype == np.uint8
    a = upload(slot)
    b = upload(scale)
    out = alloc(n * 256 * 4)
    ck(lib.unpack(a, b, w, n, out, err))
    status()
    free(a)
    free(b)
    return out


def mv(w, x, groups=1):
    a, rows, cols = w
    x = np.ascontiguousarray(x, "f4").ravel()
    assert (
        x.size == cols * groups
        and x.size <= 65536
        and rows <= 150000
        and rows % groups == 0
    )
    put(xbuf, x)
    ck(lib.dense(a, xbuf, ybuf, cols, rows // groups, groups))
    return get(ybuf, rows)


def moe(experts, x, weights):
    p = (P * 6)(*experts)
    x = np.ascontiguousarray(x, "f4")
    w = np.ascontiguousarray(weights, "f4")
    assert x.size == 5120 and w.size == 6 and len(experts) == 6
    put(xbuf, x)
    ck(lib.routed(p, ptr(w), xbuf, tmp, ybuf, err))
    y = get(ybuf, 5120)
    status()
    return y


def scalar(slot, scale, state=None):
    n = scale.size
    assert scale.dtype == np.float16 and slot.flags.c_contiguous and 0 < n <= 1048576
    if state is None:
        width = slot.shape[1]
        assert slot.shape == (n, width) and slot.dtype == np.uint8 and width in (57, 95)
    else:
        width = 32
        assert slot.dtype == np.int32 and slot.size == 8 * n
        assert state.dtype == np.uint8 and state.size == n and state.flags.c_contiguous
    out = np.empty(n * (128 if state is not None else 256), "f4")
    sc = np.ascontiguousarray(scale, "f4")
    rc = rust.stc_rows(
        C.c_size_t(n), C.c_size_t(width), ptr(slot), ptr(sc), ptr(state), ptr(out)
    )
    if rc:
        raise ValueError(f"invalid STC block {rc}")
    return out
