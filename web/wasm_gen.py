"""Hand-write the WASM matmul kernels, byte by byte, without a C toolchain.

The module exports a growable memory plus two variable-size kernels:
  matmul(hin, hinlen, w, b, out, houtlen)                     out = b + w * hin
  matmul_batch(hin, n, hinlen, w, b, out, houtlen)            n vectors sharing w and b
Sizes are arguments, so one module serves every layer of any model in this family.

Each body is written as an instruction list with comments, and `Module` turns those into the binary
sections. f32 arithmetic in the order (b[i] + w[i][j] * x[j]) accumulated left to right, which is what
both the JS fallback and PyTorch do.
"""
import struct
from pathlib import Path

I32 = 0x7F
F32 = 0x7D


# ---------------------------------------------------------------- instruction encoding
def i32_const(v):
    return b"\x41" + _sleb(v)


def f32_const(v):
    return b"\x43" + struct.pack("<f", v)


def local_get(i):
    return b"\x20" + _uleb(i)


def local_set(i):
    return b"\x21" + _uleb(i)


def local_tee(i):
    return b"\x22" + _uleb(i)


def _uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _sleb(n):
    out = bytearray()
    more = True
    while more:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and not (b & 0x40)) or (n == -1 and (b & 0x40)):
            more = False
        else:
            b |= 0x80
        out.append(b)
    return bytes(out)


def block(bt=0x40):
    return b"\x02" + bytes([bt])


def loop(bt=0x40):
    return b"\x03" + bytes([bt])


def end():
    return b"\x0b"


def br(n):
    return b"\x0c" + _uleb(n)


def br_if(n):
    return b"\x0d" + _uleb(n)


I32_ADD, I32_SUB, I32_MUL = b"\x6a", b"\x6b", b"\x6c"
I32_LT_S, I32_GE_S = b"\x48", b"\x4e"
F32_ADD, F32_MUL = b"\x92", b"\x94"
F32_LOAD = b"\x2a\x02\x00"
F32_STORE = b"\x38\x02\x00"
DROP = b"\x1a"


def body(params, locals_, code):
    """locals_: list of (count, type) groups after the parameters."""
    out = bytearray()
    groups = []
    for count, ty in locals_:
        groups.append((count, ty))
    out += _uleb(len(groups))
    for count, ty in groups:
        out += _uleb(count) + bytes([ty])
    out += b""
    # locals are appended to the expression section; the function's own body ends with end()
    out += code
    return bytes(out)


def module(type_sigs, funcs, bodies, export, memory_pages=256, max_pages=32768):
    def vec(items):
        return _uleb(len(items)) + b"".join(items)

    # 1 type
    types = []
    for params, results in type_sigs:
        t = b"\x60" + _uleb(len(params)) + b"".join(bytes([p]) for p in params)
        t += _uleb(len(results)) + b"".join(bytes([r]) for r in results)
        types.append(t)
    sec1 = vec(types)
    # 3 function
    sec3 = vec([_uleb(i) for i in funcs])
    # 5 memory
    sec5 = vec([b"\x01" + _uleb(memory_pages) + _uleb(max_pages)])
    # 7 export
    exps = []
    for i, (name, kind, idx) in enumerate(export):
        nb = name.encode()
        exps.append(_uleb(len(nb)) + nb + bytes([kind]) + _uleb(idx))
    sec7 = vec(exps)
    # 10 code
    codes = []
    for b in bodies:
        codes.append(_uleb(len(b)) + b)
    sec10 = vec(codes)

    out = bytearray(b"\x00asm\x01\x00\x00\x00")
    for sid, sec in ((1, sec1), (3, sec3), (5, sec5), (7, sec7), (10, sec10)):
        out += bytes([sid]) + _uleb(len(sec)) + sec
    return bytes(out)


# ---------------------------------------------------------------- matmul(hin, hinlen, w, b, out, houtlen)
# params: 0 hin, 1 hinlen, 2 w, 3 b, 4 out, 5 houtlen
# locals: 6 i, 7 j, 8 v(f32), 9 rowptr, 10 acc(i32 for addresses)
def matmul_body():
    code = bytearray()
    # i = 0
    code += i32_const(0) + local_set(6)
    code += block() + loop()
    code += local_get(6) + local_get(5) + I32_GE_S + br_if(1)   # if i >= houtlen break
    # v = b[i]
    code += local_get(3) + local_get(6) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD + local_set(8)
    # rowptr = w + i*hinlen*4
    code += local_get(2) + local_get(6) + local_get(1) + I32_MUL + i32_const(4) + I32_MUL + I32_ADD
    code += local_set(9)
    # j = 0
    code += i32_const(0) + local_set(7)
    code += block() + loop()
    code += local_get(7) + local_get(1) + I32_GE_S + br_if(1)
    # v += rowptr[j] * hin[j]
    code += local_get(8)
    code += local_get(9) + local_get(7) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD
    code += local_get(0) + local_get(7) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD
    code += F32_MUL + F32_ADD
    code += local_set(8)
    code += local_get(7) + i32_const(1) + I32_ADD + local_set(7) + br(0)
    code += end() + end()
    # out[i] = v
    code += local_get(4) + local_get(6) + i32_const(4) + I32_MUL + I32_ADD + local_get(8) + F32_STORE
    code += local_get(6) + i32_const(1) + I32_ADD + local_set(6) + br(0)
    code += end() + end()
    code += end()
    return body(None, [(1, I32), (1, I32), (1, F32), (2, I32)], bytes(code))


# ---------------------------------------------------------------- matmul_batch
# params: 0 hin, 1 n, 2 hinlen, 3 w, 4 b, 5 out, 6 houtlen
# locals: 7 k, 8 i, 9 j, 10 v(f32), 11 rowptr, 12 srcptr, 13 dstptr
def matmul_batch_body():
    code = bytearray()
    code += i32_const(0) + local_set(7)                     # k = 0
    code += block() + loop()
    code += local_get(7) + local_get(1) + I32_GE_S + br_if(1)
    # srcptr = hin + k*hinlen*4
    code += local_get(0) + local_get(7) + local_get(2) + I32_MUL + i32_const(4) + I32_MUL + I32_ADD
    code += local_set(12)
    # dstptr = out + k*houtlen*4
    code += local_get(5) + local_get(7) + local_get(6) + I32_MUL + i32_const(4) + I32_MUL + I32_ADD
    code += local_set(13)
    code += i32_const(0) + local_set(8)                     # i = 0
    code += block() + loop()
    code += local_get(8) + local_get(6) + I32_GE_S + br_if(1)
    code += local_get(4) + local_get(8) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD + local_set(10)
    code += local_get(3) + local_get(8) + local_get(2) + I32_MUL + i32_const(4) + I32_MUL + I32_ADD
    code += local_set(11)
    code += i32_const(0) + local_set(9)                     # j = 0
    code += block() + loop()
    code += local_get(9) + local_get(2) + I32_GE_S + br_if(1)
    code += local_get(10)
    code += local_get(11) + local_get(9) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD
    code += local_get(12) + local_get(9) + i32_const(4) + I32_MUL + I32_ADD + F32_LOAD
    code += F32_MUL + F32_ADD + local_set(10)
    code += local_get(9) + i32_const(1) + I32_ADD + local_set(9) + br(0)
    code += end() + end()
    code += local_get(13) + local_get(8) + i32_const(4) + I32_MUL + I32_ADD + local_get(10) + F32_STORE
    code += local_get(8) + i32_const(1) + I32_ADD + local_set(8) + br(0)
    code += end() + end()
    code += local_get(7) + i32_const(1) + I32_ADD + local_set(7) + br(0)
    code += end() + end()
    code += end()
    return body(None, [(1, I32), (1, I32), (1, I32), (1, F32), (3, I32)], bytes(code))


def build():
    sig6 = ([I32] * 6, [])
    sig7 = ([I32] * 7, [])
    return module(
        [sig6, sig7],
        [0, 1],
        [matmul_body(), matmul_batch_body()],
        export=[("memory", 2, 0), ("matmul", 0, 0), ("matmul_batch", 0, 1)],
        memory_pages=256,
        max_pages=32768,
    )


if __name__ == "__main__":
    out = Path(__file__).parent / "matmul.wasm"
    data = build()
    out.write_bytes(data)
    print(f"wrote {out}  ({len(data)} bytes, hand-encoded)")
