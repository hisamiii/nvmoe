#!/usr/bin/env python3
import struct, pathlib, collections, numpy as np
P = pathlib.Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16")
f = open(P, "rb")
hdr = f.read(4096)
def u32(off): return struct.unpack_from("<I", hdr, off)[0]
def u64(off): return struct.unpack_from("<Q", hdr, off)[0]
print("ver", u32(8), "n_layers", u32(48), "n_moe", u32(52), "n_experts", u32(56))
tt_off, tt_bytes, tt_count, flags = struct.unpack_from("<QQII", hdr, 80)
dt_off, dd_off, dd_bytes, dt_count = struct.unpack_from("<QQQI", hdr, 104)
et_off, ed_off, ed_bytes, et_count = struct.unpack_from("<QQQI", hdr, 136)
print(f"flags={flags:#x} tables={tt_count} dense_toc={dt_count} expert_toc={et_count} expert_data={ed_bytes} ({ed_bytes/2**30:.3f} GiB)")

cur = tt_off
tables = {}
for i in range(tt_count):
    f.seek(cur); th = f.read(32)
    magic, codec, tid, meta_b, lut_b, crc = struct.unpack("<IHHIII", th[:20])
    body = f.read(meta_b + lut_b)
    tables[tid] = (codec, meta_b, lut_b, body)
    cur += (32 + meta_b + lut_b + 63) & ~63
print("table codecs:", collections.Counter((c[0], c[1], c[2]) for c in tables.values()))
# Inspect SHK2 tables for bit31 escapes
for tid, (codec, meta_b, lut_b, body) in sorted(tables.items()):
    if codec == 1:
        lut = np.frombuffer(body[meta_b:meta_b+lut_b], dtype=np.uint32)
        esc = int(np.count_nonzero(lut & 0x80000000))
        nb = ((lut >> 16) & 0xF)
        print(f"  SHK2 tid={tid} meta={meta_b} lut={lut_b} bit31_esc={esc}/2048 nb[min,max]=[{nb.min()},{nb.max()}]")
    elif codec == 2:
        lut = np.frombuffer(body[meta_b:meta_b+lut_b], dtype=np.uint16)
        tot = (lut >> 12) & 0xF
        print(f"  HUF tid={tid} meta={meta_b} lut={lut_b} tot[min,max]=[{tot.min()},{tot.max()}]")
# dense toc
desc_sz = 128
f.seek(dt_off); blob = f.read(dt_count * desc_sz)
names = []
for i in range(dt_count):
    d = blob[i*desc_sz:(i+1)*desc_sz]
    name = d[:64].split(b"\0")[0].decode()
    foff, rawb = struct.unpack_from("<QQ", d, 64)
    s0b, s1b = struct.unpack_from("<II", d, 80)
    shape = struct.unpack_from("<4I", d, 88)
    ndim, dtype, codec, r0 = struct.unpack_from("<4B", d, 104)
    tid, tflags, crc, s1off, s2b = struct.unpack_from("<HHIII", d, 108)
    names.append((name, foff, rawb, s0b, s1b, shape, ndim, dtype, codec, tid, tflags, crc, s1off, s2b))
print("dense codecs:", collections.Counter(x[8] for x in names))
print("dense flags:", collections.Counter(x[10] for x in names))
print("dense table ids:", collections.Counter(x[9] for x in names if x[8]==5))
print("total dense packed bytes:", sum((x[12] + x[4] + x[13]) if x[8] else x[3] for x in names)/2**30, "GiB")
for x in names:
    if x[8] == 5:
        name, foff, rawb, s0b, s1b, shape, ndim, dtype, codec, tid, tflags, crc, s1off, s2b = x
        blen = 1 if (tflags & 3)==0 else (shape[0] if (tflags&3)==1 else shape[1])
        print(f"  SHK2 {name:46s} shape={shape[:ndim]} N={shape[0]} K={shape[1]} flags={tflags:#06x} tid={tid} s0={s0b} s1={s1b} s1off={s1off} s2={s2b} raw={rawb/1e6:.2f}MB filesz={( (s1off) + (s2b if s2b else 0))/1e6:.2f}")
