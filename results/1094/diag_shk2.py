#!/usr/bin/env python3
import ctypes, struct, pathlib, sys, collections
sys.path.insert(0, "/home/q/Development/Projects/nemochonk-16g")
ROOT = pathlib.Path("/home/q/Development/Projects/nemochonk-16g")
P = ROOT / "models/nemochonk-nano-95b-mxfp4-v7.nc16"
f = open(P,'rb'); hdr = f.read(4096)
dt_off = struct.unpack_from("<Q", hdr, 104)[0]; dt_count = struct.unpack_from("<I", hdr, 128)[0]
f.seek(dt_off); blob = f.read(dt_count*128)
tensors = []
for i in range(dt_count):
    d = blob[i*128:(i+1)*128]
    name = d[:64].split(b"\0")[0].decode()
    shape = struct.unpack_from("<4I", d, 88)
    ndim, dtype, codec, r0 = struct.unpack_from("<4B", d, 104)
    tid, tflags = struct.unpack_from("<HH", d, 108)
    if codec == 5:
        tensors.append((name, shape[0], shape[1], tflags, tid))
print("SHK2 dense tensors:", len(tensors))
lib = ctypes.CDLL(str(ROOT/"runtime/build/libnc16_v7_npu_repack.so"))
lib.nc16_v7_repack_open.argtypes=[ctypes.c_char_p, ctypes.c_int]; lib.nc16_v7_repack_open.restype=ctypes.c_void_p
lib.nc16_v7_repack_close.argtypes=[ctypes.c_void_p]
lib.nc16_v7_decode_dense_bf16.argtypes=[ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
lib.nc16_v7_decode_dense_bf16.restype=ctypes.c_int
lib.nc16_v7_diag_reset.argtypes=[]; lib.nc16_v7_diag_get.argtypes=[ctypes.POINTER(ctypes.c_uint64)]
lib.nc16_v7_repack_last_error.restype=ctypes.c_char_p
ctx = lib.nc16_v7_repack_open(str(P).encode(), 28)
assert ctx
max_elems = max(n*k for _,n,k,_,_ in tensors)
buf = (ctypes.c_uint16 * max_elems)()
summary = collections.defaultdict(lambda: {"n":0, "esc":0, "syms":0, "max_bits":0, "max_wi":0, "maxK":0, "names":[]})
bad = []
for name, N, K, flags, tid in tensors:
    lib.nc16_v7_diag_reset()
    on=ctypes.c_uint32(); ok=ctypes.c_uint32()
    rc = lib.nc16_v7_decode_dense_bf16(ctx, name.encode(), buf, max_elems, ctypes.byref(on), ctypes.byref(ok))
    if rc != 0:
        print("DECODE FAIL", name, rc, lib.nc16_v7_repack_last_error()); break
    out = (ctypes.c_uint64 * 9)()
    lib.nc16_v7_diag_get(out)
    sh = flags & 3
    key = (sh, N, K)
    s = summary[key]; s["n"]+=1; s["esc"]+=int(out[2]); s["syms"]+=int(out[1]); s["max_bits"]=max(s["max_bits"],int(out[6])); s["max_wi"]=max(s["max_wi"],int(out[7])); s["maxK"]=max(s["maxK"],K)
    if out[2] > 0:
        bad.append((name, N, K, flags, int(out[2]), int(out[1]), int(out[6])))
lib.nc16_v7_repack_close(ctx)
for key, s in sorted(summary.items()):
    print(f"shift={key[0]} N={key[1]:5d} K={key[2]:4d} count={s['n']:3d} esc_hits={s['esc']} syms={s['syms']} max_bits={s['max_bits']} max_s1_words={s['max_wi']} (<=1152? {s['max_wi']<=1152})")
print("tensors with escapes:", len(bad))
for b in bad[:20]: print("  ESC", b)
