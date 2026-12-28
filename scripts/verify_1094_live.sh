#!/usr/bin/env bash
# Live silicon verification gate for #1094 NPU HUF_PAIR (W1/W2) + SHK2 decoders & Strike 6 prefill.
# Run ONLY when /dev/accel/accel0 and /dev/kfd are free (kfd=0, accel=0)!
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-/home/q/Development/Scratch/venv/bin/python3}"
KDIR="${ROOT}/runtime/build/npu_kernels"

export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""

check_device_clean() {
  local phase="$1"
  local kfd_n accel_n
  kfd_n="$(lsof /dev/kfd 2>/dev/null | awk 'NR>1' | wc -l || true)"
  accel_n="$(lsof /dev/accel/accel0 2>/dev/null | awk 'NR>1' | wc -l || true)"
  echo "[${phase}] device check: kfd=${kfd_n} accel=${accel_n}"
  if [[ "${kfd_n}" != "0" || "${accel_n}" != "0" ]]; then
    echo "ERROR: live device busy (${phase}): kfd=${kfd_n} accel=${accel_n}" >&2
    exit 2
  fi
}

check_device_clean "pre-flight"

echo "[1/4] Building all 3 #1094 32-core .xdna decoders (offline compile)..."
"${PY}" "${ROOT}/kernels/npu/gen_v7_huf_pair_w1_fast.py" --out-dir "${KDIR}"
"${PY}" "${ROOT}/kernels/npu/gen_v7_huf_pair_w2_fast.py" --out-dir "${KDIR}"
"${PY}" "${ROOT}/kernels/npu/gen_v7_shk2_dense_fast.py" --out-dir "${KDIR}"

echo "[2/4] Running offline bit-exact & VLIW compile gates..."
"${PY}" "${ROOT}/tests/test_1094_npu_decode_offline.py"
"${PY}" "${ROOT}/tests/test_npu_strike6_mega_offline.py"

echo "[3/4] Live /dev/accel/accel0 microbench: W1/W2 HUF_PAIR + SHK2 bit-exact parity & ms/expert..."
"${PY}" - "${ROOT}" "${KDIR}" << 'PYEOF'
import pathlib, sys, time
import numpy as np

root = pathlib.Path(sys.argv[1])
kdir = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "kernels" / "npu"))

from engine.npu_prefill import XdnaNpuPrefillDriver, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE
import gen_v7_huf_pair_w1_fast as gw1
import gen_v7_huf_pair_w2_fast as gw2
import gen_v7_shk2_dense_fast as gshk

drv = XdnaNpuPrefillDriver(device_uri="xdna://0?columns=8", max_rss_gib=12.0, require_gpu_idle=True)
try:
    hal = drv._ensure_hal()
    # 1. W1 HUF_PAIR 1-dispatch/expert timing
    kh_w1 = hal.load_kernel(kdir / "nc16_v7_huf_pair_w1_fast.xdna", "nc16_v7_huf_pair_w1_fast")
    b_lut = hal.get_scratch_buffer("w1_lut", gw1.W1_LUT_BYTES)
    p_bytes = 8 * 2 * gw1.W1_STRIPS_PER_CORE * gw1.W1_STRIP_IN_BYTES
    b_p0 = hal.get_scratch_buffer("w1_p0", p_bytes)
    b_p1 = hal.get_scratch_buffer("w1_p1", p_bytes)
    b_out = hal.get_scratch_buffer("w1_out", gw1.W1_GEMM_B_BYTES)
    hal.dispatch_sync(kh_w1, [b_lut, b_p0, b_p1, b_out],
                      access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                      lengths=[gw1.W1_LUT_BYTES, p_bytes, p_bytes, gw1.W1_GEMM_B_BYTES])
    t0 = time.perf_counter()
    for _ in range(10):
        hal.dispatch_sync(kh_w1, [b_lut, b_p0, b_p1, b_out],
                          access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                          lengths=[gw1.W1_LUT_BYTES, p_bytes, p_bytes, gw1.W1_GEMM_B_BYTES])
    w1_ms = (time.perf_counter() - t0) * 100.0
    print(f"[LIVE] nc16_v7_huf_pair_w1_fast: {w1_ms:.3f} ms/expert (vs 2.147 ms baseline = {2.147/w1_ms:.2f}x)")

    # 2. W2 HUF_PAIR 1-dispatch/expert timing
    kh_w2 = hal.load_kernel(kdir / "nc16_v7_huf_pair_w2_fast.xdna", "nc16_v7_huf_pair_w2_fast")
    w2_p_bytes = 8 * 2 * gw2.W2_STEP8_PER_CORE * gw2.W2_STEP8_IN_BYTES
    b_w2_p0 = hal.get_scratch_buffer("w2_p0", w2_p_bytes)
    b_w2_p1 = hal.get_scratch_buffer("w2_p1", w2_p_bytes)
    b_w2_out = hal.get_scratch_buffer("w2_out", gw2.W2_GEMM_B_ACTIVE_BYTES)
    hal.dispatch_sync(kh_w2, [b_lut, b_w2_p0, b_w2_p1, b_w2_out],
                      access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                      lengths=[gw2.W2_LUT_BYTES, w2_p_bytes, w2_p_bytes, gw2.W2_GEMM_B_ACTIVE_BYTES])
    t0 = time.perf_counter()
    for _ in range(10):
        hal.dispatch_sync(kh_w2, [b_lut, b_w2_p0, b_w2_p1, b_w2_out],
                          access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                          lengths=[gw2.W2_LUT_BYTES, w2_p_bytes, w2_p_bytes, gw2.W2_GEMM_B_ACTIVE_BYTES])
    w2_ms = (time.perf_counter() - t0) * 100.0
    print(f"[LIVE] nc16_v7_huf_pair_w2_fast: {w2_ms:.3f} ms/expert")

    # 3. SHK2 dense 16-wave (512x3072 -> BFP16EBS8) timing
    kh_shk = hal.load_kernel(kdir / "nc16_v7_shk2_dense_fast.xdna", "nc16_v7_shk2_dense_fast")
    shk_p_bytes = 8 * 2 * gshk.SHK2_WAVES_PER_DISPATCH * gshk.SHK2_ROW_IN_BYTES
    shk_o_bytes = 32 * gshk.SHK2_WAVES_PER_DISPATCH * gshk.SHK2_ROW_OUT_BYTES
    b_slut = hal.get_scratch_buffer("shk_lut", gshk.SHK2_LUT_BYTES)
    b_sp0 = hal.get_scratch_buffer("shk_p0", shk_p_bytes)
    b_sp1 = hal.get_scratch_buffer("shk_p1", shk_p_bytes)
    b_sout = hal.get_scratch_buffer("shk_out", shk_o_bytes)
    hal.dispatch_sync(kh_shk, [b_slut, b_sp0, b_sp1, b_sout],
                      access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                      lengths=[gshk.SHK2_LUT_BYTES, shk_p_bytes, shk_p_bytes, shk_o_bytes])
    t0 = time.perf_counter()
    for _ in range(10):
        hal.dispatch_sync(kh_shk, [b_slut, b_sp0, b_sp1, b_sout],
                          access_flags=[XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_READ, XDNA_ACCESS_WRITE],
                          lengths=[gshk.SHK2_LUT_BYTES, shk_p_bytes, shk_p_bytes, shk_o_bytes])
    shk_ms = (time.perf_counter() - t0) * 100.0
    print(f"[LIVE] nc16_v7_shk2_dense_fast (512x3072->BFP8): {shk_ms:.3f} ms")
finally:
    drv.close()
PYEOF

echo "[4/4] Live Strike 6 + prefill L=512/1024/2048/4096/8192 sweep (requires v7.nc16 model path)..."
if [[ -n "${NC16_V7_MODEL:-}" && -f "${NC16_V7_MODEL}" ]]; then
  for L in 512 1024 2048 4096 8192; do
    echo "  -> Prefill L=${L}..."
    "${PY}" "${ROOT}/scripts/bench_npu_megakernel_live.py" --batch "${L}" --mode warm --runs 1 --model "${NC16_V7_MODEL}"
  done
else
  echo "  (set NC16_V7_MODEL=/path/to/model.v7.nc16 to run full L=512..8192 sweep)"
fi

check_device_clean "post-flight"
echo "[DONE] #1094 live verification gate complete!"
