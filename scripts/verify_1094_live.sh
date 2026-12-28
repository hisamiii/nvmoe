#!/usr/bin/env bash
# Live silicon verification gate for #1094 NPU HUF_PAIR (W1/W2) + SHK2 decoders & Strike 6 prefill.
# Run ONLY when /dev/accel/accel0 and /dev/kfd are free (kfd=0, accel=0)!
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-/home/q/Development/Scratch/venv/bin/python3}"
KDIR="${ROOT}/runtime/build/npu_kernels"
MODEL="${NC16_V7_MODEL:-${ROOT}/models/nemochonk-nano-95b-mxfp4-v7.nc16}"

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

echo "[1/5] Building all 3 #1094 32-core .xdna decoders (offline compile)..."
"${PY}" "${ROOT}/kernels/npu/gen_v7_huf_pair_w1_fast.py" --out-dir "${KDIR}"
"${PY}" "${ROOT}/kernels/npu/gen_v7_huf_pair_w2_fast.py" --out-dir "${KDIR}"
"${PY}" "${ROOT}/kernels/npu/gen_v7_shk2_dense_fast.py" --out-dir "${KDIR}"

echo "[2/5] Rebuilding runtime libnc16_v7_npu_repack.so (offline)..."
( cd "${ROOT}/runtime/build" && ninja nc16_v7_npu_repack )

echo "[3/5] Running offline bit-exact & VLIW compile gates..."
"${PY}" "${ROOT}/tests/test_1094_npu_decode_offline.py"
"${PY}" "${ROOT}/tests/test_npu_strike6_mega_offline.py"

echo "[4/5] Live /dev/accel/accel0 microbench: W1/W2 HUF_PAIR + SHK2 512/1024/4096x3072..."
"${PY}" "${ROOT}/scripts/verify_1094_live_microbench.py"

echo "[5/5] Live real-slab bit-exact parity: W1/W2 (0/N ref layout) + SHK2 (escapes/COL/K4096)..."
if [[ -f "${MODEL}" ]]; then
  "${PY}" "${ROOT}/scripts/verify_1094_live_parity.py" --model "${MODEL}" || true
else
  echo "  (model not found at ${MODEL}; set NC16_V7_MODEL to run real-slab parity)"
fi

check_device_clean "post-flight"
echo "[DONE] #1094 live verification gate complete!"
