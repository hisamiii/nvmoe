#!/usr/bin/env python3
"""Probe HAL allocation breakdown + RAM budget without running decode."""
import sys, os
sys.path.insert(0, '.')
from engine.config import DEFAULT_NC16_PATH, DEFAULT_HSACO_DIR
from engine.model_engine import NemoChonkEngine

# instrument the clamp to see init-time inputs
_orig = NemoChonkEngine._compute_safe_cache_bytes
def _patched(self, requested_gib):
    r = _orig(self, requested_gib)
    excl = set()
    if self._exclude_output_weight_from_dense:
        excl.add("output.weight")
    if self._exclude_w2_from_dense:
        excl |= self._k1_w2_excluded_names
    if self._exclude_shk2_from_dense:
        excl |= self._k1_shk2_excluded_names
    dg = (self.archive.estimate_dense_pool_bytes(exclude_tensors=excl if excl else None) / 1024**3
          if self.archive is not None else 0.0)
    print(f"[clamp] requested={requested_gib} dense_gib={dg:.3f} "
          f"zskip_hal={self._k1_zskip_hal_bytes/1024**3:.3f} "
          f"pen_hal={self._penumbra_hal_bytes/1024**3:.3f} "
          f"excl_w2={self._exclude_w2_from_dense} -> cap={r[0]/1024**3:.3f} GiB slot={r[1]}", flush=True)
    return r
NemoChonkEngine._compute_safe_cache_bytes = _patched

cache_gib = float(sys.argv[1]) if len(sys.argv) > 1 else 10.5
model = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT_NC16_PATH)

eng = NemoChonkEngine(
    nc16_path=model,
    backend='loom_gpu',
    expert_cache_gib=cache_gib,
    hsaco_dir=str(DEFAULT_HSACO_DIR),
)
vm, hal, tot = eng.total_ram_gib()
print(f"cache_gib={cache_gib} VmRSS={vm:.3f} HAL={hal:.3f} total={tot:.3f} cap=16.00")
print(f"hal total_allocated_bytes={eng.hal.total_allocated_bytes} ({eng.hal.total_allocated_bytes/1024**3:.3f} GiB)")
for name in ["_dsa_hot_kv_buf", "_vk_ws_buf", "_penumbra_buf", "_k1_zskip_buf", "_k1_shk2_buf",
             "_param_f32_buf", "_ws_buf", "_gdp_state_buf", "_ablit_buf", "_cs_buf", "_k1_aux_buf",
             "dense_buf"]:
    b = getattr(eng, name, None)
    if b is not None:
        try:
            print(f"  {name}: {b.nbytes/1024**3:.3f} GiB" if hasattr(b, 'nbytes') else f"  {name}: {b}")
        except Exception as e:
            print(f"  {name}: <err {e}>")
# cache capacity
print(f"cache_capacity_bytes={getattr(eng, 'cache_capacity_bytes', None)}")
# clamp internals
excl = set()
if eng._exclude_output_weight_from_dense:
    excl.add("output.weight")
if eng._exclude_w2_from_dense:
    excl |= eng._k1_w2_excluded_names
if eng._exclude_shk2_from_dense:
    excl |= eng._k1_shk2_excluded_names
print(f"excl sizes: total={len(excl)} w2={len(eng._k1_w2_excluded_names)} shk2={len(eng._k1_shk2_excluded_names)}")
dg = eng.archive.estimate_dense_pool_bytes(exclude_tensors=excl if excl else None) / 1024**3
dg_full = eng.archive.estimate_dense_pool_bytes(exclude_tensors=None) / 1024**3
print(f"dense_gib excl={dg:.3f} full={dg_full:.3f}")
print(f"k1_zskip_hal={eng._k1_zskip_hal_bytes/1024**3:.3f} k1_shk2_hal={eng._k1_shk2_hal_bytes/1024**3:.3f}")
cap_bytes, slot_bytes = eng._compute_safe_cache_bytes(11.0)
print(f"recompute cap_bytes={cap_bytes/1024**3:.3f} GiB slot_bytes={slot_bytes}")
vm, hal, tot = eng.total_ram_gib()
vm, hal, tot = eng.total_ram_gib()
ok = tot <= 16.0
print(f"FITS: {ok} (total={tot:.3f})")
eng.close()
