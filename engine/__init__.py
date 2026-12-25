"""NemoChonk-Nano-95B-A7B 16 GiB Bit-Exact Local Inference Engine."""

from .config import (
    HARD_RSS_CAP_GIB,
    MAX_DENSE_RAM_GIB,
    ModelConfig,
    SublayerSpec,
    parse_layer_schedule,
    process_rss_gib,
    process_hwm_gib,
)

__all__ = [
    "HARD_RSS_CAP_GIB",
    "MAX_DENSE_RAM_GIB",
    "ModelConfig",
    "SublayerSpec",
    "parse_layer_schedule",
    "process_rss_gib",
    "process_hwm_gib",
]
