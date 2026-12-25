# nemochonk-serve Flight Soak Scorecard (PASS)

- timestamp: `2026-12-25T19:48:50Z`
- backend: `ctypes`
- base_url: `http://127.0.0.1:39839`

## Gates

| Gate | Result |
| --- | :---: |
| `health_endpoint` | PASS |
| `models_endpoint` | PASS |
| `metrics_endpoint` | PASS |
| `prefill_b64_ok` | PASS |
| `prefill_b256_ok` | PASS |
| `prefill_b4096_ok` | PASS |
| `tool_call_prefill_ok` | PASS |
| `multi_turn_turn1_ok` | PASS |
| `multi_turn_turn2_ok` | PASS |
| `prefix_cache_hit_detected` | PASS |
| `decode_64tok_ok` | PASS |
| `decode_tok_s_positive` | PASS |
| `bit_exactness` | PASS |
| `determinism` | PASS |
| `sse_json_parity` | PASS |
| `rss_within_cap` | PASS |
| `swap_zero` | PASS |
| `stray_procs_zero` | PASS |
| `metrics_telemetry_fields` | PASS |

## Phase Details

```json
{
  "endpoints": {
    "health": {
      "status": "ok",
      "model_id": "nemochonk-nano-95b-a7b",
      "version": "0.2.0-serve-unify",
      "backend": "ctypes",
      "ctypes_runtime": true,
      "radix_cache_active": true,
      "gdp_ring_active": true,
      "handoff_active": true,
      "active_requests": 0,
      "total_requests": 0,
      "vm_rss_gib": 0.0766,
      "vm_hwm_gib": 0.0766,
      "vm_swap_kib": 0,
      "rss_cap_gib": 16.0,
      "rss_within_cap": true,
      "swap_zero": true,
      "peak_rss_gib": 0.0752,
      "radix_stats": {
        "inserts": 0,
        "dedup_hits": 0,
        "lookup_calls": 0,
        "prefix_hits": 0,
        "prefix_misses": 0,
        "restores": 0,
        "evictions": 0,
        "crc_errors": 0,
        "tokens_skipped": 0,
        "resident_bytes": 344,
        "peak_resident_bytes": 344,
        "cached_checkpoints": 0,
        "total_nodes": 1
      },
      "gdp_ring_stats": {
        "spec_steps_begun": 0,
        "draft_tokens_recorded": 0,
        "fast_path_commits": 0,
        "rollbacks": 0,
        "rollback_zero_accept": 0,
        "replay_steps_total": 0,
        "anchor_bytes": 31653888,
        "delta_ring_bytes": 14254080,
        "total_ram_bytes": 45907968,
        "last_rollback_ms": 0.0,
        "total_rollback_ms": 0.0
      }
    },
    "models": {
      "object": "list",
      "data": [
        {
          "id": "nemochonk-nano-95b-a7b",
          "object": "model",
          "created": 1798228130,
          "owned_by": "nemochonk-16g",
          "max_model_len": 1048576
        }
      ]
    }
  },
  "prefill_sweep": {
    "64": {
      "target_tokens": 64,
      "actual_prompt_tokens": 79,
      "ok": true,
      "ttft_ms": 46.282,
      "prefill_tok_s": 21806.9,
      "error": null
    },
    "256": {
      "target_tokens": 256,
      "actual_prompt_tokens": 264,
      "ok": true,
      "ttft_ms": 44.198,
      "prefill_tok_s": 43996.4,
      "error": null
    },
    "4096": {
      "target_tokens": 4096,
      "actual_prompt_tokens": 4044,
      "ok": true,
      "ttft_ms": 129.171,
      "prefill_tok_s": 49192.5,
      "error": null
    }
  },
  "tool_call_prefill": {
    "ok": true,
    "ttft_ms": 47.929,
    "tool_calls": [],
    "finish_reason": "length"
  },
  "multi_turn": {
    "turn1": {
      "ok": true,
      "ttft_ms": 50.044,
      "cached": 1
    },
    "turn2": {
      "ok": true,
      "ttft_ms": 39.556,
      "cached": 534,
      "prefix_hit": true
    }
  },
  "decode_64": {
    "ok": true,
    "completion_tokens": 64,
    "decode_tok_s": 28.161,
    "total_ms": 2313.69,
    "nc16_stats": {
      "ttft_ms": 2.54,
      "prefill_ms": 2.54,
      "prefill_tok_s": 3542.7,
      "decode_ms": 2308.333,
      "decode_tok_s": 27.726,
      "uring_wait_ms": 12.844,
      "spec_prefetch_hit_pct": 0.3281,
      "draft_acceptance_tau": 0.0,
      "draft_tokens": 0,
      "draft_accepted": 0,
      "prefix_cache_hit": false,
      "cached_tokens": 0,
      "npu_prefill_used": true,
      "handoff_ms": 0.0,
      "total_ms": 2311.597,
      "peak_rss_gib": 0.0773,
      "vm_swap_kib": 0
    }
  },
  "bit_exactness": {
    "match": true,
    "server_tokens": 32,
    "reference_tokens": 32
  },
  "memory": {
    "vm_rss_gib": 0.0773,
    "vm_hwm_gib": 0.0773,
    "peak_rss_gib": 0.0773,
    "vm_swap_kib": 0,
    "peak_swap_kib": 0,
    "cap_gib": 16.0,
    "within_cap": true,
    "swap_zero": true
  },
  "stray_procs": 0,
  "metrics_final": {
    "model_id": "nemochonk-nano-95b-a7b",
    "version": "0.2.0-serve-unify",
    "backend": "ctypes",
    "timestamp": 1798228138.326565,
    "uptime_s": 8.2,
    "memory": {
      "vm_rss_gib": 0.0773,
      "vm_hwm_gib": 0.0773,
      "peak_rss_gib": 0.0773,
      "vm_swap_kib": 0,
      "peak_swap_kib": 0,
      "cap_gib": 16.0,
      "within_cap": true,
      "swap_zero": true
    },
    "requests": {
      "total_requests": 12,
      "total_errors": 0,
      "uptime_s": 8.2,
      "requests_in_window": 12,
      "ttft_ms": {
        "mean": 10.664,
        "p50": 3.26,
        "p95": 82.269,
        "min": 1.177,
        "max": 82.269
      },
      "prefill_tok_s": {
        "mean": 43487.4,
        "p50": 21806.9
      },
      "decode_tok_s": {
        "mean": 27.823,
        "p50": 27.852,
        "min": 27.548,
        "max": 27.956
      },
      "uring_wait_ms": {
        "mean": 3.612,
        "p50": 3.211,
        "total": 43.347
      },
      "spec_prefetch_hit_pct": {
        "mean": 0.3151,
        "p50": 0.3125
      },
      "draft_acceptance_tau": {
        "mean": 0.0,
        "p50": 0.0
      },
      "prefix_cache_hit_rate": 0.0833,
      "npu_prefill_rate": 1.0,
      "total_prompt_tokens": 5911,
      "total_generated_tokens": 216,
      "total_cached_tokens": 546
    },
    "backend_totals": {
      "total_prefill_tokens": 5911,
      "total_decode_tokens": 216,
      "total_uring_wait_ms": 43.347,
      "spec_prefetch_issued": 432,
      "spec_prefetch_hit": 138,
      "spec_prefetch_hit_pct": 0.3194,
      "draft_tokens": 0,
      "draft_accepted": 0,
      "draft_acceptance_tau": 0.0,
      "prefix_cache_entries": 6
    },
    "components": {
      "radix_prefix_cache": {
        "inserts": 0,
        "dedup_hits": 0,
        "lookup_calls": 0,
        "prefix_hits": 0,
        "prefix_misses": 0,
        "restores": 0,
        "evictions": 0,
        "crc_errors": 0,
        "tokens_skipped": 0,
        "resident_bytes": 344,
        "peak_resident_bytes": 344,
        "cached_checkpoints": 0,
        "total_nodes": 1,
        "ram_hits": 0,
        "ssd_spill_hits": 0,
        "spills_to_ssd": 0,
        "ssd_restores": 0,
        "ssd_evictions": 0,
        "ssd_bytes_used": 0,
        "spilled_checkpoints": 0,
        "raw_gdp_resident": 0,
        "stored_gdp_resident": 0,
        "edge_splits": 0,
        "zero_copy_forks": 0,
        "kv_cow_copies": 0,
        "kv_pages_freed": 0,
        "compress_ms": 0.0,
        "decompress_ms": 0.0,
        "spill_write_ms": 0.0,
        "spill_read_ms": 0.0
      },
      "gdp_spec_ring": {
        "spec_steps_begun": 0,
        "draft_tokens_recorded": 0,
        "fast_path_commits": 0,
        "rollbacks": 0,
        "rollback_zero_accept": 0,
        "replay_steps_total": 0,
        "anchor_bytes": 31653888,
        "delta_ring_bytes": 14254080,
        "total_ram_bytes": 45907968,
        "last_rollback_ms": 0.0,
        "total_rollback_ms": 0.0,
        "state_bytes": 31653888
      },
      "npu_gpu_handoff": {
        "handoff_count": 0,
        "total_handoff_ms": 0.0,
        "avg_handoff_ms": 0.0
      }
    }
  }
}
```