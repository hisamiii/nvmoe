// Copyright 2026 NemoChonk-16G Contributors
// Pure hrx-loom 0.3.0 (iree_hal + libamdf) event-driven gfx1151 GPU HAL bridge.

#include "loom_gpu_hal.h"

#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/tooling/device_util.h"
#include "loom/tooling/execution/hal/runtime.h"

namespace {

thread_local std::string g_last_error;

void SetError(const std::string& msg) { g_last_error = msg; }

void SetStatusError(const char* prefix, iree_status_t status) {
  if (iree_status_is_ok(status)) return;
  char buf[1024];
  iree_host_size_t len = 0;
  if (iree_status_format(status, sizeof(buf), buf, &len)) {
    g_last_error = std::string(prefix) + ": " + std::string(buf, len);
  } else {
    g_last_error = std::string(prefix) + ": status=" +
                   std::to_string(static_cast<int>(iree_status_code(status)));
  }
  iree_status_ignore(status);
}

struct HalBuffer {
  iree_hal_buffer_t* buffer = nullptr;
  iree_hal_buffer_mapping_t mapping = {};
  void* host_ptr = nullptr;
  bool mapped = false;
  bool is_host_imported = false;
  uint64_t byte_length = 0;
  uint64_t alloc_length = 0;
};

struct ConstParamDesc {
  uint16_t offset = 0;
  uint16_t size = 0;
};

struct HalKernel {
  iree_hal_executable_t* executable = nullptr;
  iree_hal_executable_function_t function = {};
  uint32_t constant_byte_length = 0;
  uint16_t binding_count = 0;
  std::vector<ConstParamDesc> const_params;
  // NC16_DISPATCH_TALLY diagnostics: export name + IREE executable-local
  // function ordinal, so a host-side dispatch count can be compared against
  // NC16_HAL_PROFILE's (executable_id, ordinal) attribution.
  std::string dbg_name;
  uint32_t dbg_ordinal = 0;
};

struct HalExecutable {
  iree_hal_executable_t* executable = nullptr;
  std::vector<std::unique_ptr<HalKernel>> kernels;
};

struct Nc16ProfileSink {
  iree_hal_resource_t resource;
  uint64_t ts_freq_hz = 100000000ULL;
  uint64_t dropped = 0;
  std::map<std::pair<uint64_t, uint32_t>, std::string> fn_names;
  std::vector<iree_hal_profile_dispatch_event_t> events;
  std::vector<iree_hal_profile_queue_event_t> queue_events;
};

// NC16_DISPATCH_TALLY: host-side dispatch count keyed by the export name the
// runtime loaded, plus the IREE function ordinal. Independent of the device
// profiler, so it can confirm or refute an NC16_HAL_PROFILE attribution.
bool DispatchTallyEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("NC16_DISPATCH_TALLY");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return on;
}

std::map<std::string, uint64_t>& DispatchTally() {
  static std::map<std::string, uint64_t> t;
  return t;
}

// Ring of the last few host dispatches, in order, so the device profile's
// name attribution can be checked positionally against what the runtime
// actually requested.
std::vector<std::string>& DispatchTail() {
  static std::vector<std::string> t;
  return t;
}

uint64_t HostNowUs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// Host-side submit/wait cost, so a submission-bound loop is separable from GPU
// time without a profiler. Printed at close under NC16_HAL_IO_TIMING=1.
struct IoCounters {
  uint64_t submit_us = 0;
  uint64_t submits = 0;
  uint64_t wait_us = 0;
  uint64_t waits = 0;
};
IoCounters g_io;

// Bounded poll budget before falling back to the blocking semaphore wait.
// Default is 0: pure event-driven blocking, zero GPU spin-waits (hard
// invariant). Opt in with NC16_HAL_SPIN_US=<us> only when explicitly
// measuring the tradeoff; the 2 ms budget was worth -0.76% on warm K=1 p50
// (3/3 interleaved pairs) and is neutral on the 16-token verify_k loop, whose
// 2.9 ms waits turned out to be real GPU time rather than wakeup latency.
uint64_t SpinBudgetUs() {
  static const uint64_t us = [] {
    const char* v = std::getenv("NC16_HAL_SPIN_US");
    if (!v || v[0] == '\0') return uint64_t{0};
    return static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
  }();
  return us;
}

bool IoTimingEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("NC16_HAL_IO_TIMING");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return on;
}

static void Nc16ProfileSinkDestroy(iree_hal_profile_sink_t* base) {
  delete reinterpret_cast<Nc16ProfileSink*>(base);
}

static iree_status_t Nc16ProfileSinkBegin(
    iree_hal_profile_sink_t*, const iree_hal_profile_chunk_metadata_t*) {
  return iree_ok_status();
}

static iree_status_t Nc16ProfileSinkEnd(
    iree_hal_profile_sink_t*, const iree_hal_profile_chunk_metadata_t*,
    iree_status_code_t) {
  return iree_ok_status();
}

static iree_status_t Nc16ProfileSinkWrite(
    iree_hal_profile_sink_t* base,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_host_size_t iovec_count, const iree_const_byte_span_t* iovecs) {
  auto* s = reinterpret_cast<Nc16ProfileSink*>(base);
  s->dropped += metadata->dropped_record_count;
  if (iovec_count == 0) return iree_ok_status();
  std::vector<uint8_t> joined_buf;
  const uint8_t* data = iovecs[0].data;
  size_t len = iovecs[0].data_length;
  if (iovec_count > 1) {
    for (iree_host_size_t i = 0; i < iovec_count; ++i) {
      joined_buf.insert(joined_buf.end(), iovecs[i].data,
                        iovecs[i].data + iovecs[i].data_length);
    }
    data = joined_buf.data();
    len = joined_buf.size();
  }
  if (iree_string_view_equal(metadata->content_type,
                             IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES)) {
    const size_t n = len / sizeof(iree_hal_profile_device_record_t);
    const auto* recs =
        reinterpret_cast<const iree_hal_profile_device_record_t*>(data);
    for (size_t i = 0; i < n; ++i) {
      if (recs[i].timestamp_frequency_hz > 0) {
        s->ts_freq_hz = recs[i].timestamp_frequency_hz;
      }
    }
  } else if (iree_string_view_equal(
                 metadata->content_type,
                 IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS)) {
    size_t off = 0;
    while (off + sizeof(iree_hal_profile_executable_function_record_t) <= len) {
      iree_hal_profile_executable_function_record_t r;
      std::memcpy(&r, data + off, sizeof(r));
      if (r.record_length < sizeof(r) || off + r.record_length > len) break;
      std::string nm(reinterpret_cast<const char*>(data + off + sizeof(r)),
                     r.name_length);
      s->fn_names[{r.executable_id, r.function_ordinal}] = std::move(nm);
      off += r.record_length;
    }
  } else if (iree_string_view_equal(
                 metadata->content_type,
                 IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS)) {
    const size_t n = len / sizeof(iree_hal_profile_dispatch_event_t);
    const auto* recs =
        reinterpret_cast<const iree_hal_profile_dispatch_event_t*>(data);
    s->events.insert(s->events.end(), recs, recs + n);
  } else if (iree_string_view_equal(
                 metadata->content_type,
                 IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS)) {
    const size_t n = len / sizeof(iree_hal_profile_queue_event_t);
    const auto* recs =
        reinterpret_cast<const iree_hal_profile_queue_event_t*>(data);
    s->queue_events.insert(s->queue_events.end(), recs, recs + n);
  }
  return iree_ok_status();
}

static const iree_hal_profile_sink_vtable_t kNc16ProfileSinkVtable = {
    .destroy = Nc16ProfileSinkDestroy,
    .begin_session = Nc16ProfileSinkBegin,
    .write = Nc16ProfileSinkWrite,
    .end_session = Nc16ProfileSinkEnd,
};

struct HalContext {
  loom_run_hal_runtime_t rt = {};
  bool rt_init = false;
  iree_hal_pool_t* direct_io_pool = nullptr;
  const iree_hal_executable_target_t* exec_target = nullptr;
  iree_hal_semaphore_t* timeline_sem = nullptr;
  uint64_t next_signal = 0;
  uint64_t completed_signal = 0;
  iree_hal_command_buffer_t* active_cb = nullptr;
  std::vector<iree_hal_command_buffer_t*> inflight_cbs;
  std::unordered_set<HalBuffer*> buffers;
  std::unordered_set<HalExecutable*> executables;
  uint64_t total_allocated_bytes = 0;
  uint64_t total_imported_bytes = 0;
  bool profile_enabled = false;
  bool profile_all_subs = false;  // NC16_HAL_PROFILE=2: whole-run aggregate
  std::string profile_json_path;  // NC16_HAL_PROFILE_JSON=<path>
  Nc16ProfileSink* profile_sink = nullptr;
};

struct SubTimelineStats {
  uint64_t submission_id = 0;
  uint64_t min_start = 0;
  uint64_t max_end = 0;
  uint64_t union_busy_ticks = 0;
  uint64_t sum_ticks = 0;
  uint64_t intra_bubble_ticks = 0;
  uint64_t overlap_ticks = 0;
  uint64_t gap_before_ticks = 0;
  uint32_t dispatch_count = 0;
};

struct GapRecord {
  const char* kind = "intra_cb";
  uint64_t submission_id = 0;
  std::string prev_kernel;
  std::string next_kernel;
  uint64_t start_tick = 0;
  uint64_t end_tick = 0;
  double gap_us = 0.0;
};

std::string JsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char ch : in) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned int>(static_cast<unsigned char>(ch)));
          out += buf;
        } else {
          out.push_back(ch);
        }
        break;
    }
  }
  return out;
}

void ComputeTimelineStatsFromRecords(
    const nc16_hal_dispatch_record_t* records, uint32_t count,
    uint64_t ts_freq_hz, nc16_hal_profile_summary_t* out_summary,
    std::vector<SubTimelineStats>* out_subs) {
  std::memset(out_summary, 0, sizeof(*out_summary));
  out_summary->ts_freq_hz = ts_freq_hz;
  if (out_subs) out_subs->clear();
  if (!records || count == 0 || ts_freq_hz == 0) return;

  std::map<uint64_t, std::vector<uint32_t>> by_sub;
  for (uint32_t i = 0; i < count; ++i) {
    if (records[i].end_tick < records[i].start_tick) continue;
    by_sub[records[i].submission_id].push_back(i);
  }
  if (by_sub.empty()) return;

  const double tick_to_ms = 1000.0 / static_cast<double>(ts_freq_hz);
  uint64_t global_min_start = UINT64_MAX;
  uint64_t global_max_end = 0;
  uint64_t total_busy_ticks = 0;
  uint64_t total_sum_ticks = 0;
  uint64_t total_intra_bubble_ticks = 0;
  uint64_t total_overlap_ticks = 0;
  uint64_t total_valid_dispatches = 0;

  std::vector<SubTimelineStats> subs;
  subs.reserve(by_sub.size());

  for (const auto& kv : by_sub) {
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(kv.second.size());
    uint64_t sub_sum = 0;
    for (uint32_t idx : kv.second) {
      const auto& r = records[idx];
      intervals.emplace_back(r.start_tick, r.end_tick);
      sub_sum += (r.end_tick - r.start_tick);
    }
    std::sort(intervals.begin(), intervals.end());

    uint64_t cur_s = intervals[0].first;
    uint64_t cur_e = intervals[0].second;
    uint64_t sub_union = 0;
    for (size_t i = 1; i < intervals.size(); ++i) {
      if (intervals[i].first <= cur_e) {
        if (intervals[i].second > cur_e) cur_e = intervals[i].second;
      } else {
        sub_union += (cur_e - cur_s);
        cur_s = intervals[i].first;
        cur_e = intervals[i].second;
      }
    }
    sub_union += (cur_e - cur_s);

    const uint64_t sub_min = intervals.front().first;
    const uint64_t sub_max = cur_e;
    const uint64_t sub_span = sub_max - sub_min;
    const uint64_t sub_bubble = sub_span > sub_union ? (sub_span - sub_union) : 0;
    const uint64_t sub_overlap = sub_sum > sub_union ? (sub_sum - sub_union) : 0;

    if (sub_min < global_min_start) global_min_start = sub_min;
    if (sub_max > global_max_end) global_max_end = sub_max;
    total_busy_ticks += sub_union;
    total_sum_ticks += sub_sum;
    total_intra_bubble_ticks += sub_bubble;
    total_overlap_ticks += sub_overlap;
    total_valid_dispatches += static_cast<uint64_t>(intervals.size());

    SubTimelineStats st;
    st.submission_id = kv.first;
    st.min_start = sub_min;
    st.max_end = sub_max;
    st.union_busy_ticks = sub_union;
    st.sum_ticks = sub_sum;
    st.intra_bubble_ticks = sub_bubble;
    st.overlap_ticks = sub_overlap;
    st.dispatch_count = static_cast<uint32_t>(intervals.size());
    subs.push_back(st);
  }

  // Sort submissions by start tick to measure exact inter-CB GPU queue bubbles.
  std::sort(subs.begin(), subs.end(),
            [](const SubTimelineStats& a, const SubTimelineStats& b) {
              if (a.min_start != b.min_start) return a.min_start < b.min_start;
              return a.submission_id < b.submission_id;
            });

  uint64_t inter_cb_ticks = 0;
  uint64_t frontier_end = subs[0].max_end;
  for (size_t i = 1; i < subs.size(); ++i) {
    if (subs[i].min_start > frontier_end) {
      subs[i].gap_before_ticks = subs[i].min_start - frontier_end;
      inter_cb_ticks += subs[i].gap_before_ticks;
    }
    if (subs[i].max_end > frontier_end) {
      frontier_end = subs[i].max_end;
    }
  }

  out_summary->total_submissions = static_cast<uint64_t>(subs.size());
  out_summary->total_dispatches = total_valid_dispatches;
  out_summary->gpu_span_ms =
      global_max_end >= global_min_start
          ? static_cast<double>(global_max_end - global_min_start) * tick_to_ms
          : 0.0;
  out_summary->gpu_busy_ms = static_cast<double>(total_busy_ticks) * tick_to_ms;
  out_summary->sum_dispatches_ms =
      static_cast<double>(total_sum_ticks) * tick_to_ms;
  out_summary->intra_cb_bubble_ms =
      static_cast<double>(total_intra_bubble_ticks) * tick_to_ms;
  out_summary->inter_cb_bubble_ms =
      static_cast<double>(inter_cb_ticks) * tick_to_ms;
  out_summary->overlap_ms =
      static_cast<double>(total_overlap_ticks) * tick_to_ms;

  if (out_subs) *out_subs = std::move(subs);
}

int WriteProfileJson(const Nc16ProfileSink* s, const char* json_path) {
  if (!s || !json_path || !json_path[0]) return -1;
  std::vector<nc16_hal_dispatch_record_t> recs;
  recs.reserve(s->events.size());
  for (const auto& ev : s->events) {
    nc16_hal_dispatch_record_t r = {};
    r.submission_id = ev.submission_id;
    r.executable_id = ev.executable_id;
    r.function_ordinal = ev.function_ordinal;
    r.command_index = ev.command_index;
    r.workgroup_count[0] = ev.workgroup_count[0];
    r.workgroup_count[1] = ev.workgroup_count[1];
    r.workgroup_count[2] = ev.workgroup_count[2];
    r.start_tick = ev.start_tick;
    r.end_tick = ev.end_tick;
    recs.push_back(r);
  }
  nc16_hal_profile_summary_t sum = {};
  std::vector<SubTimelineStats> subs;
  ComputeTimelineStatsFromRecords(
      recs.data(), static_cast<uint32_t>(recs.size()), s->ts_freq_hz, &sum,
      &subs);
  sum.dropped_events = s->dropped;
  sum.host_submit_ms = static_cast<double>(g_io.submit_us) / 1000.0;
  sum.host_wait_ms = static_cast<double>(g_io.wait_us) / 1000.0;
  sum.host_submits = g_io.submits;
  sum.host_waits = g_io.waits;

  const double tick_to_ms =
      s->ts_freq_hz > 0 ? (1000.0 / static_cast<double>(s->ts_freq_hz)) : 0.0;
  const double tick_to_us = tick_to_ms * 1000.0;

  // Per-kernel (name + grid) aggregation and intra-CB gap collection.
  struct KernKey {
    std::string name;
    uint32_t gx = 0, gy = 0, gz = 0;
    bool operator<(const KernKey& o) const {
      if (name != o.name) return name < o.name;
      if (gx != o.gx) return gx < o.gx;
      if (gy != o.gy) return gy < o.gy;
      return gz < o.gz;
    }
  };
  struct KernAgg {
    uint64_t count = 0;
    double total_ms = 0.0;
    double min_us = 1e30;
    double max_us = 0.0;
  };
  std::map<KernKey, KernAgg> kagg;
  std::map<uint64_t, std::vector<size_t>> by_sub;
  for (size_t i = 0; i < s->events.size(); ++i) {
    const auto& ev = s->events[i];
    if (ev.end_tick < ev.start_tick) continue;
    by_sub[ev.submission_id].push_back(i);
    const auto it = s->fn_names.find({ev.executable_id, ev.function_ordinal});
    const std::string nm = (it != s->fn_names.end()) ? it->second : "unknown";
    const double dms = static_cast<double>(ev.end_tick - ev.start_tick) * tick_to_ms;
    const double dus = dms * 1000.0;
    KernKey kk{nm, ev.workgroup_count[0], ev.workgroup_count[1],
               ev.workgroup_count[2]};
    auto& a = kagg[kk];
    a.count++;
    a.total_ms += dms;
    if (dus < a.min_us) a.min_us = dus;
    if (dus > a.max_us) a.max_us = dus;
  }

  std::vector<std::pair<KernKey, KernAgg>> krows(kagg.begin(), kagg.end());
  std::sort(krows.begin(), krows.end(), [](const auto& a, const auto& b) {
    return a.second.total_ms > b.second.total_ms;
  });

  // Collect intra-CB and inter-CB bubbles.
  std::vector<GapRecord> gaps;
  std::map<uint64_t, std::pair<std::string, std::string>> sub_endpoints;
  for (auto& kv : by_sub) {
    auto& idxs = kv.second;
    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
      if (s->events[a].start_tick != s->events[b].start_tick)
        return s->events[a].start_tick < s->events[b].start_tick;
      return s->events[a].end_tick < s->events[b].end_tick;
    });
    auto name_of = [&](size_t idx) -> std::string {
      const auto& ev = s->events[idx];
      auto it = s->fn_names.find({ev.executable_id, ev.function_ordinal});
      return (it != s->fn_names.end()) ? it->second : "unknown";
    };
    if (!idxs.empty()) {
      sub_endpoints[kv.first] = {name_of(idxs.front()), name_of(idxs.back())};
    }
    uint64_t frontier = s->events[idxs[0]].end_tick;
    std::string frontier_nm = name_of(idxs[0]);
    for (size_t k = 1; k < idxs.size(); ++k) {
      const auto& ev = s->events[idxs[k]];
      const std::string cur_nm = name_of(idxs[k]);
      if (ev.start_tick > frontier) {
        GapRecord g;
        g.kind = "intra_cb";
        g.submission_id = kv.first;
        g.prev_kernel = frontier_nm;
        g.next_kernel = cur_nm;
        g.start_tick = frontier;
        g.end_tick = ev.start_tick;
        g.gap_us = static_cast<double>(ev.start_tick - frontier) * tick_to_us;
        gaps.push_back(std::move(g));
      }
      if (ev.end_tick >= frontier) {
        frontier = ev.end_tick;
        frontier_nm = cur_nm;
      }
    }
  }
  for (size_t i = 1; i < subs.size(); ++i) {
    if (subs[i].gap_before_ticks > 0) {
      GapRecord g;
      g.kind = "inter_cb";
      g.submission_id = subs[i].submission_id;
      g.prev_kernel = sub_endpoints[subs[i - 1].submission_id].second;
      g.next_kernel = sub_endpoints[subs[i].submission_id].first;
      g.start_tick = subs[i - 1].max_end;
      g.end_tick = subs[i].min_start;
      g.gap_us = static_cast<double>(subs[i].gap_before_ticks) * tick_to_us;
      gaps.push_back(std::move(g));
    }
  }
  std::sort(gaps.begin(), gaps.end(), [](const GapRecord& a, const GapRecord& b) {
    return a.gap_us > b.gap_us;
  });
  if (gaps.size() > 32) gaps.resize(32);

  std::FILE* fp = std::fopen(json_path, "wb");
  if (!fp) {
    SetError(std::string("failed to open profile json for write: ") + json_path);
    return -1;
  }
  std::fprintf(fp, "{\n");
  std::fprintf(fp, "  \"schema\": \"nc16.hal.profile.v1\",\n");
  std::fprintf(fp, "  \"ts_freq_hz\": %llu,\n",
               static_cast<unsigned long long>(sum.ts_freq_hz));
  std::fprintf(fp, "  \"dropped_events\": %llu,\n",
               static_cast<unsigned long long>(sum.dropped_events));
  std::fprintf(fp, "  \"queue_events_captured\": %zu,\n",
               s->queue_events.size());
  std::fprintf(fp, "  \"summary\": {\n");
  std::fprintf(fp, "    \"total_submissions\": %llu,\n",
               static_cast<unsigned long long>(sum.total_submissions));
  std::fprintf(fp, "    \"total_dispatches\": %llu,\n",
               static_cast<unsigned long long>(sum.total_dispatches));
  std::fprintf(fp, "    \"gpu_span_ms\": %.6f,\n", sum.gpu_span_ms);
  std::fprintf(fp, "    \"gpu_busy_ms\": %.6f,\n", sum.gpu_busy_ms);
  std::fprintf(fp, "    \"sum_dispatches_ms\": %.6f,\n", sum.sum_dispatches_ms);
  std::fprintf(fp, "    \"intra_cb_bubble_ms\": %.6f,\n", sum.intra_cb_bubble_ms);
  std::fprintf(fp, "    \"inter_cb_bubble_ms\": %.6f,\n", sum.inter_cb_bubble_ms);
  std::fprintf(fp, "    \"overlap_ms\": %.6f,\n", sum.overlap_ms);
  std::fprintf(fp, "    \"host_submit_ms\": %.6f,\n", sum.host_submit_ms);
  std::fprintf(fp, "    \"host_wait_ms\": %.6f,\n", sum.host_wait_ms);
  std::fprintf(fp, "    \"host_submits\": %llu,\n",
               static_cast<unsigned long long>(sum.host_submits));
  std::fprintf(fp, "    \"host_waits\": %llu\n",
               static_cast<unsigned long long>(sum.host_waits));
  std::fprintf(fp, "  },\n");

  std::fprintf(fp, "  \"submissions\": [\n");
  for (size_t i = 0; i < subs.size(); ++i) {
    const auto& sb = subs[i];
    std::fprintf(
        fp,
        "    {\"submission_id\": %llu, \"dispatches\": %u, \"span_ms\": %.6f, "
        "\"busy_ms\": %.6f, \"sum_ms\": %.6f, \"bubble_ms\": %.6f, "
        "\"overlap_ms\": %.6f, \"gap_before_ms\": %.6f, "
        "\"start_tick\": %llu, \"end_tick\": %llu}%s\n",
        static_cast<unsigned long long>(sb.submission_id), sb.dispatch_count,
        static_cast<double>(sb.max_end - sb.min_start) * tick_to_ms,
        static_cast<double>(sb.union_busy_ticks) * tick_to_ms,
        static_cast<double>(sb.sum_ticks) * tick_to_ms,
        static_cast<double>(sb.intra_bubble_ticks) * tick_to_ms,
        static_cast<double>(sb.overlap_ticks) * tick_to_ms,
        static_cast<double>(sb.gap_before_ticks) * tick_to_ms,
        static_cast<unsigned long long>(sb.min_start),
        static_cast<unsigned long long>(sb.max_end),
        (i + 1 < subs.size()) ? "," : "");
  }
  std::fprintf(fp, "  ],\n");

  std::fprintf(fp, "  \"kernels\": [\n");
  for (size_t i = 0; i < krows.size(); ++i) {
    const auto& kk = krows[i].first;
    const auto& ka = krows[i].second;
    const double avg_us =
        ka.count > 0 ? (ka.total_ms * 1000.0 / static_cast<double>(ka.count))
                     : 0.0;
    const double pct = sum.sum_dispatches_ms > 0.0
                           ? (100.0 * ka.total_ms / sum.sum_dispatches_ms)
                           : 0.0;
    std::fprintf(
        fp,
        "    {\"kernel\": \"%s\", \"grid\": [%u, %u, %u], \"dispatches\": %llu, "
        "\"total_ms\": %.6f, \"pct_dispatches\": %.2f, \"avg_us\": %.3f, "
        "\"min_us\": %.3f, \"max_us\": %.3f}%s\n",
        JsonEscape(kk.name).c_str(), kk.gx, kk.gy, kk.gz,
        static_cast<unsigned long long>(ka.count), ka.total_ms, pct, avg_us,
        ka.count > 0 ? ka.min_us : 0.0, ka.max_us,
        (i + 1 < krows.size()) ? "," : "");
  }
  std::fprintf(fp, "  ],\n");

  std::fprintf(fp, "  \"top_gaps\": [\n");
  for (size_t i = 0; i < gaps.size(); ++i) {
    const auto& g = gaps[i];
    std::fprintf(
        fp,
        "    {\"kind\": \"%s\", \"submission_id\": %llu, "
        "\"prev_kernel\": \"%s\", \"next_kernel\": \"%s\", "
        "\"gap_us\": %.3f, \"start_tick\": %llu, \"end_tick\": %llu}%s\n",
        g.kind, static_cast<unsigned long long>(g.submission_id),
        JsonEscape(g.prev_kernel).c_str(), JsonEscape(g.next_kernel).c_str(),
        g.gap_us, static_cast<unsigned long long>(g.start_tick),
        static_cast<unsigned long long>(g.end_tick),
        (i + 1 < gaps.size()) ? "," : "");
  }
  std::fprintf(fp, "  ]\n");
  std::fprintf(fp, "}\n");
  std::fclose(fp);
  return 0;
}

void EnsureDriversRegistered() {
  static bool registered = false;
  if (!registered) {
    iree_status_t st = iree_hal_amd_driver_module_register(
        iree_hal_available_driver_registry());
    if (!iree_status_is_ok(st) &&
        iree_status_code(st) != IREE_STATUS_ALREADY_EXISTS) {
      SetStatusError("register_amd_drivers", st);
    } else {
      iree_status_ignore(st);
    }
    registered = true;
  }
}

void ReleaseInflightCbs(HalContext* c) {
  for (auto* cb : c->inflight_cbs) {
    iree_hal_command_buffer_release(cb);
  }
  c->inflight_cbs.clear();
}

}  // namespace

extern "C" {

const char* nc16_hal_last_error(void) { return g_last_error.c_str(); }

void* nc16_hal_open(const char* device_uri) {
  g_last_error.clear();
  EnsureDriversRegistered();

  auto ctx = std::make_unique<HalContext>();
  const char* uri = (device_uri && device_uri[0])
                        ? device_uri
                        : "rdna://0?completion_spin_ns=0";

  loom_run_hal_runtime_options_t opts;
  loom_run_hal_runtime_options_initialize(iree_make_cstring_view(uri), &opts);

  // NC16_HAL_ASAN=1: provision the ASAN + TSAN runtime service globals
  // (`iree_asan_config`, `iree_tsan_config`) so that --sanitizer=all
  // executables can be loaded. Without them the HAL rejects any instrumented
  // image with "GPU image requires runtime service global `iree_*san_config`,
  // which the native device has not provisioned". Opt-in only: the shadow
  // reservations and redzones are wasted work for the production
  // (uninstrumented) path.
  {
    const char* san_env = std::getenv("NC16_HAL_ASAN");
    if (san_env && san_env[0] != '\0' && san_env[0] != '0') {
      opts.runtime_features |= IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_ASAN |
                               IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_TSAN;
    }
  }

  iree_status_t st = loom_run_hal_runtime_initialize(
      &opts, iree_allocator_system(), &ctx->rt);
  if (!iree_status_is_ok(st)) {
    SetStatusError("loom_run_hal_runtime_initialize", st);
    return nullptr;
  }
  ctx->rt_init = true;

  // Select executable target from device spec matching the dispatch queue.
  const iree_hal_device_spec_t* spec = iree_hal_device_spec(ctx->rt.device);
  const iree_hal_device_executable_spec_t* exec_spec =
      iree_hal_device_spec_executables(spec);
  if (!exec_spec || exec_spec->target_count == 0) {
    SetError("HAL device exposes 0 executable targets");
    loom_run_hal_runtime_deinitialize(&ctx->rt);
    return nullptr;
  }
  ctx->exec_target = &exec_spec->targets[0];

  st = iree_hal_semaphore_create(ctx->rt.device,
                                 IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                 /*initial_value=*/0,
                                 IREE_HAL_SEMAPHORE_FLAG_NONE,
                                 &ctx->timeline_sem);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_semaphore_create", st);
    loom_run_hal_runtime_deinitialize(&ctx->rt);
    return nullptr;
  }

  // Create a dedicated HOST_POINTER import pool for zero-copy O_DIRECT io_uring
  // straight into GPU-accessible unified LPDDR5X (0 host bounce memcpy!).
  {
    iree_hal_pool_family_access_t fam = {
        .family = iree_hal_queue_family(ctx->rt.dispatch_queue),
        .usage = IREE_HAL_BUFFER_USAGE_DISPATCH,
    };
    const iree_hal_pool_scope_t import_scope = {
        .family_count = 1,
        .families = &fam,
        .host =
            {
                .access = IREE_HAL_MEMORY_ACCESS_READ |
                          IREE_HAL_MEMORY_ACCESS_WRITE,
                .modes = IREE_HAL_MAPPING_MODE_SCOPED |
                         IREE_HAL_MAPPING_MODE_PERSISTENT,
            },
    };
    const iree_hal_pool_import_class_t host_import = {
        .storage_class = iree_hal_make_external_storage_class(
            IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
    };
    iree_hal_slab_pool_options_t import_opts;
    iree_hal_slab_pool_options_initialize(&import_opts);
    import_opts.owned.mode = IREE_HAL_SLAB_POOL_IMPORT_ONLY;
    import_opts.imports.class_count = 1;
    import_opts.imports.classes = &host_import;
    import_opts.trace_name = IREE_SV("nc16.direct_io");
    iree_status_t imp_st = iree_hal_slab_pool_create(
        ctx->rt.device_group, import_scope, &import_opts,
        iree_allocator_system(), &ctx->direct_io_pool);
    if (!iree_status_is_ok(imp_st)) {
      iree_status_ignore(imp_st);
      ctx->direct_io_pool = nullptr;
    }
  }

  if (const char* pjson = std::getenv("NC16_HAL_PROFILE_JSON")) {
    if (pjson[0] != '\0') {
      ctx->profile_json_path = pjson;
    }
  }
  if (const char* hp = std::getenv("NC16_HAL_PROFILE")) {
    if (hp[0] == '1' || hp[0] == '2') {
      uint32_t pflags = NC16_HAL_PROFILE_FLAG_QUEUE_EVENTS;
      if (hp[0] == '2') pflags |= NC16_HAL_PROFILE_FLAG_ALL_SUBS;
      (void)nc16_hal_profile_begin(ctx.get(), pflags);
    }
  } else if (!ctx->profile_json_path.empty()) {
    (void)nc16_hal_profile_begin(
        ctx.get(),
        NC16_HAL_PROFILE_FLAG_ALL_SUBS | NC16_HAL_PROFILE_FLAG_QUEUE_EVENTS);
  }

  return ctx.release();
}

void nc16_hal_close(void* handle) {
  if (!handle) return;
  auto* c = static_cast<HalContext*>(handle);
  if (c->timeline_sem && c->next_signal > c->completed_signal) {
    iree_status_t st = loom_run_hal_semaphore_wait(
        c->timeline_sem, c->next_signal, iree_infinite_timeout(),
        IREE_ASYNC_WAIT_FLAG_NONE);
    iree_status_ignore(st);
  }
  if (c->profile_enabled && c->profile_sink) {
    iree_status_t pst = iree_hal_device_profiling_end(c->rt.device);
    iree_status_ignore(pst);
    auto* s = c->profile_sink;
    if (!c->profile_json_path.empty()) {
      (void)WriteProfileJson(s, c->profile_json_path.c_str());
    }
    // Summarize the LAST big submission (>= 300 dispatches -> 1-CB decode token!)
    std::map<uint64_t, std::vector<size_t>> by_sub;
    for (size_t i = 0; i < s->events.size(); ++i) {
      by_sub[s->events[i].submission_id].push_back(i);
    }
    uint64_t best_sub = 0;
    std::vector<uint64_t> big_subs;
    for (const auto& kv : by_sub) {
      if (kv.second.size() >= 300) {
        best_sub = kv.first;
        big_subs.push_back(kv.first);
      }
    }
    if (c->profile_all_subs && s->ts_freq_hz > 0 && !by_sub.empty()) {
      const double tick_to_ms = 1000.0 / static_cast<double>(s->ts_freq_hz);
      struct TotAgg {
        uint64_t count = 0;
        double sum_ms = 0.0;
      };
      std::map<std::string, TotAgg> tot;
      double tot_ms = 0.0;
      uint64_t tot_disp = 0;
      std::vector<uint64_t> all_subs;
      for (const auto& kv : by_sub) all_subs.push_back(kv.first);
      const size_t first = all_subs.size() >= 2 ? 1 : 0;
      for (size_t si = first; si < all_subs.size(); ++si) {
        for (size_t idx : by_sub[all_subs[si]]) {
          const auto& ev = s->events[idx];
          if (ev.end_tick < ev.start_tick) continue;
          const double dms =
              static_cast<double>(ev.end_tick - ev.start_tick) * tick_to_ms;
          const auto it =
              s->fn_names.find({ev.executable_id, ev.function_ordinal});
          const std::string nm =
              (it != s->fn_names.end()) ? it->second : "unknown";
          char key[160];
          std::snprintf(key, sizeof(key), "%s [%ux%u]", nm.c_str(),
                        ev.workgroup_count[0], ev.workgroup_count[1]);
          auto& a = tot[key];
          a.count++;
          a.sum_ms += dms;
          tot_ms += dms;
          tot_disp++;
        }
      }
      std::vector<std::pair<std::string, TotAgg>> trows(tot.begin(), tot.end());
      std::sort(trows.begin(), trows.end(), [](const auto& a, const auto& b) {
        return a.second.sum_ms > b.second.sum_ms;
      });
      nc16_hal_profile_summary_t full_sum = {};
      (void)nc16_hal_profile_get_summary(c, &full_sum);
      std::fprintf(stderr,
                   "\n=== NC16_HAL_PROFILE=2 whole-run (all submissions after "
                   "load): %zu subs, %llu dispatches, %.3f ms GPU total "
                   "(intra_bubble=%.3f ms, inter_bubble=%.3f ms) ===\n",
                   all_subs.size() - first,
                   static_cast<unsigned long long>(tot_disp), tot_ms,
                   full_sum.intra_cb_bubble_ms, full_sum.inter_cb_bubble_ms);
      size_t shown = 0;
      for (const auto& r : trows) {
        if (shown++ >= 36) break;
        std::fprintf(stderr, "  %-52s n=%5llu %8.3f ms %5.1f%%\n",
                     r.first.c_str(),
                     static_cast<unsigned long long>(r.second.count),
                     r.second.sum_ms,
                     tot_ms > 0.0 ? 100.0 * r.second.sum_ms / tot_ms : 0.0);
      }
    }
    if (best_sub != 0 && s->ts_freq_hz > 0) {
      // Average across last up to 8 steady 1-CB submissions!
      size_t start_si = big_subs.size() > 8 ? (big_subs.size() - 8) : 0;
      size_t load_subs_skipped = 0;
      if (big_subs.size() >= 2 && start_si == 0) {
        start_si = 1;
        load_subs_skipped = 1;
      }
      const size_t n_subs = big_subs.size() - start_si;
      const double tick_to_ms = 1000.0 / static_cast<double>(s->ts_freq_hz);
      struct Agg {
        uint64_t count = 0;
        double sum_ms = 0.0;
        double max_us = 0.0;
      };
      std::map<std::string, Agg> agg;
      double tot_span_ms = 0.0;
      double tot_busy_ms = 0.0;
      for (size_t si = start_si; si < big_subs.size(); ++si) {
        const auto& idxs = by_sub[big_subs[si]];
        uint64_t min_t = UINT64_MAX, max_t = 0;
        for (size_t idx : idxs) {
          const auto& ev = s->events[idx];
          if (ev.start_tick < min_t) min_t = ev.start_tick;
          if (ev.end_tick > max_t) max_t = ev.end_tick;
          const double dms =
              (ev.end_tick >= ev.start_tick)
                  ? static_cast<double>(ev.end_tick - ev.start_tick) * tick_to_ms
                  : 0.0;
          tot_busy_ms += dms;
          auto it = s->fn_names.find({ev.executable_id, ev.function_ordinal});
          std::string nm = (it != s->fn_names.end()) ? it->second : "unknown";
          char key[160];
          std::snprintf(key, sizeof(key), "%s [%ux%u]", nm.c_str(),
                        ev.workgroup_count[0], ev.workgroup_count[1]);
          auto& a = agg[key];
          a.count++;
          a.sum_ms += dms;
          if (dms * 1000.0 > a.max_us) a.max_us = dms * 1000.0;
        }
        if (max_t >= min_t) {
          tot_span_ms += static_cast<double>(max_t - min_t) * tick_to_ms;
        }
      }
      std::vector<std::pair<std::string, Agg>> rows(agg.begin(), agg.end());
      std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second.sum_ms > b.second.sum_ms;
      });
      std::fprintf(stderr,
                   "\n=== NC16_HAL_PROFILE (freq=%llu Hz, %zu steady 1-CB subs, "
                   "dropped=%llu, %zu dispatches/tok, load_subs_skipped=%zu) ===\n"
                   "  Span (last_end - first_start): %.3f ms/tok | Sum(dispatches): %.3f ms/tok | Gaps/barriers: %.3f ms/tok\n",
                   static_cast<unsigned long long>(s->ts_freq_hz), n_subs,
                   static_cast<unsigned long long>(s->dropped),
                   by_sub[best_sub].size(), load_subs_skipped,
                   tot_span_ms / n_subs,
                   tot_busy_ms / n_subs, (tot_span_ms - tot_busy_ms) / n_subs);
      for (const auto& r : rows) {
        const double ms_tok = r.second.sum_ms / n_subs;
        const double cnt_tok = static_cast<double>(r.second.count) / n_subs;
        const double avg_us = (ms_tok * 1000.0) / std::max(1.0, cnt_tok);
        std::fprintf(stderr,
                     "  %-56s n=%5.1f  %7.3f ms/tok  avg=%7.1f us  max=%7.1f us\n",
                     r.first.c_str(), cnt_tok, ms_tok, avg_us, r.second.max_us);
      }
      // Also print last 12 dispatches (Penumbra tail) of the final submission!
      const auto& last_idxs = by_sub[best_sub];
      std::fprintf(stderr, "  --- Last 15 dispatches (trailing + Penumbra) ---\n");
      size_t tail0 = last_idxs.size() > 15 ? (last_idxs.size() - 15) : 0;
      uint64_t prev_end = s->events[last_idxs[tail0]].start_tick;
      for (size_t k = tail0; k < last_idxs.size(); ++k) {
        const auto& ev = s->events[last_idxs[k]];
        auto it = s->fn_names.find({ev.executable_id, ev.function_ordinal});
        const char* nm = (it != s->fn_names.end()) ? it->second.c_str() : "?";
        double dur_us = static_cast<double>(ev.end_tick - ev.start_tick) * tick_to_ms * 1000.0;
        double gap_us = static_cast<double>(static_cast<int64_t>(ev.start_tick - prev_end)) * tick_to_ms * 1000.0;
        std::fprintf(stderr, "    [%3zu] %-36s [%4ux%-2u] dur=%7.1f us  gap=%+6.1f us\n",
                     k, nm, ev.workgroup_count[0], ev.workgroup_count[1], dur_us, gap_us);
        prev_end = ev.end_tick;
      }
    }
    iree_hal_profile_sink_release(
        reinterpret_cast<iree_hal_profile_sink_t*>(c->profile_sink));
    c->profile_sink = nullptr;
    c->profile_enabled = false;
  }
  if (IoTimingEnabled()) {
    std::fprintf(stderr,
                 "\n=== NC16_HAL_IO_TIMING ===\n"
                 "  submits=%llu host_submit_ms=%.1f (avg %.3f ms)\n"
                 "  waits=%llu host_wait_ms=%.1f (avg %.3f ms)\n",
                 static_cast<unsigned long long>(g_io.submits),
                 static_cast<double>(g_io.submit_us) / 1000.0,
                 g_io.submits ? static_cast<double>(g_io.submit_us) / 1000.0 /
                                    static_cast<double>(g_io.submits)
                              : 0.0,
                 static_cast<unsigned long long>(g_io.waits),
                 static_cast<double>(g_io.wait_us) / 1000.0,
                 g_io.waits ? static_cast<double>(g_io.wait_us) / 1000.0 /
                                  static_cast<double>(g_io.waits)
                            : 0.0);
  }
  if (DispatchTallyEnabled()) {
    auto& t = DispatchTally();
    std::vector<std::pair<std::string, uint64_t>> rows(t.begin(), t.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a.second > b.second;
    });
    std::fprintf(stderr, "\n=== NC16_DISPATCH_TALLY (host-side, by export name) ===\n");
    for (const auto& r : rows) {
      std::fprintf(stderr, "  %-64s %8llu\n", r.first.c_str(),
                   static_cast<unsigned long long>(r.second));
    }
    const auto& tail = DispatchTail();
    std::fprintf(stderr, "  --- last %zu host dispatches ---\n", tail.size());
    for (size_t i = 0; i < tail.size(); ++i) {
      std::fprintf(stderr, "    [%3zu] %s\n", i, tail[i].c_str());
    }
  }
  if (c->active_cb) {
    iree_hal_command_buffer_release(c->active_cb);
    c->active_cb = nullptr;
  }
  ReleaseInflightCbs(c);
  for (auto* ex : c->executables) {
    if (ex->executable) iree_hal_executable_release(ex->executable);
    delete ex;
  }
  c->executables.clear();
  for (auto* hb : c->buffers) {
    if (hb->mapped) {
      iree_hal_buffer_unmap_range(&hb->mapping);
    }
    if (hb->buffer) iree_hal_buffer_release(hb->buffer);
    delete hb;
  }
  c->buffers.clear();
  if (c->timeline_sem) {
    iree_hal_semaphore_release(c->timeline_sem);
    c->timeline_sem = nullptr;
  }
  if (c->direct_io_pool) {
    iree_hal_pool_release(c->direct_io_pool);
    c->direct_io_pool = nullptr;
  }
  if (c->rt_init) {
    loom_run_hal_runtime_deinitialize(&c->rt);
    c->rt_init = false;
  }
  delete c;
}

void* nc16_hal_alloc_buffer(void* ctx, uint64_t byte_length,
                            uint64_t min_alignment, void** out_host_ptr) {
  if (!ctx || byte_length == 0) {
    SetError("nc16_hal_alloc_buffer: invalid args");
    return nullptr;
  }
  auto* c = static_cast<HalContext*>(ctx);
  auto hb = std::make_unique<HalBuffer>();
  hb->byte_length = byte_length;

  const iree_device_size_t align =
      min_alignment > 0 ? static_cast<iree_device_size_t>(min_alignment) : 4096u;
  iree_status_t st = iree_hal_pool_allocate_buffer(
      c->rt.staging_pool,
      iree_hal_make_pool_reservation_request(
          static_cast<iree_device_size_t>(byte_length), align),
      iree_infinite_timeout(), &hb->buffer);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_pool_allocate_buffer", st);
    return nullptr;
  }

  st = iree_hal_buffer_map_range(
      hb->buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, /*byte_offset=*/0,
      static_cast<iree_device_size_t>(byte_length), &hb->mapping);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_buffer_map_range(PERSISTENT)", st);
    iree_hal_buffer_release(hb->buffer);
    return nullptr;
  }
  hb->mapped = true;
  hb->host_ptr = hb->mapping.contents.data;

  if (out_host_ptr) {
    *out_host_ptr = hb->host_ptr;
  }
  c->total_allocated_bytes += byte_length;
  HalBuffer* raw = hb.release();
  c->buffers.insert(raw);
  return raw;
}

void* nc16_hal_alloc_direct_io_buffer(void* ctx, uint64_t byte_length,
                                      uint64_t min_alignment,
                                      void** out_host_ptr,
                                      int* out_is_direct_io_safe) {
  if (out_is_direct_io_safe) *out_is_direct_io_safe = 0;
  if (!ctx || byte_length == 0) {
    SetError("nc16_hal_alloc_direct_io_buffer: invalid args");
    return nullptr;
  }
  auto* c = static_cast<HalContext*>(ctx);

  iree_hal_pool_t* import_pool =
      c->direct_io_pool ? c->direct_io_pool : c->rt.staging_pool;
  const iree_hal_external_storage_class_t storage_class =
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  iree_hal_pool_import_requirements_t reqs = {};
  const bool can_import = iree_hal_pool_query_import_requirements(
      import_pool, storage_class, &reqs);

  if (can_import) {
    uint64_t align = min_alignment > 4096u ? min_alignment : 4096u;
    if (byte_length >= (2ULL << 20) && align < (2ULL << 20)) {
      align = (2ULL << 20);  // 2 MiB alignment for THP (GPU TLB + O_DIRECT GUP)
    }
    if (reqs.base_alignment > align) align = reqs.base_alignment;
    uint64_t gran = reqs.byte_length_granularity > 4096u
                        ? reqs.byte_length_granularity
                        : 4096u;
    uint64_t alloc_len = (byte_length + gran - 1u) & ~(gran - 1u);
    if (reqs.min_byte_length > alloc_len) {
      alloc_len = (reqs.min_byte_length + gran - 1u) & ~(gran - 1u);
    }

    void* ptr = nullptr;
    if (posix_memalign(&ptr, static_cast<size_t>(align),
                       static_cast<size_t>(alloc_len)) == 0 &&
        ptr != nullptr) {
#if defined(MADV_HUGEPAGE)
      if (alloc_len >= (2ULL << 20)) {
        (void)madvise(ptr, static_cast<size_t>(alloc_len), MADV_HUGEPAGE);
      }
#endif
      iree_hal_external_storage_t storage = {};
      storage.storage_class = storage_class;
      storage.payload.host_pointer = ptr;
      storage.byte_length = static_cast<iree_device_size_t>(alloc_len);
      storage.host_properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
                                IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
      storage.maintenance_range = iree_hal_make_buffer_range(
          0, static_cast<iree_device_size_t>(alloc_len));
      storage.release = [](void*, iree_hal_external_storage_class_t,
                           iree_hal_external_storage_payload_t payload) {
        free(payload.host_pointer);
      };
      storage.release_user_data = nullptr;

      auto hb = std::make_unique<HalBuffer>();
      hb->byte_length = byte_length;
      hb->alloc_length = alloc_len;
      hb->host_ptr = ptr;
      hb->is_host_imported = true;

      iree_status_t st = iree_hal_pool_import_buffer(
          import_pool, &storage,
          iree_hal_make_buffer_range(
              0, static_cast<iree_device_size_t>(byte_length)),
          &hb->buffer);
      iree_hal_external_storage_release(&storage);
      if (iree_status_is_ok(st)) {
        if (out_host_ptr) *out_host_ptr = ptr;
        if (out_is_direct_io_safe) *out_is_direct_io_safe = 1;
        // Host-imported RAM pages are already accounted in Linux VmRSS, so do
        // not double-count them in total_allocated_bytes (device-only BOs).
        c->total_imported_bytes += alloc_len;
        HalBuffer* raw = hb.release();
        c->buffers.insert(raw);
        return raw;
      }
      SetStatusError("iree_hal_pool_import_buffer(direct_io)", st);
    }
  }

  // Fallback to standard HAL staging buffer (requires bounce copy for O_DIRECT).
  return nc16_hal_alloc_buffer(ctx, byte_length, min_alignment, out_host_ptr);
}

void nc16_hal_free_buffer(void* ctx, void* buf_handle) {
  if (!ctx || !buf_handle) return;
  auto* c = static_cast<HalContext*>(ctx);
  auto* hb = static_cast<HalBuffer*>(buf_handle);
  auto it = c->buffers.find(hb);
  if (it != c->buffers.end()) {
    c->buffers.erase(it);
    if (hb->is_host_imported) {
      const uint64_t sub = hb->alloc_length ? hb->alloc_length : hb->byte_length;
      if (c->total_imported_bytes >= sub) {
        c->total_imported_bytes -= sub;
      } else {
        c->total_imported_bytes = 0;
      }
    } else if (c->total_allocated_bytes >= hb->byte_length) {
      c->total_allocated_bytes -= hb->byte_length;
    }
  }
  if (hb->mapped) {
    iree_hal_buffer_unmap_range(&hb->mapping);
    hb->mapped = false;
  }
  if (hb->buffer) {
    iree_hal_buffer_release(hb->buffer);
    hb->buffer = nullptr;
  }
  delete hb;
}

uint64_t nc16_hal_buffer_size(void* buf_handle) {
  if (!buf_handle) return 0;
  return static_cast<HalBuffer*>(buf_handle)->byte_length;
}

void* nc16_hal_buffer_host_ptr(void* buf_handle) {
  if (!buf_handle) return nullptr;
  return static_cast<HalBuffer*>(buf_handle)->host_ptr;
}

uint64_t nc16_hal_total_allocated_bytes(void* ctx) {
  if (!ctx) return 0;
  return static_cast<HalContext*>(ctx)->total_allocated_bytes;
}

uint64_t nc16_hal_total_imported_bytes(void* ctx) {
  if (!ctx) return 0;
  return static_cast<HalContext*>(ctx)->total_imported_bytes;
}

void* nc16_hal_load_hsaco(void* ctx, const char* hsaco_path) {
  if (!ctx || !hsaco_path) {
    SetError("nc16_hal_load_hsaco: invalid args");
    return nullptr;
  }
  auto* c = static_cast<HalContext*>(ctx);

  std::ifstream ifs(hsaco_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    SetError(std::string("failed to open hsaco: ") + hsaco_path);
    return nullptr;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    SetError(std::string("empty hsaco: ") + hsaco_path);
    return nullptr;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
    SetError(std::string("failed reading hsaco: ") + hsaco_path);
    return nullptr;
  }

  iree_hal_executable_load_params_t params;
  iree_hal_executable_load_params_initialize(&params);
  params.executable_data =
      iree_make_const_byte_span(bytes.data(), bytes.size());

  auto ex = std::make_unique<HalExecutable>();
  iree_status_t st = iree_hal_executable_load(
      iree_hal_queue_family(c->rt.dispatch_queue), c->exec_target, &params,
      &ex->executable);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_executable_load", st);
    return nullptr;
  }

  HalExecutable* raw = ex.release();
  c->executables.insert(raw);
  return raw;
}

void nc16_hal_unload_hsaco(void* ctx, void* exec_handle) {
  if (!ctx || !exec_handle) return;
  auto* c = static_cast<HalContext*>(ctx);
  auto* ex = static_cast<HalExecutable*>(exec_handle);
  c->executables.erase(ex);
  if (ex->executable) {
    iree_hal_executable_release(ex->executable);
    ex->executable = nullptr;
  }
  delete ex;
}

void* nc16_hal_lookup_kernel(void* ctx, void* exec_handle,
                             const char* export_name) {
  if (!ctx || !exec_handle || !export_name) {
    SetError("nc16_hal_lookup_kernel: invalid args");
    return nullptr;
  }
  auto* ex = static_cast<HalExecutable*>(exec_handle);
  iree_hal_executable_function_t fn = iree_hal_executable_function_invalid();
  iree_status_t st = iree_hal_executable_lookup_function_by_name(
      ex->executable, iree_make_cstring_view(export_name), &fn);
  if (!iree_status_is_ok(st)) {
    SetStatusError(export_name, st);
    return nullptr;
  }

  iree_hal_executable_function_info_t info = {};
  st = iree_hal_executable_function_info(ex->executable, fn, &info);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_executable_function_info", st);
    return nullptr;
  }

  auto k = std::make_unique<HalKernel>();
  k->executable = ex->executable;
  k->function = fn;
  k->constant_byte_length = info.constant_byte_length;
  k->binding_count = info.binding_count;
  k->dbg_name = export_name;
  k->dbg_ordinal = static_cast<uint32_t>(fn.value);

  if (info.parameter_count > 0) {
    std::vector<iree_hal_executable_function_parameter_t> params(
        info.parameter_count);
    st = iree_hal_executable_function_parameters(
        ex->executable, fn, params.size(), params.data());
    if (!iree_status_is_ok(st)) {
      SetStatusError("iree_hal_executable_function_parameters", st);
      return nullptr;
    }
    for (size_t i = 0; i < params.size(); ++i) {
      if (params[i].type == IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT) {
        k->const_params.push_back({params[i].offset, params[i].size});
      }
    }
  }

  HalKernel* raw = k.get();
  ex->kernels.push_back(std::move(k));
  return raw;
}

int nc16_hal_kernel_info(void* kernel_handle, uint32_t* out_const_bytes,
                         uint32_t* out_num_const_params,
                         uint32_t* out_num_bindings) {
  if (!kernel_handle) return -1;
  auto* k = static_cast<HalKernel*>(kernel_handle);
  if (out_const_bytes) *out_const_bytes = k->constant_byte_length;
  if (out_num_const_params)
    *out_num_const_params = static_cast<uint32_t>(k->const_params.size());
  if (out_num_bindings) *out_num_bindings = k->binding_count;
  return 0;
}

static int BatchBeginWithMode(void* ctx, iree_hal_command_buffer_mode_t mode) {
  if (!ctx) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (c->active_cb) {
    SetError("nc16_hal_batch_begin: batch already active");
    return -1;
  }

  if (c->profile_enabled) {
    mode = static_cast<iree_hal_command_buffer_mode_t>(
        mode | IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA);
  }
  iree_hal_command_buffer_t* cb = nullptr;
  iree_status_t st = iree_hal_command_buffer_create(
      iree_hal_queue_family(c->rt.dispatch_queue), mode,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, /*binding_capacity=*/0, &cb);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_create", st);
    return -1;
  }

  st = iree_hal_command_buffer_begin(cb);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_begin", st);
    iree_hal_command_buffer_release(cb);
    return -1;
  }

  // Host-write visibility barrier at start of batch (coherent with CPU/io_uring writes).
  const iree_hal_memory_barrier_t mem_b = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_HOST_WRITE |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const iree_hal_barrier_t bar = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST |
                           IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &mem_b,
  };
  st = iree_hal_command_buffer_barrier(cb, &bar);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_barrier(begin)", st);
    iree_hal_command_buffer_release(cb);
    return -1;
  }

  c->active_cb = cb;
  return 0;
}

int nc16_hal_batch_begin(void* ctx) {
  return BatchBeginWithMode(ctx, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT);
}

int nc16_hal_batch_begin_reusable(void* ctx) {
  return BatchBeginWithMode(ctx, static_cast<iree_hal_command_buffer_mode_t>(0));
}

int nc16_hal_batch_barrier(void* ctx) {
  if (!ctx) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->active_cb) return -1;
  const iree_hal_memory_barrier_t mem_b = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const iree_hal_barrier_t bar = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &mem_b,
  };
  iree_status_t st = iree_hal_command_buffer_barrier(c->active_cb, &bar);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_barrier", st);
    return -1;
  }
  return 0;
}

int nc16_hal_batch_dispatch(void* ctx, void* kernel_handle, uint32_t gx,
                            uint32_t gy, uint32_t gz,
                            const uint64_t* scalar_vals, uint32_t n_scalars,
                            void* const* buf_handles,
                            const uint64_t* buf_offsets,
                            const uint64_t* buf_lengths, uint32_t n_bufs,
                            int barrier_after) {
  if (!ctx || !kernel_handle) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->active_cb) {
    SetError("nc16_hal_batch_dispatch: no active batch");
    return -1;
  }
  auto* k = static_cast<HalKernel*>(kernel_handle);

  if (n_scalars != k->const_params.size()) {
    SetError("nc16_hal_batch_dispatch: scalar count mismatch (got " +
             std::to_string(n_scalars) + ", expected " +
             std::to_string(k->const_params.size()) + ")");
    return -1;
  }
  if (n_bufs != k->binding_count || n_bufs > 64) {
    SetError("nc16_hal_batch_dispatch: binding count mismatch (got " +
             std::to_string(n_bufs) + ", expected " +
             std::to_string(k->binding_count) + ")");
    return -1;
  }
  if (k->constant_byte_length > 256) {
    SetError("nc16_hal_batch_dispatch: constant_byte_length > 256");
    return -1;
  }

  uint8_t const_buf[256];
  std::memset(const_buf, 0, k->constant_byte_length);
  for (uint32_t i = 0; i < n_scalars; ++i) {
    const auto& p = k->const_params[i];
    if (static_cast<uint32_t>(p.offset) + p.size > k->constant_byte_length) {
      SetError("nc16_hal_batch_dispatch: reflected param out of bounds");
      return -1;
    }
    std::memcpy(const_buf + p.offset, &scalar_vals[i],
                p.size <= sizeof(uint64_t) ? p.size : sizeof(uint64_t));
  }

  iree_hal_buffer_ref_t refs[64];
  for (uint32_t i = 0; i < n_bufs; ++i) {
    auto* hb = static_cast<HalBuffer*>(buf_handles[i]);
    if (!hb || !hb->buffer) {
      SetError("nc16_hal_batch_dispatch: null buffer handle at binding " +
               std::to_string(i));
      return -1;
    }
    const uint64_t off = buf_offsets ? buf_offsets[i] : 0;
    const uint64_t len =
        (buf_lengths && buf_lengths[i] > 0) ? buf_lengths[i]
                                            : (hb->byte_length - off);
    refs[i] = iree_hal_make_buffer_ref(hb->buffer,
                                       static_cast<iree_device_size_t>(off),
                                       static_cast<iree_device_size_t>(len));
  }

  const iree_hal_dispatch_config_t cfg =
      iree_hal_make_static_dispatch_config(gx, gy, gz);
  const iree_const_byte_span_t cspan =
      iree_make_const_byte_span(const_buf, k->constant_byte_length);
  const iree_hal_buffer_ref_list_t blist = {n_bufs, refs};

  iree_status_t st = iree_hal_command_buffer_dispatch(
      c->active_cb, k->executable, k->function, cfg, cspan, blist,
      IREE_HAL_DISPATCH_FLAG_NONE);
  if (DispatchTallyEnabled()) {
    char key[192];
    std::snprintf(key, sizeof(key), "%s ord=%u [%ux%u]", k->dbg_name.c_str(),
                  k->dbg_ordinal, gx, gy);
    DispatchTally()[key]++;
    auto& tail = DispatchTail();
    if (tail.size() >= 24) tail.erase(tail.begin());
    tail.push_back(key);
  }
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_dispatch", st);
    return -1;
  }

  if (barrier_after) {
    return nc16_hal_batch_barrier(ctx);
  }
  return 0;
}

static int SubmitActiveBatch(HalContext* c, bool host_visible,
                             uint64_t* out_signal_val) {
  if (!c->active_cb) {
    SetError("nc16_hal_batch_submit_async: no active batch");
    return -1;
  }

  const iree_hal_memory_barrier_t mem_b = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = static_cast<iree_hal_access_scope_t>(
          host_visible ? (IREE_HAL_ACCESS_SCOPE_HOST_READ |
                          IREE_HAL_ACCESS_SCOPE_DISPATCH_READ)
                       : (IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                          IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE)),
  };
  const iree_hal_barrier_t bar = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = static_cast<iree_hal_execution_stage_t>(
          host_visible ? (IREE_HAL_EXECUTION_STAGE_HOST |
                          IREE_HAL_EXECUTION_STAGE_DISPATCH)
                       : IREE_HAL_EXECUTION_STAGE_DISPATCH),
      .memory_barrier_count = 1,
      .memory_barriers = &mem_b,
  };
  iree_status_t st = iree_hal_command_buffer_barrier(c->active_cb, &bar);
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(c->active_cb);
  }
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_end", st);
    iree_hal_command_buffer_release(c->active_cb);
    c->active_cb = nullptr;
    return -1;
  }

  uint64_t wait_val = c->next_signal;
  uint64_t sig_val = ++c->next_signal;
  iree_hal_semaphore_list_t wait_list = iree_hal_semaphore_list_empty();
  if (wait_val > c->completed_signal) {
    wait_list.count = 1;
    wait_list.semaphores = &c->timeline_sem;
    wait_list.payload_values = &wait_val;
  }
  iree_hal_semaphore_list_t sig_list = {
      .count = 1,
      .semaphores = &c->timeline_sem,
      .payload_values = &sig_val,
  };

  st = iree_hal_queue_execute(c->rt.dispatch_queue, wait_list, sig_list,
                              c->active_cb,
                              iree_hal_buffer_binding_table_empty(),
                              IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_queue_execute", st);
    iree_hal_command_buffer_release(c->active_cb);
    c->active_cb = nullptr;
    return -1;
  }

  c->inflight_cbs.push_back(c->active_cb);
  c->active_cb = nullptr;
  if (out_signal_val) *out_signal_val = sig_val;
  return 0;
}

int nc16_hal_batch_submit_async(void* ctx, uint64_t* out_signal_val) {
  if (!ctx) return -1;
  const uint64_t t0 = HostNowUs();
  const int rc = SubmitActiveBatch(static_cast<HalContext*>(ctx),
                                   /*host_visible=*/true, out_signal_val);
  g_io.submit_us += HostNowUs() - t0;
  g_io.submits++;
  return rc;
}

int nc16_hal_batch_submit_device_only(void* ctx, uint64_t* out_signal_val) {
  if (!ctx) return -1;
  const uint64_t t0 = HostNowUs();
  const int rc = SubmitActiveBatch(static_cast<HalContext*>(ctx),
                                   /*host_visible=*/false, out_signal_val);
  g_io.submit_us += HostNowUs() - t0;
  g_io.submits++;
  return rc;
}

int nc16_hal_wait(void* ctx, uint64_t signal_val) {
  if (!ctx) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (signal_val <= c->completed_signal) return 0;
  const uint64_t t_wait0 = HostNowUs();
  bool reached = false;
  const uint64_t spin_us = SpinBudgetUs();
  if (spin_us > 0) {
    for (;;) {
      uint64_t v = 0;
      if (iree_status_is_ok(iree_hal_semaphore_query(c->timeline_sem, &v)) &&
          v >= signal_val) {
        reached = true;
        break;
      }
      if (HostNowUs() - t_wait0 >= spin_us) break;
      std::this_thread::yield();
    }
  }
  if (!reached) {
    iree_status_t st = loom_run_hal_semaphore_wait(
        c->timeline_sem, signal_val, iree_infinite_timeout(),
        IREE_ASYNC_WAIT_FLAG_NONE);
    if (!iree_status_is_ok(st)) {
      SetStatusError("loom_run_hal_semaphore_wait", st);
      return -1;
    }
  }
  g_io.wait_us += HostNowUs() - t_wait0;
  g_io.waits++;
  c->completed_signal = signal_val;
  if (c->completed_signal >= c->next_signal) {
    ReleaseInflightCbs(c);
  }
  if (c->profile_enabled) {
    iree_status_t fst = iree_hal_device_profiling_flush(c->rt.device);
    iree_status_ignore(fst);
  }
  return 0;
}

int nc16_hal_batch_submit_and_wait(void* ctx) {
  uint64_t sig = 0;
  int rc = nc16_hal_batch_submit_async(ctx, &sig);
  if (rc != 0) return rc;
  return nc16_hal_wait(ctx, sig);
}

void* nc16_hal_batch_finalize_reusable(void* ctx) {
  if (!ctx) return nullptr;
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->active_cb) {
    SetError("nc16_hal_batch_finalize_reusable: no active batch");
    return nullptr;
  }
  const iree_hal_memory_barrier_t mem_b = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_HOST_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ,
  };
  const iree_hal_barrier_t bar = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST |
                           IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .memory_barrier_count = 1,
      .memory_barriers = &mem_b,
  };
  iree_status_t st = iree_hal_command_buffer_barrier(c->active_cb, &bar);
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(c->active_cb);
  }
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_command_buffer_end(reusable)", st);
    iree_hal_command_buffer_release(c->active_cb);
    c->active_cb = nullptr;
    return nullptr;
  }
  void* handle = static_cast<void*>(c->active_cb);
  c->active_cb = nullptr;
  return handle;
}

int nc16_hal_reusable_submit_async(void* ctx, void* cb_handle,
                                   uint64_t* out_signal_val) {
  if (!ctx || !cb_handle) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  auto* cb = static_cast<iree_hal_command_buffer_t*>(cb_handle);

  uint64_t wait_val = c->next_signal;
  uint64_t sig_val = ++c->next_signal;
  iree_hal_semaphore_list_t wait_list = iree_hal_semaphore_list_empty();
  if (wait_val > c->completed_signal) {
    wait_list.count = 1;
    wait_list.semaphores = &c->timeline_sem;
    wait_list.payload_values = &wait_val;
  }
  iree_hal_semaphore_list_t sig_list = {
      .count = 1,
      .semaphores = &c->timeline_sem,
      .payload_values = &sig_val,
  };
  iree_status_t st = iree_hal_queue_execute(
      c->rt.dispatch_queue, wait_list, sig_list, cb,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (!iree_status_is_ok(st)) {
    SetStatusError("iree_hal_queue_execute(reusable)", st);
    return -1;
  }
  if (out_signal_val) *out_signal_val = sig_val;
  return 0;
}

void nc16_hal_reusable_release(void* ctx, void* cb_handle) {
  if (!cb_handle) return;
  if (ctx) {
    auto* c = static_cast<HalContext*>(ctx);
    if (c->next_signal > c->completed_signal) {
      (void)nc16_hal_wait(ctx, c->next_signal);
    }
  }
  iree_hal_command_buffer_release(
      static_cast<iree_hal_command_buffer_t*>(cb_handle));
}

// ---------------------------------------------------------------------------
// Native AQL / KFD profiling API + pure-CPU timeline/probe analyzers
// ---------------------------------------------------------------------------

int nc16_hal_profile_begin(void* ctx, uint32_t flags) {
  if (!ctx) {
    SetError("nc16_hal_profile_begin: null ctx");
    return -1;
  }
  auto* c = static_cast<HalContext*>(ctx);
  if (c->profile_enabled) return 0;

  auto* sink = new Nc16ProfileSink();
  iree_hal_resource_initialize(&kNc16ProfileSinkVtable, &sink->resource);
  iree_hal_device_profiling_options_t popts = {};
  popts.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                        IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
  if (flags & NC16_HAL_PROFILE_FLAG_QUEUE_EVENTS) {
    popts.data_families |= IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS;
  }
  popts.sink = reinterpret_cast<iree_hal_profile_sink_t*>(sink);
  iree_status_t pst = iree_hal_device_profiling_begin(c->rt.device, &popts);
  if (!iree_status_is_ok(pst)) {
    SetStatusError("iree_hal_device_profiling_begin", pst);
    iree_hal_profile_sink_release(
        reinterpret_cast<iree_hal_profile_sink_t*>(sink));
    return -1;
  }
  c->profile_enabled = true;
  c->profile_all_subs = (flags & NC16_HAL_PROFILE_FLAG_ALL_SUBS) != 0;
  c->profile_sink = sink;
  return 0;
}

int nc16_hal_profile_end(void* ctx) {
  if (!ctx) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->profile_enabled || !c->profile_sink) return 0;
  iree_status_t pst = iree_hal_device_profiling_end(c->rt.device);
  iree_status_ignore(pst);
  if (!c->profile_json_path.empty()) {
    (void)WriteProfileJson(c->profile_sink, c->profile_json_path.c_str());
  }
  iree_hal_profile_sink_release(
      reinterpret_cast<iree_hal_profile_sink_t*>(c->profile_sink));
  c->profile_sink = nullptr;
  c->profile_enabled = false;
  return 0;
}

int nc16_hal_profile_is_enabled(void* ctx) {
  if (!ctx) return 0;
  return static_cast<HalContext*>(ctx)->profile_enabled ? 1 : 0;
}

int nc16_hal_profile_get_summary(void* ctx,
                                 nc16_hal_profile_summary_t* out_summary) {
  if (!ctx || !out_summary) return -1;
  std::memset(out_summary, 0, sizeof(*out_summary));
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->profile_sink) return -1;
  if (c->profile_enabled) {
    iree_status_t fst = iree_hal_device_profiling_flush(c->rt.device);
    iree_status_ignore(fst);
  }
  const auto* s = c->profile_sink;
  std::vector<nc16_hal_dispatch_record_t> recs;
  recs.reserve(s->events.size());
  for (const auto& ev : s->events) {
    nc16_hal_dispatch_record_t r = {};
    r.submission_id = ev.submission_id;
    r.executable_id = ev.executable_id;
    r.function_ordinal = ev.function_ordinal;
    r.command_index = ev.command_index;
    r.workgroup_count[0] = ev.workgroup_count[0];
    r.workgroup_count[1] = ev.workgroup_count[1];
    r.workgroup_count[2] = ev.workgroup_count[2];
    r.start_tick = ev.start_tick;
    r.end_tick = ev.end_tick;
    recs.push_back(r);
  }
  ComputeTimelineStatsFromRecords(
      recs.data(), static_cast<uint32_t>(recs.size()), s->ts_freq_hz,
      out_summary, nullptr);
  out_summary->dropped_events = s->dropped;
  out_summary->host_submit_ms = static_cast<double>(g_io.submit_us) / 1000.0;
  out_summary->host_wait_ms = static_cast<double>(g_io.wait_us) / 1000.0;
  out_summary->host_submits = g_io.submits;
  out_summary->host_waits = g_io.waits;
  return 0;
}

int nc16_hal_profile_dump_json(void* ctx, const char* json_path) {
  if (!ctx || !json_path || !json_path[0]) return -1;
  auto* c = static_cast<HalContext*>(ctx);
  if (!c->profile_sink) {
    SetError("nc16_hal_profile_dump_json: profiling not enabled");
    return -1;
  }
  if (c->profile_enabled) {
    iree_status_t fst = iree_hal_device_profiling_flush(c->rt.device);
    iree_status_ignore(fst);
  }
  return WriteProfileJson(c->profile_sink, json_path);
}

void* nc16_hal_probe_alloc(void* ctx, uint32_t num_regions, uint32_t clock_mode,
                           uint64_t clock_freq_hz) {
  if (!ctx || num_regions == 0 || num_regions > 250u) {
    SetError("nc16_hal_probe_alloc: invalid args");
    return nullptr;
  }
  // 8192 bytes covers up to 254 regions (matching view<1024xi64> in probe IR).
  const uint64_t min_bytes =
      (NC16_HAL_PROBE_HEADER_U64S +
       static_cast<uint64_t>(num_regions) * NC16_HAL_PROBE_SLOT_U64S) *
      sizeof(uint64_t);
  const uint64_t alloc_bytes = min_bytes < 8192u ? 8192u : min_bytes;
  void* host_ptr = nullptr;
  void* buf = nc16_hal_alloc_buffer(ctx, alloc_bytes, 4096u, &host_ptr);
  if (!buf) return nullptr;
  if (nc16_hal_probe_reset(buf, num_regions, clock_mode, clock_freq_hz) != 0) {
    nc16_hal_free_buffer(ctx, buf);
    return nullptr;
  }
  return buf;
}

int nc16_hal_probe_reset(void* buf_handle, uint32_t num_regions,
                         uint32_t clock_mode, uint64_t clock_freq_hz) {
  if (!buf_handle) return -1;
  auto* hb = static_cast<HalBuffer*>(buf_handle);
  const uint64_t need =
      (NC16_HAL_PROBE_HEADER_U64S +
       static_cast<uint64_t>(num_regions) * NC16_HAL_PROBE_SLOT_U64S) *
      sizeof(uint64_t);
  if (!hb->host_ptr || hb->byte_length < need) return -1;
  std::memset(hb->host_ptr, 0, static_cast<size_t>(hb->byte_length));
  auto* hdr = static_cast<nc16_hal_probe_header_t*>(hb->host_ptr);
  hdr->magic = NC16_HAL_PROBE_MAGIC;
  hdr->version = NC16_HAL_PROBE_VERSION;
  hdr->clock_mode = clock_mode;
  hdr->clock_freq_hz = clock_freq_hz;
  hdr->num_regions = num_regions;
  return 0;
}

int nc16_hal_probe_read(void* buf_handle, uint32_t max_regions,
                        nc16_hal_probe_header_t* out_header,
                        nc16_hal_probe_slot_t* out_slots) {
  if (!buf_handle) return -1;
  auto* hb = static_cast<HalBuffer*>(buf_handle);
  return nc16_hal_probe_parse_buffer(hb->host_ptr, hb->byte_length, out_header,
                                     out_slots, max_regions);
}

int nc16_hal_analyze_dispatches(const nc16_hal_dispatch_record_t* records,
                                uint32_t count, uint64_t ts_freq_hz,
                                nc16_hal_profile_summary_t* out_summary) {
  if (!out_summary || ts_freq_hz == 0) return -1;
  ComputeTimelineStatsFromRecords(records, count, ts_freq_hz, out_summary,
                                  nullptr);
  return 0;
}

int nc16_hal_probe_parse_buffer(const void* data, uint64_t byte_length,
                                nc16_hal_probe_header_t* out_header,
                                nc16_hal_probe_slot_t* out_slots,
                                uint32_t max_slots) {
  if (!data || byte_length < sizeof(nc16_hal_probe_header_t)) return -1;
  nc16_hal_probe_header_t hdr = {};
  std::memcpy(&hdr, data, sizeof(hdr));
  if (hdr.magic != NC16_HAL_PROBE_MAGIC ||
      hdr.version != NC16_HAL_PROBE_VERSION) {
    return -2;
  }
  const uint64_t avail_slots =
      (byte_length - sizeof(nc16_hal_probe_header_t)) /
      sizeof(nc16_hal_probe_slot_t);
  const uint32_t n = static_cast<uint32_t>(
      std::min<uint64_t>({hdr.num_regions, avail_slots, max_slots}));
  if (out_header) *out_header = hdr;
  if (out_slots && n > 0) {
    const auto* base = static_cast<const uint8_t*>(data) +
                       sizeof(nc16_hal_probe_header_t);
    std::memcpy(out_slots, base, n * sizeof(nc16_hal_probe_slot_t));
  }
  return static_cast<int>(n);
}

}  // extern "C"
