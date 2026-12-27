// Copyright 2026 NemoChonk-16G Contributors
// Implementation of the FD-isolated CPU-only TLWU NPU drafter daemon scaffold
// (#1030). See tlwu_npu_daemon.h for the binary layout and IPC protocol.

#include "tlwu_npu_daemon.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace nc16 {

volatile sig_atomic_t g_tlwu_daemon_stop = 0;

namespace {

// ---------------------------------------------------------------------------
// Minimal dependency-free JSON parser (sufficient for the DF2P0001 tensor
// directory: objects, arrays, strings, numbers, true/false/null).
// ---------------------------------------------------------------------------

struct JsonValue {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
  bool boolean = false;
  double number = 0.0;
  std::string str;
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;

  const JsonValue* Find(const char* key) const {
    if (type != kObject) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

  bool Parse(JsonValue* out, std::string* err) {
    if (!ParseValue(out, err)) return false;
    SkipWs();
    if (p_ != end_) {
      *err = "trailing bytes after JSON document";
      return false;
    }
    return true;
  }

 private:
  void SkipWs() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
  }

  bool Fail(std::string* err, const char* msg) {
    *err = msg;
    return false;
  }

  bool ParseValue(JsonValue* out, std::string* err) {
    SkipWs();
    if (p_ >= end_) return Fail(err, "unexpected end of JSON");
    switch (*p_) {
      case '{': return ParseObject(out, err);
      case '[': return ParseArray(out, err);
      case '"': {
        out->type = JsonValue::kString;
        return ParseString(&out->str, err);
      }
      case 't':
        if (end_ - p_ >= 4 && memcmp(p_, "true", 4) == 0) {
          p_ += 4;
          out->type = JsonValue::kBool;
          out->boolean = true;
          return true;
        }
        return Fail(err, "bad literal");
      case 'f':
        if (end_ - p_ >= 5 && memcmp(p_, "false", 5) == 0) {
          p_ += 5;
          out->type = JsonValue::kBool;
          out->boolean = false;
          return true;
        }
        return Fail(err, "bad literal");
      case 'n':
        if (end_ - p_ >= 4 && memcmp(p_, "null", 4) == 0) {
          p_ += 4;
          out->type = JsonValue::kNull;
          return true;
        }
        return Fail(err, "bad literal");
      default: return ParseNumber(out, err);
    }
  }

  bool ParseObject(JsonValue* out, std::string* err) {
    out->type = JsonValue::kObject;
    ++p_;  // '{'
    SkipWs();
    if (p_ < end_ && *p_ == '}') {
      ++p_;
      return true;
    }
    while (true) {
      SkipWs();
      if (p_ >= end_ || *p_ != '"') return Fail(err, "expected object key");
      std::string key;
      if (!ParseString(&key, err)) return false;
      SkipWs();
      if (p_ >= end_ || *p_ != ':') return Fail(err, "expected ':'");
      ++p_;
      JsonValue val;
      if (!ParseValue(&val, err)) return false;
      out->obj.emplace_back(std::move(key), std::move(val));
      SkipWs();
      if (p_ >= end_) return Fail(err, "unterminated object");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == '}') {
        ++p_;
        return true;
      }
      return Fail(err, "expected ',' or '}'");
    }
  }

  bool ParseArray(JsonValue* out, std::string* err) {
    out->type = JsonValue::kArray;
    ++p_;  // '['
    SkipWs();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return true;
    }
    while (true) {
      JsonValue val;
      if (!ParseValue(&val, err)) return false;
      out->arr.push_back(std::move(val));
      SkipWs();
      if (p_ >= end_) return Fail(err, "unterminated array");
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == ']') {
        ++p_;
        return true;
      }
      return Fail(err, "expected ',' or ']'");
    }
  }

  bool ParseString(std::string* out, std::string* err) {
    ++p_;  // '"'
    out->clear();
    while (p_ < end_ && *p_ != '"') {
      char c = *p_++;
      if (c == '\\') {
        if (p_ >= end_) return Fail(err, "bad escape");
        char e = *p_++;
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            if (end_ - p_ < 4) return Fail(err, "bad \\u escape");
            unsigned cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p_++;
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
              else return Fail(err, "bad \\u hex digit");
            }
            // BMP-only encoding is enough for this directory (ASCII names).
            if (cp < 0x80) {
              out->push_back((char)cp);
            } else if (cp < 0x800) {
              out->push_back((char)(0xC0 | (cp >> 6)));
              out->push_back((char)(0x80 | (cp & 0x3F)));
            } else {
              out->push_back((char)(0xE0 | (cp >> 12)));
              out->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
              out->push_back((char)(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: return Fail(err, "unknown escape");
        }
      } else {
        out->push_back(c);
      }
    }
    if (p_ >= end_) return Fail(err, "unterminated string");
    ++p_;  // '"'
    return true;
  }

  bool ParseNumber(JsonValue* out, std::string* err) {
    const char* start = p_;
    if (p_ < end_ && *p_ == '-') ++p_;
    while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    if (p_ < end_ && *p_ == '.') {
      ++p_;
      while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    }
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
      ++p_;
      if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
      while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    }
    if (p_ == start) return Fail(err, "expected number");
    std::string text(start, p_ - start);
    char* endptr = nullptr;
    double v = strtod(text.c_str(), &endptr);
    if (endptr != text.c_str() + text.size()) return Fail(err, "bad number");
    out->type = JsonValue::kNumber;
    out->number = v;
    return true;
  }

  const char* p_;
  const char* end_;
};

bool JsonGetU64(const JsonValue* v, uint64_t* out) {
  if (!v || v->type != JsonValue::kNumber || v->number < 0.0 ||
      v->number > 9007199254740992.0) {
    return false;
  }
  *out = (uint64_t)v->number;
  return (double)*out == v->number;
}

bool JsonGetU32(const JsonValue* v, uint32_t* out) {
  uint64_t tmp = 0;
  if (!JsonGetU64(v, &tmp) || tmp > 0xFFFFFFFFull) return false;
  *out = (uint32_t)tmp;
  return true;
}

uint32_t LoadU32LE(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

uint64_t LoadU64LE(const uint8_t* p) {
  return (uint64_t)LoadU32LE(p) | ((uint64_t)LoadU32LE(p + 4) << 32);
}

uint64_t NowUs() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

// ---------------------------------------------------------------------------
// TlwuModel
// ---------------------------------------------------------------------------

TlwuModel::~TlwuModel() { Unload(); }

void TlwuModel::Unload() {
  if (map_ != nullptr) {
    munmap(map_, (size_t)map_len_);
    map_ = nullptr;
  }
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
  map_len_ = 0;
  payload_ = nullptr;
  info_ = TlwuModelInfo{};
}

bool TlwuModel::Load(const std::string& path, bool strict, std::string* err) {
  Unload();
  fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    *err = "open failed: " + std::string(strerror(errno));
    return false;
  }
  struct stat st;
  if (fstat(fd_, &st) != 0 || st.st_size < 20) {
    *err = "fstat failed or file too small";
    Unload();
    return false;
  }
  map_len_ = (uint64_t)st.st_size;
  void* m = mmap(nullptr, (size_t)map_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (m == MAP_FAILED) {
    *err = "mmap failed: " + std::string(strerror(errno));
    Unload();
    return false;
  }
  map_ = (uint8_t*)m;

  // Fixed 20-byte header: magic[8] + version u32 le + header_len u64 le.
  if (memcmp(map_, "DF2P0001", 8) != 0) {
    *err = "bad magic (expected DF2P0001)";
    Unload();
    return false;
  }
  const uint32_t version = LoadU32LE(map_ + 8);
  const uint64_t dir_len = LoadU64LE(map_ + 12);
  if (version != 1u) {
    *err = "unsupported version";
    Unload();
    return false;
  }
  if (dir_len == 0 || dir_len > (1ull << 20) || 20ull + dir_len > map_len_) {
    *err = "bad directory length";
    Unload();
    return false;
  }

  // JSON tensor directory.
  JsonValue root;
  {
    JsonParser parser((const char*)(map_ + 20), dir_len);
    if (!parser.Parse(&root, err) || root.type != JsonValue::kObject) {
      if (err->empty()) *err = "directory is not a JSON object";
      Unload();
      return false;
    }
  }

  TlwuModelInfo info;
  info.version = version;
  info.dir_len = dir_len;
  info.total_bytes = map_len_;
  info.payload_file_off = 20ull + dir_len;
  info.payload_bytes = map_len_ - info.payload_file_off;

  uint64_t tmp = 0;
  uint32_t tmp32 = 0;
  if (!JsonGetU64(root.Find("version"), &tmp) || tmp != 1) {
    *err = "directory version mismatch";
    Unload();
    return false;
  }
  if (const JsonValue* qs = root.Find("quant_scheme")) {
    if (qs->type != JsonValue::kString) {
      *err = "quant_scheme is not a string";
      Unload();
      return false;
    }
    info.quant_scheme = qs->str;
  }
  if (!JsonGetU32(root.Find("ffn_dim"), &tmp32)) {
    *err = "missing ffn_dim";
    Unload();
    return false;
  }
  info.ffn_dim = tmp32;

  const JsonValue* cfg = root.Find("config");
  if (!cfg || cfg->type != JsonValue::kObject) {
    *err = "missing config object";
    Unload();
    return false;
  }
  if (!JsonGetU32(cfg->Find("hidden_size"), &info.hidden_size) ||
      !JsonGetU32(cfg->Find("intermediate_size"), &tmp32) ||
      !JsonGetU32(cfg->Find("num_hidden_layers"), &info.num_layers) ||
      !JsonGetU32(cfg->Find("num_attention_heads"), &info.num_query_heads) ||
      !JsonGetU32(cfg->Find("num_key_value_heads"), &info.num_kv_heads) ||
      !JsonGetU32(cfg->Find("head_dim"), &info.head_dim) ||
      !JsonGetU32(cfg->Find("vocab_size"), &info.vocab_size)) {
    *err = "config field missing or not a uint";
    Unload();
    return false;
  }
  if (tmp32 != info.ffn_dim) {
    *err = "config.intermediate_size != ffn_dim";
    Unload();
    return false;
  }

  const JsonValue* tensors = root.Find("tensors");
  if (!tensors || tensors->type != JsonValue::kArray || tensors->arr.empty()) {
    *err = "missing tensors array";
    Unload();
    return false;
  }

  struct Range {
    uint64_t lo, hi;
  };
  std::vector<Range> ranges;
  ranges.reserve(tensors->arr.size() * 2);

  for (const JsonValue& tv : tensors->arr) {
    if (tv.type != JsonValue::kObject) {
      *err = "tensor entry is not an object";
      Unload();
      return false;
    }
    TlwuTensorInfo t;
    const JsonValue* name = tv.Find("name");
    if (!name || name->type != JsonValue::kString) {
      *err = "tensor missing name";
      Unload();
      return false;
    }
    t.name = name->str;
    const JsonValue* shape = tv.Find("shape");
    if (!shape || shape->type != JsonValue::kArray || shape->arr.empty()) {
      *err = "tensor " + t.name + " missing shape";
      Unload();
      return false;
    }
    t.numel = 1;
    for (const JsonValue& dim : shape->arr) {
      uint64_t d = 0;
      if (!JsonGetU64(&dim, &d) || d == 0) {
        *err = "tensor " + t.name + " bad shape dim";
        Unload();
        return false;
      }
      t.shape.push_back((int64_t)d);
      t.numel *= d;
    }
    if (!JsonGetU32(tv.Find("quant"), &t.quant) ||
        !JsonGetU64(tv.Find("data_off"), &t.data_off) ||
        !JsonGetU64(tv.Find("data_len"), &t.data_len) ||
        !JsonGetU64(tv.Find("scale_off"), &t.scale_off) ||
        !JsonGetU64(tv.Find("scale_len"), &t.scale_len)) {
      *err = "tensor " + t.name + " missing quant/off/len fields";
      Unload();
      return false;
    }
    // Quant-scheme length identities (q3_g64: 3-bit codes, group-64 fp16
    // scales; quant=0: raw bf16).
    uint64_t want_data = 0, want_scale = 0;
    if (t.quant == 0u) {
      want_data = t.numel * 2u;
      want_scale = 0;
    } else if (t.quant == 3u) {
      want_data = (t.numel * 3u + 7u) / 8u;
      want_scale = ((t.numel + 63u) / 64u) * 2u;
    } else {
      *err = "tensor " + t.name + " has unknown quant code";
      Unload();
      return false;
    }
    if (t.data_len != want_data || t.scale_len != want_scale) {
      *err = "tensor " + t.name + " length mismatch vs quant scheme";
      Unload();
      return false;
    }
    if (t.data_off + t.data_len > info.payload_bytes ||
        t.scale_off + t.scale_len > info.payload_bytes) {
      *err = "tensor " + t.name + " out of payload bounds";
      Unload();
      return false;
    }
    if (t.data_len) ranges.push_back({t.data_off, t.data_off + t.data_len});
    if (t.scale_len) ranges.push_back({t.scale_off, t.scale_off + t.scale_len});
    info.num_params += t.numel;
    info.tensors.push_back(std::move(t));
  }

  if (strict) {
    // Exact gap-free tiling of the payload by tensor ranges.
    std::sort(ranges.begin(), ranges.end(),
              [](const Range& a, const Range& b) { return a.lo < b.lo; });
    uint64_t cursor = 0;
    for (const Range& r : ranges) {
      if (r.lo != cursor) {
        *err = "payload ranges overlap or leave a gap";
        Unload();
        return false;
      }
      cursor = r.hi;
    }
    if (cursor != info.payload_bytes) {
      *err = "payload ranges do not cover the payload exactly";
      Unload();
      return false;
    }

    char buf[256];
    auto strict_fail = [&](const char* what, uint64_t got, uint64_t want) {
      snprintf(buf, sizeof(buf), "strict check failed: %s got %llu want %llu",
               what, (unsigned long long)got, (unsigned long long)want);
      *err = buf;
      Unload();
      return false;
    };
    if (info.dir_len != kTlwuExpectedDirLen)
      return strict_fail("dir_len", info.dir_len, kTlwuExpectedDirLen);
    if (info.total_bytes != kTlwuExpectedTotalBytes)
      return strict_fail("total_bytes", info.total_bytes, kTlwuExpectedTotalBytes);
    if (info.payload_bytes != kTlwuExpectedPayloadBytes)
      return strict_fail("payload_bytes", info.payload_bytes, kTlwuExpectedPayloadBytes);
    if (info.num_params != kTlwuExpectedParams)
      return strict_fail("num_params", info.num_params, kTlwuExpectedParams);
    if (info.tensors.size() != kTlwuExpectedTensors)
      return strict_fail("n_tensors", info.tensors.size(), kTlwuExpectedTensors);
    if (info.hidden_size != kTlwuHiddenDim)
      return strict_fail("hidden_size", info.hidden_size, kTlwuHiddenDim);
    if (info.ffn_dim != kTlwuFfnDim)
      return strict_fail("ffn_dim", info.ffn_dim, kTlwuFfnDim);
    if (info.num_layers != kTlwuNumLayers)
      return strict_fail("num_layers", info.num_layers, kTlwuNumLayers);
    if (info.num_query_heads != kTlwuNumQueryHeads)
      return strict_fail("num_query_heads", info.num_query_heads, kTlwuNumQueryHeads);
    if (info.num_kv_heads != kTlwuNumKvHeads)
      return strict_fail("num_kv_heads", info.num_kv_heads, kTlwuNumKvHeads);
    if (info.vocab_size != kTlwuVocabSize)
      return strict_fail("vocab_size", info.vocab_size, kTlwuVocabSize);
    if (info.quant_scheme != "q3_g64") {
      *err = "strict check failed: quant_scheme != q3_g64";
      Unload();
      return false;
    }
  }

  payload_ = map_ + info.payload_file_off;
  info_ = std::move(info);
  return true;
}

uint64_t TlwuModel::TouchPayload() {
  if (!payload_ || info_.payload_bytes == 0) return 0;
  volatile uint64_t sink = 0;
  const uint64_t n = info_.payload_bytes;
  for (uint64_t off = 0; off < n; off += 4096) {
    sink += *reinterpret_cast<volatile const uint8_t*>(payload_ + off);
  }
  sink += *reinterpret_cast<volatile const uint8_t*>(payload_ + n - 1);
  return sink;
}

const TlwuTensorInfo* TlwuModel::FindTensor(const std::string& name) const {
  for (const auto& t : info_.tensors) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// CpuStubBackend
// ---------------------------------------------------------------------------

bool CpuStubBackend::Propose(const TlwuRequestView& req, TlwuResponseView* resp) {
  if (!resp || !resp->draft_tokens || !resp->draft_conf || !req.context_tokens ||
      !req.tap_hidden) {
    return false;
  }
  const uint32_t k =
      std::max(1u, std::min(req.max_draft_k, kTlwuMaxDraftK));
  uint64_t h = 0x9E3779B97F4A7C15ull ^
               ((uint64_t)req.step_id * 0x100000001B3ull) ^
               (uint64_t)req.seed;
  for (uint32_t i = 0; i < req.n_ctx; ++i) {
    h = (h ^ req.context_tokens[i]) * 0x100000001B3ull;
  }
  const uint64_t bytes_per_tap =
      (uint64_t)req.hidden_dim * (req.tap_dtype == kTlwuTapDtypeF32 ? 4u : 2u);
  const uint64_t tap_bytes = (uint64_t)req.n_taps * bytes_per_tap;
  for (uint64_t i = 0; i < tap_bytes; i += 64) {
    h = (h ^ req.tap_hidden[i]) * 0x100000001B3ull;
  }
  uint64_t s = h ? h : 0x123456789ABCDEFull;
  for (uint32_t i = 0; i < k; ++i) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    const uint64_t x = s * 0x2545F4914F6CDD1Dull;
    resp->draft_tokens[i] = (int32_t)(x % vocab_size_);
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    const uint64_t y = s * 0x2545F4914F6CDD1Dull;
    resp->draft_conf[i] = (float)((double)(y >> 11) * (1.0 / 9007199254740992.0));
  }
  resp->n_draft = k;
  resp->status = kTlwuStatusOk;
  return true;
}

// ---------------------------------------------------------------------------
// TlwuDaemon
// ---------------------------------------------------------------------------

TlwuDaemon::~TlwuDaemon() {
  if (shm_ != nullptr) {
    munmap(shm_, shm_len_);
    shm_ = nullptr;
  }
  if (shm_fd_ >= 0) {
    close(shm_fd_);
    shm_fd_ = -1;
  }
}

bool TlwuDaemon::MapShm(int fd, std::string* err) {
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TlwuShmRing)) {
    *err = "shm object smaller than TlwuShmRing";
    return false;
  }
  shm_len_ = (size_t)st.st_size;
  void* m = mmap(nullptr, shm_len_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED) {
    *err = "shm mmap failed: " + std::string(strerror(errno));
    return false;
  }
  shm_ = (TlwuShmRing*)m;
  shm_fd_ = fd;
  if (shm_->magic != kTlwuShmMagic || shm_->version != kTlwuShmVersion) {
    *err = "shm magic/version mismatch (layout drift vs parent?)";
    munmap(shm_, shm_len_);
    shm_ = nullptr;
    shm_fd_ = -1;
    return false;
  }
  return true;
}

bool TlwuDaemon::AttachShmFd(int fd, std::string* err) {
  return MapShm(fd, err);
}

bool TlwuDaemon::AttachShmPath(const std::string& path, std::string* err) {
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    *err = "shm open failed: " + std::string(strerror(errno));
    return false;
  }
  if (!MapShm(fd, err)) {
    close(fd);
    return false;
  }
  return true;
}

int TlwuDaemon::Run() {
  if (!shm_ || !backend_) return 2;
  uint32_t seen = __atomic_load_n(&shm_->req_seq, __ATOMIC_ACQUIRE);
  while (true) {
    if (g_tlwu_daemon_stop || stop_requested_) break;
    if (__atomic_load_n(&shm_->shutdown_flag, __ATOMIC_ACQUIRE)) break;
    const uint32_t cur = __atomic_load_n(&shm_->req_seq, __ATOMIC_ACQUIRE);
    if (cur == seen) {
      TlwuFutexWait(&shm_->req_seq, cur, 100 /* ms, bounds signal latency */);
      continue;
    }
    seen = cur;
    if (__atomic_load_n(&shm_->shutdown_flag, __ATOMIC_ACQUIRE)) break;

    // Validate the request before touching payload areas.
    TlwuRequestView req;
    req.step_id = shm_->step_id;
    req.n_taps = shm_->n_taps;
    req.n_ctx = shm_->n_ctx;
    req.max_draft_k = shm_->max_draft_k;
    req.seed = shm_->seed;
    req.tap_dtype = shm_->tap_dtype;
    req.temperature = shm_->temperature;
    req.context_tokens = shm_->context_tokens;
    req.tap_hidden = shm_->tap_hidden;

    TlwuResponseView resp;
    resp.draft_tokens = shm_->draft_tokens;
    resp.draft_conf = shm_->draft_conf;
    if (shm_len_ >= sizeof(TlwuShmRing) + kTlwuExtHiddenBytes) {
      resp.out_hidden_bf16 = reinterpret_cast<uint16_t*>(
          reinterpret_cast<uint8_t*>(shm_) + sizeof(TlwuShmRing));
    }

    const bool valid = req.n_taps <= kTlwuMaxTaps &&
                       req.n_ctx <= kTlwuMaxCtxTokens &&
                       req.max_draft_k >= 1 &&
                       req.max_draft_k <= kTlwuMaxDraftK &&
                       req.tap_dtype <= kTlwuTapDtypeF32;

    uint32_t status = kTlwuStatusOk;
    uint32_t n_draft = 0;
    const uint64_t t0 = NowUs();
    if (valid) {
      if (backend_->Propose(req, &resp)) {
        status = resp.status;
        n_draft = resp.n_draft;
      } else {
        status = kTlwuStatusBackendError;
      }
    } else {
      status = kTlwuStatusBadRequest;
    }
    const uint64_t t1 = NowUs();

    shm_->status = status;
    shm_->n_draft = n_draft;
    shm_->latency_us = (uint32_t)(t1 - t0);
    __atomic_add_fetch(&shm_->resp_seq, 1u, __ATOMIC_RELEASE);
    TlwuFutexWake(&shm_->resp_seq, 1);
    ++served_;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Linux helpers
// ---------------------------------------------------------------------------

int TlwuFutexWait(volatile uint32_t* addr, uint32_t expected,
                  uint32_t timeout_ms) {
  struct timespec ts;
  ts.tv_sec = timeout_ms / 1000;
  ts.tv_nsec = (long)(timeout_ms % 1000) * 1000000L;
  // NOTE: non-private ops on purpose. The ring lives in a memfd MAP_SHARED
  // mapping shared across processes; FUTEX_*_PRIVATE is keyed per-mm and
  // would never match between parent and daemon.
  long r = syscall(SYS_futex, (uint32_t*)addr, FUTEX_WAIT, expected, &ts,
                   nullptr, 0);
  if (r == 0) return 0;
  return errno;
}

int TlwuFutexWake(volatile uint32_t* addr, int wake_count) {
  long r = syscall(SYS_futex, (uint32_t*)addr, FUTEX_WAKE, wake_count,
                   nullptr, nullptr, 0);
  if (r < 0) return errno;
  return (int)r;
}

bool TlwuForbiddenDeviceFdOpen(std::string* detail, bool allow_accel) {
  DIR* dir = opendir("/proc/self/fd");
  if (!dir) return false;
  bool found = false;
  struct dirent* de;
  while ((de = readdir(dir)) != nullptr) {
    if (de->d_name[0] == '.') continue;
    char link_path[300];
    snprintf(link_path, sizeof(link_path), "/proc/self/fd/%s", de->d_name);
    char target[256];
    ssize_t n = readlink(link_path, target, sizeof(target) - 1);
    if (n <= 0) continue;
    target[n] = '\0';
    if (strncmp(target, "/dev/kfd", 8) == 0 ||
        (!allow_accel && strncmp(target, "/dev/accel", 10) == 0)) {
      if (detail) *detail = target;
      found = true;
      break;
    }
  }
  closedir(dir);
  return found;
}

}  // namespace nc16
