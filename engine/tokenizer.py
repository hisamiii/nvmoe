"""Mistral Tekken v15 tokenizer + chat template + tool-calling formatter/parser.

Compatible with `mistral-vibe`, `opencode`, and OpenAI `/v1/chat/completions`:
  - Loads `tekken.json` directly from DEFAULT_SOURCE_MODEL_DIR (262,144 vocab:
    1,000 special tokens [0..999] + 261,144 byte-level BPE tokens [1000..262143]).
  - Uses fast C-backed `regex` / greedy BPE merge rank table (zero dependency on
    external `mistral_common` or `tiktoken` wheels!).
  - Supports `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[INST]`, `[/INST]`,
    `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`,
    `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`, `<s>`, `</s>`.
"""

from __future__ import annotations

import array as _array
import base64
import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import DEFAULT_TEKKEN_PATH

# Canonical NemoChonk-Nano / Tekken v15 special token IDs
BOS_ID = 1
EOS_ID = 2
INST_ID = 3
INST_END_ID = 4
TOOLS_ID = 5
TOOLS_END_ID = 6
TOOL_RESULTS_ID = 7
TOOL_RESULTS_END_ID = 8
TOOL_CALLS_ID = 9
IMG_ID = 10
PAD_ID = 11
SYSTEM_ID = 17
SYSTEM_END_ID = 18
ARGS_ID = 32
CALL_ID_ID = 33
THINK_ID = 34
THINK_END_ID = 35
MODEL_SETTINGS_ID = 36
MODEL_SETTINGS_END_ID = 37


def _bpe_merge(piece: bytes, ranks: Dict[bytes, int]) -> List[int]:
    """Exact Tiktoken/Tekken byte-level BPE merge over one pre-tokenized byte chunk."""
    n = len(piece)
    if n == 0:
        return []
    if n == 1:
        return [ranks[piece]]
    if piece in ranks:
        return [ranks[piece]]

    # Track token boundaries as indices into piece
    parts: List[bytes] = [piece[i : i + 1] for i in range(n)]
    while len(parts) > 1:
        best_rank = None
        best_idx = -1
        for i in range(len(parts) - 1):
            pair = parts[i] + parts[i + 1]
            r = ranks.get(pair)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return [ranks[p] for p in parts]


def _malloc_trim_zero() -> None:
    """Best-effort glibc malloc_trim(0) so freed parser pages return to the OS."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)
    except Exception:
        pass


class _TokenBytesView:
    """Lightweight sequence view over the compact token-byte blob."""

    __slots__ = ("_tok",)

    def __init__(self, tok: "TekkenTokenizer"):
        self._tok = tok

    def __len__(self) -> int:
        return self._tok.vocab_size

    def __getitem__(self, idx):
        tok = self._tok
        if isinstance(idx, slice):
            return [tok._token_bytes(i) for i in range(*idx.indices(tok.vocab_size))]
        i = int(idx)
        if i < 0:
            i += tok.vocab_size
        if i < 0 or i >= tok.vocab_size:
            raise IndexError(idx)
        return tok._token_bytes(i)

    def __iter__(self):
        tok = self._tok
        for i in range(tok.vocab_size):
            yield tok._token_bytes(i)


class _BytesToRankView:
    """Read-only mapping view over the compact vocab hash table (compat API)."""

    __slots__ = ("_tok",)

    def __init__(self, tok: "TekkenTokenizer"):
        self._tok = tok

    def __len__(self) -> int:
        return max(0, self._tok.vocab_size - self._tok.num_special_tokens)

    def get(self, key: bytes, default: Any = None) -> Any:
        r = self._tok._lookup_rank(key)
        return default if r < 0 else r

    def __getitem__(self, key: bytes) -> int:
        r = self._tok._lookup_rank(key)
        if r < 0:
            raise KeyError(key)
        return r

    def __contains__(self, key: object) -> bool:
        return isinstance(key, (bytes, bytearray)) and self._tok._lookup_rank(bytes(key)) >= 0


# Pre-tokenization fallback pattern compatible with Python's stdlib `re`
# (approximates Tekken's Unicode regex when `regex` package isn't installed).
_STDLIB_SPLIT_RE = re.compile(
    r"[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    re.UNICODE,
)


class TekkenTokenizer:
    """Mistral Tekken v15 byte-level BPE tokenizer + Vibe/OpenCode chat template."""

    def __init__(self, tekken_path: Optional[str | Path] = DEFAULT_TEKKEN_PATH):
        self.path = Path(tekken_path) if tekken_path else None
        self.num_special_tokens = 1000
        self.vocab_size = 262144
        self.special_str_to_id: Dict[str, int] = {}
        self.special_id_to_str: Dict[int, str] = {}
        self._vocab_off = 1000
        self._offsets: Optional[_array.array] = None
        self._lens: Optional[_array.array] = None
        self._blob: bytes = b""
        self._ht: Optional[_array.array] = None
        self._ht_mask = 0
        self._byte_rank: List[int] = [-1] * 256
        self.id_to_bytes = _TokenBytesView(self)
        self.bytes_to_rank = _BytesToRankView(self)
        self._split_re = _STDLIB_SPLIT_RE
        self._special_re: Optional[re.Pattern] = None

        if self.path is not None and self.path.is_file():
            self._load_tekken_json(self.path)
        else:
            self._init_minimal_fallback()
        _malloc_trim_zero()

    def _ensure_arrays(self) -> None:
        if self._offsets is None:
            self._vocab_off = int(self.num_special_tokens)
            self._offsets = _array.array("I", [0]) * int(self.vocab_size)
            self._lens = _array.array("H", [0]) * int(self.vocab_size)

    def _token_bytes(self, tid: int) -> bytes:
        ln = int(self._lens[tid]) if self._lens is not None else 0
        if ln <= 0:
            return b""
        off = int(self._offsets[tid])
        return self._blob[off : off + ln]

    def _build_lookup(self) -> None:
        self._ensure_arrays()
        assert self._offsets is not None and self._lens is not None
        blob = bytes(self._blob)
        self._blob = blob
        offsets = self._offsets
        lens = self._lens
        off = self._vocab_off
        vocab_size = int(self.vocab_size)
        target = max(16, max(0, vocab_size - off) * 2)
        size = 16
        while size < target:
            size <<= 1
        ht = _array.array("i", [0]) * size
        mask = size - 1
        byte_rank = [-1] * 256
        for tid in range(off, vocab_size):
            ln = int(lens[tid])
            if ln <= 0:
                continue
            o = int(offsets[tid])
            piece = blob[o : o + ln]
            if ln == 1:
                byte_rank[piece[0]] = tid - off
            h = hash(piece) & mask
            while True:
                v = int(ht[h])
                if v == 0:
                    ht[h] = tid + 1
                    break
                etid = v - 1
                eln = int(lens[etid])
                if eln == ln:
                    eo = int(offsets[etid])
                    if blob[eo : eo + eln] == piece:
                        ht[h] = tid + 1  # later rank overwrites duplicate (dict parity)
                        break
                h = (h + 1) & mask
        self._ht = ht
        self._ht_mask = mask
        self._byte_rank = byte_rank

    def _lookup_tid(self, piece: bytes) -> int:
        ln = len(piece)
        if ln == 0:
            return -1
        if ln == 1:
            r = self._byte_rank[piece[0]]
            if r >= 0:
                return self._vocab_off + r
        ht = self._ht
        if ht is None:
            return -1
        blob = self._blob
        offsets = self._offsets
        lens = self._lens
        assert offsets is not None and lens is not None
        mask = self._ht_mask
        h = hash(piece) & mask
        while True:
            v = int(ht[h])
            if v == 0:
                return -1
            tid = v - 1
            eln = int(lens[tid])
            if eln == ln:
                eo = int(offsets[tid])
                if blob[eo : eo + ln] == piece:
                    return tid
            h = (h + 1) & mask

    def _lookup_rank(self, piece: bytes) -> int:
        tid = self._lookup_tid(piece)
        return -1 if tid < 0 else tid - self._vocab_off

    def _bpe_merge_tids(self, piece: bytes) -> List[int]:
        n = len(piece)
        if n == 0:
            return []
        tid = self._lookup_tid(piece)
        if tid >= 0:
            return [tid]
        if n == 1:
            raise KeyError(piece)
        parts: List[bytes] = [piece[i : i + 1] for i in range(n)]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                pair = parts[i] + parts[i + 1]
                ptid = self._lookup_tid(pair)
                if ptid >= 0:
                    r = ptid - self._vocab_off
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        out: List[int] = []
        for p in parts:
            ptid = self._lookup_tid(p)
            if ptid < 0:
                raise KeyError(p)
            out.append(ptid)
        return out

    def _load_tekken_json(self, path: Path) -> None:
        named_specials: List[str] = []
        pattern: Optional[str] = None
        with path.open("rb") as f:
            prefix = f.read(65536)
            m = re.search(rb'"default_num_special_tokens"\s*:\s*(\d+)', prefix)
            if m:
                self.num_special_tokens = int(m.group(1))
            m = re.search(
                rb'"default_vocab_size"\s*:\s*(\d+)|"num_vocab_tokens"\s*:\s*(\d+)',
                prefix,
            )
            if m:
                self.vocab_size = int(m.group(1) or m.group(2))
            m = re.search(rb'"pattern"\s*:\s*"((?:\\.|[^"\\])*)"', prefix)
            if m:
                pattern = json.loads('"' + m.group(1).decode("utf-8") + '"')

            self._ensure_arrays()
            assert self._offsets is not None and self._lens is not None
            offsets = self._offsets
            lens = self._lens
            blob = bytearray()
            vocab_off = int(self.num_special_tokens)
            vocab_size = int(self.vocab_size)
            special_re = re.compile(
                rb'\{\s*"rank"\s*:\s*(\d+)\s*,\s*"token_str"\s*:\s*"((?:\\.|[^"\\])*)"'
            )
            vocab_re = re.compile(
                rb'\{\s*"rank"\s*:\s*(\d+)\s*,\s*"token_bytes"\s*:\s*"([A-Za-z0-9+/=]*)"'
            )
            chunk_bytes = 4 * 1024 * 1024
            carry = b""
            f.seek(0)
            while True:
                chunk = f.read(chunk_bytes)
                if not chunk:
                    break
                data = carry + chunk
                for vm in vocab_re.finditer(data):
                    rank = int(vm.group(1))
                    tid = vocab_off + rank
                    if tid >= vocab_size or int(lens[tid]) != 0:
                        continue
                    tb = base64.b64decode(vm.group(2))
                    if len(tb) > 65535:
                        raise ValueError("token_bytes too long")
                    offsets[tid] = len(blob)
                    lens[tid] = len(tb)
                    blob += tb
                for sm in special_re.finditer(data):
                    rank = int(sm.group(1))
                    if rank >= vocab_size or int(lens[rank]) != 0:
                        continue
                    raw = sm.group(2)
                    if b"\\" in raw:
                        s = json.loads('"' + raw.decode("utf-8") + '"')
                    else:
                        s = raw.decode("utf-8")
                    self.special_str_to_id[s] = rank
                    self.special_id_to_str[rank] = s
                    tb = s.encode("utf-8")
                    if len(tb) > 65535:
                        raise ValueError("token_str too long")
                    offsets[rank] = len(blob)
                    lens[rank] = len(tb)
                    blob += tb
                    if not s.startswith("<SPECIAL_"):
                        named_specials.append(s)
                carry = data[-4096:]
            self._blob = bytes(blob)
            if not blob:
                raise ValueError(f"tekken.json: no vocab entries parsed from {path}")

        if pattern:
            try:
                import regex as re_uni  # type: ignore

                self._split_re = re_uni.compile(pattern)
            except Exception:
                self._split_re = _STDLIB_SPLIT_RE

        named_specials.sort(key=len, reverse=True)
        if named_specials:
            self._special_re = re.compile("|".join(re.escape(s) for s in named_specials))
        self._build_lookup()

    def _init_minimal_fallback(self) -> None:
        """Lightweight byte-level fallback for unit tests without tekken.json on disk."""
        self._vocab_off = int(self.num_special_tokens)
        self._offsets = _array.array("I", [0]) * int(self.vocab_size)
        self._lens = _array.array("H", [0]) * int(self.vocab_size)
        self._blob = b""
        base_specials = {
            0: "<unk>",
            1: "<s>",
            2: "</s>",
            3: "[INST]",
            4: "[/INST]",
            5: "[AVAILABLE_TOOLS]",
            6: "[/AVAILABLE_TOOLS]",
            7: "[TOOL_RESULTS]",
            8: "[/TOOL_RESULTS]",
            9: "[TOOL_CALLS]",
            11: "<pad>",
            17: "[SYSTEM_PROMPT]",
            18: "[/SYSTEM_PROMPT]",
            32: "[ARGS]",
            33: "[CALL_ID]",
            34: "[THINK]",
            35: "[/THINK]",
            36: "[MODEL_SETTINGS]",
            37: "[/MODEL_SETTINGS]",
        }
        for tid, s in base_specials.items():
            self.special_str_to_id[s] = tid
            self.special_id_to_str[tid] = s
            tb = s.encode("utf-8")
            self._offsets[tid] = len(self._blob)
            self._lens[tid] = len(tb)
            self._blob += tb
        self._special_re = re.compile(
            "|".join(re.escape(s) for s in sorted(base_specials.values(), key=len, reverse=True))
        )
        for b in range(256):
            bb = bytes([b])
            tid = int(self.num_special_tokens) + b
            if tid < int(self.vocab_size):
                self._offsets[tid] = len(self._blob)
                self._lens[tid] = 1
                self._blob += bb
        self._build_lookup()

    @property
    def bos_id(self) -> int:
        return self.special_str_to_id.get("<s>", BOS_ID)

    @property
    def eos_id(self) -> int:
        return self.special_str_to_id.get("</s>", EOS_ID)

    def encode_text(self, text: str, allow_special: bool = False) -> List[int]:
        if not text:
            return []
        if allow_special and self._special_re is not None:
            out: List[int] = []
            pos = 0
            for m in self._special_re.finditer(text):
                if m.start() > pos:
                    out.extend(self._encode_ordinary(text[pos : m.start()]))
                out.append(self.special_str_to_id[m.group(0)])
                pos = m.end()
            if pos < len(text):
                out.extend(self._encode_ordinary(text[pos:]))
            return out
        return self._encode_ordinary(text)

    def _encode_ordinary(self, text: str) -> List[int]:
        out: List[int] = []
        for m in self._split_re.finditer(text):
            chunk = m.group(0).encode("utf-8")
            out.extend(self._bpe_merge_tids(chunk))
        return out

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        offsets = self._offsets
        lens = self._lens
        blob = self._blob
        vocab_size = int(self.vocab_size)
        num_special = int(self.num_special_tokens)
        assert offsets is not None and lens is not None
        for tid in token_ids:
            t = int(tid)
            if t < 0 or t >= vocab_size:
                continue
            if skip_special_tokens and t < num_special:
                continue
            ln = int(lens[t])
            if ln > 0:
                o = int(offsets[t])
                buf.extend(blob[o : o + ln])
        return buf.decode("utf-8", errors="replace")

    def decode_token(self, token_id: int, skip_special_tokens: bool = False) -> str:
        return self.decode([token_id], skip_special_tokens=skip_special_tokens)

    # -----------------------------------------------------------------------
    # Mistral / NemoChonk Chat Template & Tool-Calling (mistral-vibe & opencode)
    # -----------------------------------------------------------------------

    def format_chat(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        """Encodes OpenAI-format messages + tools into exact Tekken v15 token IDs."""
        ids: List[int] = [self.bos_id]

        # Optional model settings (reasoning_effort)
        if reasoning_effort in ("low", "high", "max"):
            ids.append(self.special_str_to_id.get("[MODEL_SETTINGS]", MODEL_SETTINGS_ID))
            ids.extend(self.encode_text(json.dumps({"reasoning_effort": reasoning_effort})))
            ids.append(self.special_str_to_id.get("[/MODEL_SETTINGS]", MODEL_SETTINGS_END_ID))

        # Collect leading system messages
        sys_parts: List[str] = []
        rest: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "system" and not rest:
                content = _flatten_content(msg.get("content", ""))
                if content:
                    sys_parts.append(content)
            else:
                rest.append(msg)

        if sys_parts:
            ids.append(self.special_str_to_id.get("[SYSTEM_PROMPT]", SYSTEM_ID))
            ids.extend(self.encode_text("\n\n".join(sys_parts)))
            ids.append(self.special_str_to_id.get("[/SYSTEM_PROMPT]", SYSTEM_END_ID))

        if tools:
            ids.append(self.special_str_to_id.get("[AVAILABLE_TOOLS]", TOOLS_ID))
            ids.extend(self.encode_text(json.dumps(list(tools), ensure_ascii=False)))
            ids.append(self.special_str_to_id.get("[/AVAILABLE_TOOLS]", TOOLS_END_ID))

        for msg in rest:
            role = msg.get("role", "user")
            content = _flatten_content(msg.get("content", ""))

            if role == "user":
                ids.append(self.special_str_to_id.get("[INST]", INST_ID))
                ids.extend(self.encode_text(content))
                ids.append(self.special_str_to_id.get("[/INST]", INST_END_ID))
            elif role == "assistant":
                reasoning = msg.get("reasoning_content")
                if reasoning:
                    ids.append(self.special_str_to_id.get("[THINK]", THINK_ID))
                    ids.extend(self.encode_text(str(reasoning)))
                    ids.append(self.special_str_to_id.get("[/THINK]", THINK_END_ID))
                if content:
                    ids.extend(self.encode_text(content))
                tool_calls = msg.get("tool_calls") or []
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = str(fn.get("name", ""))
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    call_id = str(tc.get("id", ""))
                    ids.append(self.special_str_to_id.get("[TOOL_CALLS]", TOOL_CALLS_ID))
                    ids.extend(self.encode_text(name))
                    if call_id:
                        ids.append(self.special_str_to_id.get("[CALL_ID]", CALL_ID_ID))
                        ids.extend(self.encode_text(call_id))
                    ids.append(self.special_str_to_id.get("[ARGS]", ARGS_ID))
                    ids.extend(self.encode_text(args))
                ids.append(self.eos_id)
            elif role == "tool":
                ids.append(self.special_str_to_id.get("[TOOL_RESULTS]", TOOL_RESULTS_ID))
                call_id = msg.get("tool_call_id")
                if call_id:
                    ids.append(self.special_str_to_id.get("[CALL_ID]", CALL_ID_ID))
                    ids.extend(self.encode_text(str(call_id)))
                ids.extend(self.encode_text(content))
                ids.append(self.special_str_to_id.get("[/TOOL_RESULTS]", TOOL_RESULTS_END_ID))
            elif role == "system":
                ids.append(self.special_str_to_id.get("[SYSTEM_PROMPT]", SYSTEM_ID))
                ids.extend(self.encode_text(content))
                ids.append(self.special_str_to_id.get("[/SYSTEM_PROMPT]", SYSTEM_END_ID))

        if add_generation_prompt and rest and rest[-1].get("role") == "assistant":
            pass
        return ids


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def parse_assistant_output(text: str) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """Parses raw assistant output into (content, reasoning_content, tool_calls).

    Supports BOTH Mistral Tekken v15 `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` format
    AND JSON-array `[TOOL_CALLS][{"name": ..., "arguments": ...}]` format so both
    `mistral-vibe` and `opencode` work seamlessly.
    """
    reasoning: Optional[str] = None
    rem = text

    # 1. Extract [THINK]...[/THINK]
    if "[THINK]" in rem:
        m = re.search(r"\[THINK\](.*?)\[/THINK\]", rem, flags=re.S)
        if m:
            reasoning = m.group(1)
            rem = rem[: m.start()] + rem[m.end() :]
        else:
            # Unclosed thinking trace
            idx = rem.find("[THINK]")
            reasoning = rem[idx + len("[THINK]") :]
            rem = rem[:idx]

    # 2. Extract [TOOL_CALLS]
    tool_calls: List[Dict[str, Any]] = []
    if "[TOOL_CALLS]" in rem:
        first_idx = rem.find("[TOOL_CALLS]")
        content = rem[:first_idx].strip()
        tail = rem[first_idx:]
        segments = [s for s in tail.split("[TOOL_CALLS]") if s]
        for seg in segments:
            seg_s = seg.strip()
            if seg_s.startswith("[") or seg_s.startswith("{"):
                # JSON list or object format
                try:
                    parsed = json.loads(seg_s)
                    items = parsed if isinstance(parsed, list) else [parsed]
                    for it in items:
                        args = it.get("arguments", {})
                        args_s = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                        tool_calls.append(
                            {
                                "id": str(it.get("id") or f"call_{uuid.uuid4().hex[:9]}"),
                                "type": "function",
                                "function": {
                                    "name": str(it.get("name", "")),
                                    "arguments": args_s,
                                },
                            }
                        )
                    continue
                except json.JSONDecodeError:
                    pass
            # Native Tekken v15 format: name([CALL_ID]id)?[ARGS]json
            name_part = seg_s
            call_id = f"call_{uuid.uuid4().hex[:9]}"
            args_str = "{}"
            if "[ARGS]" in name_part:
                name_part, args_str = name_part.split("[ARGS]", 1)
                args_str = args_str.strip()
            if "[CALL_ID]" in name_part:
                name_part, cid = name_part.split("[CALL_ID]", 1)
                if cid.strip():
                    call_id = cid.strip()
            name = name_part.strip()
            if name:
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
        return content, reasoning, tool_calls

    return rem, reasoning, tool_calls
