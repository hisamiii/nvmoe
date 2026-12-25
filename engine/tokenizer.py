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
        self.bytes_to_rank: Dict[bytes, int] = {}
        self.id_to_bytes: List[bytes] = []
        self._split_re = _STDLIB_SPLIT_RE
        self._special_re: Optional[re.Pattern] = None

        if self.path is not None and self.path.is_file():
            self._load_tekken_json(self.path)
        else:
            self._init_minimal_fallback()

    def _load_tekken_json(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data.get("config", {})
        self.num_special_tokens = int(cfg.get("default_num_special_tokens", 1000))
        self.vocab_size = int(cfg.get("default_vocab_size", 262144))

        # Try optional `regex` module for exact Unicode category classes (\p{L}, \p{N})
        pattern = cfg.get("pattern")
        if pattern:
            try:
                import regex as re_uni  # type: ignore

                self._split_re = re_uni.compile(pattern)
            except Exception:
                self._split_re = _STDLIB_SPLIT_RE

        # Special tokens [0 .. num_special_tokens-1]
        self.id_to_bytes = [b""] * self.vocab_size
        named_specials: List[str] = []
        for entry in data.get("special_tokens", []):
            rk = int(entry["rank"])
            s = str(entry["token_str"])
            self.special_str_to_id[s] = rk
            self.special_id_to_str[rk] = s
            self.id_to_bytes[rk] = s.encode("utf-8")
            if not s.startswith("<SPECIAL_"):
                named_specials.append(s)

        # Sort longest-first so "[/TOOL_RESULTS]" matches before "["
        named_specials.sort(key=len, reverse=True)
        if named_specials:
            self._special_re = re.compile("|".join(re.escape(s) for s in named_specials))

        # Byte-level BPE vocab [num_special_tokens .. vocab_size-1]
        offset = self.num_special_tokens
        for entry in data.get("vocab", []):
            rk = int(entry["rank"])
            tid = offset + rk
            if tid >= self.vocab_size:
                continue
            tb = base64.b64decode(entry["token_bytes"])
            self.bytes_to_rank[tb] = rk
            self.id_to_bytes[tid] = tb

    def _init_minimal_fallback(self) -> None:
        """Lightweight byte-level fallback for unit tests without tekken.json on disk."""
        self.id_to_bytes = [b""] * self.vocab_size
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
            self.id_to_bytes[tid] = s.encode("utf-8")
        self._special_re = re.compile(
            "|".join(re.escape(s) for s in sorted(base_specials.values(), key=len, reverse=True))
        )
        for b in range(256):
            bb = bytes([b])
            self.bytes_to_rank[bb] = b
            self.id_to_bytes[self.num_special_tokens + b] = bb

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
        off = self.num_special_tokens
        ranks = self.bytes_to_rank
        for m in self._split_re.finditer(text):
            chunk = m.group(0).encode("utf-8")
            for rk in _bpe_merge(chunk, ranks):
                out.append(off + rk)
        return out

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        for tid in token_ids:
            t = int(tid)
            if t < 0 or t >= self.vocab_size:
                continue
            if skip_special_tokens and t < self.num_special_tokens:
                continue
            buf.extend(self.id_to_bytes[t])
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
