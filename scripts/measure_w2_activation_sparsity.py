#!/usr/bin/env python3
"""cpu-only numpy reimplementation of the nemochonk_ref.py forward (bf16-faithful)
to measure exact clamped_relu2 activation zero fractions for:
  - 4 dense mlp w2 inputs (file layers 1,3,69,71; K=12288)
  - 28 shared-expert w2 inputs (moe file layers; K=4096)
  - routed-expert w2 inputs (validation vs known 82.3% zero fraction)
on the real decode_cot_code trace (first 512 tokens of traces_28l.npz decode_ids).

validates against H_28L_decode.npy (exact gpu reference routed inputs h).
strictly cpu: no torch, no gpu. ram cap 2.0 gib asserted per block.
"""
import json
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "16")
import numpy as np

sys.path.insert(0, "/home/q/Development/Scratch/mxfp4-entropy-probe")
from mxfp4_io import SafetensorsMmap, E2M1_VAL, unpack_nibbles

PROBE = "/home/q/Development/Scratch/mxfp4-entropy-probe"
OUT_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w2_sparsity_masks.npz")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w2_sparsity_stats.json")
SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 512

HIDDEN = 3072
N_STREAMS = 3
RMS_EPS = 1e-5
CLAMP = 16.0
MAX_FORGET = 0.1
N_EXP = 512
TOPK = 10
ROUTE_SCALE = 3.16
LATENT = 768
EXP_HID = 4096
GDP_HEADS = 24
GDP_GROUPS = 24
GDP_KDIM = 128
GDP_VDIM = 64
GDP_HH = 3
GDP_CONV = 4
GDP_NORM_EPS = 1e-5
L2_EPS = 1e-6

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def layer_types_from_pattern(pattern):
    types = []
    i = 0
    while i < len(pattern):
        sym, fol = pattern[i], pattern[i + 1 : i + 2]
        if sym in "M*" and fol == "E":
            types.append("shortcut_moe_gdp" if sym == "M" else "shortcut_moe_attn")
            i += 2
        elif sym == "M":
            types.append("linear_attention")
            i += 1
        elif sym == "-":
            types.append("mlp")
            i += 1
        else:
            raise ValueError(f"bad pattern char {sym!r} at {i}")
    return types


def sublayer_indices(layer_types):
    idx, i = [], 0
    for t in layer_types:
        idx.append(i)
        i += 2 if t.startswith("shortcut_moe") else 1
    return idx


LAYER_TYPES = layer_types_from_pattern(PATTERN)
SUBLAYERS = sublayer_indices(LAYER_TYPES)


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] rss={rss_gib():.2f}G {msg}", flush=True)


def bf16_round(x):
    """round fp32 array to nearest bf16 (rne), returned as fp32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) & 0xFFFF0000).view(np.float32)


def gemm_bf16(a, w):
    """bf16 gemm mimic: fp32 accumulate of bf16-valued operands, rne round to bf16."""
    return bf16_round(a @ w.T)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def silu(x):
    return x * sigmoid(x)


def rms_norm(x, weight, eps=RMS_EPS):
    xf = np.asarray(x, dtype=np.float32)
    return bf16_round(xf * (1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)) * weight)


def read_streams(streams, read_weights):
    s = streams.shape[0]
    stacked = streams.reshape(s, N_STREAMS, HIDDEN)
    return bf16_round((stacked * read_weights[None, :, None]).sum(axis=1))


def write_streams(streams, update, write, retention):
    s = streams.shape[0]
    stacked = streams.reshape(s, N_STREAMS, HIDDEN)
    written = stacked * retention[None, :, None] + update[:, None, :] * write[None, :, None]
    return bf16_round(written).reshape(s, N_STREAMS * HIDDEN)


def conn_factors(read_logit, write_logit, retention_logit):
    read = sigmoid(read_logit.astype(np.float32))
    write = 2.0 * sigmoid(write_logit.astype(np.float32))
    retention = 1.0 - MAX_FORGET * sigmoid(-retention_logit.astype(np.float32))
    return read, write, retention


def clamped_relu2(x, clamp=CLAMP):
    c = bf16_round(clamp * np.tanh(x.astype(np.float32) / clamp))
    return bf16_round(np.square(np.maximum(c, 0.0)))


def l2_normalize(x):
    return x * (1.0 / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + L2_EPS))


def householder_major(w, heads, steps):
    r = w.shape[0]
    return w.reshape(heads, steps, -1, w.shape[1]).transpose(1, 0, 2, 3).reshape(r, w.shape[1])


class St:
    def __init__(self):
        self.st = SafetensorsMmap()

    def g(self, name):
        """bf16/f32 tensor as float32 (bf16 values exact); drops mmap pages after copy."""
        v = self.st.get_f32(name)
        self.drop()
        return v

    def drop(self):
        import mmap as _mmap
        for mm in self.st._mmaps.values():
            try:
                mm.madvise(_mmap.MADV_DONTNEED)
            except OSError:
                pass


def load_block_tensors(st, sub, ltype):
    p = f"layers.{sub}."
    t = {}
    if ltype == "mlp":
        t["norm"] = st.g(p + "ffn_norm.weight")
        t["w1"] = st.g(p + "ffn.ffn.w1.weight")
        t["w2"] = st.g(p + "ffn.ffn.w2.weight")
        t["conn"] = tuple(st.g(p + f"ffn_connection.{n}") for n in
                          ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"))
    elif ltype == "linear_attention":
        t["norm"] = st.g(p + "attention_norm.weight")
        t["conn"] = tuple(st.g(p + f"attention_connection.{n}") for n in
                          ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"))
        load_gdp(st, p, t)
    elif ltype in ("shortcut_moe_attn", "shortcut_moe_gdp"):
        t["shortcut_norm"] = st.g(p + "shortcut_moe_pre_norm.weight")
        t["shortcut_read_logit"] = st.g(p + "shortcut_moe_reader.read_logit")
        t["gate"] = st.g(p + "gate.weight")
        t["router_biases"] = st.g(p + "router_biases")
        t["down_proj"] = st.g(p + "routed_expert_down_proj.weight")
        t["up_proj"] = st.g(p + "routed_expert_up_proj.weight")
        t["latent_norm"] = st.g(p + "routed_expert_norm.weight")
        t["ffn_norm"] = st.g(p + "ffn_norm.weight")
        t["mixer_conn"] = tuple(st.g(p + f"attention_connection.{n}") for n in
                                ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"))
        t["moe_conn"] = tuple(st.g(p + f"ffn_connection.{n}") for n in
                              ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"))
        t["attn_norm"] = st.g(p + "attention_norm.weight")
        t["shared_w1"] = st.g(p + "shared_experts.w1.weight")
        t["shared_w2"] = st.g(p + "shared_experts.w2.weight")
        if ltype == "shortcut_moe_attn":
            t["attn_wq"] = st.g(p + "attention.wq.weight")
            t["attn_wk"] = st.g(p + "attention.wk.weight")
            t["attn_wv"] = st.g(p + "attention.wv.weight")
            t["attn_wo"] = st.g(p + "attention.wo.weight")
        else:
            load_gdp(st, p, t)
    else:
        raise ValueError(ltype)
    return t


def load_gdp(st, p, t):
    t["g_wo_gate"] = st.g(p + "attention.wo_gate.weight")
    t["g_wv"] = householder_major(st.g(p + "attention.wv.weight"), GDP_HEADS, GDP_HH)
    t["g_wk"] = householder_major(st.g(p + "attention.wk.weight"), GDP_GROUPS, GDP_HH)
    t["g_wq"] = st.g(p + "attention.wq.weight")
    t["g_w_beta"] = householder_major(st.g(p + "attention.w_beta.weight"), GDP_HEADS, GDP_HH)
    t["g_w_decay"] = st.g(p + "attention.w_decay.weight")
    t["g_v_conv"] = householder_major(st.g(p + "attention.v_conv1d.weight"), GDP_HEADS, GDP_HH)
    t["g_k_conv"] = householder_major(st.g(p + "attention.k_conv1d.weight"), GDP_GROUPS, GDP_HH)
    t["g_q_conv"] = st.g(p + "attention.q_conv1d.weight")
    t["g_A_log"] = st.g(p + "attention.decay.A_log")
    t["g_dt_bias"] = st.g(p + "attention.decay.dt_bias")
    t["g_o_norm"] = st.g(p + "attention.o_norm.weight")
    t["g_wo"] = st.g(p + "attention.wo.weight")


def gdp_mixer(x, t):
    """x: (s, 3072) bf16-valued f32. returns (s, 3072) bf16-valued f32."""
    s = x.shape[0]
    W_in = np.concatenate([t["g_wo_gate"], t["g_wv"], t["g_wk"], t["g_wq"],
                           t["g_w_beta"], t["g_w_decay"]], axis=0)  # (18432, 3072)
    proj = gemm_bf16(x, W_in)  # (s, 18432)
    del W_in
    gate = proj[:, :1536]
    mixed = proj[:, 1536 : 1536 + 16896]
    beta_in = proj[:, 1536 + 16896 : 1536 + 16896 + 72]
    decay_in = proj[:, 1536 + 16896 + 72 :]
    del proj
    # depthwise causal conv (kernel 4, pad 3, take first s), bf16 out, then silu bf16
    conv_w = np.concatenate([t["g_v_conv"], t["g_k_conv"], t["g_q_conv"]], axis=0)  # (16896, 4)
    C = mixed.shape[1]
    inp = np.concatenate([np.zeros((GDP_CONV - 1, C), dtype=np.float32), mixed], axis=0)
    conv = np.zeros((s, C), dtype=np.float32)
    for i in range(GDP_CONV):
        conv += conv_w[:, i][None, :] * inp[i : i + s]
    del inp, mixed
    conv = bf16_round(conv)
    conv = bf16_round(silu(conv))
    value = conv[:, :4608].reshape(s * GDP_HH, GDP_HEADS, GDP_VDIM)
    key = conv[:, 4608 : 4608 + 9216].reshape(s * GDP_HH, GDP_GROUPS, GDP_KDIM)
    query = conv[:, 4608 + 9216 :].reshape(s, GDP_GROUPS, GDP_KDIM)
    del conv
    beta = sigmoid(beta_in.astype(np.float32))  # (s, 72) f32
    beta = beta.reshape(s, GDP_HH, GDP_HEADS).reshape(s * GDP_HH, GDP_HEADS)
    bt = beta.T.copy()  # (24, s*3)
    del beta, beta_in
    log_decay = -np.exp(t["g_A_log"].astype(np.float32))[None, :] * softplus(
        decay_in.astype(np.float32) + t["g_dt_bias"].astype(np.float32)[None, :])  # (s, 24)
    del decay_in
    dec = np.exp(log_decay.T)  # (24, s)
    del log_decay
    q = l2_normalize(query.transpose(1, 0, 2).astype(np.float32)) / (GDP_KDIM ** 0.5)  # (24, s, 128)
    k = l2_normalize(key.transpose(1, 0, 2).astype(np.float32))  # (24, s*3, 128)
    v = value.transpose(1, 0, 2).astype(np.float32)  # (24, s*3, 64)
    del query, key, value
    state = np.zeros((GDP_HEADS, GDP_KDIM, GDP_VDIM), dtype=np.float32)
    outs = np.empty((s, GDP_HEADS, GDP_VDIM), dtype=np.float32)
    for tok in range(s):
        state *= dec[:, tok][:, None, None]
        for u in range(tok * GDP_HH, (tok + 1) * GDP_HH):
            kt = k[:, u]  # (24, 128)
            delta = (v[:, u] - np.sum(state * kt[:, :, None], axis=1)) * bt[:, u][:, None]
            state += kt[:, :, None] * delta[:, None, :]
        outs[tok] = np.sum(state * q[:, tok][:, :, None], axis=1)
    del k, v, q, bt, dec, state
    out = bf16_round(outs).reshape(s, GDP_HEADS * GDP_VDIM)  # (s, 1536)
    del outs
    gated = out.astype(np.float32) * silu(gate.astype(np.float32))  # f32, no round
    del out, gate
    grouped = gated.reshape(s, GDP_HEADS, GDP_VDIM)
    grouped = grouped * (1.0 / np.sqrt(np.mean(grouped * grouped, axis=-1, keepdims=True) + GDP_NORM_EPS))
    normed = bf16_round(grouped.reshape(s, GDP_HEADS * GDP_VDIM) * t["g_o_norm"].astype(np.float32)[None, :])
    del grouped, gated
    return gemm_bf16(normed, t["g_wo"])


def dsa_attention_dense(x, t):
    """x: (s, 3072). dense causal nope gqa attention, scale 1/16, bf16 rounded outputs."""
    s = x.shape[0]
    q = gemm_bf16(x, t["attn_wq"]).reshape(s, 16, 256).transpose(1, 0, 2)  # (16, s, 256)
    k = gemm_bf16(x, t["attn_wk"]).reshape(s, 1, 256).transpose(1, 0, 2)
    v = gemm_bf16(x, t["attn_wv"]).reshape(s, 1, 256).transpose(1, 0, 2)
    k = np.repeat(k, 16, axis=0)
    v = np.repeat(v, 16, axis=0)
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    del q, k, v
    scores = np.matmul(qf, kf.transpose(0, 2, 1)) * (1.0 / 16.0)  # (16, s, s)
    del qf, kf
    ar = np.arange(s)
    mask = ar[None, :] > ar[:, None]  # (s, s) True where key position is in the future
    scores[:, mask] = -np.inf
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    o = np.matmul(scores, vf)  # (16, s, 256) f32
    del scores, vf
    o = bf16_round(o.transpose(1, 0, 2).reshape(s, 4096))
    return gemm_bf16(o, t["attn_wo"])


def dense_mlp(x, t, record):
    z = gemm_bf16(x, t["w1"])  # (s, 12288)
    a = clamped_relu2(z)
    if record is not None:
        record("dense", a)
    del z
    return gemm_bf16(a, t["w2"])


def dequant_chunk(st, sub, experts, proj):
    """dequant mxfp4 for a list of experts -> list of bf16-valued f32 arrays (out, in)."""
    ws = []
    for e in experts:
        packed = np.array(st.st.get_u8(f"layers.{sub}.experts.{e}.{proj}.weight"))
        scales = np.array(st.st.get_u8(f"layers.{sub}.experts.{e}.{proj}.weight_scale"))
        st.drop()
        nib = unpack_nibbles(packed)
        del packed
        vals = E2M1_VAL[nib]
        del nib
        shp = vals.shape
        vals_blk = vals.reshape(shp[:-1] + (shp[-1] // 32, 32))
        sc = np.ldexp(np.ones(scales.shape, dtype=np.float32), scales.astype(np.int32) - 127)
        del scales
        W = (vals_blk * sc[..., None]).reshape(shp)
        del vals, vals_blk, sc
        ws.append(bf16_round(W))
        del W
    return ws


def shortcut_moe_block(streams, t, st, sub, ltype, rec):
    s = streams.shape[0]
    # routed input (pre-mixer read + shortcut norm)
    read = sigmoid(t["shortcut_read_logit"].astype(np.float32))
    routed_input = rms_norm(read_streams(streams, read), t["shortcut_norm"])
    # router
    logits = routed_input.astype(np.float32) @ t["gate"].astype(np.float32).T  # (s, 512) f32
    scores = sigmoid(logits)
    keys = scores + t["router_biases"].astype(np.float32)[None, :]
    order = np.argsort(-keys, axis=1, kind="stable")[:, :TOPK]
    idx = order  # (s, 10)
    w_sel = np.take_along_axis(scores, idx, axis=1)
    weights = w_sel / w_sel.sum(axis=1, keepdims=True) * ROUTE_SCALE  # (s, 10) f32
    del logits, scores, keys, w_sel
    # expert input h
    h = gemm_bf16(routed_input, t["down_proj"])  # (s, 768) bf16
    rec("h", h, sub)
    del routed_input
    # routed experts, grouped by expert, ascending expert order (matches reference chunk order)
    flat_e = idx.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_t = np.repeat(np.arange(s), TOPK)
    order_e = np.argsort(flat_e, kind="stable")
    flat_e, flat_w, flat_t = flat_e[order_e], flat_w[order_e], flat_t[order_e]
    counts = np.bincount(flat_e, minlength=N_EXP)
    ends = np.cumsum(counts)
    starts = ends - counts
    out = np.zeros((s, LATENT), dtype=np.float32)
    routed_nz = 0
    routed_tot = 0
    uniq = np.unique(flat_e)
    CH = 4
    for c0 in range(0, len(uniq), CH):
        chunk = uniq[c0 : c0 + CH]
        w1s = dequant_chunk(st, sub, chunk, "w1")
        w2s = dequant_chunk(st, sub, chunk, "w2")
        for j, e in enumerate(chunk):
            s0, s1 = int(starts[e]), int(ends[e])
            if s1 <= s0:
                continue
            rows = flat_t[s0:s1]
            ws = flat_w[s0:s1]
            he = h[rows]  # (n, 768)
            z = gemm_bf16(he, w1s[j])  # (n, 4096)
            a = clamped_relu2(z)
            routed_nz += int(np.count_nonzero(a))
            routed_tot += a.size
            aw = bf16_round(a * ws[:, None].astype(np.float32))
            o = gemm_bf16(aw, w2s[j])  # (n, 768)
            out[rows] += o
            del he, z, a, aw, o
        del w1s, w2s
    rec("routed_stat", (routed_nz, routed_tot), sub)
    del h, flat_e, flat_w, flat_t, order_e, counts, ends, starts, idx, weights
    # routed output proj
    normed = rms_norm(out, t["latent_norm"])  # f32 in, bf16 out
    del out
    routed = gemm_bf16(normed, t["up_proj"])  # (s, 3072) bf16
    del normed
    # mixer on the pre-moe read
    read, write, retention = conn_factors(*t["mixer_conn"])
    mixer_input = rms_norm(read_streams(streams, read), t["attn_norm"])
    if ltype == "shortcut_moe_attn":
        update = dsa_attention_dense(mixer_input, t)
    else:
        update = gdp_mixer(mixer_input, t)
    del mixer_input
    streams = write_streams(streams, update, write, retention)
    del update
    # shared expert on the post-mixer read
    read, write, retention = conn_factors(*t["moe_conn"])
    shared_input = rms_norm(read_streams(streams, read), t["ffn_norm"])
    zsh = gemm_bf16(shared_input, t["shared_w1"])  # (s, 4096)
    del shared_input
    aw_sh = clamped_relu2(zsh)
    del zsh
    rec("shared", aw_sh, sub)
    shared = gemm_bf16(aw_sh, t["shared_w2"])  # (s, 3072)
    del aw_sh
    update = bf16_round(routed + shared)
    del routed, shared
    streams = write_streams(streams, update, write, retention)
    del update
    return streams


def main():
    t_start = time.time()
    traces = np.load(os.path.join(PROBE, "traces_28l.npz"))
    ids = traces["decode_ids"][:SEQ].astype(np.int64)
    log(f"trace decode_cot_code first {SEQ} tokens")
    st = St()
    # embedding rows via pread (avoid touching the 1.6 gib embedding mmap)
    name = "tok_embeddings.weight"
    shard, b0, b1, dtype, shape = st.st.tensors[name]
    assert dtype == "BF16" and shape == (262144, 3072)
    fobj = st.st._files[shard]
    row_b = 3072 * 2
    emb = np.empty((SEQ, 3072), dtype=np.float32)
    for i, tok in enumerate(ids):
        fobj.seek(b0 + int(tok) * row_b)
        raw = np.frombuffer(fobj.read(row_b), dtype=np.uint16)
        emb[i] = (raw.astype(np.uint32) << 16).view(np.float32)
    streams = np.tile(emb, (1, N_STREAMS))  # (s, 9216) bf16-valued
    del emb
    # h reference for validation
    href = np.load(os.path.join(PROBE, "H_28L_decode.npy"), mmap_mode="r")  # (28, 4096, 768) u16
    log(f"href shape {href.shape} {href.dtype}")

    masks = {"dense": {}, "shared": {}}
    stats = {"dense": [], "shared": [], "routed": [], "h_cos": [], "blocks": []}
    moe_i = 0
    dense_i = 0

    def rec(kind, payload, sub=None):
        nonlocal moe_i, dense_i
        if kind == "dense":
            a = payload
            masks["dense"][int(sub)] = (a != 0)
            zf = 1.0 - float(np.count_nonzero(a)) / a.size
            stats["dense"].append({"sub": int(sub), "zero_frac": zf,
                                   "per_tok_zero_frac": (1.0 - np.count_nonzero(a, axis=1) / a.shape[1]).tolist()})
            log(f"  dense mlp L{sub}: zero_frac={zf:.4f}")
            dense_i += 1
        elif kind == "shared":
            a = payload
            masks["shared"][int(sub)] = (a != 0)
            zf = 1.0 - float(np.count_nonzero(a)) / a.size
            stats["shared"].append({"sub": int(sub), "zero_frac": zf,
                                    "per_tok_zero_frac": (1.0 - np.count_nonzero(a, axis=1) / a.shape[1]).tolist()})
            log(f"  shared L{sub}: zero_frac={zf:.4f}")
        elif kind == "routed_stat":
            nz, tot = payload
            stats["routed"].append({"sub": int(sub), "zero_frac": 1.0 - nz / tot})
            log(f"  routed L{sub}: zero_frac={1.0 - nz / tot:.4f}")
        elif kind == "h":
            h = payload
            ref_u16 = np.asarray(href[moe_i, : h.shape[0]])
            ref_f = (ref_u16.astype(np.uint32) << 16).view(np.float32)
            a = h.astype(np.float32).reshape(-1)
            b = ref_f.reshape(-1).astype(np.float32)
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            exact = float(np.mean(a == b))
            stats["h_cos"].append({"moe_i": moe_i, "sub": int(sub), "cos": cos, "exact_frac": exact})
            log(f"  h L{sub} vs H_28L[{moe_i}]: cos={cos:.6f} exact={exact:.4f}")
            moe_i += 1

    n_blocks = len(LAYER_TYPES)
    for li in range(n_blocks):
        sub = SUBLAYERS[li]
        ltype = LAYER_TYPES[li]
        tl = time.time()
        t = load_block_tensors(st, sub, ltype)
        if ltype == "mlp":
            read, write, retention = conn_factors(*t["conn"])
            bi = rms_norm(read_streams(streams, read), t["norm"])
            upd = dense_mlp(bi, t, lambda k, p, s=sub: rec(k, p, s))
            del bi
            streams = write_streams(streams, upd, write, retention)
            del upd, read, write, retention
        elif ltype == "linear_attention":
            read, write, retention = conn_factors(*t["conn"])
            bi = rms_norm(read_streams(streams, read), t["norm"])
            upd = gdp_mixer(bi, t)
            del bi
            streams = write_streams(streams, upd, write, retention)
            del upd, read, write, retention
        else:
            streams = shortcut_moe_block(streams, t, st, sub, ltype, rec)
        # free block tensors
        t.clear()
        del t
        st.drop()
        import gc
        gc.collect()
        rms = float(np.sqrt(np.mean(streams.astype(np.float32) ** 2)))
        stats["blocks"].append({"li": li, "sub": int(sub), "ltype": ltype, "sec": time.time() - tl, "rms": rms})
        log(f"block {li:02d} L{sub:02d} {ltype:18s} {time.time()-tl:6.1f}s rms={rms:.4f}")
        assert rss_gib() <= 2.0, f"RSS cap exceeded: {rss_gib():.2f} GiB"
        assert np.isfinite(rms), f"non-finite streams at block {li}"

    # save masks (packed bits) + stats
    out = {}
    for sub, m in masks["dense"].items():
        out[f"dense_{sub}"] = np.packbits(m, axis=1)
    for sub, m in masks["shared"].items():
        out[f"shared_{sub}"] = np.packbits(m, axis=1)
    np.savez_compressed(OUT_NPZ, **out)
    stats["seq"] = SEQ
    stats["total_sec"] = time.time() - t_start
    stats["peak_rss_gib"] = rss_gib()
    with open(OUT_JSON, "w") as f:
        json.dump(stats, f)
    log(f"DONE total={time.time()-t_start:.1f}s peak_rss={rss_gib():.2f}G -> {OUT_NPZ} {OUT_JSON}")


if __name__ == "__main__":
    main()
