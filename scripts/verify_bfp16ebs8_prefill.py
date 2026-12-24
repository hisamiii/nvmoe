#!/usr/bin/env python3
"""72-sublayer (44 logical block) bfp16ebs8 NPU prefill precision verification.

Simulates exact MXFP4 -> bfp16ebs8 (verified 0.0 error) + bfp16ebs8 activation
and weight rounding (block size 8 along K, 1 shared E8 exponent + 8 signed
int8 mantissas, round-to-nearest-even, carry bumps E, -128 representable,
subnormals flushed to zero) on all linear/MoE matmuls while keeping norms,
softmax, GDP recurrence, router, wide-residual read/write, and output_head
in exact FP32/BF16 reference precision.

Evaluates on decode_cot_code (512 tokens; also reports first 256 tokens):
  - exact logit KL(ref || npu) and KL(npu || ref)
  - logit cosine similarity
  - top-1 greedy token agreement (and top-5 overlap)
  - MoE routing top-10 set agreement across all 28 MoE layers

Strict ROCm safety rules:
  - Pure eager ROCm ONLY (NO torch.compile, NO expandable_segments, NO rocprofv3).
  - ROCFFT_RTC_PROCESS=0, TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
  - Peak VRAM <= 18 GiB, peak RSS <= 14 GiB.
"""
import gc
import json
import os
import resource
import sys
import time

os.environ["ROCFFT_RTC_PROCESS"] = "0"
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
    del os.environ["PYTORCH_HIP_ALLOC_CONF"]

import numpy as np
import torch
import torch.nn.functional as F

PROBE_DIR = "/home/q/Development/Scratch/mxfp4-entropy-probe"
sys.path.insert(0, PROBE_DIR)

import nemochonk_ref as R
import probe_decode_28layers as P
from mxfp4_io import SafetensorsMmap

SEQ_LEN = 512


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def quant_bfp16ebs8(x: torch.Tensor) -> torch.Tensor:
    """Exact AIE2P bfp16ebs8 quantize+dequantize along the last dimension (K % 8 == 0).

    Per hrx-loom-library/motif/format/bfp16ebs8/README.md:
      - Blocks of 8 values share 8-bit exponent E and signed int8 mantissas m in [-128, 127].
      - Value = m * 2^(E - 133).
      - Round-to-nearest-even; positive rounding carry (+128) increments E and re-rounds;
        -128 remains representable; subnormals flush to zero.
    Returns FP32 tensor of exact bfp16ebs8-representable values.
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    assert K % 8 == 0, f"bfp16ebs8 requires K % 8 == 0, got {K}"
    xf = x.float().reshape(-1, K // 8, 8)
    # Flush subnormals (< 2^-126) to zero
    min_normal = 2.0 ** -126
    xf = torch.where(xf.abs() < min_normal, torch.zeros_like(xf), xf)

    amax = xf.abs().amax(dim=-1, keepdim=True)  # (N, K//8, 1)
    nonzero = amax > 0.0
    # Shared exponent E_unbiased = floor(log2(amax))
    # Clamp safe input for log2
    safe_amax = torch.where(nonzero, amax, torch.ones_like(amax))
    e_unbiased = torch.floor(torch.log2(safe_amax))
    # step = 2^(e_unbiased - 6) = 2^((e_unbiased + 127) - 133)
    step = torch.ldexp(torch.ones_like(e_unbiased), (e_unbiased - 6).to(torch.int32))
    q = torch.round(xf / step)  # torch.round is round-to-nearest-even!

    # Handle positive rounding carry: if any element rounds to +128, bump E by 1 and re-round
    carry = (q >= 128.0).any(dim=-1, keepdim=True)
    if bool(carry.any()):
        step2 = step * 2.0
        q2 = torch.round(xf / step2)
        step = torch.where(carry, step2, step)
        q = torch.where(carry, q2, q)

    q = torch.clamp(q, -128.0, 127.0)
    out = torch.where(nonzero, q * step, torch.zeros_like(xf))
    return out.reshape(orig_shape)


def bfp16_matmul(a: torch.Tensor, w: torch.Tensor, use_bfp16: bool) -> torch.Tensor:
    """Compute a @ w.T with either exact BF16 or exact bfp16ebs8 operands (FP32 accum -> BF16)."""
    if not use_bfp16:
        return a @ w.T
    aq = quant_bfp16ebs8(a)
    wq = quant_bfp16ebs8(w)
    # AIE2P bfp16ebs8 MAC accumulates in FP32, output rounded to BF16
    return (aq @ wq.T).to(torch.bfloat16)


def bfp16_matmul_f32(a: torch.Tensor, w: torch.Tensor, use_bfp16: bool) -> torch.Tensor:
    """Same as bfp16_matmul but returns FP32 (for MoE routed sum accumulation)."""
    if not use_bfp16:
        return (a @ w.T).float()
    aq = quant_bfp16ebs8(a)
    wq = quant_bfp16ebs8(w)
    return aq @ wq.T


def moe_experts_fwd(h, weights, idx, pw1, ps1, pw2, ps2, device, use_bfp16: bool, exp_chunk=64, verify_mxfp4_exact=False):
    N = h.shape[0]
    out = torch.zeros(N, R.LATENT, dtype=torch.float32, device=device)
    flat_e = idx.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_t = torch.arange(N, device=device).repeat_interleave(R.TOPK)
    order = torch.argsort(flat_e, stable=True)
    flat_e, flat_w, flat_t = flat_e[order], flat_w[order], flat_t[order]
    counts = torch.bincount(flat_e, minlength=R.N_EXP)
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    counts_cpu = counts.cpu().tolist()
    mxfp4_max_err = 0.0

    for e0 in range(0, R.N_EXP, exp_chunk):
        e1 = min(e0 + exp_chunk, R.N_EXP)
        if sum(counts_cpu[e0:e1]) == 0 and not (verify_mxfp4_exact and e0 == 0):
            continue
        w1 = R.dequant_mxfp4_gpu(pw1[e0:e1], ps1[e0:e1], device).to(torch.bfloat16)
        w2 = R.dequant_mxfp4_gpu(pw2[e0:e1], ps2[e0:e1], device).to(torch.bfloat16)
        if verify_mxfp4_exact and e0 == 0:
            w1_f32 = R.dequant_mxfp4_gpu(pw1[0:4], ps1[0:4], device)
            w2_f32 = R.dequant_mxfp4_gpu(pw2[0:4], ps2[0:4], device)
            e1_err = float((quant_bfp16ebs8(w1_f32) - w1_f32).abs().max().item())
            e2_err = float((quant_bfp16ebs8(w2_f32) - w2_f32).abs().max().item())
            mxfp4_max_err = max(e1_err, e2_err)
            del w1_f32, w2_f32
        for e in range(e0, e1):
            if counts_cpu[e] == 0:
                continue
            s0, s1 = int(starts[e]), int(ends[e])
            rows = flat_t[s0:s1]
            ws = flat_w[s0:s1]
            z = bfp16_matmul(h[rows], w1[e - e0], use_bfp16)
            a = R.clamped_relu2(z)
            aw = (a.float() * ws.unsqueeze(1)).to(torch.bfloat16)
            out[rows] += bfp16_matmul_f32(aw, w2[e - e0], use_bfp16)
        del w1, w2
    return out, mxfp4_max_err


def gdp_mixer_bfp16(x, w, use_bfp16: bool):
    """Exact GDP mixer with bfp16ebs8 on in_proj and wo matmuls, FP32 recurrence/conv/norms."""
    if not use_bfp16:
        return P.gdp_mixer_chunkwise(x, w)
    b, s, _ = x.shape
    t = w.tensors
    W_in = torch.cat([t["g_wo_gate"], t["g_wv"], t["g_wk"], t["g_wq"], t["g_w_beta"], t["g_w_decay"]], dim=0)
    proj = bfp16_matmul(x, W_in, True)
    gate = proj[..., :1536]
    mixed = proj[..., 1536 : 1536 + 16896]
    beta = proj[..., 1536 + 16896 : 1536 + 16896 + 72]
    decay_in = proj[..., 1536 + 16896 + 72 :]

    conv_w = torch.cat([t["g_v_conv"], t["g_k_conv"], t["g_q_conv"]], dim=0).unsqueeze(1)
    conv = F.conv1d(mixed.transpose(1, 2), conv_w, padding=R.GDP_CONV - 1, groups=conv_w.shape[0])[..., :s].transpose(1, 2)
    conv = F.silu(conv)

    value = conv[..., :4608].reshape(b, s * R.GDP_HH, R.GDP_HEADS, R.GDP_VDIM)
    key = conv[..., 4608 : 4608 + 9216].reshape(b, s * R.GDP_HH, R.GDP_GROUPS, R.GDP_KDIM)
    query = conv[..., 4608 + 9216 :].reshape(b, s, R.GDP_GROUPS, R.GDP_KDIM)

    beta = torch.sigmoid(beta.float()).reshape(b, s, R.GDP_HH, R.GDP_HEADS).flatten(1, 2)
    log_decay = -t["g_A_log"].float().exp() * F.softplus(decay_in.float() + t["g_dt_bias"].float())

    q = R.l2_normalize(query.transpose(1, 2).float()) / (R.GDP_KDIM ** 0.5)
    k = R.l2_normalize(key.transpose(1, 2).float())
    v = value.transpose(1, 2).float()
    bt = beta.transpose(1, 2).float()
    dec = log_decay.transpose(1, 2).float().exp()

    state = torch.zeros(b, R.GDP_HEADS, R.GDP_KDIM, R.GDP_VDIM, dtype=torch.float32, device=x.device)
    outs = []
    for tok in range(s):
        state = state * dec[:, :, tok, None, None]
        for u in range(tok * R.GDP_HH, (tok + 1) * R.GDP_HH):
            kt = k[:, :, u]
            delta = (v[:, :, u] - (state * kt.unsqueeze(-1)).sum(dim=-2)) * bt[:, :, u].unsqueeze(-1)
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((state * q[:, :, tok].unsqueeze(-1)).sum(dim=-2))
    out = torch.stack(outs, dim=1).to(x.dtype).reshape(b, s, 1536)
    gated = out.float() * F.silu(gate.float())
    grouped = gated.reshape(b, s, R.GDP_HEADS, R.GDP_VDIM)
    grouped = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + R.GDP_NORM_EPS)
    normed = (grouped.reshape(b, s, 1536) * t["g_o_norm"].float()).to(x.dtype)
    return bfp16_matmul(normed, t["g_wo"], True)


def dsa_attention_bfp16(x, w, idx_w, use_bfp16: bool):
    """Exact DSA attention for S <= 2048 (pure causal), with bfp16ebs8 on wq/wk/wv/wo, exact FP32/BF16 softmax."""
    if not use_bfp16:
        return P.dsa_attention_sparse(x, w, idx_w)
    b, s, _ = x.shape
    assert s <= 2048, "bfp16ebs8 check uses pure causal path for s <= 2048"
    t = w.tensors
    q = bfp16_matmul(x, t["attn_wq"], True).view(b, s, 16, 256).transpose(1, 2)
    k = bfp16_matmul(x, t["attn_wk"], True).view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    v = bfp16_matmul(x, t["attn_wv"], True).view(b, s, 1, 256).transpose(1, 2).expand(b, 16, s, 256)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o = o.transpose(1, 2).reshape(b, s, 4096)
    return bfp16_matmul(o, t["attn_wo"], True)


def load_tensor_f32(st, name, device):
    return torch.from_numpy(np.array(st.get_f32(name), copy=True)).to(device=device, dtype=torch.float32)


def load_tensor_bf16(st, name, device):
    return torch.from_numpy(np.array(st.get_f32(name), copy=True)).to(device=device, dtype=torch.bfloat16)


def load_bf16_raw(st, name, device):
    s, b0, b1, dtype, shape = st.tensors[name]
    assert dtype == "BF16"
    fobj = st._files[s]
    fobj.seek(b0)
    raw = np.empty((b1 - b0) // 2, dtype=np.uint16)
    got = fobj.readinto(memoryview(raw).cast("B"))
    assert got == b1 - b0
    return torch.from_numpy(raw.reshape(shape)).view(torch.bfloat16).to(device)


def run_forward(st, ids_np, emb_cpu, device, use_bfp16: bool, label: str):
    t0 = time.time()
    print(f"\n=== RUN: {label} (S={len(ids_np)}, bfp16ebs8={use_bfp16}) ===", flush=True)
    ids = torch.from_numpy(ids_np[None, :]).to(device)
    emb_dev = emb_cpu.to(device=device, dtype=torch.bfloat16)
    streams = emb_dev[ids].repeat(1, 1, R.N_STREAMS)
    del emb_dev, ids
    torch.cuda.empty_cache()

    route_idx_all = np.empty((28, len(ids_np), R.TOPK), dtype=np.int16)
    m_idx = 0
    mxfp4_err = 0.0

    with torch.no_grad():
        for li in range(len(R.LAYER_TYPES)):
            sub = R.SUBLAYERS[li]
            ltype = R.LAYER_TYPES[li]
            w = P.load_layer_weights_copy(st, sub, ltype, device)
            if ltype.startswith("shortcut_moe"):
                packed = P.load_packed_experts_copy(st, sub, device)
                idx_w = P.load_indexer_weights(st, sub, device) if ltype == "shortcut_moe_attn" else None
                t = w.tensors
                b, s, _ = streams.shape
                routed_input = R.shortcut_routed_input(streams, w)
                flat = routed_input.reshape(-1, R.HIDDEN)
                weights, idx = R.route(flat, w)  # router stays FP32
                route_idx_all[m_idx] = idx.cpu().numpy().astype(np.int16)
                h = bfp16_matmul(flat, t["down_proj"], use_bfp16)
                routed_sum, me = moe_experts_fwd(
                    h, weights, idx, *packed, device, use_bfp16,
                    exp_chunk=64, verify_mxfp4_exact=(use_bfp16 and m_idx == 0),
                )
                if use_bfp16 and m_idx == 0:
                    mxfp4_err = me
                normed = R.rms_norm(routed_sum, t["latent_norm"])
                routed = bfp16_matmul(normed, t["up_proj"], use_bfp16).reshape(b, s, R.HIDDEN)

                read, write, retention = R.conn_factors(*t["mixer_conn"])
                mixer_input = R.rms_norm(R.read_streams(streams, read), t["attn_norm"])
                if ltype == "shortcut_moe_attn":
                    update = dsa_attention_bfp16(mixer_input, w, idx_w, use_bfp16)
                else:
                    update = gdp_mixer_bfp16(mixer_input, w, use_bfp16)
                streams = R.write_streams(streams, update, write, retention)

                read, write, retention = R.conn_factors(*t["moe_conn"])
                shared_input = R.rms_norm(R.read_streams(streams, read), t["ffn_norm"])
                zsh = bfp16_matmul(shared_input, t["shared_w1"], use_bfp16)
                shared = bfp16_matmul(R.clamped_relu2(zsh), t["shared_w2"], use_bfp16)
                streams = R.write_streams(streams, routed + shared, write, retention)

                del packed, idx_w, h, routed_sum, normed, routed, mixer_input, update, shared_input, zsh, shared
                w.free()
                del w
                m_idx += 1
            else:
                t_d = w.tensors
                read, write, retention = R.conn_factors(*t_d["conn"])
                bi = R.rms_norm(R.read_streams(streams, read), t_d["norm"])
                if ltype == "mlp":
                    z = bfp16_matmul(bi, t_d["w1"], use_bfp16)
                    upd = bfp16_matmul(R.clamped_relu2(z), t_d["w2"], use_bfp16)
                    del z
                else:
                    upd = gdp_mixer_bfp16(bi, w, use_bfp16)
                streams = R.write_streams(streams, upd, write, retention)
                w.free()
                del w, bi, upd
            if li % 11 == 0 or li == len(R.LAYER_TYPES) - 1:
                P._madvise_drop(st)
                torch.cuda.empty_cache()
                print(
                    f"  L{li:02d}/43 sub={sub:02d} ({ltype:17s}) {time.time()-t0:5.1f}s "
                    f"rss={rss_gib():.2f}G vram={torch.cuda.max_memory_allocated()/2**30:.2f}G",
                    flush=True,
                )

        read_logit = load_tensor_f32(st, "wide_residual_readout.read_logit", device)
        final_norm_w = load_tensor_bf16(st, "norm.weight", device)
        h_pre = R.read_streams(streams, torch.sigmoid(read_logit)).squeeze(0)
        h_norm = R.rms_norm(h_pre, final_norm_w)
        del streams, read_logit, final_norm_w, h_pre
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"  done {label} in {elapsed:.1f}s | mxfp4_to_bfp16_max_err={mxfp4_err:.3e}", flush=True)
    return h_norm.cpu(), route_idx_all, mxfp4_err, elapsed


def compare_logits(h_ref_cpu, h_npu_cpu, st, device):
    """Stream output.weight in chunks to compute exact FP32 logits and compare KL, cosine, top-1."""
    t0 = time.time()
    out_w = load_bf16_raw(st, "output.weight", device)  # (262144, 3072) = 1.50 GiB
    h_ref = h_ref_cpu.to(device)
    h_npu = h_npu_cpu.to(device)
    S = h_ref.shape[0]
    chunk = 64

    kl_ref_npu = []
    kl_npu_ref = []
    cos_sim = []
    max_abs = []
    top1_eq = []
    top5_ov = []
    ref_top1_list = []
    npu_top1_list = []

    with torch.no_grad():
        for i0 in range(0, S, chunk):
            i1 = min(i0 + chunk, S)
            # unemb_logits_in_fp32 = true in params.json
            lg_ref = (h_ref[i0:i1] @ out_w.T).float()
            lg_npu = (h_npu[i0:i1] @ out_w.T).float()

            lp_ref = F.log_softmax(lg_ref, dim=-1)
            lp_npu = F.log_softmax(lg_npu, dim=-1)
            p_ref = lp_ref.exp()
            p_npu = lp_npu.exp()

            kl_rn = (p_ref * (lp_ref - lp_npu)).sum(dim=-1)
            kl_nr = (p_npu * (lp_npu - lp_ref)).sum(dim=-1)
            cs = F.cosine_similarity(lg_ref, lg_npu, dim=-1)
            ma = (lg_ref - lg_npu).abs().amax(dim=-1)

            r_top5 = lg_ref.topk(5, dim=-1).indices
            n_top5 = lg_npu.topk(5, dim=-1).indices
            t1_eq = (r_top5[:, 0] == n_top5[:, 0]).float()
            # top-5 set overlap
            ov = (r_top5.unsqueeze(2) == n_top5.unsqueeze(1)).any(dim=2).float().mean(dim=-1)

            kl_ref_npu.append(kl_rn.cpu().numpy())
            kl_npu_ref.append(kl_nr.cpu().numpy())
            cos_sim.append(cs.cpu().numpy())
            max_abs.append(ma.cpu().numpy())
            top1_eq.append(t1_eq.cpu().numpy())
            top5_ov.append(ov.cpu().numpy())
            ref_top1_list.append(r_top5[:, 0].cpu().numpy())
            npu_top1_list.append(n_top5[:, 0].cpu().numpy())
            del lg_ref, lg_npu, lp_ref, lp_npu, p_ref, p_npu

    del out_w, h_ref, h_npu
    torch.cuda.empty_cache()

    kl_rn = np.concatenate(kl_ref_npu)
    kl_nr = np.concatenate(kl_npu_ref)
    cs = np.concatenate(cos_sim)
    ma = np.concatenate(max_abs)
    t1 = np.concatenate(top1_eq)
    t5 = np.concatenate(top5_ov)

    def summarize(sl, name):
        return {
            "window": name,
            "n_tokens": int(len(kl_rn[sl])),
            "kl_ref_npu_mean": float(np.mean(kl_rn[sl])),
            "kl_ref_npu_p95": float(np.percentile(kl_rn[sl], 95)),
            "kl_ref_npu_max": float(np.max(kl_rn[sl])),
            "kl_npu_ref_mean": float(np.mean(kl_nr[sl])),
            "logit_cosine_mean": float(np.mean(cs[sl])),
            "logit_cosine_min": float(np.min(cs[sl])),
            "logit_max_abs_mean": float(np.mean(ma[sl])),
            "top1_agree": float(np.mean(t1[sl])),
            "top1_agree_count": int(np.sum(t1[sl])),
            "top5_overlap_mean": float(np.mean(t5[sl])),
        }

    print(f"  logit comparison done in {time.time()-t0:.1f}s", flush=True)
    return {
        "tok_256": summarize(slice(0, 256), "0..255"),
        "tok_512": summarize(slice(0, S), f"0..{S-1}"),
    }


def main():
    t_start = time.time()
    device = torch.device("cuda")
    torch.cuda.init()
    print(f"device: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | hip={getattr(torch.version, 'hip', None)}", flush=True)
    print(f"ROCFFT_RTC_PROCESS={os.environ.get('ROCFFT_RTC_PROCESS')} AOTRITON={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')}", flush=True)

    traces = np.load(os.path.join(PROBE_DIR, "traces_28l.npz"))
    ids_np = traces["decode_ids"][:SEQ_LEN].copy()

    st = SafetensorsMmap()
    P._madvise_drop(st)
    emb_cpu = P.load_embedding_bf16(st)

    h_ref, idx_ref, _, t_ref = run_forward(st, ids_np, emb_cpu, device, use_bfp16=False, label="BF16_REF")
    h_npu, idx_npu, mxfp4_err, t_npu = run_forward(st, ids_np, emb_cpu, device, use_bfp16=True, label="BFP16EBS8_NPU")

    h_cos = float(F.cosine_similarity(h_ref.float(), h_npu.float(), dim=-1).mean().item())
    h_rel_l2 = float(((h_ref.float() - h_npu.float()).norm(dim=-1) / (h_ref.float().norm(dim=-1) + 1e-12)).mean().item())

    # Routing top-10 set overlap across all 28 MoE layers
    exact_set_agree = 0
    elem_overlap = 0.0
    total_tl = 28 * SEQ_LEN
    for m in range(28):
        for t in range(SEQ_LEN):
            s_ref = set(idx_ref[m, t].tolist())
            s_npu = set(idx_npu[m, t].tolist())
            inter = len(s_ref & s_npu)
            elem_overlap += inter / 10.0
            if inter == 10:
                exact_set_agree += 1

    logit_stats = compare_logits(h_ref, h_npu, st, device)
    st.close()

    res = {
        "trace": "decode_cot_code",
        "seq_len": SEQ_LEN,
        "mxfp4_to_bfp16ebs8_max_abs_err": mxfp4_err,
        "final_h_norm_cosine_mean": h_cos,
        "final_h_norm_rel_l2_mean": h_rel_l2,
        "routing_28L_elem_overlap": float(elem_overlap / total_tl),
        "routing_28L_exact_top10_set_agree": float(exact_set_agree / total_tl),
        "logits": logit_stats,
        "timing_sec": {
            "ref": t_ref,
            "npu": t_npu,
            "total": time.time() - t_start,
        },
        "peak_rss_gib": rss_gib(),
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
    }

    out_path = "/home/q/Development/Projects/nemochonk-16g/results/bfp16ebs8_prefill_verify.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
