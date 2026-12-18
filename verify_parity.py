#!/usr/bin/env python3
"""
Standalone float64 verification of the exact 2688 -> 2816 residual-rescaled
padding identity across RMSNorm, Mamba-style gated residual, GQA attention,
sigmoid+bias MoE router, and relu^2 routed + shared experts.
"""

import math
import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def main() -> None:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    B, T = 2, 7
    D, Dp = 2688, 2816
    Fe, Fep = 1856, 2048
    Fs, Fsp = 3712, 3840
    E, top_k = 8, 2
    alpha = math.sqrt(Dp / D)
    eps = 1e-5

    vocab = 64
    ids = torch.randint(0, vocab, (B, T))

    # Original weights
    emb = torch.randn(vocab, D) * 0.05
    n1 = torch.randn(D) + 1.0
    w_q = torch.randn(256, D) * 0.02
    w_k = torch.randn(128, D) * 0.02
    w_v = torch.randn(128, D) * 0.02
    w_o = torch.randn(D, 256) * 0.02

    n2 = torch.randn(D) + 1.0
    w_router = torch.randn(E, D) * 0.02
    b_router = torch.linspace(36.2, 51.3, E)  # realistic drifted Megatron router bias
    w_up = torch.randn(E, Fe, D) * 0.02
    w_down = torch.randn(E, D, Fe) * 0.02
    w_sup = torch.randn(Fs, D) * 0.02
    w_sdown = torch.randn(D, Fs) * 0.02

    nf = torch.randn(D) + 1.0
    lm_head = torch.randn(vocab, D) * 0.02

    def pad2(t: torch.Tensor, r: int, c: int) -> torch.Tensor:
        out = torch.zeros(r, c, dtype=t.dtype)
        out[: t.shape[0], : t.shape[1]] = t
        return out

    def pad1(t: torch.Tensor, n: int) -> torch.Tensor:
        out = torch.zeros(n, dtype=t.dtype)
        out[: t.shape[0]] = t
        return out

    # Exact residual-rescaled padded weights
    emb_p = pad2(emb * alpha, vocab, Dp)
    n1_p = pad1(n1 / alpha, Dp)
    w_q_p, w_k_p, w_v_p = pad2(w_q, 256, Dp), pad2(w_k, 128, Dp), pad2(w_v, 128, Dp)
    w_o_p = pad2(w_o * alpha, Dp, 256)

    n2_p = pad1(n2 / alpha, Dp)
    w_router_p = pad2(w_router, E, Dp)
    w_up_p = torch.stack([pad2(w_up[e], Fep, Dp) for e in range(E)])
    w_down_p = torch.stack([pad2(w_down[e] * alpha, Dp, Fep) for e in range(E)])
    w_sup_p = pad2(w_sup, Fsp, Dp)
    w_sdown_p = pad2(w_sdown * alpha, Dp, Fsp)

    nf_p = pad1(nf / alpha, Dp)
    lm_head_p = pad2(lm_head, vocab, Dp)

    def forward(emb_, n1_, wq, wk, wv, wo, n2_, wr, br, wu, wd, wsu, wsd, nf_, lm):
        x = emb_[ids]
        h = rms_norm(x, n1_, eps)
        q = F.linear(h, wq).view(B, T, 4, 64).transpose(1, 2)
        k = F.linear(h, wk).view(B, T, 2, 64).repeat_interleave(2, dim=2).transpose(1, 2)
        v = F.linear(h, wv).view(B, T, 2, 64).repeat_interleave(2, dim=2).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(attn.transpose(1, 2).reshape(B, T, 256), wo)

        h = rms_norm(x, n2_, eps)
        scores = torch.sigmoid(F.linear(h, wr))
        top_idx = torch.topk(scores + br, k=top_k, dim=-1).indices
        top_w = torch.gather(scores, -1, top_idx)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

        moe = torch.zeros_like(x)
        for e in range(E):
            mask = (top_idx == e).any(dim=-1)
            if mask.any():
                w_e = (top_w * (top_idx == e)).sum(dim=-1, keepdim=True)
                y_e = F.linear(F.relu(F.linear(h, wu[e])).pow(2), wd[e])
                moe = moe + w_e * y_e
        shared = F.linear(F.relu(F.linear(h, wsu)).pow(2), wsd)
        x = x + moe + shared
        return F.linear(rms_norm(x, nf_, eps), lm), top_idx

    logits_orig, idx_orig = forward(
        emb, n1, w_q, w_k, w_v, w_o, n2, w_router, b_router, w_up, w_down, w_sup, w_sdown, nf, lm_head
    )
    logits_pad, idx_pad = forward(
        emb_p, n1_p, w_q_p, w_k_p, w_v_p, w_o_p, n2_p, w_router_p, b_router, w_up_p, w_down_p, w_sup_p, w_sdown_p, nf_p, lm_head_p
    )

    # Also show what naive unscaled padding does
    n1_naive = pad1(n1, Dp)
    n2_naive = pad1(n2, Dp)
    nf_naive = pad1(nf, Dp)
    logits_naive, _ = forward(
        pad2(emb, vocab, Dp), n1_naive, w_q_p, w_k_p, w_v_p, pad2(w_o, Dp, 256),
        n2_naive, w_router_p, b_router, w_up_p,
        torch.stack([pad2(w_down[e], Dp, Fep) for e in range(E)]),
        w_sup_p, pad2(w_sdown, Dp, Fsp), nf_naive, lm_head_p
    )

    max_err_exact = (logits_orig - logits_pad).abs().max().item()
    max_err_naive = (logits_orig - logits_naive).abs().max().item()
    route_flips = (idx_orig != idx_pad).sum().item()

    print(f"Exact residual-rescaled padding (alpha=sqrt({Dp}/{D})): max_abs_diff = {max_err_exact:.3e}, router_flips = {route_flips}")
    print(f"Naive zero-padding (unscaled):                         max_abs_diff = {max_err_naive:.3e}")
    assert max_err_exact < 1e-13 and route_flips == 0


if __name__ == "__main__":
    main()
