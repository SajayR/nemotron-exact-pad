#!/usr/bin/env python3
"""
Exact algebraic residual-rescaled padding for Nemotron-H / Nemotron-H-MoE models
(e.g. gnani/gnani-evon-v3.3-30B-A3B, gnani/gnani-evon-v3.4, NVIDIA-Nemotron-3-Nano-30B-A3B).

Purpose:
  Pad hidden_size (2688 -> 2816), moe_intermediate_size (1856 -> 2048), and
  moe_shared_expert_intermediate_size (3712 -> 3840) to multiples of 256 so that
  STOCK llama.cpp quantizes all major weight matrices to true 2-3 bit K-quants
  and IQ-quants (IQ2_XXS, IQ2_M, IQ3_XXS, Q2_K, Q3_K_S, ...) instead of silently
  falling back to Q4_0 / IQ4_NL / Q5_0 / Q8_0.

Exact invariance (including RMSNorm epsilon):
  Let D = hidden_size, D' = target_hidden_size, alpha = sqrt(D' / D).
  - Residual stream invariant: x' = [alpha * x, 0_{D'-D}].
    Then (1/D') * ||x'||_2^2 = (1/D') * alpha^2 * ||x||_2^2 = (1/D) * ||x||_2^2,
    so RMS(x') = sqrt((1/D') ||x'||_2^2 + eps) == RMS(x) identically!
  - Residual RMSNorm weights (layers.{L}.norm.weight, backbone.norm_f.weight):
    w' = [w / alpha, 0_{D'-D}].
    Then y'[:D] = (w/alpha) * (alpha * x / RMS(x)) = y, and y'[D:] = 0.
    Padding w'[D:] = 0 (kept in F32) also zeros any quantization noise leaked into
    the padded residual channels before entering downstream projections / routers.
  - Residual producers (embeddings, ssm out_proj, attn o_proj, expert/shared down_proj):
    W_active *= alpha, zero-pad output dim D -> D'.
  - Residual consumers (ssm in_proj, attn q/k/v_proj, router gate, expert/shared up_proj, lm_head):
    zero-pad input dim D -> D' (no alpha scaling).
  - Expert / shared FFN intermediates (Fe -> Fe', Fs -> Fs'):
    zero-pad up_proj output dim and down_proj input dim (exact since relu2(0) = 0).

Streaming design:
  Reads input safetensors via mmap one tensor at a time and flushes output shards
  bounded by --max-shard-gb to keep peak RAM low (~109 GB intermediate disk for 30B-A3B).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def ceil_multiple(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def scale_active_f64(t: torch.Tensor, factor: float, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Multiply tensor by scalar factor in float64 (row-chunked for low peak RAM) and cast."""
    target_dtype = out_dtype if out_dtype is not None else t.dtype
    if t.ndim == 2 and t.numel() > 2_000_000:
        out = torch.empty(t.shape, dtype=target_dtype)
        step = max(1, 1_000_000 // max(1, t.shape[1]))
        for i in range(0, t.shape[0], step):
            out[i : i + step] = (t[i : i + step].to(torch.float64) * factor).to(target_dtype)
        return out
    return (t.to(torch.float64) * factor).to(target_dtype)


def pad_1d(t: torch.Tensor, new_len: int) -> torch.Tensor:
    if t.ndim != 1:
        raise ValueError(f"Expected 1D tensor, got shape {tuple(t.shape)}")
    old_len = t.shape[0]
    if new_len < old_len:
        raise ValueError(f"Cannot shrink 1D tensor {old_len} -> {new_len}")
    if new_len == old_len:
        return t.contiguous()
    out = torch.zeros((new_len,), dtype=t.dtype)
    out[:old_len] = t
    return out


def pad_2d(t: torch.Tensor, new_rows: int, new_cols: int) -> torch.Tensor:
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    old_rows, old_cols = t.shape
    if new_rows < old_rows or new_cols < old_cols:
        raise ValueError(f"Cannot shrink 2D tensor {(old_rows, old_cols)} -> {(new_rows, new_cols)}")
    if new_rows == old_rows and new_cols == old_cols:
        return t.contiguous()
    out = torch.zeros((new_rows, new_cols), dtype=t.dtype)
    out[:old_rows, :old_cols] = t
    return out


# Compiled regexes for Nemotron-H / Nemotron-H-MoE tensor names
RE_LAYER_NORM = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.norm\.weight$")
RE_SSM_IN = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.in_proj\.weight$")
RE_SSM_OUT_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.out_proj\.weight$")
RE_SSM_OUT_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.out_proj\.bias$")
RE_SSM_UNCHANGED = re.compile(
    r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(?:A_log|D|dt_bias|conv1d\.weight|conv1d\.bias|norm\.weight)$"
)
RE_ATTN_QKV_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(?:q_proj|k_proj|v_proj)\.weight$")
RE_ATTN_QKV_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.(?:q_proj|k_proj|v_proj)\.bias$")
RE_ATTN_O_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.o_proj\.weight$")
RE_ATTN_O_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.o_proj\.bias$")
RE_ROUTER_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.gate\.weight$")
RE_ROUTER_BIAS = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.gate\.e_score_correction_bias$")
RE_EXP_UP_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.up_proj\.weight$")
RE_EXP_UP_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.up_proj\.bias$")
RE_EXP_DOWN_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.down_proj\.weight$")
RE_EXP_DOWN_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.down_proj\.bias$")
RE_SHEXP_UP_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.up_proj\.weight$")
RE_SHEXP_UP_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.up_proj\.bias$")
RE_SHEXP_DOWN_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.down_proj\.weight$")
RE_SHEXP_DOWN_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.shared_experts\.down_proj\.bias$")
RE_DENSE_UP_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.up_proj\.weight$")
RE_DENSE_UP_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.up_proj\.bias$")
RE_DENSE_DOWN_W = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.down_proj\.weight$")
RE_DENSE_DOWN_B = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.down_proj\.bias$")


def transform_tensor(
    name: str,
    t: torch.Tensor,
    *,
    d_old: int,
    d_new: int,
    fe_old: int | None,
    fe_new: int | None,
    fs_old: int | None,
    fs_new: int | None,
    alpha: float,
    tie_word_embeddings: bool,
    scaled_dtype: torch.dtype | None,
    stats: dict[str, int],
) -> torch.Tensor:
    """Apply exact algebraic rescaling + zero-padding to a single Nemotron-H tensor."""

    def bump(cat: str) -> None:
        stats[cat] = stats.get(cat, 0) + 1

    # 1. Token embeddings: [vocab, D] -> [vocab, D'], active *= alpha
    if name in ("backbone.embeddings.weight", "model.embed_tokens.weight"):
        assert t.ndim == 2 and t.shape[1] == d_old, f"{name}: expected [*, {d_old}], got {tuple(t.shape)}"
        bump("token_embd_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), t.shape[0], d_new)

    # 2. Final output norm: [D] -> [D'], active /= alpha (or /= alpha^2 if tied embeddings)
    if name in ("backbone.norm_f.weight", "model.norm.weight"):
        assert t.ndim == 1 and t.shape[0] == d_old, f"{name}: expected [{d_old}], got {tuple(t.shape)}"
        bump("output_norm_scaled_padded")
        divisor = (alpha * alpha) if tie_word_embeddings else alpha
        return pad_1d(scale_active_f64(t, 1.0 / divisor, scaled_dtype), d_new)

    # 3. LM head: [vocab, D] -> [vocab, D'], NO alpha scaling
    if name == "lm_head.weight":
        assert t.ndim == 2 and t.shape[1] == d_old, f"{name}: expected [*, {d_old}], got {tuple(t.shape)}"
        bump("lm_head_padded")
        return pad_2d(t, t.shape[0], d_new)

    # 4. Per-layer residual RMSNorm: [D] -> [D'], active /= alpha, pad with 0
    if RE_LAYER_NORM.match(name):
        assert t.ndim == 1 and t.shape[0] == d_old, f"{name}: expected [{d_old}], got {tuple(t.shape)}"
        bump("layer_norm_scaled_padded")
        return pad_1d(scale_active_f64(t, 1.0 / alpha, scaled_dtype), d_new)

    # 5. Mamba-2 SSM in_proj: [d_in_proj, D] -> [d_in_proj, D'], NO alpha
    if RE_SSM_IN.match(name):
        assert t.ndim == 2 and t.shape[1] == d_old, f"{name}: expected [*, {d_old}], got {tuple(t.shape)}"
        bump("ssm_in_padded")
        return pad_2d(t, t.shape[0], d_new)

    # 6. Mamba-2 SSM out_proj: [D, d_inner] -> [D', d_inner], active *= alpha
    if RE_SSM_OUT_W.match(name):
        assert t.ndim == 2 and t.shape[0] == d_old, f"{name}: expected [{d_old}, *], got {tuple(t.shape)}"
        bump("ssm_out_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), d_new, t.shape[1])

    if RE_SSM_OUT_B.match(name):
        assert t.ndim == 1 and t.shape[0] == d_old, f"{name}: expected [{d_old}], got {tuple(t.shape)}"
        bump("ssm_out_bias_scaled_padded")
        return pad_1d(scale_active_f64(t, alpha, scaled_dtype), d_new)

    # 7. Mamba-2 internal tensors (A_log, D, dt_bias, conv1d, grouped mixer.norm): UNCHANGED
    if RE_SSM_UNCHANGED.match(name):
        bump("ssm_internal_unchanged")
        return t.contiguous()

    # 8. Attention Q/K/V: [out, D] -> [out, D'], NO alpha
    if RE_ATTN_QKV_W.match(name):
        assert t.ndim == 2 and t.shape[1] == d_old, f"{name}: expected [*, {d_old}], got {tuple(t.shape)}"
        bump("attn_qkv_padded")
        return pad_2d(t, t.shape[0], d_new)

    if RE_ATTN_QKV_B.match(name):
        bump("attn_qkv_bias_unchanged")
        return t.contiguous()

    # 9. Attention O: [D, n_head*head_dim] -> [D', n_head*head_dim], active *= alpha
    if RE_ATTN_O_W.match(name):
        assert t.ndim == 2 and t.shape[0] == d_old, f"{name}: expected [{d_old}, *], got {tuple(t.shape)}"
        bump("attn_o_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), d_new, t.shape[1])

    if RE_ATTN_O_B.match(name):
        assert t.ndim == 1 and t.shape[0] == d_old, f"{name}: expected [{d_old}], got {tuple(t.shape)}"
        bump("attn_o_bias_scaled_padded")
        return pad_1d(scale_active_f64(t, alpha, scaled_dtype), d_new)

    # 10. MoE Router weight: [n_experts, D] -> [n_experts, D'], NO alpha
    if RE_ROUTER_W.match(name):
        assert t.ndim == 2 and t.shape[1] == d_old, f"{name}: expected [*, {d_old}], got {tuple(t.shape)}"
        bump("router_weight_padded")
        return pad_2d(t, t.shape[0], d_new)

    # 11. MoE Router correction bias: [n_experts] -> UNCHANGED (keep exact dtype, e.g. F32)
    if RE_ROUTER_BIAS.match(name):
        bump("router_bias_unchanged")
        return t.contiguous()

    # 12. MoE Routed expert up_proj: [Fe, D] -> [Fe', D'], NO alpha
    if RE_EXP_UP_W.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (fe_old, d_old), f"{name}: expected {(fe_old, d_old)}, got {tuple(t.shape)}"
        bump("expert_up_padded")
        return pad_2d(t, fe_new, d_new)

    if RE_EXP_UP_B.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (fe_old,), f"{name}: expected {(fe_old,)}, got {tuple(t.shape)}"
        bump("expert_up_bias_padded")
        return pad_1d(t, fe_new)

    # 13. MoE Routed expert down_proj: [D, Fe] -> [D', Fe'], active *= alpha
    if RE_EXP_DOWN_W.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (d_old, fe_old), f"{name}: expected {(d_old, fe_old)}, got {tuple(t.shape)}"
        bump("expert_down_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), d_new, fe_new)

    if RE_EXP_DOWN_B.match(name):
        assert tuple(t.shape) == (d_old,), f"{name}: expected {(d_old,)}, got {tuple(t.shape)}"
        bump("expert_down_bias_scaled_padded")
        return pad_1d(scale_active_f64(t, alpha, scaled_dtype), d_new)

    # 14. MoE Shared expert up_proj: [Fs, D] -> [Fs', D'], NO alpha
    if RE_SHEXP_UP_W.match(name):
        assert fs_old is not None and fs_new is not None
        assert tuple(t.shape) == (fs_old, d_old), f"{name}: expected {(fs_old, d_old)}, got {tuple(t.shape)}"
        bump("shared_expert_up_padded")
        return pad_2d(t, fs_new, d_new)

    if RE_SHEXP_UP_B.match(name):
        assert fs_old is not None and fs_new is not None
        assert tuple(t.shape) == (fs_old,), f"{name}: expected {(fs_old,)}, got {tuple(t.shape)}"
        bump("shared_expert_up_bias_padded")
        return pad_1d(t, fs_new)

    # 15. MoE Shared expert down_proj: [D, Fs] -> [D', Fs'], active *= alpha
    if RE_SHEXP_DOWN_W.match(name):
        assert fs_old is not None and fs_new is not None
        assert tuple(t.shape) == (d_old, fs_old), f"{name}: expected {(d_old, fs_old)}, got {tuple(t.shape)}"
        bump("shared_expert_down_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), d_new, fs_new)

    if RE_SHEXP_DOWN_B.match(name):
        assert tuple(t.shape) == (d_old,), f"{name}: expected {(d_old,)}, got {tuple(t.shape)}"
        bump("shared_expert_down_bias_scaled_padded")
        return pad_1d(scale_active_f64(t, alpha, scaled_dtype), d_new)

    # 16. Dense MLP layer (for non-MoE Nemotron-H variants):
    if RE_DENSE_UP_W.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (fe_old, d_old), f"{name}: expected {(fe_old, d_old)}, got {tuple(t.shape)}"
        bump("dense_up_padded")
        return pad_2d(t, fe_new, d_new)

    if RE_DENSE_UP_B.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (fe_old,), f"{name}: expected {(fe_old,)}, got {tuple(t.shape)}"
        bump("dense_up_bias_padded")
        return pad_1d(t, fe_new)

    if RE_DENSE_DOWN_W.match(name):
        assert fe_old is not None and fe_new is not None
        assert tuple(t.shape) == (d_old, fe_old), f"{name}: expected {(d_old, fe_old)}, got {tuple(t.shape)}"
        bump("dense_down_scaled_padded")
        return pad_2d(scale_active_f64(t, alpha, scaled_dtype), d_new, fe_new)

    if RE_DENSE_DOWN_B.match(name):
        assert tuple(t.shape) == (d_old,), f"{name}: expected {(d_old,)}, got {tuple(t.shape)}"
        bump("dense_down_bias_scaled_padded")
        return pad_1d(scale_active_f64(t, alpha, scaled_dtype), d_new)

    raise ValueError(f"Unrecognized tensor name '{name}' with shape {tuple(t.shape)} and dtype {t.dtype}")


def pad_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    align: int = 256,
    target_hidden: int | None = None,
    target_moe_ff: int | None = None,
    target_shared_ff: int | None = None,
    scaled_dtype: str = "f32",
    max_shard_bytes: int = 2_000_000_000,
    single_file_if_small: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    dtype_map = {
        "preserve": None,
        "f32": torch.float32,
        "fp32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if scaled_dtype not in dtype_map:
        raise ValueError(f"Unsupported scaled_dtype={scaled_dtype!r}, expected one of {list(dtype_map)}")
    scaled_torch_dtype = dtype_map[scaled_dtype]
    config_path = src_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing {config_path}")
    cfg = json.loads(config_path.read_text())

    if cfg.get("model_type") != "nemotron_h":
        raise ValueError(f"Expected model_type='nemotron_h', got {cfg.get('model_type')!r}")
    if cfg.get("moe_latent_size") not in (None, 0):
        raise ValueError(f"moe_latent_size={cfg.get('moe_latent_size')} not supported yet by this script")
    if cfg.get("num_nextn_predict_layers", 0):
        raise ValueError(f"num_nextn_predict_layers={cfg.get('num_nextn_predict_layers')} not supported yet")

    mlp_act = cfg.get("mlp_hidden_act", "relu2")
    if mlp_act not in ("relu2", "relu", "silu", "gelu"):
        raise ValueError(f"Activation {mlp_act!r} may not satisfy f(0)==0")

    d_old = int(cfg["hidden_size"])
    d_new = target_hidden if target_hidden is not None else ceil_multiple(d_old, align)

    is_moe = "moe_intermediate_size" in cfg and cfg.get("n_routed_experts", 0) > 0
    if is_moe:
        fe_old = int(cfg["moe_intermediate_size"])
        fe_new = target_moe_ff if target_moe_ff is not None else ceil_multiple(fe_old, align)
        fs_old = int(cfg["moe_shared_expert_intermediate_size"]) if cfg.get("moe_shared_expert_intermediate_size") else None
        fs_new = (
            target_shared_ff
            if target_shared_ff is not None
            else (ceil_multiple(fs_old, align) if fs_old is not None else None)
        )
    else:
        fe_old = int(cfg["intermediate_size"])
        fe_new = target_moe_ff if target_moe_ff is not None else ceil_multiple(fe_old, align)
        fs_old = None
        fs_new = None

    alpha = math.sqrt(d_new / d_old)
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", False))

    if verbose:
        print(f"[pad_nemotron_h] src={src_dir}")
        print(f"[pad_nemotron_h] dst={dst_dir}")
        print(f"[pad_nemotron_h] hidden_size: {d_old} -> {d_new} (alpha={alpha:.16f})")
        print(f"[pad_nemotron_h] moe_intermediate_size: {fe_old} -> {fe_new}")
        if fs_old is not None:
            print(f"[pad_nemotron_h] moe_shared_expert_intermediate_size: {fs_old} -> {fs_new}")
        print(f"[pad_nemotron_h] tie_word_embeddings={tie_word_embeddings}, max_shard_bytes={max_shard_bytes:,}")

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files (tokenizer, templates, licenses, etc.)
    skip_suffixes = (".safetensors", ".bin", ".pt")
    skip_names = {"config.json", "model.safetensors.index.json"}
    for entry in sorted(src_dir.iterdir()):
        if entry.name in skip_names:
            continue
        if entry.is_file():
            if entry.name.endswith(skip_suffixes):
                continue
            shutil.copy2(entry, dst_dir / entry.name)
        elif entry.is_dir() and not entry.name.startswith("."):
            shutil.copytree(entry, dst_dir / entry.name, dirs_exist_ok=True)

    # Discover input safetensors shards
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.exists():
        src_index = json.loads(index_path.read_text())
        weight_map: dict[str, str] = src_index["weight_map"]
        # Group keys by shard preserving deterministic order
        shards_to_keys: dict[str, list[str]] = {}
        for k, shard_name in weight_map.items():
            shards_to_keys.setdefault(shard_name, []).append(k)
        input_shards = [(src_dir / s, ks) for s, ks in shards_to_keys.items()]
    else:
        single_st = src_dir / "model.safetensors"
        if not single_st.exists():
            raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {src_dir}")
        with safe_open(str(single_st), framework="pt", device="cpu") as f:
            input_shards = [(single_st, list(f.keys()))]

    # Stream tensor-by-tensor, flushing shards bounded by max_shard_bytes
    stats: dict[str, int] = {}
    router_bias_info: list[dict[str, Any]] = []
    orig_params = 0
    padded_params = 0
    orig_bytes = 0
    padded_bytes = 0

    tmp_shard_files: list[Path] = []
    shard_key_lists: list[list[str]] = []
    cur_tensors: dict[str, torch.Tensor] = {}
    cur_bytes = 0

    def flush_shard() -> None:
        nonlocal cur_tensors, cur_bytes
        if not cur_tensors:
            return
        idx = len(tmp_shard_files) + 1
        tmp_path = dst_dir / f".tmp-shard-{idx:05d}.safetensors"
        save_file(cur_tensors, str(tmp_path), metadata={"format": "pt"})
        tmp_shard_files.append(tmp_path)
        shard_key_lists.append(list(cur_tensors.keys()))
        if verbose:
            print(f"  flushed shard {idx}: {len(cur_tensors)} tensors, {cur_bytes / 1e9:.3f} GB")
        cur_tensors.clear()
        cur_bytes = 0
        gc.collect()

    for shard_path, keys in input_shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                orig_params += t.numel()
                orig_bytes += t.numel() * t.element_size()

                if RE_ROUTER_BIAS.match(k):
                    tf = t.to(torch.float32)
                    router_bias_info.append({
                        "name": k,
                        "dtype": str(t.dtype),
                        "min": float(tf.min().item()),
                        "max": float(tf.max().item()),
                        "spread": float((tf.max() - tf.min()).item()),
                    })

                t_new = transform_tensor(
                    k,
                    t,
                    d_old=d_old,
                    d_new=d_new,
                    fe_old=fe_old,
                    fe_new=fe_new,
                    fs_old=fs_old,
                    fs_new=fs_new,
                    alpha=alpha,
                    tie_word_embeddings=tie_word_embeddings,
                    scaled_dtype=scaled_torch_dtype,
                    stats=stats,
                )
                del t

                t_bytes = t_new.numel() * t_new.element_size()
                padded_params += t_new.numel()
                padded_bytes += t_bytes

                if cur_tensors and (cur_bytes + t_bytes > max_shard_bytes):
                    flush_shard()

                cur_tensors[k] = t_new
                cur_bytes += t_bytes
        gc.collect()

    flush_shard()

    # Finalize shard filenames and index
    n_shards = len(tmp_shard_files)
    if n_shards == 1 and single_file_if_small and not index_path.exists():
        final_path = dst_dir / "model.safetensors"
        if final_path.exists():
            final_path.unlink()
        tmp_shard_files[0].rename(final_path)
        out_weight_map = None
    else:
        out_weight_map = {}
        for i, (tmp_p, klist) in enumerate(zip(tmp_shard_files, shard_key_lists), start=1):
            fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            final_path = dst_dir / fname
            if final_path.exists():
                final_path.unlink()
            tmp_p.rename(final_path)
            for k in klist:
                out_weight_map[k] = fname
        out_index = {
            "metadata": {"total_size": padded_bytes},
            "weight_map": out_weight_map,
        }
        (dst_dir / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2) + "\n")

    # Write updated config.json
    new_cfg = dict(cfg)
    new_cfg["hidden_size"] = d_new
    if "intermediate_size" in new_cfg and new_cfg["intermediate_size"] == fe_old:
        new_cfg["intermediate_size"] = fe_new
    if "moe_intermediate_size" in new_cfg:
        new_cfg["moe_intermediate_size"] = fe_new
    if fs_new is not None and "moe_shared_expert_intermediate_size" in new_cfg:
        new_cfg["moe_shared_expert_intermediate_size"] = fs_new
    (dst_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")

    manifest = {
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "hidden_size": [d_old, d_new],
        "moe_intermediate_size": [fe_old, fe_new],
        "moe_shared_expert_intermediate_size": [fs_old, fs_new],
        "alpha": alpha,
        "tie_word_embeddings": tie_word_embeddings,
        "orig_params": orig_params,
        "padded_params": padded_params,
        "param_overhead_pct": 100.0 * (padded_params - orig_params) / orig_params,
        "orig_bytes": orig_bytes,
        "padded_bytes": padded_bytes,
        "num_output_shards": n_shards,
        "tensor_category_counts": stats,
        "router_bias_audit": {
            "count": len(router_bias_info),
            "dtypes": sorted({x["dtype"] for x in router_bias_info}),
            "max_abs": max((max(abs(x["min"]), abs(x["max"])) for x in router_bias_info), default=0.0),
        },
    }
    (dst_dir / "padding_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if verbose:
        print(
            f"[pad_nemotron_h] DONE: {orig_params:,} -> {padded_params:,} params "
            f"(+{manifest['param_overhead_pct']:.3f}%), {n_shards} shard(s)"
        )
        print(f"[pad_nemotron_h] categories: {json.dumps(stats, sort_keys=True)}")
        if router_bias_info:
            print(
                f"[pad_nemotron_h] router bias audit: {manifest['router_bias_audit']}"
            )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact residual-rescaled padding for Nemotron-H / Evon checkpoints")
    ap.add_argument("src", type=Path, help="Input HF checkpoint directory")
    ap.add_argument("dst", type=Path, help="Output padded HF checkpoint directory")
    ap.add_argument("--align", type=int, default=256, help="Target multiple (default: 256)")
    ap.add_argument("--target-hidden", type=int, default=None, help="Override target hidden_size")
    ap.add_argument("--target-moe-ff", type=int, default=None, help="Override target moe_intermediate_size")
    ap.add_argument("--target-shared-ff", type=int, default=None, help="Override target moe_shared_expert_intermediate_size")
    ap.add_argument(
        "--scaled-dtype",
        default="f32",
        choices=["preserve", "f32", "f16", "bf16"],
        help="Dtype for alpha-rescaled tensors (use 'f32' when converting BF16->F32 GGUF for quantization to eliminate BF16 alpha-rounding noise)",
    )
    ap.add_argument("--max-shard-gb", type=float, default=0.5, help="Max output shard size in GB (default: 0.5 for low-RAM streaming)")
    args = ap.parse_args()

    torch.set_num_threads(4)
    pad_checkpoint(
        args.src,
        args.dst,
        align=args.align,
        target_hidden=args.target_hidden,
        target_moe_ff=args.target_moe_ff,
        target_shared_ff=args.target_shared_ff,
        scaled_dtype=args.scaled_dtype,
        max_shard_bytes=int(args.max_shard_gb * 1e9),
    )


if __name__ == "__main__":
    main()
