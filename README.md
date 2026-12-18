# nemotron-exact-pad

Every stock-loadable "Q2_K" and "Q3_K_S" GGUF for the Nemotron-3-Nano / `gnani-evon-v3.3` family (30B-A3B) is secretly ~16.8 GiB (~18 GB).

The reason is `hidden_size = 2688`, `moe_intermediate_size = 1856`, and `moe_shared_expert_intermediate_size = 3712`. None of those are divisible by 256, so stock `llama-quantize` (`fallback_type_for`) silently falls back on **134 of 163 quantizable tensors (98.99% of weights)**: `IQ1/IQ2/IQ3/IQ4_XS` become `IQ4_NL`, `Q2_K/Q3_K` become `Q4_0`, and `Q4_K` becomes `Q5_0`. That traps a 30B-A3B model right above the 16 GB VRAM wall.

Prior padded builds only padded the MoE expert axes, which requires compiling a patched `llama.cpp` fork because the residual stream stays 2688. Instead, you can pad the entire residual stream to `2816` (`11 * 256`) and rescale it so every RMSNorm computes the exact same function, `eps` included. The resulting standard GGUFs load in stock `llama.cpp` with zero patches (tested on CUDA, HIP/ROCm, and CPU; works anywhere stock `llama.cpp` / Ollama / LM Studio support Nemotron-H).

## The 3-line identity

Let $D = 2688$, $D' = 2816$, and $\alpha = \sqrt{D' / D} = \sqrt{22/21}$.

Maintain the padded residual invariant $x' = [\alpha x,\; 0_{128}]$. Then:

$$\frac{1}{D'} \|x'\|_2^2 = \frac{1}{D'} \alpha^2 \|x\|_2^2 = \frac{1}{D} \|x\|_2^2 \implies \mathrm{RMS}(x') = \sqrt{\frac{1}{D'}\|x'\|_2^2 + \varepsilon} \equiv \mathrm{RMS}(x)$$

With residual RMSNorm weights set to $w' = [w / \alpha,\; 0_{128}]$, the active slice reproduces $y = \mathrm{RMSNorm}(x)$ exactly (including $\varepsilon$), and the trailing 128 norm weights being zero also scrub any quantization noise leaked into padded channels before they reach attention, Mamba-2, or the MoE router.

Applied across the checkpoint:
- **Residual writers** (`embeddings`, `ssm out_proj`, `attn o_proj`, `expert/shared down_proj`): scale active rows by $\alpha$, zero-pad output dim `2688 -> 2816`.
- **Residual RMSNorms** (layer norms + final `norm_f`): divide active entries by $\alpha$, zero-pad `2688 -> 2816` (divide `norm_f` by $\alpha^2$ if `tie_word_embeddings=true`).
- **Residual readers** (`ssm in_proj`, `attn q/k/v_proj`, router `gate`, `expert/shared up_proj`, `lm_head`): zero-pad input dim `2688 -> 2816`, no rescaling.
- **MoE & shared FFN widths** (`1856 -> 2048`, `3712 -> 3840`): zero-pad (exact because `relu2(0) = 0`).
- **Mamba-2 internals & router correction bias** (`A_log`, `D`, `dt_bias`, `conv1d`, grouped `mixer.norm`, `e_score_correction_bias`): untouched.

One practical catch: do **not** round `W_bf16 * alpha` back to 7-bit-mantissa BF16 before converting to GGUF (in our 6-layer synthetic test, re-rounding back to BF16 added `~0.0035` KLD before quantization even began). Keep scaled tensors in F32 (`--scaled-dtype f32`, default here) and convert with `--outtype f16` (safe when `max(|w| * alpha) << 65504`, matching `evon-v3.3`'s `52.50`; synthetic F16-vs-F32 quantization diff was `<0.0003` KLD vs `~0.006` SE) or `--outtype f32`.

## Exactness & `gnani/gnani-evon-v3.3-30B-A3B` benchmarks

- **Algebra & synthetic checks:** `max_abs_diff = 1.78e-14` in float64 (`python verify_parity.py`); `KLD = 3.6e-11` raw F64 and `0.000000` in stock `llama-perplexity --kl-divergence` (F32 vs F32, CPU & RX 7900 XTX HIP).
- **Real 31.75B `gnani/gnani-evon-v3.3-30B-A3B` weights (stock `llama.cpp` `b13449`, H100 80GB):**
  - **`padded-Q8_0` (quantized from exact `padded-f32.gguf`) vs `unpadded-Q8_0`:** EN PPL **`5.933` vs `5.933`** (`KLD 0.00231` vs `0.00237`), Indic PPL **`7.617` vs `7.601`** (`KLD 0.00467` vs `0.00471`).
  - **`padded-F16` vs `unpadded-BF16`:** EN KLD `0.00218`, Indic KLD `0.00304` (pure F16-vs-BF16 format noise; F32 vs F32 is `0.000000`).
  - Padding adds `+14.84%` raw parameters (`31.75B -> 36.46B`), which is more than offset once K/IQ quants stop falling back (`0/163` unintended fallbacks on every padded file).

All 2-3 bit padded GGUFs below were quantized from `padded-f16.gguf` using a 144-chunk English+Indic imatrix (`padded-Q8_0` was quantized from `padded-f32.gguf`). All KLD numbers are measured against true `unpadded-BF16` logits (`80` chunks x 512 tokens each: `wikitext-2-raw` test for EN, held-out `hi/ta/bn/te` Wikipedia for Indic, strictly disjoint from calibration).

| Variant | Size (GiB) | Fallbacks | EN PPL | EN KLD | EN Top-1 | Indic PPL | Indic KLD | Indic Top-1 | H100 `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unpadded-BF16` | 59.17 | 0 | 5.927 | 0.00000 | 100.00% | 7.614 | 0.00000 | 100.00% | 231.7 |
| `unpadded-Q8_0` | 31.45 | 0 | 5.933 | 0.00237 | 97.82% | 7.601 | 0.00471 | 96.70% | 278.1 |
| `unpadded-IQ4_NL` (imatrix) | 16.88 | 1 | 6.039 | 0.02167 | 92.76% | 7.841 | 0.04109 | 90.17% | 383.2 |
| `unpadded-Q4_0` | 16.88 | 1 | 6.220 | 0.06271 | 88.06% | 8.250 | 0.09628 | 84.86% | 376.2 |
| **`padded-IQ3_XS`** | **14.24** | **0** | **6.339** | **0.07057** | **87.96%** | **8.387** | **0.12341** | **82.94%** | **307.0** |
| **`padded-IQ3_XXS`** | **13.19** | **0** | **6.539** | **0.10313** | **85.22%** | **8.746** | **0.17547** | **80.04%** | **325.6** |
| `padded-Q3_K_S` | 14.80 | 0 | 7.264 | 0.20157 | 77.79% | 9.296 | 0.22227 | 77.21% | 366.7 |
| `padded-Q2_K` | 13.03 | 0 | 7.918 | 0.27136 | 74.79% | 11.375 | 0.42350 | 69.38% | 403.0 |
| `padded-IQ2_M` | 11.36 | 0 | 7.858 | 0.28386 | 76.42% | 12.433 | 0.53670 | 66.98% | 344.8 |
| `padded-IQ2_S` | 10.39 | 0 | 8.326 | 0.33260 | 74.78% | 12.588 | 0.55537 | 66.10% | 350.5 |
| `padded-IQ2_XXS` | 9.16 | 0 | 10.587 | 0.57549 | 67.18% | 22.313 | 1.15215 | 52.64% | 378.5 |

Pre-built `IQ3_XS` and `IQ3_XXS` GGUFs + the EN+Indic imatrix are up at `https://huggingface.co/SajayR/gnani-evon-v3.3-30B-A3B-3bit-GGUF`.

### Where it loses
- **Sub-3-bit collapses on Indic:** Even with a 55% Indic+Hinglish imatrix, Indic KLD climbs 1.5x-2.0x faster than English below 3 bits (`0.175 -> 0.537 -> 1.152`), and 2-bit hits heavy repetition loops (`4/5` prompts on `IQ2_M`, `5/5` on `IQ2_S` and `IQ2_XXS`). Stick to `IQ3_XS` (`14.24 GiB`, close to unpadded `Q4_0` on English and `0.123` vs `0.096` KLD on Indic) or `IQ3_XXS` (`13.19 GiB`).
- **4-bit+ stays unpadded:** At `Q4_0` / `IQ4_NL`, unpadded already avoids expert fallback, so the `+14.84%` padded parameters only cost VRAM (though `Q4_K_M` actually shrinks from `22.98` to `21.24 GiB` because unpadded `Q4_K` falls back to `Q5_0`).
- **13-18% slower `tg128` vs unpadded `Q4_0`:** Expected from dequantizing IQ3 lookup tables + `+14.8%` wider matrices; the win is fitting on a 16 GB GPU (model + 32K KV/Mamba cache is `~14.49 GiB` for `IQ3_XS` / `~13.44 GiB` for `IQ3_XXS`, plus `llama.cpp` compute scratch) instead of spilling experts to system RAM.

## Usage

Requires `torch` and `safetensors`. Streams shard-by-shard to keep RAM bounded (~109 GB disk for the intermediate padded `--scaled-dtype f32` checkpoint on a 30B-A3B model).

```bash
# 1. Verify the RMSNorm + MoE invariance locally in float64 (~2s on CPU)
python verify_parity.py

# 2. Pad any Nemotron-H-MoE checkpoint (evon-v3.3, evon-v3.4, Nemotron-3-Nano)
python pad_nemotron_h.py /path/to/hf_checkpoint /path/to/padded_checkpoint --scaled-dtype f32

# 3. Convert and quantize with stock llama.cpp
python llama.cpp/convert_hf_to_gguf.py /path/to/padded_checkpoint --outfile padded-f16.gguf --outtype f16
llama-imatrix -m padded-f16.gguf -f calib.txt -o padded.imatrix -ngl 99
llama-quantize --imatrix padded.imatrix padded-f16.gguf padded-IQ3_XS.gguf IQ3_XS
```

## License

Apache-2.0.
