# PTQ Accuracy-Drop Report
_Model: `gpt2` | Eval Corpus: `Built-in English Eval Corpus` | Generated: 2026-11-30 21:27_

## Summary Table

| Method | Bits | Group | Sym | PPL | ΔPPL | Packed Size (MB) | Compress (vs FP16) | RAM (MB) | Tok/s | TTFT (ms) | Qtime (s) |
| ------ | ---- | ----- | --- | --: | ---: | ---------------: | -----------------: | -------: | ----: | --------: | --------: |
| fp16_baseline | 16b | per-ch | ✓ | 7.15 | +0.00 | 237.4 | 1.00× | 474.7 | 12.3 | 145.4 | — |
| rtn_int8_per_ch | 8b | per-ch | ✓ | 7.19 | +0.04 | 119.8 | 1.98× | 474.7 | 12.9 | 103.1 | 1.24 |
| rtn_int4_g32 | 4b | g32 | ✓ | 54.57 | +47.42 | 68.0 | 3.49× | 474.7 | 12.1 | 106.5 | 3.39 |
| rtn_int4_g64 | 4b | g64 | ✓ | 164.18 | +157.03 | 64.3 | 3.69× | 474.7 | 13.1 | 111.7 | 2.36 |
| rtn_int4_g128 | 4b | g128 | ✓ | 1341.64 | +1334.49 | 62.5 | 3.80× | 474.7 | 13.5 | 105.8 | 1.57 |
| rtn_int4_per_ch | 4b | per-ch | ✓ | 8649.26 | +8642.11 | 60.9 | 3.90× | 474.7 | 13.3 | 148.0 | 1.16 |

## Visualizations

![Perplexity vs Compression Ratio](../reports/ppl_vs_compression.png)
![Speed vs Compression Ratio](../reports/speed_vs_compression.png)

## Notes
- **PPL** = Perplexity on `Built-in English Eval Corpus` (lower is better).
- **ΔPPL** = Perplexity minus FP32/FP16 baseline (positive = accuracy degradation).
- **Packed Size & Compress** = True packed weight + FP16 scale metadata size compared against FP16 baseline (237.3 MB for GPT-2 124M).
- **RAM (MB)** = In-memory parameter + buffer footprint on CPU (`float32` fake-quantized tensors; true low-bit memory savings require packed CUDA kernels such as `bitsandbytes`, `GPTQ`, or `AWQ`).
- **Tok/s** = Greedy autoregressive decode throughput on CPU.
- **TTFT (ms)** = Time to first token (single prefill forward pass).