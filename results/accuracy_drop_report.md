# PTQ Accuracy-Drop Report
_Model: `gpt2` | Eval Corpus: `WikiText-2 test` | Generated: 2026-12-04 23:40_

## Summary Table

| Method | Bits | Group | Sym | PPL | ΔPPL | Packed Size (MB) | Compress (vs FP16) | RAM (MB) | Tok/s | TTFT (ms) | Qtime (s) |
| ------ | ---- | ----- | --- | --: | ---: | ---------------: | -----------------: | -------: | ----: | --------: | --------: |
| fp16_baseline | 16b | per-ch | ✓ | 16.76 | +0.00 | 237.4 | 1.00× | 237.4 | 27.5 | 70.1 | — |
| rtn_int8_per_ch | 8b | per-ch | ✓ | 16.80 | +0.03 | 119.8 | 1.98× | 237.4 | 26.9 | 39.2 | 0.10 |
| rtn_int4_g32 | 4b | g32 | ✓ | 197.63 | +180.87 | 68.0 | 3.49× | 237.4 | 29.0 | 28.9 | 0.97 |
| rtn_int4_g64 | 4b | g64 | ✓ | 390.24 | +373.48 | 64.3 | 3.69× | 237.4 | 28.5 | 36.6 | 0.57 |
| rtn_int4_g128 | 4b | g128 | ✓ | 839.78 | +823.02 | 62.5 | 3.80× | 237.4 | 30.2 | 32.4 | 0.28 |
| rtn_int4_per_ch | 4b | per-ch | ✓ | 6414.87 | +6398.10 | 60.9 | 3.90× | 237.4 | 29.6 | 32.8 | 0.05 |

## Visualizations

![Perplexity vs Compression Ratio](../reports/ppl_vs_compression.png)
![Speed vs Compression Ratio](../reports/speed_vs_compression.png)

## Notes
- **PPL** = Perplexity on `WikiText-2 test` (lower is better).
- **ΔPPL** = Perplexity minus FP32/FP16 baseline (positive = accuracy degradation).
- **Packed Size & Compress** = True packed weight + FP16 scale metadata size compared against FP16 baseline (237.3 MB for GPT-2 124M).
- **RAM (MB)** = In-memory parameter + buffer footprint on CPU (`float32` fake-quantized tensors; true low-bit memory savings require packed CUDA kernels such as `bitsandbytes`, `GPTQ`, or `AWQ`).
- **Tok/s** = Greedy autoregressive decode throughput on CPU.
- **TTFT (ms)** = Time to first token (single prefill forward pass).