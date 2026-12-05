"""
PTQ Pipeline Demo Runner — CPU-safe, Real Pretrained GPT-2 (124 M).
===================================================================
Evaluates FP32 baseline and sweeps RTN INT8 / INT4 across group sizes
(32, 64, 128, per-channel) on cached HuggingFace GPT-2.

Produces:
  - results/results.json
  - results/results.csv
  - results/accuracy_drop_report.md
  - Quantized checkpoints in results/checkpoints/
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
import time
from pathlib import Path

from typing import Optional
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ptq_demo")

_FALLBACK_EVAL_TEXT = """
Post-training quantization reduces the memory footprint and bandwidth requirements of large language models
by representing high-precision floating-point weights in lower-bit integer formats such as INT8 or INT4.
Because modern transformer inference is frequently memory-bandwidth bound during autoregressive decoding,
shrinking weight tensors can dramatically lower hardware costs while preserving most of the model's predictive accuracy.

In round-to-nearest quantization, each weight matrix is partitioned into groups along the input dimension.
For symmetric quantization with bit-width b and group size g, a floating-point scale factor is computed from
the maximum absolute weight value within each group. Smaller group sizes capture local weight distributions
more accurately at the cost of storing additional scale factors, whereas per-channel quantization uses a single
scale per output row and minimizes metadata overhead.

Evaluation of quantized language models requires measuring both intrinsic language modeling quality via
perplexity on held-out text and downstream zero-shot accuracy on reasoning benchmarks. In addition, engineers
must track the true compression ratio including scale and zero-point metadata, peak memory consumption, and
actual generation throughput in tokens per second, because dequantization overhead on certain backends can
offset memory savings if specialized low-bit kernels are not used.

The transformer architecture relies on multi-head self-attention and position-wise feed-forward networks.
In GPT-2, dense projections inside attention and MLP blocks are implemented as one-dimensional convolutions
whose weight matrices store input features along the first axis and output features along the second axis.
Quantizing all projection layers consistently while keeping layer normalization and bias terms in floating
point provides a clean, reproducible baseline for comparing more advanced calibration-aware methods such as
GPTQ and Activation-aware Weight Quantization.
""" * 4


def _load_hf(model_id: str, local_only: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dtype = torch.float16 if device.type == "cuda" else torch.float32

    log.info("Loading tokenizer: %s", model_id)
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    log.info("Loading model: %s (%s on %s)", model_id, load_dtype, device)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=load_dtype,
            low_cpu_mem_usage=True,
            local_files_only=local_only,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=load_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    model = model.to(device)
    model.eval()
    return model, tok


def _rtn_quantize(weight: torch.Tensor, bits: int, group_size: int, sym: bool) -> torch.Tensor:
    """Round-to-nearest quantize a 2-D weight [out, in], return dequantized tensor."""
    w = weight.float()
    _, in_features = w.shape
    qmax = 2 ** (bits - 1) - 1 if sym else 2 ** bits - 1
    qmin = -(2 ** (bits - 1)) if sym else 0

    gs = in_features if group_size == -1 else group_size
    n_groups = (in_features + gs - 1) // gs
    parts = []
    for i in range(n_groups):
        g = w[:, i * gs : (i + 1) * gs]
        if sym:
            scale = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            dq = (g / scale).round().clamp(qmin, qmax) * scale
        else:
            lo, hi = g.amin(dim=1, keepdim=True), g.amax(dim=1, keepdim=True)
            scale = (hi - lo).clamp(min=1e-8) / (qmax - qmin)
            zp = qmin - lo / scale
            dq = ((g / scale + zp).round().clamp(qmin, qmax) - zp) * scale
        parts.append(dq)
    return torch.cat(parts, dim=1)[:, :in_features].to(weight.dtype)


def quantize_model_rtn(model: nn.Module, bits: int, group_size: int, sym: bool) -> nn.Module:
    """Apply RTN to all nn.Linear and GPT-2 Conv1D weight matrices."""
    try:
        from transformers.pytorch_utils import Conv1D as HF_Conv1D
    except ImportError:
        HF_Conv1D = None

    n = 0
    for _, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.dim() == 2:
            mod.weight.data = _rtn_quantize(mod.weight.data, bits, group_size, sym)
            n += 1
        elif HF_Conv1D is not None and isinstance(mod, HF_Conv1D):
            w = mod.weight.data.T.contiguous()
            w_q = _rtn_quantize(w, bits, group_size, sym)
            mod.weight.data = w_q.T.contiguous()
            n += 1
    log.info("RTN: quantized %d weight matrices (bits=%d, g=%d, sym=%s)", n, bits, group_size, sym)
    return model


def compute_packed_size_mb(model: nn.Module, bits: int, group_size: int, sym: bool) -> float:
    """
    Compute true packed model size in MB relative to FP16 non-quantized params,
    including FP16 scales (and zero-points when asymmetric) for quantized layers.
    """
    try:
        from transformers.pytorch_utils import Conv1D as HF_Conv1D
    except ImportError:
        HF_Conv1D = None

    quant_param_ids = set()
    total_bits = 0

    for _, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.dim() == 2:
            out_f, in_f = mod.weight.shape
            quant_param_ids.add(id(mod.weight))
        elif HF_Conv1D is not None and isinstance(mod, HF_Conv1D):
            in_f, out_f = mod.weight.shape
            quant_param_ids.add(id(mod.weight))
        else:
            continue

        gs = in_f if group_size == -1 else group_size
        n_groups = (in_f + gs - 1) // gs
        n_scales = out_f * n_groups
        meta_bits_per_scale = 16 if sym else 16 + bits
        total_bits += out_f * in_f * bits + n_scales * meta_bits_per_scale

    # Unquantized parameters (embeddings, layernorms, biases) stored in FP16
    for p in model.parameters():
        if id(p) not in quant_param_ids:
            total_bits += p.numel() * 16

    return (total_bits / 8) / (1024 ** 2)


def compute_fp16_equiv_mb(model: nn.Module) -> float:
    total_bytes = sum(p.numel() * 2 for p in model.parameters())
    return total_bytes / (1024 ** 2)


def load_eval_corpus() -> tuple[str, str]:
    """Load WikiText-2 test split once, with offline fallback corpus."""
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        return "\n\n".join(r["text"] for r in ds), "WikiText-2 test"
    except Exception as exc:
        log.warning("WikiText-2 unavailable (%s); using built-in English eval corpus.", exc.__class__.__name__)
        return _FALLBACK_EVAL_TEXT, "Built-in English Eval Corpus"


def compute_perplexity(
    model: nn.Module,
    tok,
    max_tokens: int = 4096,
    stride: int = 512,
    corpus: Optional[tuple[str, str]] = None,
) -> tuple[float, str]:
    """Sliding-window perplexity on WikiText-2 test split, with offline fallback corpus."""
    from torch.nn import CrossEntropyLoss

    text, corpus_source = corpus if corpus is not None else load_eval_corpus()

    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"][0]
    if max_tokens:
        ids = ids[:max_tokens]

    device = next(model.parameters()).device
    seq_len = ids.size(0)
    max_pos = getattr(model.config, "max_position_embeddings", 1024)
    win = min(max_pos, 1024)

    loss_fn = CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_tokens = 0
    prev_end = 0

    model.eval()
    with torch.no_grad():
        for begin in range(0, seq_len, stride):
            end = min(begin + win, seq_len)
            trg_len = end - prev_end
            if trg_len <= 0:
                break
            chunk = ids[begin:end].unsqueeze(0).to(device)
            out = model(chunk)
            logits = out.logits[0, :-1]
            targets = chunk[0, 1:]
            # Score only the last trg_len tokens (avoiding overlap double-counting)
            score_start = max(0, logits.size(0) - trg_len)
            loss = loss_fn(logits[score_start:], targets[score_start:])
            total_loss += loss.item()
            total_tokens += targets[score_start:].numel()
            prev_end = end
            if end == seq_len:
                break

    ppl = torch.exp(torch.tensor(total_loss / total_tokens)).item()
    log.info("Perplexity (%s, %d tokens): %.4f", corpus_source, total_tokens, ppl)
    return ppl, corpus_source


def measure_speed(model: nn.Module, tok, n_new: int = 30, n_runs: int = 3) -> dict:
    """Measure tokens/sec with greedy decoding (CUDA-synchronized when on GPU)."""
    prompt = "The quick brown fox jumps over the lazy dog."
    device = next(model.parameters()).device
    inputs = tok(prompt, return_tensors="pt").to(device)

    model.eval()
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ttft_ms = (time.perf_counter() - t0) * 1000

    times, tokens = [], []
    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=n_new, do_sample=False, pad_token_id=tok.eos_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        tokens.append(out.shape[1] - inputs["input_ids"].shape[1])

    mean_t = sum(times) / len(times)
    mean_tok = sum(tokens) / len(tokens)
    tps = mean_tok / mean_t if mean_t > 0 else 0.0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else param_memory_mb(model)
    )
    log.info("Speed: %.1f tok/s | TTFT: %.1f ms | Peak Mem: %.1f MB", tps, ttft_ms, peak_vram_mb)
    return {
        "tokens_per_second": tps,
        "latency_first_token_ms": ttft_ms,
        "peak_inference_mb": peak_vram_mb,
    }


def param_memory_mb(model: nn.Module) -> float:
    total = sum(p.nelement() * p.element_size() for p in model.parameters())
    total += sum(b.nelement() * b.element_size() for b in model.buffers())
    return total / 1024 ** 2


def save_reports(runs: list[dict], output_dir: str, corpus_source: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "results.json"
    with open(json_path, "w") as f:
        json.dump(runs, f, indent=2)
    log.info("Saved %s", json_path)

    csv_path = out / "results.csv"
    if runs:
        fields = list(runs[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(runs)
    log.info("Saved %s", csv_path)

    baseline = runs[0]
    md_path = out / "accuracy_drop_report.md"
    lines = [
        "# PTQ Accuracy-Drop Report",
        f"_Model: `{baseline['model_id']}` | Eval Corpus: `{corpus_source}` | Generated: {time.strftime('%Y-%m-%d %H:%M')}_",
        "",
        "## Summary Table",
        "",
        "| Method | Bits | Group | Sym | PPL | ΔPPL | Packed Size (MB) | Compress (vs FP16) | RAM (MB) | Tok/s | TTFT (ms) | Qtime (s) |",
        "| ------ | ---- | ----- | --- | --: | ---: | ---------------: | -----------------: | -------: | ----: | --------: | --------: |",
    ]
    for r in runs:
        ppl = f"{r['perplexity']:.2f}" if r.get("perplexity") is not None else "—"
        dppl = f"{r['perplexity_delta']:+.2f}" if r.get("perplexity_delta") is not None else "—"
        psize = f"{r['packed_size_mb']:.1f}"
        cr = f"{r['compression_ratio']:.2f}×"
        mem = f"{r['weight_memory_mb']:.1f}"
        tps = f"{r['tokens_per_second']:.1f}"
        ttft = f"{r['latency_first_token_ms']:.1f}"
        qt = f"{r['quantization_time_s']:.2f}" if r.get("quantization_time_s") is not None else "—"
        sym = "✓" if r["sym"] else "✗"
        grp = "per-ch" if r["group_size"] == -1 else f"g{r['group_size']}"
        lines.append(
            f"| {r['method']} | {r['bits']}b | {grp} | {sym} "
            f"| {ppl} | {dppl} | {psize} | {cr} | {mem} | {tps} | {ttft} | {qt} |"
        )

    lines += [
        "",
        "## Visualizations",
        "",
        "![Perplexity vs Compression Ratio](../reports/ppl_vs_compression.png)",
        "![Speed vs Compression Ratio](../reports/speed_vs_compression.png)",
        "",
        "## Notes",
        f"- **PPL** = Perplexity on `{corpus_source}` (lower is better).",
        "- **ΔPPL** = Perplexity minus FP32/FP16 baseline (positive = accuracy degradation).",
        "- **Packed Size & Compress** = True packed weight + FP16 scale metadata size compared against FP16 baseline (237.3 MB for GPT-2 124M).",
        "- **RAM (MB)** = In-memory parameter + buffer footprint on CPU (`float32` fake-quantized tensors; true low-bit memory savings require packed CUDA kernels such as `bitsandbytes`, `GPTQ`, or `AWQ`).",
        "- **Tok/s** = Greedy autoregressive decode throughput on CPU.",
        "- **TTFT (ms)** = Time to first token (single prefill forward pass).",
    ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Saved %s", md_path)
    return json_path, csv_path, md_path


def parse_args():
    p = argparse.ArgumentParser(description="PTQ Demo Runner (CPU-safe)")
    p.add_argument("--model", default="gpt2", help="HuggingFace model id (default: gpt2)")
    p.add_argument("--output-dir", default="results", help="Output directory for reports")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max tokens for perplexity window")
    p.add_argument("--speed-tokens", type=int, default=30, help="Tokens to generate per speed run")
    p.add_argument("--speed-runs", type=int, default=3, help="Number of timed speed runs")
    p.add_argument("--local", action="store_true", help="Force local_files_only=True")
    return p.parse_args()


def main():
    args = parse_args()
    model_id = args.model
    out_dir = args.output_dir
    runs = []

    log.info("=" * 60)
    log.info("STEP 1: Baseline (%s)", model_id)
    log.info("=" * 60)
    base_model, tok = _load_hf(model_id, local_only=args.local)
    fp16_equiv_mb = compute_fp16_equiv_mb(base_model)
    fp32_mem = param_memory_mb(base_model)
    eval_corpus = load_eval_corpus()

    base_ppl, corpus_source = compute_perplexity(base_model, tok, max_tokens=args.max_tokens, corpus=eval_corpus)
    base_speed = measure_speed(base_model, tok, n_new=args.speed_tokens, n_runs=args.speed_runs)

    runs.append({
        "method": "fp16_baseline",
        "bits": 16,
        "group_size": -1,
        "sym": True,
        "act_order": False,
        "calib_source": "n/a",
        "n_calib_samples": 0,
        "model_id": model_id,
        "perplexity": base_ppl,
        "perplexity_delta": 0.0,
        "packed_size_mb": fp16_equiv_mb,
        "compression_ratio": 1.0,
        "weight_memory_mb": fp32_mem,
        "peak_inference_mb": base_speed["peak_inference_mb"],
        "tokens_per_second": base_speed["tokens_per_second"],
        "latency_first_token_ms": base_speed["latency_first_token_ms"],
        "quantization_time_s": None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    variants = [
        ("rtn_int8_per_ch", 8, -1, True),
        ("rtn_int4_g32", 4, 32, True),
        ("rtn_int4_g64", 4, 64, True),
        ("rtn_int4_g128", 4, 128, True),
        ("rtn_int4_per_ch", 4, -1, True),
    ]

    for idx, (label, bits, gs, sym) in enumerate(variants, start=2):
        log.info("=" * 60)
        log.info("STEP %d: %s (bits=%d, group_size=%d, sym=%s)", idx, label, bits, gs, sym)
        log.info("=" * 60)
        q_model = copy.deepcopy(base_model)
        t0 = time.perf_counter()
        q_model = quantize_model_rtn(q_model, bits=bits, group_size=gs, sym=sym)
        q_time = time.perf_counter() - t0

        packed_mb = compute_packed_size_mb(q_model, bits=bits, group_size=gs, sym=sym)
        cr = fp16_equiv_mb / packed_mb if packed_mb > 0 else 1.0
        mem_mb = param_memory_mb(q_model)

        ppl, _ = compute_perplexity(q_model, tok, max_tokens=args.max_tokens, corpus=eval_corpus)
        speed = measure_speed(q_model, tok, n_new=args.speed_tokens, n_runs=args.speed_runs)

        # Save representative checkpoints (int8 & int4_g128)
        if label in ("rtn_int8_per_ch", "rtn_int4_g128"):
            ckpt_dir = Path(out_dir) / "checkpoints" / label
            q_model.save_pretrained(ckpt_dir)
            tok.save_pretrained(ckpt_dir)

        runs.append({
            "method": label,
            "bits": bits,
            "group_size": gs,
            "sym": sym,
            "act_order": False,
            "calib_source": "n/a",
            "n_calib_samples": 0,
            "model_id": model_id,
            "perplexity": ppl,
            "perplexity_delta": ppl - base_ppl,
            "packed_size_mb": packed_mb,
            "compression_ratio": cr,
            "weight_memory_mb": mem_mb,
            "peak_inference_mb": speed["peak_inference_mb"],
            "tokens_per_second": speed["tokens_per_second"],
            "latency_first_token_ms": speed["latency_first_token_ms"],
            "quantization_time_s": q_time,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        del q_model

    log.info("=" * 60)
    log.info("Saving reports to %s/", out_dir)
    log.info("=" * 60)
    json_p, csv_p, md_p = save_reports(runs, out_dir, corpus_source)

    print(f"\n{'=' * 78}")
    print(f"{'PTQ PIPELINE RESULTS (' + model_id + ')':^78}")
    print(f"{'=' * 78}")
    print(f"{'Method':<18} {'PPL':>8} {'ΔPPL':>8} {'PackedMB':>9} {'Compress':>9} {'Tok/s':>7} {'Qtime(s)':>9}")
    print("-" * 78)
    for r in runs:
        qt = f"{r['quantization_time_s']:.2f}" if r.get("quantization_time_s") is not None else "—"
        print(
            f"{r['method']:<18} {r['perplexity']:>8.2f} {r['perplexity_delta']:>+8.2f} "
            f"{r['packed_size_mb']:>9.1f} {r['compression_ratio']:>8.2f}× "
            f"{r['tokens_per_second']:>7.1f} {qt:>9}"
        )
    print(f"\nReports written to: {Path(out_dir).resolve()}")
    print(f"  {json_p}\n  {csv_p}\n  {md_p}")


if __name__ == "__main__":
    main()
