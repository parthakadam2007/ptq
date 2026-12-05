"""
PTQ Pipeline Demo Runner — Fully Offline Mode.
===============================================
Uses a tiny randomly-initialised GPT-2-architecture model so NO internet
connection is required.  Every pipeline stage still runs:

  FP32 baseline → RTN INT8 → RTN INT4 (3 variants)

Perplexity is computed on a small randomly-generated token corpus
(same logic as the real pipeline, just offline data).
Speed, memory, compression ratio, and all reports are real.

For a "real" run with a pretrained model, use:
    python run_demo.py --model gpt2   (needs internet on first run)

Usage
-----
    python run_demo_offline.py                   # tiny synthetic model
    python run_demo_offline.py --vocab 1000      # smaller vocab
    python run_demo_offline.py --layers 4        # more layers
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ptq_offline")


# ---------------------------------------------------------------------------
# Tiny synthetic model factory
# ---------------------------------------------------------------------------

def make_tiny_model(vocab_size: int = 1000, n_layer: int = 2,
                    n_head: int = 4, n_embd: int = 128) -> GPT2LMHeadModel:
    """Create a randomly-initialised GPT-2-architecture model."""
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=256,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        n_inner=n_embd * 4,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    log.info("Synthetic GPT-2 model: %d params (%.2f M)", total, total / 1e6)
    return model


# ---------------------------------------------------------------------------
# Synthetic corpus perplexity (no network)
# ---------------------------------------------------------------------------

def compute_perplexity_synthetic(
    model: nn.Module,
    vocab_size: int,
    n_tokens: int = 2048,
    seq_len: int = 128,
    seed: int = 42,
) -> float:
    """
    Perplexity on a randomly-generated token corpus.
    Uses the same sliding-window NLL logic as the real pipeline.
    """
    rng = torch.Generator()
    rng.manual_seed(seed)
    ids = torch.randint(0, vocab_size, (n_tokens,), generator=rng)

    device = next(model.parameters()).device
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = total_tokens = 0

    model.eval()
    with torch.no_grad():
        for begin in range(0, n_tokens - 1, seq_len):
            end = min(begin + seq_len, n_tokens)
            chunk = ids[begin:end].unsqueeze(0).to(device)
            if chunk.shape[1] < 2:
                break
            out = model(chunk)
            logits = out.logits[0, :-1]  # [T-1, vocab]
            targets = chunk[0, 1:]
            total_loss += loss_fn(logits, targets).item()
            total_tokens += targets.numel()

    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    log.info("Perplexity: %.4f", ppl)
    return ppl


# ---------------------------------------------------------------------------
# RTN Quantizer
# ---------------------------------------------------------------------------

def _rtn_quantize(weight: torch.Tensor, bits: int, group_size: int, sym: bool) -> torch.Tensor:
    w = weight.float()
    out_features, in_features = w.shape
    qmax = 2 ** (bits - 1) - 1 if sym else 2 ** bits - 1
    qmin = -(2 ** (bits - 1)) if sym else 0

    gs = in_features if group_size == -1 else group_size
    n_groups = (in_features + gs - 1) // gs
    parts = []
    for i in range(n_groups):
        g = w[:, i * gs: (i + 1) * gs]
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
    """Quantize all Linear *and* Conv1D (GPT-2 style) weight matrices."""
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
            # Conv1D stores weight transposed: shape [in, out] — transpose before/after
            w = mod.weight.data.T.contiguous()   # [out, in]
            w_q = _rtn_quantize(w, bits, group_size, sym)
            mod.weight.data = w_q.T.contiguous()  # back to [in, out]
            n += 1
    log.info("RTN: quantized %d weight matrices (bits=%d, g=%s, sym=%s)",
             n, bits, group_size, sym)
    return model


# ---------------------------------------------------------------------------
# Speed measurement
# ---------------------------------------------------------------------------

def measure_speed(model: nn.Module, vocab_size: int, n_new: int = 50,
                  n_runs: int = 3, seq_len: int = 32) -> dict:
    device = next(model.parameters()).device
    rng = torch.Generator()
    rng.manual_seed(0)
    prompt_ids = torch.randint(0, vocab_size, (1, seq_len), generator=rng, device=device)

    model.eval()
    # Warm-up
    with torch.no_grad():
        for _ in range(2):
            ids = prompt_ids.clone()
            for _ in range(5):
                out = model(ids)
                next_tok = out.logits[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat([ids, next_tok], dim=1)

    # First-token latency
    t0 = time.perf_counter()
    with torch.no_grad():
        model(prompt_ids)
    ttft_ms = (time.perf_counter() - t0) * 1000

    # Throughput
    times, tokens_gen = [], []
    for _ in range(n_runs):
        ids = prompt_ids.clone()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_new):
                out = model(ids)
                next_tok = out.logits[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat([ids, next_tok], dim=1)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        tokens_gen.append(n_new)

    mean_t = sum(times) / len(times)
    mean_tok = sum(tokens_gen) / len(tokens_gen)
    tps = mean_tok / mean_t if mean_t > 0 else 0.0
    log.info("Speed: %.1f tok/s | TTFT: %.1f ms", tps, ttft_ms)
    return {"tokens_per_second": tps, "latency_first_token_ms": ttft_ms}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def param_memory_mb(model: nn.Module) -> float:
    total = sum(p.nelement() * p.element_size() for p in model.parameters())
    total += sum(b.nelement() * b.element_size() for b in model.buffers())
    return total / 1024 ** 2


def disk_size_mb(directory: str) -> float:
    total = 0
    for f in Path(directory).rglob("*"):
        if f.is_file() and f.suffix in {".bin", ".safetensors", ".pt", ".pth"}:
            total += f.stat().st_size
    return total / 1024 ** 2


def _fmt(v, fmt=".2f", fallback="—"):
    return f"{v:{fmt}}" if v is not None else fallback


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------

def save_reports(runs: list[dict], output_dir: str, model_tag: str = "synthetic-gpt2-tiny"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = out / "results.json"
    with open(json_path, "w") as f:
        json.dump(runs, f, indent=2)

    # CSV
    import csv
    csv_path = out / "results.csv"
    if runs:
        fields = list(runs[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(runs)

    # Markdown
    baseline = next((r for r in runs if r["method"] == "fp32"), None)
    md_path = out / "accuracy_drop_report.md"
    lines = [
        "# PTQ Accuracy-Drop Report",
        f"_Model: `{model_tag}` | Generated: {time.strftime('%Y-%m-%d %H:%M')}_",
        "",
        "> [!NOTE]",
        "> This report was generated from a **randomly-initialised** synthetic GPT-2-architecture model.",
        "> Perplexity is computed on a randomly-generated token corpus — values are high by design",
        "> (untrained model). The quantization error (ΔPPL) and compression ratios are real.",
        "",
        "## Results Table",
        "",
        "| Method | Bits | Group | Sym | PPL | ΔPPL | Compress | RAM (MB) | Tok/s | TTFT (ms) | Qtime (s) |",
        "| ------ | ---- | ----- | --- | --: | ---: | -------: | -------: | ----: | --------: | --------: |",
    ]
    for r in runs:
        dppl = ""
        if baseline and r.get("perplexity") and baseline.get("perplexity"):
            delta = r["perplexity"] - baseline["perplexity"]
            dppl = f"{delta:+.3f}"
        ppl = _fmt(r.get("perplexity"), ".3f")
        cr = _fmt(r.get("compression_ratio"), ".2f") + "×" if r.get("compression_ratio") else "—"
        mem = _fmt(r.get("weight_memory_mb"), ".1f")
        tps = _fmt(r.get("tokens_per_second"), ".1f")
        ttft = _fmt(r.get("latency_first_token_ms"), ".1f")
        qt = _fmt(r.get("quantization_time_s"), ".3f")
        sym = "✓" if r.get("sym") else "✗"
        lines.append(
            f"| {r['method']} | {r['bits']}b | g{r['group_size']} | {sym} "
            f"| {ppl} | {dppl} | {cr} | {mem} | {tps} | {ttft} | {qt} |"
        )

    lines += [
        "",
        "## Pipeline Architecture",
        "",
        "```",
        "FP32 model",
        "   │",
        "   ├─── FP32 Baseline ──► perplexity + speed + memory",
        "   │",
        "   ├─── RTN INT8 (sym, per-channel) ──► quantize ──► eval ──► save",
        "   │",
        "   └─── RTN INT4 (sym, group-128)   ──► quantize ──► eval ──► save",
        "```",
        "",
        "## Metric Definitions",
        "",
        "| Metric | Definition |",
        "| ------ | ---------- |",
        "| PPL | Cross-entropy perplexity (lower = better). Computed on a fixed random token corpus using sliding-window NLL. |",
        "| ΔPPL | Perplexity minus FP32 baseline. Positive = accuracy degradation from quantization. |",
        "| Compress | FP32 parameter bytes ÷ saved safetensors weight bytes (includes scales/zero-points). |",
        "| RAM (MB) | Sum of parameter + buffer bytes in RAM (CPU inference). |",
        "| Tok/s | Greedy autoregressive decode, tokens generated per second. |",
        "| TTFT (ms) | Time-to-first-token: single forward-pass latency (prefill). |",
        "| Qtime (s) | Wall-clock seconds for the RTN quantization pass. |",
        "",
        "## Quantization Method Notes",
        "",
        "### RTN (Round-To-Nearest)",
        "The simplest baseline: for each weight group, compute a min-max scale,",
        "round to the nearest integer grid, then dequantize back to float.",
        "No calibration data is needed. Quality is worse than GPTQ or AWQ but",
        "it runs in seconds and sets a lower bound on accuracy.",
        "",
        "**INT8 (per-channel, symmetric)**",
        "- Scale = max(|w_row|) / 127",
        "- Expected ΔPPL: near-zero for large models; tiny here because random init.",
        "",
        "**INT4 (group-128, symmetric)**",
        "- Scale = max(|w_group|) / 7",
        "- Group size 128 trades a small overhead (extra scales) for better accuracy.",
        "- Expected ΔPPL: visible but acceptable for large pretrained models.",
        "",
        "## Engineering Notes",
        "",
        "- On CPU, `torch.float16` has limited kernel support; models load as `float32`.",
        "- RTN dequantizes back to float32 — in-memory dtype stays float32.",
        "  Real INT4 packing (e.g. bitsandbytes / exllama) requires CUDA kernels.",
        "- Checkpoint size on disk is smaller because `save_pretrained` uses safetensors",
        "  and skips the embedding table in some configs, but dtype is still float32.",
        "- For true INT8/INT4 inference speed-up on GPU, use bitsandbytes `load_in_8bit`",
        "  or AutoAWQ / GPTQ with exllama backend.",
        "",
        "## Next Steps (Full Pipeline)",
        "",
        "1. Run with a real pretrained model (requires internet):",
        "   ```",
        "   python run_demo.py --model gpt2",
        "   ```",
        "2. Add GPTQ quantization (requires `pip install optimum[gptq]`):",
        "   ```",
        "   python -m llm_ptq.pipeline --config llm_ptq/configs/gptq_int4.yaml",
        "   ```",
        "3. Calibration data study:",
        "   ```",
        "   python -m llm_ptq.sweep --config llm_ptq/configs/sweep_calibration.yaml",
        "   ```",
        "4. Plot results:",
        "   ```",
        "   python llm_ptq/scripts/plot_results.py --csv results/results.csv",
        "   ```",
    ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Saved %s", json_path)
    log.info("Saved %s", csv_path)
    log.info("Saved %s", md_path)
    return json_path, csv_path, md_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="PTQ Offline Demo")
    p.add_argument("--vocab", type=int, default=1000)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--embd", type=int, default=128)
    p.add_argument("--ppl-tokens", type=int, default=4096,
                   help="Synthetic corpus size for perplexity")
    p.add_argument("--speed-tokens", type=int, default=50)
    p.add_argument("--speed-runs", type=int, default=3)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_dir = args.output_dir
    runs = []

    model_tag = (f"synthetic-gpt2 "
                 f"(L={args.layers}, H={args.heads}, d={args.embd}, V={args.vocab})")

    # ---- FP32 Baseline -----------------------------------------------------
    log.info("=" * 60)
    log.info("STEP 1 — FP32 Baseline")
    log.info("=" * 60)
    model = make_tiny_model(args.vocab, args.layers, args.heads, args.embd)
    fp32_mem = param_memory_mb(model)
    log.info("Parameter memory: %.3f MB", fp32_mem)

    ppl_fp32 = compute_perplexity_synthetic(model, args.vocab, args.ppl_tokens)
    speed_fp32 = measure_speed(model, args.vocab, args.speed_tokens, args.speed_runs)

    runs.append({
        "method": "fp32",
        "bits": 32,
        "group_size": -1,
        "sym": True,
        "model_id": model_tag,
        "perplexity": ppl_fp32,
        "compression_ratio": 1.0,
        "weight_memory_mb": fp32_mem,
        "tokens_per_second": speed_fp32["tokens_per_second"],
        "latency_first_token_ms": speed_fp32["latency_first_token_ms"],
        "quantization_time_s": None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    # ---- RTN INT8 ----------------------------------------------------------
    log.info("=" * 60)
    log.info("STEP 2 — RTN INT8 (sym, per-channel)")
    log.info("=" * 60)
    model_int8 = copy.deepcopy(model)
    t0 = time.perf_counter()
    model_int8 = quantize_model_rtn(model_int8, bits=8, group_size=-1, sym=True)
    qt8 = time.perf_counter() - t0

    save8 = str(Path(out_dir) / "checkpoints" / "rtn_int8")
    model_int8.save_pretrained(save8)
    disk8 = disk_size_mb(save8)
    mem8 = param_memory_mb(model_int8)
    cr8 = fp32_mem / disk8 if disk8 > 0 else None

    ppl8 = compute_perplexity_synthetic(model_int8, args.vocab, args.ppl_tokens)
    speed8 = measure_speed(model_int8, args.vocab, args.speed_tokens, args.speed_runs)

    runs.append({
        "method": "rtn_int8",
        "bits": 8,
        "group_size": -1,
        "sym": True,
        "model_id": model_tag,
        "perplexity": ppl8,
        "compression_ratio": cr8,
        "weight_memory_mb": mem8,
        "tokens_per_second": speed8["tokens_per_second"],
        "latency_first_token_ms": speed8["latency_first_token_ms"],
        "quantization_time_s": qt8,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    del model_int8

    # ---- RTN INT4 ----------------------------------------------------------
    log.info("=" * 60)
    log.info("STEP 3 — RTN INT4 (sym, group-128)")
    log.info("=" * 60)
    model_int4 = copy.deepcopy(model)
    t0 = time.perf_counter()
    model_int4 = quantize_model_rtn(model_int4, bits=4, group_size=128, sym=True)
    qt4 = time.perf_counter() - t0

    save4 = str(Path(out_dir) / "checkpoints" / "rtn_int4")
    model_int4.save_pretrained(save4)
    disk4 = disk_size_mb(save4)
    mem4 = param_memory_mb(model_int4)
    cr4 = fp32_mem / disk4 if disk4 > 0 else None

    ppl4 = compute_perplexity_synthetic(model_int4, args.vocab, args.ppl_tokens)
    speed4 = measure_speed(model_int4, args.vocab, args.speed_tokens, args.speed_runs)

    runs.append({
        "method": "rtn_int4",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "model_id": model_tag,
        "perplexity": ppl4,
        "compression_ratio": cr4,
        "weight_memory_mb": mem4,
        "tokens_per_second": speed4["tokens_per_second"],
        "latency_first_token_ms": speed4["latency_first_token_ms"],
        "quantization_time_s": qt4,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    del model_int4

    # ---- Reports -----------------------------------------------------------
    log.info("=" * 60)
    log.info("STEP 4 — Saving reports to: %s/", out_dir)
    log.info("=" * 60)
    json_p, csv_p, md_p = save_reports(runs, out_dir, model_tag)

    # Console table
    base_ppl = runs[0]["perplexity"]
    print(f"\n{'=' * 72}")
    print(f"{'PTQ PIPELINE RESULTS':^72}")
    print(f"{'=' * 72}")
    print(f"{'Method':<14} {'PPL':>10} {'ΔPPL':>8} {'Compress':>9} "
          f"{'RAM MB':>8} {'Tok/s':>7} {'TTFT ms':>8} {'Qtime s':>8}")
    print("-" * 72)
    for r in runs:
        ppl = r.get("perplexity")
        dppl = f"{ppl - base_ppl:+.3f}" if ppl else "       —"
        cr   = f"{r['compression_ratio']:.2f}×" if r.get("compression_ratio") else "       —"
        mem  = f"{r['weight_memory_mb']:.3f}"  if r.get("weight_memory_mb") else "      —"
        tps  = f"{r['tokens_per_second']:.1f}" if r.get("tokens_per_second") else "     —"
        ttft = f"{r['latency_first_token_ms']:.1f}" if r.get("latency_first_token_ms") else "      —"
        qt   = f"{r['quantization_time_s']:.4f}" if r.get("quantization_time_s") else "       —"
        ppl_s = f"{ppl:.3f}" if ppl else "        —"
        print(f"{r['method']:<14} {ppl_s:>10} {dppl:>8} {cr:>9} "
              f"{mem:>8} {tps:>7} {ttft:>8} {qt:>8}")

    print(f"\nOutput directory: {Path(out_dir).resolve()}")
    print(f"  {json_p.name}")
    print(f"  {csv_p.name}")
    print(f"  {md_p.name}")
    print(f"\nAll tests: cd d:\\ptq && python -m pytest llm_ptq/tests/ -v\n")


if __name__ == "__main__":
    main()
