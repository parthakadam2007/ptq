# LLM Post-Training Quantization (PTQ) Pipeline

> **8-week research project** — INT8 / INT4 compression of LLMs with calibration-data selection and accuracy-drop evaluation.

## Quick Start

```bash
# 1. Install core deps
pip install -e ".[dev]"          # all dev tools
pip install -e ".[bnb]"         # +bitsandbytes
pip install -e ".[gptq]"        # +GPTQ
pip install -e ".[awq]"         # +AWQ

# 2. Run FP16 baseline
python -m llm_ptq.pipeline --config llm_ptq/configs/fp16_baseline.yaml

# 3. Quantize with GPTQ
python -m llm_ptq.pipeline --config llm_ptq/configs/gptq_int4.yaml

# 4. Sweep calibration data
python -m llm_ptq.sweep --config llm_ptq/configs/sweep_calibration.yaml

# 5. Plot results
python llm_ptq/scripts/plot_results.py --results results/results.csv --output reports/
```

## Repository Structure

```
d:\ptq\
├── llm_ptq/
│   ├── calib/
│   │   ├── dataset.py          # Calibration data loader (C4, WikiText-2, Pile, custom)
│   │   └── selector.py         # Sample selection strategies (random, diverse, PPL)
│   ├── quantize/
│   │   ├── base.py             # Abstract BaseQuantizer + QuantConfig
│   │   ├── rtn.py              # Round-to-nearest (INT8/INT4, group/per-channel)
│   │   ├── bnb.py              # bitsandbytes INT8 (LLM.int8) + NF4 (QLoRA)
│   │   ├── gptq.py             # GPTQ via optimum/auto-gptq
│   │   └── awq.py              # AWQ via autoawq
│   ├── eval/
│   │   ├── perplexity.py       # WikiText-2 test PPL (sliding window)
│   │   ├── tasks.py            # lm-eval zero-shot tasks (HellaSwag, ARC, MMLU)
│   │   ├── memory.py           # GPU VRAM + disk size + compression ratio
│   │   ├── speed.py            # Tokens/sec + TTFT benchmark
│   │   └── reporter.py         # JSON / CSV / Markdown report generation
│   ├── configs/
│   │   ├── fp16_baseline.yaml
│   │   ├── rtn_int4.yaml
│   │   ├── bnb_int8.yaml
│   │   ├── bnb_nf4.yaml
│   │   ├── gptq_int4.yaml
│   │   ├── awq_int4.yaml
│   │   ├── sweep_calibration.yaml   # Calib source/size sweep
│   │   └── sweep_groupsize.yaml     # Group size / act_order sweep
│   ├── scripts/
│   │   ├── run_baseline.py     # Quick standalone baseline evaluator
│   │   └── plot_results.py     # 5-panel results figure generator
│   ├── tests/
│   │   ├── test_calib.py
│   │   ├── test_quantize.py     
│   │   └── test_eval.py
│   ├── pipeline.py             # Full pipeline orchestrator
│   └── sweep.py                # Grid sweep runner
├── results/                    # Auto-created: JSONs, CSVs per run
├── reports/                    # Auto-created: Markdown reports + PNGs
├── docs/                       # Technical write-up placeholder
├── pyproject.toml
└── requirements.txt
```

## Architecture

```
FP16 Model
    │
    ▼
Calibration Data ──► CalibrationDataset (C4 / WikiText-2 / Pile / custom)
    │                  • n_samples: 128–512
    │                  • seq_len: 512–2048
    │                  • Selection: random / length-diverse / PPL-diverse
    ▼
Quantizer
    ├── RTN        INT8 / INT4, sym/asym, per-channel / grouped
    ├── bitsandbytes  INT8 (LLM.int8) / NF4 (QLoRA double-quant)
    ├── GPTQ       Hessian-based, act_order, damp_percent
    └── AWQ        Activation-aware channel scaling
    │
    ▼
Quantized Checkpoint
    │
    ▼
Evaluation
    ├── Perplexity (WikiText-2 test, sliding window)
    ├── Zero-shot tasks (HellaSwag, ARC-E, ARC-C, MMLU subset)
    ├── GPU memory (weights + peak inference)
    ├── Disk size (including scales & zero-points)
    ├── Compression ratio (fp16_size / quant_size)
    └── Throughput (tokens/sec + TTFT)
    │
    ▼
Reports (JSON / CSV / Markdown / Plots)
```

## Methods Compared

| Method | Bits | Calib needed | Notes |
|---|---|---|---|
| FP16 baseline | 16 | ✗ | Reference |
| RTN | 4 / 8 | ✗ | Naïve, fast |
| bitsandbytes INT8 | 8 | ✗ | Outlier-aware |
| bitsandbytes NF4 | 4 | ✗ | Double quantization |
| GPTQ | 4 / 8 | ✓ | Hessian-based |
| AWQ | 4 | ✓ | Activation-aware |

## Evaluation Metrics

| Metric | Direction | Notes |
|---|---|---|
| Compression ratio | Higher = better | Must include scales + zp |
| Perplexity (PPL) | Lower = better | WikiText-2 **test** only |
| Task accuracy | Higher = better | Fixed 0-shot, fixed batch |
| GPU VRAM (MB) | Lower = better | Peak during inference |
| Tokens/sec | Higher = better | Decode throughput |
| Quantization time | Lower = better | Wall-clock seconds |

## Critical Engineering Rules

1. **Calibration ≠ test data** — never use test splits for calibration.
2. **Compression ratio includes scales and zero-points** — measure real on-disk size.
3. **Quantization ≠ speedup** — always measure tokens/sec independently.
4. **Fixed evaluation settings** — same prompts, few-shot count, batch size across all methods.
5. **Fix seeds** — reproducible calibration sampling.

## Week-by-Week Plan

| Week | Deliverable |
|---|---|
| 1–2 | Pick model, FP16 baseline (PPL + tasks + memory + speed) |
| 3–4 | RTN + bitsandbytes INT8/NF4 baselines |
| 5–6 | GPTQ pipeline + AWQ pipeline |
| 7 | Calibration-data experiments (sweep_calibration.yaml) |
| 8 | Group size / act_order sweep, one-command pipeline, report + demo |

## Running Tests

```bash
pytest llm_ptq/tests/ -v
# Skip GPU-requiring tests on CPU machines:
pytest llm_ptq/tests/ -v -m "not gpu and not slow"
```

## Hardware Requirements

| Model Size | Min VRAM | Notes |
|---|---|---|
| 1B–3B | 8 GB | All methods feasible |
| 7B | 16–24 GB | FP16 needs ~14 GB |
| 13B+ | 40 GB+ | Use multi-GPU device_map |

