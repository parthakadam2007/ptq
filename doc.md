1. The Basics: What This Project Is Trying to Achieve
The Problem

Large Language Models (LLMs) store billions of weights as 16-bit floating-point numbers (FP16, 2 bytes per parameter). A 7B model needs ~14 GB of GPU VRAM just to hold its weights, before any activations or KV-cache.

What Post-Training Quantization (PTQ) Does

Instead of retraining the model, PTQ compresses an already-trained model by mapping its FP16 weights down to 8-bit (INT8) or 4-bit (INT4 / NF4) integers after training:

Goal: Shrink model size and GPU memory (2× to ~4× smaller) while keeping accuracy as close to the original FP16 model as possible.
The Tradeoff: Lower bit-width saves more memory, but rounding weights introduces quantization error (measured as higher perplexity or lower benchmark accuracy).
Why Calibration & Grouping Matter:
Group size (32, 64, 128, or -1 for per-channel): Splits each weight row into smaller chunks with their own scale factor. Smaller groups preserve accuracy better, at the cost of extra scale metadata.
Calibration data: Naive rounding (RTN) ignores how inputs actually activate weights. Methods like GPTQ and AWQ pass a small calibration set (e.g., 128–512 text samples) through the model so they can protect the most important weights.
What This Pipeline Achieves

This repository builds a repeatable, config-driven benchmarking pipeline to answer:

Which quantization method, bit-width, group size, and calibration dataset gives the best compression for the smallest accuracy loss?

It automates the full lifecycle: FP16 Baseline → Calibration Data → Quantizer (RTN / bitsandbytes / GPTQ / AWQ) → Evaluation (Perplexity, Zero-Shot Tasks, Memory, Compression, Speed) → Report & Plots

2. How It Is Done in Code

The codebase is organized into 4 core stages under llm_ptq/, orchestrated by pipeline.py.

Stage 1: Configuration & Orchestration (pipeline.py & sweep.py)
run_pipeline(config_path) reads a YAML file from llm_ptq/configs/ (such as fp16_baseline.yaml), loads the Hugging Face model and tokenizer, optionally evaluates the FP16 baseline first, runs quantization, evaluates the quantized model, and writes reports.
run_sweep(sweep_config_path) in sweep.py takes a base YAML config plus a grid of dot-separated keys (e.g., quantization.bits, quantization.group_size, calibration.n_samples), expands itertools.product over all combinations, runs run_pipeline() on each temporary config, and merges all runs into sweep_results.json, sweep_results.csv, and sweep_accuracy_drop_report.md.
Stage 2: Calibration Data & Selection (llm_ptq/calib/)
dataset.py: Defines CalibConfig and CalibrationDataset (a PyTorch Dataset returning fixed-length token chunks). load_calibration_data() loads text from c4, wikitext-2, pile, or a custom file (keeping calibration data strictly separate from test splits) and tokenizes/chunks it into seq_len sequences.
selector.py: Defines CalibrationSelector with three SelectionStrategy options to pick n samples from a larger pool:
random: Uniform random sampling.
length_diverse: Picks samples evenly across token-length percentiles.
perplexity_diverse: Runs forward passes to pick samples with high loss variance that stress the quantizer.
Stage 3: Quantization Backends (llm_ptq/quantize/)

All quantizers share a single interface defined in base.py:

QuantConfig: Unified dataclass holding method, bits, group_size, sym, act_order, damp_percent, output_dir, and device.
BaseQuantizer: Abstract base class with quantize(model, tokenizer, calib_data) and save(model, tokenizer).

Each backend implements BaseQuantizer:

RTN (rtn.py): RTNQuantizer iterates over nn.Linear layers and calls _quantize_tensor(), which splits each weight matrix into groups of size group_size (or full row if -1), computes symmetric or asymmetric min-max scales, rounds to the integer grid (qmin..qmax), and dequantizes back to float. Needs no calibration data.
bitsandbytes (bnb.py): BitsAndBytesQuantizer reloads the model with BitsAndBytesConfig for INT8 (LLM.int8()) or NF4 (QLoRA 4-bit NormalFloat).
GPTQ (gptq.py) & AWQ (awq.py): Wrap optimum.gptq and autoawq, passing calib_data so Hessian / activation statistics guide 4-bit weight rounding.

(Note: For CPU-only / offline environments without optimum or autoawq, run_demo.py and run_demo_offline.py run a self-contained RTN pipeline in float32 and also handle GPT-2's Conv1D layers.)

Stage 4: Evaluation, Reporting & Plotting (llm_ptq/eval/ & llm_ptq/scripts/)
Perplexity (perplexity.py): compute_perplexity() runs sliding-window cross-entropy over the wikitext-2 test split so each token is scored with proper context without double-counting overlaps.
Zero-Shot Tasks (tasks.py): run_zero_shot_tasks() invokes python -m lm_eval via subprocess on tasks like hellaswag, arc_easy, and arc_challenge and parses the JSON scores.
Memory & Compression (memory.py): measure_gpu_memory() tracks parameter bytes and peak CUDA inference VRAM; measure_model_file_size() inspects saved .bin / .safetensors files; compute_compression_ratio() divides FP16 size by quantized size (including scales/zero-points).
Speed (speed.py): measure_throughput() runs warm-up passes, measures time-to-first-token (prefill latency), and averages autoregressive model.generate() throughput (tokens_per_second).
Reporting (reporter.py): EvalReporter collects RunResult objects, computes perplexity_delta and task_accuracy_deltas against the is_baseline=True run, and exports results.json, results.csv, and accuracy_drop_report.md.
Plotting (plot_results.py): Reads results.csv with pandas and saves matplotlib charts (ppl_vs_compression.png, task_accuracy.png, calibration_study.png, speed_vs_compression.png, memory_usage.png).