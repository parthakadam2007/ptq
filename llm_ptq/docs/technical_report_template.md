# Technical Report: PTQ Pipeline for LLMs

## 1. Introduction

Post-Training Quantization (PTQ) reduces model storage from FP16 (2 bytes/weight) to INT8 (1 byte) or INT4 (0.5 bytes), enabling deployment on consumer-grade hardware. This report documents methods, experiments, and accuracy-drop results for the target model.

## 2. Model

| Property | Value |
|---|---|
| Model ID | _(fill in)_ |
| Parameters | _(fill in)_ |
| FP16 VRAM | _(fill in)_ |
| FP16 PPL | _(fill in)_ |

## 3. Methods

### 3.1 RTN (Round-To-Nearest)
Simple uniform quantization with no calibration.  Establishes the worst-case accuracy floor.

### 3.2 bitsandbytes INT8
LLM.int8() keeps high-magnitude (outlier) features in FP16 and quantizes the rest to INT8.

### 3.3 bitsandbytes NF4
4-bit NormalFloat format with double quantization of scales.

### 3.4 GPTQ
Layer-by-layer quantization minimizing weight-reconstruction error using the Hessian. Supports `act_order` re-ordering.

### 3.5 AWQ
Finds salient weight channels using activation magnitudes from calibration data, then applies INT4 with per-group scaling.

## 4. Calibration Data Study

_(Fill in after running sweep_calibration.yaml)_

| Source | n_samples | seq_len | PPL |
|---|---|---|---|
| c4 | 128 | 2048 | — |
| c4 | 256 | 2048 | — |
| wikitext2 | 128 | 2048 | — |

**Key finding:** _(fill in)_

## 5. Results

### 5.1 Perplexity and Compression

_(Paste from results/accuracy_drop_report.md or insert table)_

### 5.2 Zero-Shot Tasks

_(Paste task accuracy table)_

### 5.3 Speed and Memory

_(Paste speed and memory table)_

## 6. Key Findings

1. _(Method X) achieved Y× compression with < Z PPL increase._
2. _(Calibration source / size effects)._
3. _(act_order impact on GPTQ)._
4. _(Throughput: bitsandbytes vs GPTQ vs AWQ)._

## 7. Conclusions and Recommendations

_(Fill in after all experiments complete)_

## 8. Reproduction

```bash
# Reproduce all results:
python -m llm_ptq.pipeline --config llm_ptq/configs/fp16_baseline.yaml
python -m llm_ptq.sweep    --config llm_ptq/configs/sweep_calibration.yaml
python -m llm_ptq.sweep    --config llm_ptq/configs/sweep_groupsize.yaml
python llm_ptq/scripts/plot_results.py --results results/sweep_results.csv --output reports/
```

