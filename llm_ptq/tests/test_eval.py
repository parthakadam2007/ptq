"""
Tests for evaluation utilities (perplexity, memory, speed, reporter).
"""

import math
import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
from pathlib import Path

from llm_ptq.eval.memory import (
    _param_memory_mb,
    compute_compression_ratio,
    measure_model_file_size,
)
from llm_ptq.eval.reporter import EvalReporter, RunResult


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

class TestMemoryHelpers:
    def _simple_model(self):
        return nn.Linear(64, 64)

    def test_param_memory_positive(self):
        model = self._simple_model()
        mb = _param_memory_mb(model)
        assert mb > 0

    def test_param_memory_fp16_half_of_fp32(self):
        model_fp32 = nn.Linear(64, 64).float()
        model_fp16 = nn.Linear(64, 64).half()
        mb32 = _param_memory_mb(model_fp32)
        mb16 = _param_memory_mb(model_fp16)
        assert abs(mb32 - 2 * mb16) < 1e-6

    def test_compression_ratio(self):
        ratio = compute_compression_ratio(100.0, 25.0)
        assert ratio == pytest.approx(4.0)

    def test_compression_ratio_zero_quant(self):
        ratio = compute_compression_ratio(100.0, 0.0)
        assert ratio == float("inf")

    def test_measure_model_file_size(self, tmp_path):
        # Create fake weight files
        (tmp_path / "model.safetensors").write_bytes(b"x" * 1024 * 100)  # 100 KB
        (tmp_path / "config.json").write_text("{}")
        result = measure_model_file_size(str(tmp_path))
        assert result["weight_files_mb"] == pytest.approx(100 / 1024, rel=0.01)
        assert result["total_size_mb"] >= result["weight_files_mb"]


# ---------------------------------------------------------------------------
# EvalReporter
# ---------------------------------------------------------------------------

def _make_run(method: str, ppl: float, acc: float) -> RunResult:
    return RunResult(
        method=method,
        bits=4 if method != "fp16" else 16,
        group_size=128,
        sym=True,
        act_order=False,
        calib_source="c4",
        n_calib_samples=128,
        model_id="test-model",
        perplexity=ppl,
        task_accuracies={"hellaswag": acc, "arc_easy": acc + 0.05},
        weight_memory_mb=3000.0,
        peak_inference_mb=3500.0,
        model_size_mb=5000.0 if method == "fp16" else 1500.0,
        compression_ratio=1.0 if method == "fp16" else 3.5,
        tokens_per_second=50.0 if method == "fp16" else 90.0,
    )


class TestEvalReporter:
    def test_add_run_and_delta_computation(self):
        reporter = EvalReporter(output_dir="/tmp/test_reporter")
        baseline = _make_run("fp16", ppl=10.0, acc=0.60)
        quant = _make_run("gptq", ppl=10.8, acc=0.58)

        reporter.add_run(baseline, is_baseline=True)
        reporter.add_run(quant)

        assert quant.perplexity_delta == pytest.approx(0.8, abs=1e-4)
        assert quant.task_accuracy_deltas["hellaswag"] == pytest.approx(-0.02, abs=1e-4)

    def test_save_json(self, tmp_path):
        reporter = EvalReporter(output_dir=str(tmp_path))
        reporter.add_run(_make_run("fp16", 10.0, 0.6), is_baseline=True)
        reporter.add_run(_make_run("gptq", 10.5, 0.58))
        out = reporter.save_json("test_results")
        assert out.exists()
        import json
        data = json.loads(out.read_text())
        assert len(data) == 2

    def test_save_csv(self, tmp_path):
        reporter = EvalReporter(output_dir=str(tmp_path))
        reporter.add_run(_make_run("fp16", 10.0, 0.6), is_baseline=True)
        reporter.add_run(_make_run("gptq", 10.5, 0.58))
        out = reporter.save_csv("test_results")
        assert out.exists()
        lines = out.read_text().splitlines()
        assert len(lines) == 3  # header + 2 runs

    def test_save_markdown(self, tmp_path):
        reporter = EvalReporter(output_dir=str(tmp_path))
        reporter.add_run(_make_run("fp16", 10.0, 0.6), is_baseline=True)
        reporter.add_run(_make_run("gptq", 10.5, 0.58))
        out = reporter.save_markdown("test_report")
        assert out.exists()
        content = out.read_text()
        assert "PTQ Accuracy-Drop Report" in content
        assert "gptq" in content

    def test_no_baseline_no_delta(self):
        reporter = EvalReporter(output_dir="/tmp/test_reporter2")
        run = _make_run("gptq", 11.0, 0.57)
        reporter.add_run(run)
        assert run.perplexity_delta is None

