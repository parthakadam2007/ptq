"""
Tests for calibration data loading and selection.
"""

import pytest
import torch
from unittest.mock import MagicMock, patch

from llm_ptq.calib.dataset import CalibConfig, CalibrationDataset, _tokenize_and_chunk
from llm_ptq.calib.selector import CalibrationSelector, SelectionStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_tokenizer(vocab_size: int = 1000):
    """Create a minimal mock tokenizer."""
    tok = MagicMock()
    tok.eos_token = "</s>"
    tok.pad_token = None

    def encode_side_effect(text, return_tensors, truncation, add_special_tokens):
        # Return a fixed-length tensor
        n = min(len(text), 4000)
        return {"input_ids": torch.randint(0, vocab_size, (1, n))}

    tok.side_effect = None
    tok.__call__ = MagicMock(side_effect=encode_side_effect)
    return tok


def _make_dataset(n: int = 64, seq_len: int = 128) -> CalibrationDataset:
    samples = [torch.randint(0, 1000, (seq_len,)) for _ in range(n)]
    return CalibrationDataset(samples)


# ---------------------------------------------------------------------------
# CalibrationDataset
# ---------------------------------------------------------------------------

class TestCalibrationDataset:
    def test_len(self):
        ds = _make_dataset(32)
        assert len(ds) == 32

    def test_getitem_shape(self):
        ds = _make_dataset(10, seq_len=64)
        item = ds[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert item["input_ids"].shape == (64,)
        assert item["attention_mask"].shape == (64,)

    def test_attention_mask_all_ones(self):
        ds = _make_dataset(5, seq_len=16)
        for i in range(len(ds)):
            assert (ds[i]["attention_mask"] == 1).all()


# ---------------------------------------------------------------------------
# Tokenize and chunk
# ---------------------------------------------------------------------------

class TestTokenizeAndChunk:
    def test_chunk_count(self):
        """Should produce at most n_samples chunks."""
        tok = _make_mock_tokenizer()
        cfg = CalibConfig(n_samples=4, seq_len=100)
        texts = ["a" * 1000]  # long enough to produce many chunks
        chunks = _tokenize_and_chunk(tok, texts, cfg)
        assert len(chunks) <= cfg.n_samples

    def test_chunk_length(self):
        """Each chunk must be exactly seq_len tokens."""
        tok = _make_mock_tokenizer()
        cfg = CalibConfig(n_samples=4, seq_len=50)
        texts = ["x" * 5000]
        chunks = _tokenize_and_chunk(tok, texts, cfg)
        for c in chunks:
            assert c.shape == (cfg.seq_len,)


# ---------------------------------------------------------------------------
# CalibrationSelector
# ---------------------------------------------------------------------------

class TestCalibrationSelector:
    def test_random_select_count(self):
        ds = _make_dataset(100)
        sel = CalibrationSelector(strategy=SelectionStrategy.RANDOM, seed=0)
        result = sel.select(ds, n=20)
        assert len(result) == 20

    def test_random_reproducible(self):
        ds = _make_dataset(100)
        sel1 = CalibrationSelector(strategy=SelectionStrategy.RANDOM, seed=42)
        sel2 = CalibrationSelector(strategy=SelectionStrategy.RANDOM, seed=42)
        r1 = sel1.select(ds, n=10)
        r2 = sel2.select(ds, n=10)
        for a, b in zip(r1.samples, r2.samples):
            assert torch.equal(a, b)

    def test_length_diverse_count(self):
        ds = _make_dataset(100)
        sel = CalibrationSelector(strategy=SelectionStrategy.LENGTH_DIVERSE)
        result = sel.select(ds, n=20)
        assert len(result) == 20

    def test_select_returns_all_when_n_exceeds_pool(self):
        ds = _make_dataset(5)
        sel = CalibrationSelector()
        result = sel.select(ds, n=100)
        assert len(result) == 5

    def test_perplexity_diverse_requires_model(self):
        ds = _make_dataset(10)
        sel = CalibrationSelector(strategy=SelectionStrategy.PERPLEXITY_DIVERSE)
        with pytest.raises(ValueError, match="requires a model"):
            sel.select(ds, n=5)

