"""
Calibration Dataset Loader.

Supports loading and tokenizing calibration data from multiple sources:
- c4 (Colossal Clean Crawled Corpus)
- wikitext-2
- pile
- custom domain text files

IMPORTANT: Calibration data must be strictly separated from evaluation/test data.
"""

from __future__ import annotations

import random
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

SUPPORTED_SOURCES = ["c4", "wikitext2", "pile", "custom"]


@dataclass
class CalibConfig:
    """Configuration for calibration data selection."""

    source: str = "c4"
    """Source dataset. One of: c4, wikitext2, pile, custom."""

    n_samples: int = 128
    """Number of calibration samples (128–512 recommended)."""

    seq_len: int = 2048
    """Sequence length for each calibration sample."""

    seed: int = 42
    """Random seed for reproducibility."""

    custom_path: Optional[str] = None
    """Path to custom text file (one document per line). Used when source='custom'."""

    split: str = "train"
    """Dataset split to draw calibration samples from (always 'train', never 'test')."""

    domain_keywords: List[str] = field(default_factory=list)
    """Optional keywords to filter domain-specific samples from the dataset."""


class CalibrationDataset(Dataset):
    """
    A PyTorch Dataset of tokenized calibration samples.

    Each item is a dict with:
        input_ids: LongTensor [seq_len]
        attention_mask: LongTensor [seq_len]
    """

    def __init__(
        self,
        samples: List[torch.Tensor],
    ) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.samples[idx],
            "attention_mask": torch.ones_like(self.samples[idx]),
        }


def load_calibration_data(
    tokenizer: PreTrainedTokenizer,
    config: CalibConfig,
) -> CalibrationDataset:
    """
    Load and tokenize calibration data according to the given config.

    Args:
        tokenizer: HuggingFace tokenizer for the target model.
        config: CalibConfig specifying source, size, and sequence length.

    Returns:
        CalibrationDataset with ``config.n_samples`` tokenized sequences.

    Raises:
        ValueError: If source is unsupported or custom_path is missing.
    """
    logger.info(
        "Loading calibration data: source=%s, n_samples=%d, seq_len=%d",
        config.source,
        config.n_samples,
        config.seq_len,
    )

    random.seed(config.seed)
    raw_texts: List[str] = _fetch_raw_texts(config)
    samples = _tokenize_and_chunk(tokenizer, raw_texts, config)

    logger.info("Calibration dataset ready: %d samples", len(samples))
    return CalibrationDataset(samples)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_raw_texts(config: CalibConfig) -> List[str]:
    """Download/read raw texts from the chosen source."""
    source = config.source.lower()

    if source == "c4":
        return _load_c4(config)
    elif source == "wikitext2":
        return _load_wikitext2(config)
    elif source == "pile":
        return _load_pile(config)
    elif source == "custom":
        return _load_custom(config)
    else:
        raise ValueError(
            f"Unsupported calibration source '{config.source}'. "
            f"Choose from: {SUPPORTED_SOURCES}"
        )


def _load_c4(config: CalibConfig) -> List[str]:
    """Load texts from allenai/c4 (English)."""
    from datasets import load_dataset  # lazy import
    # Streaming avoids downloading the full dataset
    dataset = load_dataset(
        "allenai/c4",
        "en",
        split=config.split,
        streaming=True,
        trust_remote_code=True,
    )
    texts: List[str] = []
    for row in dataset:
        text = row["text"]
        if _matches_domain(text, config.domain_keywords):
            texts.append(text)
        if len(texts) >= config.n_samples * 10:  # over-sample then chunk
            break
    random.shuffle(texts)
    return texts


def _load_wikitext2(config: CalibConfig) -> List[str]:
    """Load from wikitext-2-raw-v1 train split."""
    from datasets import load_dataset  # lazy import
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=config.split)
    texts = [row["text"] for row in dataset if len(row["text"].strip()) > 50]
    random.shuffle(texts)
    return texts


def _load_pile(config: CalibConfig) -> List[str]:
    """Load from EleutherAI/pile (subset)."""
    from datasets import load_dataset  # lazy import
    dataset = load_dataset(
        "EleutherAI/pile",
        split=config.split,
        streaming=True,
        trust_remote_code=True,
    )
    texts: List[str] = []
    for row in dataset:
        text = row["text"]
        if _matches_domain(text, config.domain_keywords):
            texts.append(text)
        if len(texts) >= config.n_samples * 10:
            break
    random.shuffle(texts)
    return texts


def _load_custom(config: CalibConfig) -> List[str]:
    """Load from a local text file (one document per line)."""
    if not config.custom_path:
        raise ValueError("custom_path must be set when source='custom'.")
    path = Path(config.custom_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom calibration file not found: {path}")
    texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.shuffle(texts)
    return texts


def _matches_domain(text: str, keywords: List[str]) -> bool:
    """Return True if text contains any domain keyword (or no keywords specified)."""
    if not keywords:
        return True
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def _tokenize_and_chunk(
    tokenizer: PreTrainedTokenizer,
    texts: List[str],
    config: CalibConfig,
) -> List[torch.Tensor]:
    """
    Concatenate texts, tokenize, and slice into fixed-length chunks.

    Returns up to ``config.n_samples`` chunks of length ``config.seq_len``.
    """
    # Concatenate with EOS separator
    eos = tokenizer.eos_token or ""
    combined = eos.join(texts)

    encodings = tokenizer(
        combined,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=False,
    )
    token_ids: torch.Tensor = encodings["input_ids"][0]  # shape: [total_tokens]

    chunks: List[torch.Tensor] = []
    stride = config.seq_len
    for start in range(0, len(token_ids) - config.seq_len + 1, stride):
        chunk = token_ids[start : start + config.seq_len]
        chunks.append(chunk)
        if len(chunks) >= config.n_samples:
            break

    if len(chunks) < config.n_samples:
        logger.warning(
            "Only %d calibration chunks available (requested %d). "
            "Consider using a larger dataset or shorter seq_len.",
            len(chunks),
            config.n_samples,
        )

    return chunks
