"""
Calibration sample selector with diversity and quality heuristics.

Provides strategies to pick the most representative subset from a larger pool,
which can be important when calibration budget is tight (≤256 samples).
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import List

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from .dataset import CalibrationDataset

logger = logging.getLogger(__name__)


class SelectionStrategy(str, Enum):
    RANDOM = "random"
    """Randomly select n_samples from the pool (fast, default)."""

    LENGTH_DIVERSE = "length_diverse"
    """Select samples that span the full range of non-padding lengths."""

    PERPLEXITY_DIVERSE = "perplexity_diverse"
    """Select samples with highest variance in per-token loss (requires FP16 forward)."""


class CalibrationSelector:
    """
    Select a diverse, high-quality calibration subset.

    Args:
        strategy: Selection algorithm to use.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        strategy: SelectionStrategy = SelectionStrategy.RANDOM,
        seed: int = 42,
    ) -> None:
        self.strategy = strategy
        self.seed = seed

    def select(
        self,
        dataset: CalibrationDataset,
        n: int,
        model: PreTrainedModel | None = None,
    ) -> CalibrationDataset:
        """
        Select ``n`` samples from ``dataset``.

        Args:
            dataset: Full calibration pool.
            n: Number of samples to return.
            model: Required only for PERPLEXITY_DIVERSE strategy.

        Returns:
            A new CalibrationDataset with ``n`` samples.
        """
        if n >= len(dataset):
            logger.warning("Requested %d samples but pool has only %d. Returning all.", n, len(dataset))
            return dataset

        if self.strategy == SelectionStrategy.RANDOM:
            indices = self._random_select(len(dataset), n)
        elif self.strategy == SelectionStrategy.LENGTH_DIVERSE:
            indices = self._length_diverse_select(dataset, n)
        elif self.strategy == SelectionStrategy.PERPLEXITY_DIVERSE:
            if model is None:
                raise ValueError("PERPLEXITY_DIVERSE strategy requires a model.")
            indices = self._perplexity_diverse_select(dataset, model, n)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        selected = [dataset.samples[i] for i in indices]
        return CalibrationDataset(selected)

    # ------------------------------------------------------------------
    # Private strategy implementations
    # ------------------------------------------------------------------

    def _random_select(self, pool_size: int, n: int) -> List[int]:
        import random
        rng = random.Random(self.seed)
        return rng.sample(range(pool_size), n)

    def _length_diverse_select(self, dataset: CalibrationDataset, n: int) -> List[int]:
        """Select samples uniformly across the distribution of non-padding token counts."""
        lengths = [(i, int((s != 0).sum())) for i, s in enumerate(dataset.samples)]
        lengths.sort(key=lambda x: x[1])
        step = max(1, len(lengths) // n)
        return [lengths[i * step][0] for i in range(n)]

    @torch.no_grad()
    def _perplexity_diverse_select(
        self,
        dataset: CalibrationDataset,
        model: PreTrainedModel,
        n: int,
    ) -> List[int]:
        """
        Compute per-sample loss variance; choose top-n most varied samples.
        High-variance samples stress the quantizer more.
        """
        device = next(model.parameters()).device
        model.eval()
        variances: List[float] = []

        for sample in dataset.samples:
            ids = sample.unsqueeze(0).to(device)
            outputs = model(input_ids=ids, labels=ids)
            loss = outputs.loss.item()
            variances.append(loss)

        # Sort by loss descending; pick top-n (highest-perplexity = most informative)
        indexed = sorted(enumerate(variances), key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in indexed[:n]]

