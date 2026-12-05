"""
Perplexity evaluation on WikiText-2.

Perplexity = exp(average negative log-likelihood) over held-out test tokens.
Lower is better; close to FP16 baseline = good quantization.

IMPORTANT: Uses the wikitext-2-raw-v1 TEST split only — never the train split
used for calibration.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
from torch.nn import CrossEntropyLoss
from transformers import PreTrainedModel, PreTrainedTokenizer
from tqdm import tqdm

logger = logging.getLogger(__name__)

_WIKITEXT_DATASET = "Salesforce/wikitext"
_WIKITEXT_CONFIG = "wikitext-2-raw-v1"
_WIKITEXT_SPLIT = "test"  # NEVER use 'train' here


@torch.no_grad()
def compute_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    stride: int = 512,
    max_tokens: Optional[int] = None,
    dataset_name: str = _WIKITEXT_DATASET,
    dataset_config: str = _WIKITEXT_CONFIG,
    device: Optional[torch.device] = None,
) -> float:
    """
    Compute perplexity on WikiText-2 test split using a sliding window.

    Args:
        model: Model to evaluate (FP16 or quantized).
        tokenizer: Corresponding tokenizer.
        stride: Window stride in tokens (default 512 avoids context bias).
        max_tokens: Cap evaluation at this many tokens (None = all).
        dataset_name: HuggingFace dataset name.
        dataset_config: Dataset configuration string.
        device: Target device; inferred from model if None.

    Returns:
        Perplexity (float). Lower is better.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # Load and tokenize test corpus
    from datasets import load_dataset  # lazy import
    test_dataset = load_dataset(dataset_name, dataset_config, split=_WIKITEXT_SPLIT)
    test_text = "\n\n".join(row["text"] for row in test_dataset)

    encodings = tokenizer(test_text, return_tensors="pt")
    input_ids: torch.Tensor = encodings["input_ids"][0]

    if max_tokens is not None:
        input_ids = input_ids[:max_tokens]

    seq_len = input_ids.size(0)
    max_len = model.config.max_position_embeddings

    loss_fn = CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_tokens = 0

    prev_end = 0
    for begin in tqdm(range(0, seq_len, stride), desc="Perplexity"):
        end = min(begin + max_len, seq_len)
        target_begin = max(begin, prev_end)

        chunk = input_ids[begin:end].unsqueeze(0).to(device)
        outputs = model(chunk)
        logits = outputs.logits  # [1, chunk_len, vocab]

        # Only count tokens in the new window (beyond prev_end)
        shift = target_begin - begin
        logits_slice = logits[0, shift:-1, :]     # [n, vocab]
        labels_slice = chunk[0, shift + 1:]       # [n]

        loss = loss_fn(logits_slice, labels_slice)
        n_tokens = labels_slice.size(0)

        total_loss += loss.item()
        total_tokens += n_tokens
        prev_end = end

        if end == seq_len:
            break

    avg_nll = total_loss / total_tokens
    ppl = math.exp(avg_nll)
    logger.info("Perplexity (WikiText-2 test): %.4f", ppl)
    return ppl
