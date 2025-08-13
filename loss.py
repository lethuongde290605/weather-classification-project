from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossEntropyFromOneHot(nn.Module):
    """Cross-Entropy that accepts one-hot or index targets.

    - If `targets_idx` is provided, use it directly.
    - Else expect `targets_onehot` and convert to indices with argmax.
    - Supports label smoothing (PyTorch's cross_entropy built-in arg from 1.10+).
    """
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, 
                targets_onehot: Optional[torch.Tensor] = None,
                targets_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        if targets_idx is None:
            if targets_onehot is None:
                raise ValueError("Either targets_idx or targets_onehot must be provided.")
            targets_idx = targets_onehot.argmax(dim=1)
        return F.cross_entropy(logits, targets_idx, label_smoothing=self.label_smoothing)
