import torch
from torch import nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    """Per-region history encoder; causal mode uses left padding only.

    Input [B,R,T], output [B,R,T,D]. Kernel length is in samples, not
    seconds. Legacy symmetric mode is retained for old callers.
    """
    def __init__(self, d_model: int = 128, kernel_size: int = 5, *, causal: bool = False):
        super().__init__()
        if kernel_size < 1 or (not causal and kernel_size % 2 == 0):
            raise ValueError("kernel_size must be positive (and odd in symmetric mode)")
        self.kernel_size = kernel_size
        self.causal = causal
        self.conv = nn.Conv1d(1, d_model, kernel_size=kernel_size,
                              padding=0 if causal else kernel_size // 2)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        b, r, t = y.shape
        x = y.reshape(b * r, 1, t)
        if self.causal:
            x = F.pad(x, (self.kernel_size - 1, 0))
        x = self.norm(self.conv(x).transpose(1, 2))
        return x.reshape(b, r, t, -1)
