"""Whisper encoder + linear CTC head.

Loads the `openai/whisper-base` encoder (d_model read from config, = 512, NOT
768) and appends `nn.Linear(d_model, num_classes)`. The encoder is freezable for
a warmup window and supports gradient checkpointing.

Forward: log-mel [B, 80, 3000] -> encoder [B, 1500, 512] -> logits [B, 1500, V].
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import WhisperModel


class WhisperCTC(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        num_classes: int = 41,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        # Load full model, keep only the encoder (base is small; decoder is GC'd).
        self.encoder = WhisperModel.from_pretrained(model_name).encoder
        self.d_model = self.encoder.config.d_model
        self.head = nn.Linear(self.d_model, num_classes)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

    def freeze_encoder(self, freeze: bool = True) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = not freeze

    @property
    def encoder_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """input_features: [B, 80, 3000] -> logits [B, T(=1500), num_classes]."""
        hidden = self.encoder(input_features=input_features).last_hidden_state
        return self.head(hidden)
