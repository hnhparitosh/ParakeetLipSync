"""Whisper encoder + linear CTC head.

Loads the `openai/whisper-base` encoder (d_model read from config, = 512, NOT
768) and appends `nn.Linear(d_model, num_classes)`. The encoder is freezable for
a warmup window and supports gradient checkpointing.

Forward: log-mel [B, 80, 3000] -> encoder [B, 1500, 512] -> logits [B, T, V].

Output rate
-----------
Whisper's encoder emits **50 fps (20 ms/frame)**. With ``output_hop_ms=10`` a
small learned 2x upsampler runs on the encoder hidden states and the head then
emits **100 fps (10 ms/frame)**. This halves the quantisation floor for phone
boundaries and lets the same logits drive both the CTC loss and frame-level CE
from MFA boundaries. The default remains 20 ms.

Regularisation
--------------
`dropout` / `attention_dropout` are applied by constructing the encoder with a
modified `WhisperConfig`. Setting `model.config.dropout` *after*
`from_pretrained` is a no-op because Whisper captures the values as plain floats
in its layers at construction time. Existing checkpoints still load: dropout
has no parameters, so the state dict is unchanged.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import WhisperConfig, WhisperModel

#: Whisper's native encoder frame rate.
BASE_HOP_MS = 20
#: Encoder output length for a full 30 s window at the base rate.
BASE_ENCODER_FRAMES = 1500
VALID_HOPS_MS = (10, 20)


class WhisperCTC(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        num_classes: int = 41,
        gradient_checkpointing: bool = False,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        activation_dropout: float = 0.0,
        output_hop_ms: int = BASE_HOP_MS,
    ):
        super().__init__()
        if output_hop_ms not in VALID_HOPS_MS:
            raise ValueError(
                f"output_hop_ms must be one of {VALID_HOPS_MS}, got {output_hop_ms}"
            )
        self.output_hop_ms = int(output_hop_ms)
        self.samples_per_frame = 16000 * self.output_hop_ms // 1000
        self.frame_duration = self.output_hop_ms / 1000.0
        self.max_output_frames = BASE_ENCODER_FRAMES * (BASE_HOP_MS // self.output_hop_ms)

        # Build the encoder with the regularisation values already in the config:
        # Whisper copies them into plain floats / attention modules at __init__.
        config = WhisperConfig.from_pretrained(model_name)
        if dropout:
            config.dropout = dropout
        if attention_dropout:
            config.attention_dropout = attention_dropout
        if activation_dropout:
            config.activation_dropout = activation_dropout
        self.encoder = WhisperModel.from_pretrained(model_name, config=config).encoder
        self.d_model = self.encoder.config.d_model

        # 2x learned upsampling: 1500 frames (20 ms) -> 3000 frames (10 ms).
        self.upsample: nn.Module | None = None
        if self.output_hop_ms == 10:
            self.upsample = nn.Sequential(
                nn.ConvTranspose1d(
                    self.d_model,
                    self.d_model,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                nn.GELU(),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
            )

        self.head = nn.Linear(self.d_model, num_classes)
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

    def freeze_encoder(self, freeze: bool = True) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = not freeze

    @property
    def encoder_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())

    @property
    def upsample_factor(self) -> int:
        return BASE_HOP_MS // self.output_hop_ms

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """input_features: [B, 80, 3000] -> logits [B, T, num_classes].

        T = 1500 at 20 ms, 3000 at 10 ms.
        """
        hidden = self.encoder(input_features=input_features).last_hidden_state
        if self.upsample is not None:
            # Conv layers want [B, C, T].
            hidden = self.upsample(hidden.transpose(1, 2)).transpose(1, 2)
        return self.head(hidden)
