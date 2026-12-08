"""Cuewise v0 network: Smart Turn v3's architecture (Whisper-tiny encoder + attention pooling) with three heads.

Heads (all from the same pooled encoding of the last 8 s of the caller's audio):
- ``classifier``  -> end_of_turn logit (named as in Smart Turn so its trained head warm-starts this one)
- ``continue_head`` -> will_continue logit (the caller resumes within 1 s)
- ``floor_head``  -> 3 logits over FLOOR_CLASSES, used while the agent is speaking
- ``complete_head`` (optional, v3+) -> "the sentence is complete" logit, warm-started as a copy of Smart Turn's
  classifier and trained only on single-speaker utterance-ending data, so ``end_of_turn`` can mean "the other
  person takes the turn" without the two definitions pulling one head in opposite directions
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

FLOOR_CLASSES = ("backchannel", "barge_in", "other")
N_MELS, N_FRAMES = 80, 800  # 8 s of 10 ms log-mel frames, as produced by cuewise._whisper_features


def tiny_config() -> WhisperConfig:
    """Whisper-tiny encoder dimensions; 400 positions = 8 s after the encoder's stride-2 convolution."""
    return WhisperConfig(d_model=384, encoder_layers=4, encoder_attention_heads=6, encoder_ffn_dim=1536,
                         num_mel_bins=N_MELS, max_source_positions=400, decoder_layers=4,
                         decoder_attention_heads=6, decoder_ffn_dim=1536)


def head(hidden: int, out: int) -> nn.Sequential:
    """Smart Turn's classifier shape."""
    return nn.Sequential(nn.Linear(hidden, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
                         nn.Linear(256, 64), nn.GELU(), nn.Linear(64, out))


class CuewiseNet(nn.Module):
    def __init__(self, config: WhisperConfig | None = None, complete_head: bool = False):
        super().__init__()
        config = config or tiny_config()
        self.encoder = WhisperEncoder(config)
        hidden = config.d_model
        self.pool_attention = nn.Sequential(nn.Linear(hidden, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = head(hidden, 1)
        self.continue_head = head(hidden, 1)
        self.floor_head = head(hidden, len(FLOOR_CLASSES))
        self.complete_head = head(hidden, 1) if complete_head else None

    def pooled(self, input_features: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_features=input_features).last_hidden_state
        weights = torch.softmax(self.pool_attention(hidden), dim=1)
        return (hidden * weights).sum(dim=1)

    def forward(self, input_features: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = self.pooled(input_features)
        out = {"end_of_turn": self.classifier(pooled).squeeze(-1),
               "will_continue": self.continue_head(pooled).squeeze(-1),
               "floor": self.floor_head(pooled)}
        if self.complete_head is not None:
            out["complete"] = self.complete_head(pooled).squeeze(-1)
        return out


def load_checkpoint(path) -> CuewiseNet:
    """A CuewiseNet built to match a saved state dict (with or without the complete head)."""
    state = torch.load(path, map_location="cpu")
    model = CuewiseNet(complete_head=any(k.startswith("complete_head.") for k in state))
    model.load_state_dict(state)
    return model
