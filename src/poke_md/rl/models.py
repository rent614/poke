"""PyTorch neural architectures for Regulation M-D Singles Team Preview & Battle Policy/Value."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from poke_md.rl.encoder import (
    BATTLE_OBS_DIM,
    NUM_BATTLE_ACTIONS,
    NUM_PREVIEW_ACTIONS,
    PREVIEW_OBS_DIM,
)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:  # pragma: no cover - local env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for neural models. Install with `pip install -e '.[rl]'` "
            "(pre-installed on Google Colab Pro)."
        )


def resolve_device(device: str = "auto") -> str:
    """Resolve `'auto'` to `'cuda'`, `'mps'`, or `'cpu'`."""
    _require_torch()
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if HAS_TORCH:

    class _ResidualBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.Dropout(dropout),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)


    class TeamPreviewNet(nn.Module):
        """Scores all 60 canonical 6->3 Team Preview orders (lead + 2 bench) and predicts win probability."""

        def __init__(
            self,
            obs_dim: int = PREVIEW_OBS_DIM,
            hidden_dim: int = 256,
            num_blocks: int = 3,
            num_actions: int = NUM_PREVIEW_ACTIONS,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.config = {
                "obs_dim": obs_dim,
                "hidden_dim": hidden_dim,
                "num_blocks": num_blocks,
                "num_actions": num_actions,
                "dropout": dropout,
            }
            self.input_proj = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.blocks = nn.ModuleList([_ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
            self.norm = nn.LayerNorm(hidden_dim)
            self.policy_head = nn.Linear(hidden_dim, num_actions)
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.input_proj(x)
            for block in self.blocks:
                h = block(h)
            h = self.norm(h)
            logits = self.policy_head(h)
            value = torch.sigmoid(self.value_head(h)).squeeze(-1)
            return logits, value

        def save(self, path: str | Path) -> None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": self.config, "state_dict": self.state_dict()}, p)

        @classmethod
        def load(cls, path: str | Path, map_location: str = "cpu") -> "TeamPreviewNet":
            ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
            model = cls(**ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            return model


    class BattlePolicyValueNet(nn.Module):
        """Actor-Critic network outputting 14-action masked policy logits and win probability value."""

        def __init__(
            self,
            obs_dim: int = BATTLE_OBS_DIM,
            hidden_dim: int = 256,
            num_blocks: int = 4,
            num_actions: int = NUM_BATTLE_ACTIONS,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.config = {
                "obs_dim": obs_dim,
                "hidden_dim": hidden_dim,
                "num_blocks": num_blocks,
                "num_actions": num_actions,
                "dropout": dropout,
            }
            self.input_proj = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.blocks = nn.ModuleList([_ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
            self.norm = nn.LayerNorm(hidden_dim)
            self.policy_head = nn.Linear(hidden_dim, num_actions)
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(
            self,
            x: torch.Tensor,
            legal_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.input_proj(x)
            for block in self.blocks:
                h = block(h)
            h = self.norm(h)
            logits = self.policy_head(h)
            if legal_mask is not None:
                logits = logits.masked_fill(~legal_mask.bool(), -1e9)
            value = torch.sigmoid(self.value_head(h)).squeeze(-1)
            return logits, value

        def save(self, path: str | Path) -> None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": self.config, "state_dict": self.state_dict()}, p)

        @classmethod
        def load(cls, path: str | Path, map_location: str = "cpu") -> "BattlePolicyValueNet":
            ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
            model = cls(**ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            return model

else:  # pragma: no cover

    class TeamPreviewNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

        @classmethod
        def load(cls, *args: Any, **kwargs: Any) -> "TeamPreviewNet":
            _require_torch()
            raise RuntimeError("unreachable")


    class BattlePolicyValueNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

        @classmethod
        def load(cls, *args: Any, **kwargs: Any) -> "BattlePolicyValueNet":
            _require_torch()
            raise RuntimeError("unreachable")
