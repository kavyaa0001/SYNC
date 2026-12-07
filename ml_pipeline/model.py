"""PyTorch Bidirectional LSTM (BiLSTM) sequence classifier for 30-frame sign gestures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ml_pipeline.extractor import FEATURE_DIM
from ml_pipeline.vocabulary import STARTER_VOCABULARY

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sync_bilstm.pt"


class SignBiLSTM(nn.Module):
    """Bidirectional LSTM classifier for (batch, 30, 258) holistic landmark sequences."""

    def __init__(
        self,
        input_size: int = FEATURE_DIM,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = len(STARTER_VOCABULARY),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, apply_softmax: bool = False) -> torch.Tensor:
        """Forward pass on input tensor of shape (batch, seq_len, 258).

        Returns raw logits by default (for CrossEntropyLoss), or Softmax probabilities
        when apply_softmax=True.
        """
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_size * 2)
        # Combine bidirectional final hidden states (order/velocity) with mean pooling (posture)
        forward_last = lstm_out[:, -1, : self.hidden_size]
        backward_first = lstm_out[:, 0, self.hidden_size :]
        endpoints = torch.cat([forward_last, backward_first], dim=-1)
        pooled = 0.5 * endpoints + 0.5 * lstm_out.mean(dim=1)
        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)
        if apply_softmax:
            return self.softmax(logits)
        return logits

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return Softmax class probabilities of shape (batch, num_classes)."""
        self.eval()
        return self.forward(x, apply_softmax=True)


def init_orthogonal_weights(model: SignBiLSTM, seed: int = 42) -> SignBiLSTM:
    """Deterministically initialize BiLSTM and FC weights for out-of-the-box startup."""
    gen = torch.Generator()
    gen.manual_seed(seed)

    for name, param in model.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param, generator=gen)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param, generator=gen)
        elif "fc" in name and "weight" in name:
            nn.init.xavier_uniform_(param, generator=gen)
        elif "bias" in name:
            nn.init.zeros_(param)

    return model


def save_checkpoint(
    model: SignBiLSTM,
    labels: List[str],
    model_path: Path | str = DEFAULT_MODEL_PATH,
    is_starter_weights: bool = False,
    metrics: Optional[Dict[str, object]] = None,
) -> Path:
    """Persist model state_dict, vocabulary labels, and metadata to disk."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "labels": list(labels),
        "config": {
            "input_size": model.input_size,
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "num_classes": model.num_classes,
            "dropout": model.dropout_rate,
        },
        "is_starter_weights": is_starter_weights,
        "metrics": metrics or {},
    }
    torch.save(payload, path)
    return path


def initialize_starter_weights(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    labels: Optional[List[str]] = None,
    force: bool = False,
    pretrain: bool = True,
) -> Path:
    """Create starter BiLSTM checkpoint if none exists so SYNC runs out-of-the-box."""
    path = Path(model_path)
    if path.exists() and not force:
        return path

    vocab = list(labels or STARTER_VOCABULARY)
    model = SignBiLSTM(
        input_size=FEATURE_DIM,
        hidden_size=128,
        num_layers=2,
        num_classes=len(vocab),
        dropout=0.3,
    )
    init_orthogonal_weights(model)

    if pretrain:
        from ml_pipeline.starter_data import generate_anatomical_starter_dataset

        torch.manual_seed(42)
        X_syn, y_syn, _ = generate_anatomical_starter_dataset(vocab, samples_per_class=16, seed=42)
        ds = torch.utils.data.TensorDataset(torch.from_numpy(X_syn), torch.from_numpy(y_syn))
        loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=0.0)

        model.train()
        for _epoch in range(55):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
        model.eval()

    return save_checkpoint(model, vocab, path, is_starter_weights=True)


def load_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    device: str = "cpu",
) -> Tuple[SignBiLSTM, List[str], Dict[str, object]]:
    """Load SignBiLSTM checkpoint from disk, initializing starter weights if missing."""
    path = Path(model_path)
    if not path.exists():
        initialize_starter_weights(path)

    checkpoint = torch.load(path, map_location=torch.device(device), weights_only=False)
    labels: List[str] = list(checkpoint.get("labels", STARTER_VOCABULARY))
    cfg = checkpoint.get("config", {})
    model = SignBiLSTM(
        input_size=int(cfg.get("input_size", FEATURE_DIM)),
        hidden_size=int(cfg.get("hidden_size", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        num_classes=len(labels),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(torch.device(device))
    model.eval()
    metadata = {
        "is_starter_weights": bool(checkpoint.get("is_starter_weights", False)),
        "metrics": checkpoint.get("metrics", {}),
        "model_path": str(path),
    }
    return model, labels, metadata
