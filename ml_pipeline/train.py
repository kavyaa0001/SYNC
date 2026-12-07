"""Training pipeline for SYNC SignBiLSTM with Adam, CrossEntropyLoss, and sklearn metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml_pipeline.collect_data import DEFAULT_DATASET_DIR, SEQUENCE_LENGTH, load_recorded_dataset
from ml_pipeline.extractor import FEATURE_DIM
from ml_pipeline.model import DEFAULT_MODEL_PATH, SignBiLSTM, save_checkpoint
from ml_pipeline.vocabulary import STARTER_VOCABULARY

DEFAULT_METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "training_metrics.json"


def _augment_sequences(
    X: np.ndarray,
    y: np.ndarray,
    min_per_class: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure small user-recorded datasets have enough samples for stratified split & generalization."""
    rng = np.random.default_rng(seed)
    X_aug: List[np.ndarray] = [X]
    y_aug: List[np.ndarray] = [y]

    unique_classes = np.unique(y)
    for cls_idx in unique_classes:
        cls_samples = X[y == cls_idx]
        needed = max(0, min_per_class - len(cls_samples))
        if needed == 0:
            continue
        gen_seqs: List[np.ndarray] = []
        for i in range(needed):
            base = cls_samples[i % len(cls_samples)].copy()
            noise = rng.normal(0.0, 0.012, size=base.shape).astype(np.float32)
            # Keep zero-padded missing landmarks strictly zero
            mask = (base != 0.0).astype(np.float32)
            scale = rng.uniform(0.95, 1.05)
            gen_seqs.append((base * scale + noise) * mask)
        X_aug.append(np.stack(gen_seqs, axis=0))
        y_aug.append(np.full((needed,), cls_idx, dtype=np.int64))

    return np.concatenate(X_aug, axis=0), np.concatenate(y_aug, axis=0)


def generate_synthetic_starter_data(
    labels: Optional[List[str]] = None,
    samples_per_class: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate anatomically grounded starter trajectories for the 20 starter signs."""
    from ml_pipeline.starter_data import generate_anatomical_starter_dataset

    return generate_anatomical_starter_dataset(
        labels=labels,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def train_model(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
    epochs: int = 35,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    include_synthetic_starter: bool = False,
    progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
) -> Dict[str, object]:
    """Train SignBiLSTM using Adam + CrossEntropyLoss and compute validation metrics."""
    X_real, y_real, labels_real = load_recorded_dataset(dataset_dir)
    used_synthetic = False

    if len(labels_real) >= 2:
        X, y, labels = X_real, y_real, labels_real
    elif include_synthetic_starter:
        X_syn, y_syn, syn_labels = generate_synthetic_starter_data(STARTER_VOCABULARY)
        if len(labels_real) == 1 and labels_real[0] in syn_labels:
            # Replace matching starter class with real recordings
            target_idx = syn_labels.index(labels_real[0])
            mask = y_syn != target_idx
            X = np.concatenate([X_syn[mask], X_real], axis=0)
            y = np.concatenate([y_syn[mask], np.full((len(y_real),), target_idx, dtype=np.int64)], axis=0)
            labels = syn_labels
        else:
            X, y, labels = X_syn, y_syn, syn_labels
        used_synthetic = True
    else:
        raise ValueError(
            "At least 2 sign classes with recorded sequences are required to train. "
            "Record sequences in Dataset & Training Mode or pass --synthetic-starter."
        )

    X_bal, y_bal = _augment_sequences(X, y, min_per_class=8)

    X_train, X_val, y_train, y_val = train_test_split(
        X_bal,
        y_bal,
        test_size=0.2,
        random_state=42,
        stratify=y_bal,
    )

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    device = torch.device("cpu")
    model = SignBiLSTM(
        input_size=FEATURE_DIM,
        hidden_size=128,
        num_layers=2,
        num_classes=len(labels),
        dropout=0.3,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    X_val_t = torch.from_numpy(X_val).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)

        epoch_loss = running_loss / max(1, len(train_ds))

        model.eval()
        with torch.inference_mode():
            val_logits = model(X_val_t)
            val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()
            val_acc = float(accuracy_score(y_val, val_preds))
            val_f1 = float(f1_score(y_val, val_preds, average="weighted", zero_division=0))

        history.append({"epoch": epoch, "loss": round(epoch_loss, 4), "val_accuracy": round(val_acc, 4)})
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if progress_callback is not None:
            progress_callback(epoch, epochs, epoch_loss, val_acc)

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.inference_mode():
        final_preds = torch.argmax(model(X_val_t), dim=-1).cpu().numpy()

    precision = float(precision_score(y_val, final_preds, average="weighted", zero_division=0))
    recall = float(recall_score(y_val, final_preds, average="weighted", zero_division=0))
    f1 = float(f1_score(y_val, final_preds, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(y_val, final_preds))
    cm = confusion_matrix(y_val, final_preds, labels=list(range(len(labels)))).tolist()

    metrics_report: Dict[str, object] = {
        "labels": labels,
        "num_classes": len(labels),
        "total_sequences": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "epochs": epochs,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "history": history,
        "used_synthetic_bootstrap": used_synthetic,
    }

    save_checkpoint(
        model=model,
        labels=labels,
        model_path=model_path,
        is_starter_weights=False,
        metrics=metrics_report,
    )

    m_path = Path(metrics_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")

    return metrics_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SYNC SignBiLSTM Classifier")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--synthetic-starter",
        action="store_true",
        help="Bootstrap training with synthetic starter trajectories if <2 real classes exist",
    )
    args = parser.parse_args()

    report = train_model(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        include_synthetic_starter=args.synthetic_starter,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
