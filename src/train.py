"""Model training pipeline for AI Music Studio."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LSTM_UNITS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    TRAINING_HISTORY_PATH,
    TRAINING_LIVE_STATUS_PATH,
    ensure_directories,
)
from src.preprocess import load_processed_data, preprocess_dataset

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, Dict[str, float], float], None]


def _make_tracker_callback(
    total_epochs: int,
    progress_callback: Optional[ProgressCallback] = None,
):
    import keras

    class _TrainingTrackerCallback(keras.callbacks.Callback):
        """Persists per-epoch loss/accuracy metrics and notifies UI listeners."""

        def __init__(self) -> None:
            super().__init__()
            self.total_epochs = total_epochs
            self.progress_callback = progress_callback
            self.records = []
            self.start_time = time.time()

        def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
            logs = logs or {}
            elapsed = time.time() - self.start_time
            record = {
                "epoch": epoch + 1,
                "loss": round(float(logs.get("loss", 0.0)), 5),
                "accuracy": round(float(logs.get("accuracy", 0.0)), 5),
                "val_loss": round(float(logs.get("val_loss", 0.0)), 5),
                "val_accuracy": round(float(logs.get("val_accuracy", 0.0)), 5),
                "elapsed_seconds": round(elapsed, 2),
            }
            self.records.append(record)
            pd.DataFrame(self.records).to_csv(TRAINING_HISTORY_PATH, index=False)

            status_payload = {
                "state": "training",
                "current_epoch": epoch + 1,
                "total_epochs": self.total_epochs,
                "progress": round((epoch + 1) / max(1, self.total_epochs), 4),
                "latest": record,
            }
            TRAINING_LIVE_STATUS_PATH.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

            if self.progress_callback is not None:
                self.progress_callback(epoch + 1, self.total_epochs, record, elapsed)

    return _TrainingTrackerCallback()


def train_model(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lstm_units: int = DEFAULT_LSTM_UNITS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    validation_split: float = 0.1,
    progress_callback: Optional[ProgressCallback] = None,
) -> dict:
    """Train the style-conditioned LSTM model and save weights + metrics."""
    import keras
    from src.model import build_lstm_model

    ensure_directories()

    try:
        X, y, style_ids, vocab = load_processed_data()
    except FileNotFoundError:
        preprocess_dataset()
        X, y, style_ids, vocab = load_processed_data()

    vocab_size = int(vocab["vocab_size"])
    seq_length = int(vocab["seq_length"])
    styles = vocab["styles"]
    num_styles = len(styles)

    # Shuffle with a reproducible seed before splitting train/validation
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    X = X[indices]
    y = y[indices]
    style_ids = style_ids[indices].reshape(-1, 1)

    val_size = max(1, int(len(X) * validation_split))
    if len(X) - val_size < 1:
        val_size = 0

    if val_size > 0:
        X_train, X_val = X[:-val_size], X[-val_size:]
        s_train, s_val = style_ids[:-val_size], style_ids[-val_size:]
        y_train, y_val = y[:-val_size], y[-val_size:]
        val_data = ([X_val, s_val], y_val)
    else:
        X_train, s_train, y_train = X, style_ids, y
        val_data = None

    keras.utils.set_random_seed(42)
    model = build_lstm_model(
        vocab_size=vocab_size,
        seq_length=seq_length,
        num_styles=num_styles,
        lstm_units=lstm_units,
        learning_rate=learning_rate,
    )

    TRAINING_LIVE_STATUS_PATH.write_text(
        json.dumps(
            {
                "state": "training",
                "current_epoch": 0,
                "total_epochs": epochs,
                "progress": 0.0,
                "latest": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tracker = _make_tracker_callback(total_epochs=epochs, progress_callback=progress_callback)
    lr_scheduler = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss" if val_data is not None else "loss",
        factor=0.5,
        patience=4,
        min_lr=1e-4,
        verbose=0,
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss" if val_data is not None else "loss",
        save_best_only=True,
        verbose=0,
    )

    start_time = time.time()
    history = model.fit(
        [X_train, s_train],
        y_train,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[tracker, lr_scheduler, checkpoint],
        verbose=1,
    )
    total_time = round(time.time() - start_time, 2)

    if not MODEL_PATH.exists():
        model.save(str(MODEL_PATH))

    hist_dict = history.history
    final_epoch = len(hist_dict.get("loss", []))
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(MODEL_PATH),
        "vocab_size": vocab_size,
        "seq_length": seq_length,
        "styles": styles,
        "epochs": epochs,
        "completed_epochs": final_epoch,
        "batch_size": batch_size,
        "lstm_units": lstm_units,
        "learning_rate": learning_rate,
        "train_samples": int(len(X_train)),
        "val_samples": int(val_size),
        "final_loss": round(float(hist_dict["loss"][-1]), 5) if hist_dict.get("loss") else None,
        "final_accuracy": round(float(hist_dict["accuracy"][-1]), 5) if hist_dict.get("accuracy") else None,
        "best_val_loss": round(float(min(hist_dict["val_loss"])), 5) if hist_dict.get("val_loss") else None,
        "final_val_accuracy": round(float(hist_dict["val_accuracy"][-1]), 5) if hist_dict.get("val_accuracy") else None,
        "training_seconds": total_time,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    TRAINING_LIVE_STATUS_PATH.write_text(
        json.dumps(
            {
                "state": "completed",
                "current_epoch": final_epoch,
                "total_epochs": epochs,
                "progress": 1.0,
                "latest": tracker.records[-1] if tracker.records else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = train_model()
    print("Training complete:", result)

