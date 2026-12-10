"""Central configuration for AI Music Studio."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Keep Keras config/cache inside workspace so restricted or cloud sandboxes never hit ~/.keras permissions
if "KERAS_HOME" not in os.environ:
    _keras_dir = BASE_DIR / ".keras_cache"
    _keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(_keras_dir)

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MIDI_OUTPUT_DIR = OUTPUTS_DIR / "midi"
AUDIO_OUTPUT_DIR = OUTPUTS_DIR / "audio"
HISTORY_FILE = OUTPUTS_DIR / "history.json"

MODEL_PATH = MODELS_DIR / "music_lstm.keras"
MODEL_PARTS_DIR = MODELS_DIR / "parts"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.csv"
TRAINING_LIVE_STATUS_PATH = MODELS_DIR / "training_status.json"

PROCESSED_NPZ_PATH = PROCESSED_DATA_DIR / "processed_data.npz"
VOCAB_JSON_PATH = PROCESSED_DATA_DIR / "vocab.json"
DATASET_STATS_CSV_PATH = PROCESSED_DATA_DIR / "dataset_stats.csv"

STYLES = ["classical", "jazz", "piano"]

STYLE_DISPLAY = {
    "classical": "Classical",
    "jazz": "Jazz",
    "piano": "Piano",
}

STYLE_DEFAULT_BPM = {
    "classical": 108,
    "jazz": 128,
    "piano": 96,
}

# Quantization grid in quarterLength units for musical rhythmic fidelity
ALLOWED_DURATIONS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
ALLOWED_STEPS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

DEFAULT_SEQ_LENGTH = 24
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 128
DEFAULT_LSTM_UNITS = 160
DEFAULT_LEARNING_RATE = 0.002
DEFAULT_EMBED_DIM = 80
DEFAULT_STYLE_EMBED_DIM = 16
SAMPLE_RATE = 44100


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for d in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        MIDI_OUTPUT_DIR,
        AUDIO_OUTPUT_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
    for style in STYLES:
        (RAW_DATA_DIR / style).mkdir(parents=True, exist_ok=True)


def ensure_model_file() -> Path:
    """Reassemble models/music_lstm.keras from split chunks when running from a fresh clone."""
    if MODEL_PATH.exists():
        return MODEL_PATH
    if MODEL_PARTS_DIR.exists():
        parts = sorted(MODEL_PARTS_DIR.glob("music_lstm.keras.part*"))
        if parts:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            with MODEL_PATH.open("wb") as out_f:
                for part in parts:
                    out_f.write(part.read_bytes())
    return MODEL_PATH

