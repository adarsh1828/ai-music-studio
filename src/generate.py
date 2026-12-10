"""Autoregressive AI music generation using the trained style-conditioned LSTM."""

from __future__ import annotations

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    MIDI_OUTPUT_DIR,
    MODEL_PATH,
    STYLE_DEFAULT_BPM,
    STYLE_DISPLAY,
    STYLES,
    VOCAB_JSON_PATH,
    ensure_directories,
    ensure_model_file,
)

logger = logging.getLogger(__name__)

INSTRUMENT_MAP = {
    "Grand Piano": "Piano",
    "Electric Piano": "ElectricPiano",
    "Harpsichord": "Harpsichord",
    "Vibraphone": "Vibraphone",
    "Strings": "StringInstrument",
}

# Cache loaded model/vocab in memory for responsive UI generation
_MODEL_CACHE: Dict[str, object] = {"model": None, "mtime": None}


def _load_model_and_vocab() -> Tuple[object, dict]:
    import keras

    ensure_model_file()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found at models/music_lstm.keras. Please train the model first."
        )
    if not VOCAB_JSON_PATH.exists():
        raise FileNotFoundError(
            "Vocabulary file not found at data/processed/vocab.json. Run preprocessing first."
        )

    mtime = MODEL_PATH.stat().st_mtime
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["mtime"] != mtime:
        _MODEL_CACHE["model"] = keras.models.load_model(str(MODEL_PATH))
        _MODEL_CACHE["mtime"] = mtime

    vocab = json.loads(VOCAB_JSON_PATH.read_text(encoding="utf-8"))
    return _MODEL_CACHE["model"], vocab


def _sample_next_token(
    probs: np.ndarray,
    temperature: float,
    recent_tokens: List[int],
    top_k: int = 48,
) -> int:
    """Sample next token index with temperature scaling, top-k guard, and anti-looping."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.maximum(probs, 1e-9)

    # Mild repetition penalty to prevent stalling on a single note at low temperatures
    if len(recent_tokens) >= 2:
        last_tok = recent_tokens[-1]
        if recent_tokens[-2] == last_tok:
            probs[last_tok] *= 0.25
        for tok in recent_tokens[-4:]:
            probs[tok] *= 0.82

    # Apply temperature in log-probability space
    temp = max(0.15, float(temperature))
    logits = np.log(probs) / temp
    logits -= np.max(logits)
    scaled = np.exp(logits)

    # Keep top-k candidates so high creativity stays coherent
    k = min(top_k, len(scaled))
    if k < len(scaled):
        top_indices = np.argpartition(scaled, -k)[-k:]
        mask = np.zeros_like(scaled)
        mask[top_indices] = scaled[top_indices]
        scaled = mask

    total = np.sum(scaled)
    if total <= 0 or not np.isfinite(total):
        return int(np.argmax(probs))
    scaled /= total
    return int(np.random.choice(len(scaled), p=scaled))


def tokens_to_midi(
    tokens: List[str],
    output_path: Path,
    bpm: int = 110,
    instrument_name: str = "Grand Piano",
) -> Tuple[Path, List[dict]]:
    """Convert generated symbolic tokens ('pitch|dur|step') into a playable MIDI file."""
    from music21 import chord, instrument, meter, note, stream, tempo

    sc = stream.Score()
    part = stream.Part()

    inst_attr = INSTRUMENT_MAP.get(instrument_name, "Piano")
    inst_cls = getattr(instrument, inst_attr, instrument.Piano)
    part.insert(0, inst_cls())
    part.insert(0, tempo.MetronomeMark(number=int(bpm)))
    part.insert(0, meter.TimeSignature("4/4"))

    current_offset = 0.0
    piano_roll: List[dict] = []

    for idx, tok in enumerate(tokens):
        parts = tok.split("|")
        if len(parts) != 3:
            continue
        pitch_str, dur_str, step_str = parts
        try:
            dur = max(0.25, float(dur_str))
            step = max(0.0, float(step_str))
        except ValueError:
            continue

        current_offset += step
        # Subtle expressive velocity contour along 4-beat phrases
        beat_pos = current_offset % 4.0
        base_vel = 84 if beat_pos < 0.25 else (76 if abs(beat_pos - 2.0) < 0.25 else 70)
        vel = int(np.clip(base_vel + ((idx * 7) % 11) - 5, 48, 105))

        if pitch_str == "REST":
            part.insert(current_offset, note.Rest(quarterLength=dur))
            continue

        if "." in pitch_str:
            pitches = [int(p) for p in pitch_str.split(".") if p.isdigit()]
            pitches = [p for p in pitches if 21 <= p <= 108]
            if not pitches:
                continue
            c = chord.Chord(pitches, quarterLength=dur)
            c.volume.velocity = vel
            part.insert(current_offset, c)
            for p in pitches:
                piano_roll.append(
                    {"offset": round(current_offset, 3), "pitch": p, "duration": dur, "kind": "chord"}
                )
        elif pitch_str.isdigit():
            p = int(pitch_str)
            if not (21 <= p <= 108):
                continue
            n = note.Note(p, quarterLength=dur)
            n.volume.velocity = vel
            part.insert(current_offset, n)
            piano_roll.append(
                {"offset": round(current_offset, 3), "pitch": p, "duration": dur, "kind": "note"}
            )

    sc.insert(0, part)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sc.write("midi", fp=str(output_path))
    return output_path, piano_roll


def generate_music(
    style: str = "classical",
    length: int = 120,
    temperature: float = 0.85,
    bpm: Optional[int] = None,
    instrument_name: str = "Grand Piano",
    random_seed: Optional[int] = None,
) -> dict:
    """Generate a new musical sequence conditioned on style, length, and creativity."""
    ensure_directories()
    style_key = style.lower().strip()
    if style_key not in STYLES:
        raise ValueError(f"Unsupported style '{style}'. Choose from {STYLES}.")

    model, vocab = _load_model_and_vocab()
    seq_length = int(vocab["seq_length"])
    int_to_token = vocab["int_to_token"]
    style_to_int = vocab["style_to_int"]
    seeds_by_style = vocab.get("seeds_by_style", {})

    if style_key not in style_to_int:
        raise ValueError(
            f"Style '{style_key}' was not included in the trained model ({list(style_to_int.keys())})."
        )

    if random_seed is not None:
        np.random.seed(int(random_seed))
        random.seed(int(random_seed))

    seed_pool = seeds_by_style.get(style_key) or []
    if not seed_pool:
        # Fallback to any available style seed
        for pool in seeds_by_style.values():
            if pool:
                seed_pool = pool
                break
    if not seed_pool:
        raise RuntimeError("No seed sequences available in vocabulary.")

    pattern = list(random.choice(seed_pool))
    if len(pattern) < seq_length:
        pattern = ([pattern[0]] * (seq_length - len(pattern))) + pattern
    pattern = pattern[-seq_length:]

    style_id_arr = np.array([[style_to_int[style_key]]], dtype=np.int32)
    generated_indices: List[int] = []

    for _ in range(int(length)):
        x_in = np.array([pattern[-seq_length:]], dtype=np.int32)
        preds = model.predict([x_in, style_id_arr], verbose=0)[0]
        next_idx = _sample_next_token(preds, temperature=temperature, recent_tokens=generated_indices)
        generated_indices.append(next_idx)
        pattern.append(next_idx)

    # Prepend short tail of seed (4 events) + full AI-generated tokens for smooth musical opening,
    # or purely generated tokens? Use strictly AI-generated tokens so output is 100% newly generated!
    generated_tokens = [int_to_token[str(i)] for i in generated_indices if str(i) in int_to_token]

    actual_bpm = int(bpm) if bpm is not None else STYLE_DEFAULT_BPM.get(style_key, 110)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    track_id = f"ai_{style_key}_{timestamp}"
    midi_path = MIDI_OUTPUT_DIR / f"{track_id}.mid"

    midi_path, piano_roll = tokens_to_midi(
        tokens=generated_tokens,
        output_path=midi_path,
        bpm=actual_bpm,
        instrument_name=instrument_name,
    )

    total_beats = max((item["offset"] + item["duration"] for item in piano_roll), default=0.0)
    approx_seconds = round((total_beats / max(1, actual_bpm)) * 60.0, 2)

    return {
        "track_id": track_id,
        "style": style_key,
        "style_display": STYLE_DISPLAY.get(style_key, style_key.title()),
        "length_events": len(generated_tokens),
        "temperature": round(float(temperature), 2),
        "bpm": actual_bpm,
        "instrument": instrument_name,
        "midi_path": str(midi_path),
        "notes_rendered": len(piano_roll),
        "total_beats": round(total_beats, 2),
        "duration_seconds": approx_seconds,
        "piano_roll": piano_roll,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

