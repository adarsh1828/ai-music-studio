"""MIDI data preprocessing pipeline using music21, NumPy, and Pandas."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_DURATIONS,
    ALLOWED_STEPS,
    DATASET_STATS_CSV_PATH,
    DEFAULT_SEQ_LENGTH,
    PROCESSED_NPZ_PATH,
    STYLES,
    VOCAB_JSON_PATH,
    ensure_directories,
)
from src.dataset import list_dataset_files

logger = logging.getLogger(__name__)


def _quantize(value: float, grid: List[float]) -> float:
    """Snap a continuous beat value to the nearest musical grid value."""
    return min(grid, key=lambda g: abs(g - value))


def extract_midi_events(midi_path: Path) -> Tuple[List[dict], dict]:
    """Parse a MIDI file with music21 and extract note/chord/duration/offset events.

    Returns:
        (events, file_stats)
    Raises:
        Exception if the MIDI file is corrupted, unreadable, or contains no playable notes.
    """
    from music21 import chord, converter, note

    score = converter.parse(str(midi_path))
    flat = score.flatten().notesAndRests

    raw_items: List[Tuple[float, str, float, str]] = []
    note_count = 0
    chord_count = 0
    rest_count = 0
    pitches_seen: List[int] = []
    durations_seen: List[float] = []

    for el in flat:
        offset = float(el.offset)
        dur = _quantize(max(0.25, float(el.quarterLength)), ALLOWED_DURATIONS)

        if isinstance(el, note.Note):
            pitch_val = int(el.pitch.midi)
            if 21 <= pitch_val <= 108:
                raw_items.append((offset, str(pitch_val), dur, "note"))
                note_count += 1
                pitches_seen.append(pitch_val)
                durations_seen.append(dur)
        elif isinstance(el, chord.Chord):
            # Sort and deduplicate pitches, cap at 4 voices to keep vocab well-behaved
            unique_pitches = sorted({int(p.midi) for p in el.pitches if 21 <= int(p.midi) <= 108})[:4]
            if unique_pitches:
                chord_repr = ".".join(str(p) for p in unique_pitches)
                raw_items.append((offset, chord_repr, dur, "chord"))
                chord_count += 1
                pitches_seen.extend(unique_pitches)
                durations_seen.append(dur)
        elif isinstance(el, note.Rest):
            # Include meaningful rests (quarter beat or longer) so phrases breathe naturally
            if float(el.quarterLength) >= 0.5:
                raw_items.append((offset, "REST", dur, "rest"))
                rest_count += 1

    if note_count + chord_count < 8:
        raise ValueError("MIDI file contains fewer than 8 playable notes/chords.")

    # Sort chronologically by offset, then lower-to-higher pitch
    raw_items.sort(key=lambda item: (item[0], item[1]))

    events: List[dict] = []
    prev_offset = raw_items[0][0]
    for offset, pitch_repr, dur, kind in raw_items:
        delta = max(0.0, offset - prev_offset)
        step = _quantize(delta, ALLOWED_STEPS)
        # Avoid meaningless consecutive rests at step 0
        if pitch_repr == "REST" and step == 0.0:
            continue
        token = f"{pitch_repr}|{dur:g}|{step:g}"
        events.append(
            {
                "offset": round(offset, 4),
                "pitch": pitch_repr,
                "duration": dur,
                "step": step,
                "kind": kind,
                "token": token,
            }
        )
        prev_offset = offset

    stats = {
        "file": midi_path.name,
        "path": str(midi_path),
        "notes": note_count,
        "chords": chord_count,
        "rests": rest_count,
        "events": len(events),
        "unique_pitches": len(set(pitches_seen)),
        "avg_duration": round(float(np.mean(durations_seen)), 3) if durations_seen else 0.0,
        "total_beats": round(float(raw_items[-1][0] + raw_items[-1][2]), 2),
        "status": "OK",
        "error": "",
    }
    return events, stats


def preprocess_dataset(
    styles: Optional[List[str]] = None,
    seq_length: int = DEFAULT_SEQ_LENGTH,
    min_token_freq: int = 1,
) -> dict:
    """Process all MIDI files across selected styles and save reusable training tensors.

    Corrupted or invalid MIDI files are safely caught, logged, and recorded in dataset_stats.csv.
    """
    ensure_directories()
    selected_styles = [s for s in (styles or STYLES) if s in STYLES]
    if not selected_styles:
        raise ValueError("No valid music styles selected for preprocessing.")

    files_by_style = list_dataset_files()
    all_file_stats: List[dict] = []
    style_token_streams: Dict[str, List[List[str]]] = {s: [] for s in selected_styles}

    for style in selected_styles:
        files = files_by_style.get(style, [])
        for midi_path in files:
            try:
                events, stats = extract_midi_events(midi_path)
                stats["style"] = style
                all_file_stats.append(stats)
                tokens = [e["token"] for e in events]
                if len(tokens) > seq_length:
                    style_token_streams[style].append(tokens)
                else:
                    logger.info("Skipping short MIDI %s (%d tokens <= seq_length %d)", midi_path.name, len(tokens), seq_length)
            except Exception as exc:
                logger.warning("Skipping corrupted/invalid MIDI '%s': %s", midi_path, exc)
                all_file_stats.append(
                    {
                        "style": style,
                        "file": midi_path.name,
                        "path": str(midi_path),
                        "notes": 0,
                        "chords": 0,
                        "rests": 0,
                        "events": 0,
                        "unique_pitches": 0,
                        "avg_duration": 0.0,
                        "total_beats": 0.0,
                        "status": "Corrupted",
                        "error": str(exc),
                    }
                )

    stats_df = pd.DataFrame(all_file_stats)
    if not stats_df.empty:
        cols = [
            "style",
            "file",
            "status",
            "notes",
            "chords",
            "rests",
            "events",
            "unique_pitches",
            "avg_duration",
            "total_beats",
            "error",
            "path",
        ]
        stats_df = stats_df[[c for c in cols if c in stats_df.columns]]
    stats_df.to_csv(DATASET_STATS_CSV_PATH, index=False)

    # Build vocabulary across all valid streams
    token_counts: Counter = Counter()
    for streams in style_token_streams.values():
        for tok_list in streams:
            token_counts.update(tok_list)

    if not token_counts:
        raise RuntimeError(
            "No valid musical sequences extracted! Check data/raw/ for valid .mid files."
        )

    valid_tokens = sorted([tok for tok, cnt in token_counts.items() if cnt >= min_token_freq])
    # Fallback in case min_token_freq filtered too aggressively
    if len(valid_tokens) < 10:
        valid_tokens = sorted(token_counts.keys())

    token_to_int = {tok: idx for idx, tok in enumerate(valid_tokens)}
    int_to_token = {str(idx): tok for idx, tok in enumerate(valid_tokens)}
    style_to_int = {style: idx for idx, style in enumerate(selected_styles)}
    int_to_style = {str(idx): style for idx, style in enumerate(selected_styles)}

    X_list: List[List[int]] = []
    y_list: List[int] = []
    style_id_list: List[int] = []
    seeds_by_style: Dict[str, List[List[int]]] = {s: [] for s in selected_styles}

    for style in selected_styles:
        s_id = style_to_int[style]
        for tok_list in style_token_streams[style]:
            filtered = [token_to_int[t] for t in tok_list if t in token_to_int]
            if len(filtered) <= seq_length:
                continue

            # Save diverse seed phrases from the piece (beginning, middle, later sections)
            for start_pos in range(0, len(filtered) - seq_length, max(seq_length, len(filtered) // 4)):
                if len(seeds_by_style[style]) < 32:
                    seeds_by_style[style].append(filtered[start_pos : start_pos + seq_length])

            for i in range(len(filtered) - seq_length):
                X_list.append(filtered[i : i + seq_length])
                y_list.append(filtered[i + seq_length])
                style_id_list.append(s_id)

    if not X_list:
        raise RuntimeError("No training sequences could be constructed with current seq_length.")

    X = np.asarray(X_list, dtype=np.int32)
    y = np.asarray(y_list, dtype=np.int32)
    style_ids = np.asarray(style_id_list, dtype=np.int32)

    np.savez_compressed(PROCESSED_NPZ_PATH, X=X, y=y, style_ids=style_ids)

    vocab_payload = {
        "seq_length": seq_length,
        "vocab_size": len(valid_tokens),
        "styles": selected_styles,
        "token_to_int": token_to_int,
        "int_to_token": int_to_token,
        "style_to_int": style_to_int,
        "int_to_style": int_to_style,
        "seeds_by_style": seeds_by_style,
        "total_sequences": int(len(X)),
        "total_tokens": int(sum(token_counts.values())),
    }
    VOCAB_JSON_PATH.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")

    ok_files = int((stats_df["status"] == "OK").sum()) if not stats_df.empty else 0
    bad_files = int((stats_df["status"] != "OK").sum()) if not stats_df.empty else 0

    return {
        "styles": selected_styles,
        "valid_files": ok_files,
        "corrupted_files": bad_files,
        "vocab_size": len(valid_tokens),
        "total_sequences": int(len(X)),
        "seq_length": seq_length,
    }


def load_processed_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load cached preprocessed sequences and vocabulary metadata."""
    if not PROCESSED_NPZ_PATH.exists() or not VOCAB_JSON_PATH.exists():
        raise FileNotFoundError("Processed dataset not found. Run preprocessing first.")
    data = np.load(PROCESSED_NPZ_PATH)
    vocab = json.loads(VOCAB_JSON_PATH.read_text(encoding="utf-8"))
    return data["X"], data["y"], data["style_ids"], vocab


def load_dataset_stats() -> pd.DataFrame:
    """Load dataset file-level statistics CSV if available."""
    if DATASET_STATS_CSV_PATH.exists():
        return pd.read_csv(DATASET_STATS_CSV_PATH)
    return pd.DataFrame()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summary = preprocess_dataset()
    print("Preprocessing summary:", summary)

