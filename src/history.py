"""Persistent generated track history storage for AI Music Studio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.config import BASE_DIR, HISTORY_FILE, ensure_directories


def _to_portable_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    p = Path(path_value)
    try:
        return p.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _resolve_portable_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    p = Path(path_value)
    if p.is_absolute():
        if p.exists():
            return str(p)
        # Fallback if saved on another OS (e.g. Windows path loaded on Linux)
        parts = Path(path_value.replace("\\", "/")).parts
        if "outputs" in parts:
            idx = parts.index("outputs")
            return str(BASE_DIR.joinpath(*parts[idx:]))
        return str(p)
    return str(BASE_DIR / p)


def load_history() -> List[dict]:
    """Load generated track history, newest first, resolving paths portably."""
    ensure_directories()
    if not HISTORY_FILE.exists():
        return []
    try:
        items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return []
        resolved_items: List[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            for key in ("midi_path", "wav_path", "mp3_path"):
                if entry.get(key):
                    entry[key] = _resolve_portable_path(entry[key])
            resolved_items.append(entry)
        return resolved_items
    except Exception:
        return []


def add_history_entry(entry: dict) -> List[dict]:
    """Prepend a newly generated track entry to history.json (excluding bulky piano roll points)."""
    ensure_directories()
    raw_items = []
    if HISTORY_FILE.exists():
        try:
            loaded = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                raw_items = loaded
        except Exception:
            raw_items = []

    compact_entry = {k: v for k, v in entry.items() if k != "piano_roll"}
    for key in ("midi_path", "wav_path", "mp3_path"):
        if compact_entry.get(key):
            compact_entry[key] = _to_portable_path(compact_entry[key])

    raw_items.insert(0, compact_entry)
    HISTORY_FILE.write_text(json.dumps(raw_items, indent=2), encoding="utf-8")
    return load_history()


def delete_history_entry(track_id: str) -> List[dict]:
    """Remove a track from history and delete its output MIDI/WAV/MP3 files if present."""
    raw_items = []
    if HISTORY_FILE.exists():
        try:
            loaded = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                raw_items = loaded
        except Exception:
            raw_items = []

    kept: List[dict] = []
    for item in raw_items:
        if item.get("track_id") == track_id:
            for key in ("midi_path", "wav_path", "mp3_path"):
                p = _resolve_portable_path(item.get(key))
                if p and Path(p).exists():
                    try:
                        Path(p).unlink()
                    except OSError:
                        pass
        else:
            kept.append(item)
    HISTORY_FILE.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return load_history()

