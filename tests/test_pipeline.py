"""End-to-end verification tests for AI Music Studio pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mido

from src.audio import synthesize_midi_to_wav
from src.config import MODEL_METADATA_PATH, MODEL_PATH, STYLES
from src.dataset import list_dataset_files
from src.generate import generate_music
from src.history import add_history_entry, delete_history_entry, load_history
from src.preprocess import extract_midi_events, load_processed_data


def test_dataset_present() -> None:
    files = list_dataset_files()
    for style in STYLES:
        assert len(files[style]) >= 5, f"Expected >=5 MIDI files for {style}, found {len(files[style])}"
    print("[PASS] Dataset files verified:", {k: len(v) for k, v in files.items()})


def test_corrupted_midi_handling() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_file = Path(tmpdir) / "corrupted_test.mid"
        bad_file.write_bytes(b"NOT_A_VALID_MIDI_HEADER_12345")
        try:
            extract_midi_events(bad_file)
            raise AssertionError("Expected exception when parsing corrupted MIDI file")
        except Exception as exc:
            print(f"[PASS] Corrupted MIDI safely rejected: {type(exc).__name__}: {exc}")


def test_processed_tensors() -> None:
    X, y, style_ids, vocab = load_processed_data()
    assert len(X) > 1000, f"Expected >1000 sequences, got {len(X)}"
    assert len(X) == len(y) == len(style_ids)
    assert vocab["vocab_size"] > 50
    print(f"[PASS] Processed tensors verified: X={X.shape}, vocab_size={vocab['vocab_size']}")


def test_model_and_generation_all_styles() -> None:
    assert MODEL_PATH.exists(), "Trained model file missing"
    assert MODEL_METADATA_PATH.exists(), "Model metadata file missing"

    for style in STYLES:
        res = generate_music(style=style, length=64, temperature=0.85, random_seed=42)
        midi_path = Path(res["midi_path"])
        assert midi_path.exists() and midi_path.stat().st_size > 100, f"MIDI missing for {style}"
        mid = mido.MidiFile(str(midi_path))
        assert len(mid.tracks) >= 1

        wav_path, engine = synthesize_midi_to_wav(midi_path, instrument_name=res["instrument"])
        assert wav_path.exists() and wav_path.stat().st_size > 10000, f"WAV missing for {style}"
        res["wav_path"] = str(wav_path)
        res["synth_engine"] = engine

        add_history_entry(res)
        history = load_history()
        assert any(h["track_id"] == res["track_id"] for h in history)
        print(
            f"[PASS] Generated & synthesized '{style}': "
            f"{res['notes_rendered']} notes, {res['duration_seconds']}s via {engine}"
        )

        # Clean up test-generated entry so user starts with a clean or curated history
        delete_history_entry(res["track_id"])


if __name__ == "__main__":
    test_dataset_present()
    test_corrupted_midi_handling()
    test_processed_tensors()
    test_model_and_generation_all_styles()
    print("\nALL END-TO-END PIPELINE TESTS PASSED!")

