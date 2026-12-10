"""MIDI-to-Audio conversion using FluidSynth (when available) or a built-in polyphonic WAV synthesizer."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np
from scipy.io import wavfile

from src.config import AUDIO_OUTPUT_DIR, SAMPLE_RATE, ensure_directories

logger = logging.getLogger(__name__)


def _find_fluidsynth_and_soundfont() -> Tuple[Optional[str], Optional[Path]]:
    """Locate FluidSynth binary and a .sf2 SoundFont if installed on the system."""
    fs_bin = shutil.which("fluidsynth")
    if not fs_bin:
        return None, None

    candidate_dirs = [
        Path.cwd() / "soundfonts",
        Path("C:/soundfonts"),
        Path("C:/Program Files/FluidSynth"),
        Path("/usr/share/sounds/sf2"),
    ]
    for d in candidate_dirs:
        if d.exists():
            sf2_files = list(d.glob("*.sf2"))
            if sf2_files:
                return fs_bin, sf2_files[0]
    return fs_bin, None


def _extract_midi_notes_seconds(midi_path: Path) -> List[Tuple[float, float, int, int]]:
    """Parse a MIDI file with mido into (start_sec, end_sec, pitch, velocity) note events."""
    mid = mido.MidiFile(str(midi_path))
    merged = mido.merge_tracks(mid.tracks)

    tempo_us = 500000  # default 120 BPM
    ticks_per_beat = mid.ticks_per_beat or 480
    elapsed_sec = 0.0

    active_notes: Dict[Tuple[int, int], Tuple[float, int]] = {}
    notes: List[Tuple[float, float, int, int]] = []

    for msg in merged:
        if msg.time > 0:
            elapsed_sec += mido.tick2second(msg.time, ticks_per_beat, tempo_us)

        if msg.type == "set_tempo":
            tempo_us = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (getattr(msg, "channel", 0), msg.note)
            # Close any overlapping note on the same channel+pitch
            if key in active_notes:
                start_t, vel = active_notes.pop(key)
                if elapsed_sec > start_t:
                    notes.append((start_t, elapsed_sec, msg.note, vel))
            active_notes[key] = (elapsed_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (getattr(msg, "channel", 0), msg.note)
            if key in active_notes:
                start_t, vel = active_notes.pop(key)
                end_t = max(start_t + 0.06, elapsed_sec)
                notes.append((start_t, end_t, msg.note, vel))

    # Close any hanging notes
    tail_t = elapsed_sec + 0.5
    for ( _, pitch), (start_t, vel) in active_notes.items():
        notes.append((start_t, max(start_t + 0.2, tail_t), pitch, vel))

    return notes


def _synthesize_piano_note(
    freq: float,
    duration_sec: float,
    velocity: int,
    sample_rate: int = SAMPLE_RATE,
    instrument_name: str = "Grand Piano",
) -> np.ndarray:
    """Synthesize a single expressive polyphonic tone with harmonic decay and ADSR envelope."""
    release_sec = 0.28 if instrument_name != "Harpsichord" else 0.14
    total_sec = max(0.08, duration_sec) + release_sec
    n_samples = int(total_sec * sample_rate)
    t = np.linspace(0.0, total_sec, n_samples, endpoint=False, dtype=np.float32)

    if instrument_name == "Electric Piano":
        harmonics = [(1, 1.0, 2.2), (2, 0.35, 3.8), (3, 0.15, 5.5), (4, 0.08, 7.0)]
        attack_sec = 0.008
    elif instrument_name == "Harpsichord":
        harmonics = [(1, 0.85, 2.8), (2, 0.65, 3.4), (3, 0.45, 4.2), (4, 0.30, 5.0), (5, 0.18, 6.2)]
        attack_sec = 0.004
    elif instrument_name == "Vibraphone":
        harmonics = [(1, 1.0, 1.4), (2, 0.20, 4.5), (4, 0.08, 7.0)]
        attack_sec = 0.012
    elif instrument_name == "Strings":
        harmonics = [(1, 1.0, 0.6), (2, 0.52, 0.8), (3, 0.32, 1.0), (4, 0.18, 1.3)]
        attack_sec = 0.065
    else:
        # Warm Grand Piano harmonic profile
        harmonics = [
            (1, 1.00, 1.8),
            (2, 0.46, 2.8),
            (3, 0.22, 4.0),
            (4, 0.11, 5.4),
            (5, 0.05, 6.8),
        ]
        attack_sec = 0.006

    wave = np.zeros(n_samples, dtype=np.float32)
    two_pi_f = 2.0 * np.pi * freq
    for h_idx, amp, decay_rate in harmonics:
        h_freq = freq * h_idx
        if h_freq >= sample_rate * 0.45:
            continue
        wave += amp * np.sin(two_pi_f * h_idx * t) * np.exp(-decay_rate * t)

    # Smooth ADSR envelope
    env = np.ones(n_samples, dtype=np.float32)
    attack_n = max(1, int(attack_sec * sample_rate))
    if attack_n < n_samples:
        env[:attack_n] = np.linspace(0.0, 1.0, attack_n, dtype=np.float32)

    sustain_end = min(n_samples, int(duration_sec * sample_rate))
    if sustain_end < n_samples:
        rel_n = n_samples - sustain_end
        env[sustain_end:] = np.linspace(1.0, 0.0, rel_n, dtype=np.float32) ** 1.6

    vel_gain = (0.28 + 0.72 * (velocity / 127.0)) * 0.28
    return wave * env * vel_gain


def synthesize_midi_to_wav(
    midi_path: Path,
    wav_path: Optional[Path] = None,
    instrument_name: str = "Grand Piano",
) -> Tuple[Path, str]:
    """Render a MIDI file to a stereo 44.1kHz WAV file.

    Uses FluidSynth when both binary and .sf2 SoundFont are available; otherwise falls back
    to the built-in NumPy/SciPy polyphonic studio synthesizer.
    Returns:
        (wav_path, engine_used)
    """
    ensure_directories()
    midi_path = Path(midi_path)
    if wav_path is None:
        wav_path = AUDIO_OUTPUT_DIR / f"{midi_path.stem}.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try FluidSynth if available
    fs_bin, sf2_path = _find_fluidsynth_and_soundfont()
    if fs_bin and sf2_path:
        try:
            subprocess.run(
                [fs_bin, "-ni", str(sf2_path), str(midi_path), "-F", str(wav_path), "-r", str(SAMPLE_RATE)],
                check=True,
                capture_output=True,
                timeout=60,
            )
            if wav_path.exists() and wav_path.stat().st_size > 1000:
                return wav_path, f"FluidSynth ({sf2_path.name})"
        except Exception as exc:
            logger.warning("FluidSynth rendering failed (%s); falling back to built-in synth.", exc)

    # 2. Built-in NumPy/SciPy polyphonic studio synth
    notes = _extract_midi_notes_seconds(midi_path)
    if not notes:
        # Produce 1 second of silence if MIDI had no notes
        silence = np.zeros((SAMPLE_RATE, 2), dtype=np.int16)
        wavfile.write(str(wav_path), SAMPLE_RATE, silence)
        return wav_path, "Built-in Polyphonic Synth (Empty)"

    max_end = max(end_t for _, end_t, _, _ in notes) + 0.8
    total_samples = int(max_end * SAMPLE_RATE) + 1
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for start_t, end_t, pitch, vel in notes:
        freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        dur = max(0.08, end_t - start_t)
        mono = _synthesize_piano_note(
            freq=freq,
            duration_sec=dur,
            velocity=vel,
            sample_rate=SAMPLE_RATE,
            instrument_name=instrument_name,
        )
        start_idx = int(start_t * SAMPLE_RATE)
        end_idx = min(total_samples, start_idx + len(mono))
        seg = mono[: end_idx - start_idx]

        # Subtle stereo spread from bass (left) to treble (right)
        pan = float(np.clip((pitch - 36) / 60.0, 0.15, 0.85))
        left_gain = np.sqrt(1.0 - pan)
        right_gain = np.sqrt(pan)
        stereo[start_idx:end_idx, 0] += seg * left_gain
        stereo[start_idx:end_idx, 1] += seg * right_gain

    # Light stereo room ambience (short multi-tap delay)
    for delay_ms, decay in [(37, 0.16), (61, 0.11), (97, 0.07)]:
        d_samples = int((delay_ms / 1000.0) * SAMPLE_RATE)
        if d_samples < total_samples:
            stereo[d_samples:, 0] += stereo[:-d_samples, 1] * decay
            stereo[d_samples:, 1] += stereo[:-d_samples, 0] * decay

    # Soft tanh saturation + peak normalization to prevent clipping
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = np.tanh(stereo / max(1.0, peak * 0.85))
        stereo /= max(1e-6, float(np.max(np.abs(stereo))))
        stereo *= 0.90

    pcm16 = np.int16(stereo * 32767.0)
    wavfile.write(str(wav_path), SAMPLE_RATE, pcm16)
    return wav_path, "Built-in Polyphonic Synth"


def convert_wav_to_mp3_if_available(wav_path: Path) -> Optional[Path]:
    """Convert WAV to MP3 using ffmpeg if installed on PATH; returns MP3 path or None."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    mp3_path = wav_path.with_suffix(".mp3")
    try:
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
            check=True,
            capture_output=True,
            timeout=60,
        )
        if mp3_path.exists() and mp3_path.stat().st_size > 500:
            return mp3_path
    except Exception as exc:
        logger.warning("ffmpeg MP3 conversion failed: %s", exc)
    return None

