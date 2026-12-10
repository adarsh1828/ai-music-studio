"""Dataset collection, organization, and licensing management for AI Music Studio."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

from src.config import RAW_DATA_DIR, STYLES, ensure_directories

logger = logging.getLogger(__name__)

# Curated public-domain / open-corpus works bundled with music21
CORPUS_SELECTIONS: Dict[str, List[Tuple[str, str, str]]] = {
    "classical": [
        ("bach/bwv1.6.mxl", "bach_bwv1_6.mid", "J.S. Bach - Chorale BWV 1.6"),
        ("bach/bwv10.7.mxl", "bach_bwv10_7.mid", "J.S. Bach - Chorale BWV 10.7"),
        ("bach/bwv101.7.mxl", "bach_bwv101_7.mid", "J.S. Bach - Chorale BWV 101.7"),
        ("bach/bwv102.7.mxl", "bach_bwv102_7.mid", "J.S. Bach - Chorale BWV 102.7"),
        ("bach/bwv103.6.mxl", "bach_bwv103_6.mid", "J.S. Bach - Chorale BWV 103.6"),
        ("bach/bwv104.6.mxl", "bach_bwv104_6.mid", "J.S. Bach - Chorale BWV 104.6"),
        ("bach/bwv108.6.mxl", "bach_bwv108_6.mid", "J.S. Bach - Chorale BWV 108.6"),
        ("bach/bwv11.6.mxl", "bach_bwv11_6.mid", "J.S. Bach - Chorale BWV 11.6"),
        ("mozart/k155/movement1.mxl", "mozart_k155_mvt1.mid", "W.A. Mozart - String Quartet K.155 Mvt. 1"),
        ("mozart/k156/movement1.mxl", "mozart_k156_mvt1.mid", "W.A. Mozart - String Quartet K.156 Mvt. 1"),
        ("corelli/opus3no1/1grave.xml", "corelli_op3_no1_grave.mid", "A. Corelli - Trio Sonata Op.3 No.1 Grave"),
        ("handel/rinaldo/Lascia_chio_pianga.mxl", "handel_lascia_chio_pianga.mid", "G.F. Handel - Lascia ch'io pianga"),
    ],
    "piano": [
        ("mozart/k545/movement1_exposition.mxl", "mozart_k545_sonata.mid", "W.A. Mozart - Piano Sonata K.545 Exposition"),
        ("chopin/mazurka06-2.krn", "chopin_mazurka_op6_no2.mid", "F. Chopin - Mazurka Op.6 No.2"),
        ("schumann_clara/polonaise_op1n1.mxl", "clara_schumann_polonaise_1.mid", "Clara Schumann - Polonaise Op.1 No.1"),
        ("schumann_clara/polonaise_op1n2.mxl", "clara_schumann_polonaise_2.mid", "Clara Schumann - Polonaise Op.1 No.2"),
        ("schumann_clara/polonaise_op1n3.mxl", "clara_schumann_polonaise_3.mid", "Clara Schumann - Polonaise Op.1 No.3"),
        ("schumann_clara/polonaise_op1n4.mxl", "clara_schumann_polonaise_4.mid", "Clara Schumann - Polonaise Op.1 No.4"),
        ("schumann_robert/opus48no2.mxl", "robert_schumann_op48_no2.mid", "Robert Schumann - Dichterliebe Op.48 No.2"),
        ("cpebach/h186.mxl", "cpe_bach_solfeggietto_h186.mid", "C.P.E. Bach - Keyboard Piece H.186"),
        ("schubert/Lindenbaum.xml", "schubert_der_lindenbaum.mid", "F. Schubert - Der Lindenbaum (Arr.)"),
    ],
    "jazz": [
        ("joplin/maple_leaf_rag.mxl", "scott_joplin_maple_leaf_rag.mid", "Scott Joplin - Maple Leaf Rag"),
        ("leadSheet/berlinAlexandersRagtime.mxl", "irving_berlin_alexanders_ragtime.mid", "Irving Berlin - Alexander's Ragtime Band"),
    ],
}


def _build_jazz_etude(
    title: str,
    bpm: int,
    progression: List[Tuple[List[int], List[int], List[Tuple[int, float]]]],
):
    """Create a multi-part jazz MIDI score (melody, comping chords, walking bass).

    Each bar in `progression` is:
        (chord_pitches, bass_4_beats, [(melody_pitch_or_0_for_rest, duration_ql), ...])
    """
    from music21 import chord, instrument, meter, note, stream, tempo

    score = stream.Score()
    melody_part = stream.Part()
    melody_part.insert(0, instrument.Piano())
    melody_part.insert(0, tempo.MetronomeMark(number=bpm))
    melody_part.insert(0, meter.TimeSignature("4/4"))

    comp_part = stream.Part()
    comp_part.insert(0, instrument.ElectricPiano())

    bass_part = stream.Part()
    bass_part.insert(0, instrument.AcousticBass())

    for bar_idx, (chord_pitches, bass_line, melody_events) in enumerate(progression):
        bar_offset = bar_idx * 4.0

        # Syncopated Charleston / swing jazz comping pattern on beats 1 and 2-and
        c1 = chord.Chord(chord_pitches, quarterLength=1.5)
        c1.volume.velocity = 68
        comp_part.insert(bar_offset + 0.0, c1)

        c2 = chord.Chord(chord_pitches, quarterLength=1.5)
        c2.volume.velocity = 60
        comp_part.insert(bar_offset + 2.5, c2)

        # Walking quarter-note bass line
        for beat_idx, bass_pitch in enumerate(bass_line[:4]):
            b_note = note.Note(bass_pitch, quarterLength=1.0)
            b_note.volume.velocity = 76
            bass_part.insert(bar_offset + beat_idx * 1.0, b_note)

        # Swing / bebop melody line within the 4-beat bar
        cursor = 0.0
        for mel_pitch, dur in melody_events:
            if mel_pitch > 0:
                m_note = note.Note(mel_pitch, quarterLength=dur)
                m_note.volume.velocity = 88
                melody_part.insert(bar_offset + cursor, m_note)
            else:
                melody_part.insert(bar_offset + cursor, note.Rest(quarterLength=dur))
            cursor += dur

    score.insert(0, melody_part)
    score.insert(0, comp_part)
    score.insert(0, bass_part)
    return score


def _create_jazz_corpus_midis(jazz_dir: Path, overwrite: bool = False) -> List[dict]:
    """Generate authentic CC0 jazz etude MIDI files with rich 7th/9th harmonies and swing phrasing."""
    entries: List[dict] = []

    # 1. 12-Bar Jazz Blues in F
    f_blues_bars = [
        ([53, 57, 60, 63], [41, 45, 48, 46], [(69, 0.5), (72, 0.5), (74, 1.0), (72, 0.5), (69, 0.5), (65, 1.0)]),
        ([58, 62, 65, 68], [46, 50, 53, 51], [(74, 1.0), (72, 0.5), (70, 0.5), (68, 1.0), (65, 1.0)]),
        ([53, 57, 60, 63], [41, 45, 48, 52], [(69, 0.5), (70, 0.5), (72, 1.5), (69, 0.5), (65, 1.0)]),
        ([53, 57, 60, 63, 67], [41, 44, 48, 47], [(75, 0.5), (74, 0.5), (72, 0.5), (69, 0.5), (67, 1.0), (65, 1.0)]),
        ([58, 62, 65, 68], [46, 50, 53, 52], [(74, 0.5), (75, 0.5), (74, 0.5), (72, 0.5), (70, 1.0), (68, 1.0)]),
        ([59, 62, 65, 68], [47, 50, 53, 48], [(74, 1.0), (71, 0.5), (68, 0.5), (65, 1.0), (0, 1.0)]),
        ([53, 57, 60, 63], [41, 45, 48, 50], [(69, 0.5), (72, 0.5), (77, 1.0), (74, 0.5), (72, 0.5), (69, 1.0)]),
        ([50, 54, 57, 60], [38, 42, 45, 43], [(74, 0.5), (72, 0.5), (69, 0.5), (66, 0.5), (69, 1.0), (72, 1.0)]),
        ([55, 58, 62, 65], [43, 46, 50, 48], [(74, 0.5), (70, 0.5), (67, 0.5), (65, 0.5), (67, 1.0), (70, 1.0)]),
        ([58, 60, 64, 67], [48, 52, 55, 53], [(72, 0.5), (71, 0.5), (70, 0.5), (67, 0.5), (64, 1.0), (67, 1.0)]),
        ([53, 57, 60, 64], [41, 45, 50, 44], [(69, 1.0), (72, 0.5), (74, 0.5), (72, 1.0), (69, 1.0)]),
        ([55, 58, 62, 65], [43, 48, 52, 47], [(70, 0.5), (69, 0.5), (67, 0.5), (64, 0.5), (65, 2.0)]),
    ]

    # 2. Classic ii-V-I-vi Swing in C Major (2 choruses = 16 bars)
    c_ii_v_i_8 = [
        ([50, 53, 57, 60, 64], [38, 41, 45, 44], [(72, 0.5), (74, 0.5), (76, 1.0), (72, 0.5), (69, 0.5), (65, 1.0)]),
        ([53, 59, 62, 64, 67], [43, 47, 50, 49], [(74, 0.5), (71, 0.5), (67, 0.5), (65, 0.5), (64, 1.0), (67, 1.0)]),
        ([52, 55, 59, 62, 64], [48, 52, 55, 50], [(76, 1.5), (74, 0.5), (72, 1.0), (71, 1.0)]),
        ([57, 60, 64, 67], [45, 48, 52, 44], [(69, 0.5), (72, 0.5), (76, 0.5), (79, 0.5), (76, 1.0), (72, 1.0)]),
        ([50, 53, 57, 60], [38, 41, 45, 48], [(77, 0.5), (76, 0.5), (74, 0.5), (72, 0.5), (69, 1.0), (72, 1.0)]),
        ([55, 59, 62, 65], [43, 47, 50, 48], [(75, 0.5), (74, 0.5), (71, 0.5), (68, 0.5), (67, 1.0), (62, 1.0)]),
        ([52, 55, 59, 64], [48, 50, 52, 47], [(64, 0.5), (67, 0.5), (71, 0.5), (76, 0.5), (74, 1.0), (72, 1.0)]),
        ([57, 61, 64, 67], [45, 49, 52, 44], [(73, 1.0), (76, 0.5), (79, 0.5), (76, 1.0), (73, 1.0)]),
    ]

    # 3. Minor Jazz Swing in D Minor
    dm_minor_swing = [
        ([50, 53, 57, 60, 64], [38, 41, 45, 43], [(69, 0.5), (72, 0.5), (74, 1.0), (72, 0.5), (69, 0.5), (65, 1.0)]),
        ([50, 53, 57, 60, 64], [38, 45, 41, 40], [(69, 1.0), (65, 0.5), (64, 0.5), (62, 2.0)]),
        ([55, 58, 62, 65], [43, 46, 50, 48], [(70, 0.5), (74, 0.5), (77, 1.0), (74, 0.5), (70, 0.5), (67, 1.0)]),
        ([55, 58, 62, 65], [43, 50, 46, 44], [(72, 0.5), (70, 0.5), (67, 1.0), (65, 1.0), (62, 1.0)]),
        ([52, 56, 58, 62], [40, 44, 46, 45], [(68, 0.5), (71, 0.5), (74, 1.0), (72, 0.5), (71, 0.5), (68, 1.0)]),
        ([57, 61, 64, 67, 70], [45, 49, 52, 48], [(73, 0.5), (70, 0.5), (67, 0.5), (64, 0.5), (65, 1.0), (69, 1.0)]),
        ([50, 53, 57, 60], [38, 41, 45, 48], [(74, 1.5), (72, 0.5), (69, 1.0), (65, 1.0)]),
        ([57, 61, 64, 67], [45, 48, 49, 52], [(64, 0.5), (67, 0.5), (70, 0.5), (73, 0.5), (74, 2.0)]),
    ]

    # 4. Bb Bebop Turnaround
    bb_bebop = [
        ([58, 62, 65, 69], [46, 50, 53, 52], [(74, 0.5), (77, 0.5), (81, 0.5), (79, 0.5), (77, 1.0), (74, 1.0)]),
        ([55, 59, 62, 65], [43, 47, 50, 48], [(71, 0.5), (74, 0.5), (77, 0.5), (75, 0.5), (74, 1.0), (71, 1.0)]),
        ([53, 56, 60, 63], [48, 51, 55, 54], [(72, 0.5), (75, 0.5), (79, 0.5), (77, 0.5), (75, 1.0), (72, 1.0)]),
        ([57, 61, 63, 69], [41, 45, 48, 47], [(74, 0.5), (72, 0.5), (69, 0.5), (66, 0.5), (65, 1.0), (69, 1.0)]),
        ([58, 62, 65, 69], [46, 50, 53, 49], [(74, 1.0), (72, 0.5), (70, 0.5), (69, 1.0), (65, 1.0)]),
        ([51, 55, 58, 62], [39, 43, 46, 48], [(70, 0.5), (74, 0.5), (75, 0.5), (74, 0.5), (70, 1.0), (67, 1.0)]),
        ([53, 56, 60, 63], [48, 47, 46, 45], [(72, 0.5), (70, 0.5), (68, 0.5), (67, 0.5), (65, 1.0), (63, 1.0)]),
        ([53, 57, 60, 63], [41, 45, 48, 46], [(69, 0.5), (72, 0.5), (74, 0.5), (72, 0.5), (70, 2.0)]),
    ]

    # 5. Dorian Modal Jazz Groove
    modal_dorian = [
        ([50, 55, 60, 64, 69], [38, 38, 45, 43], [(74, 1.0), (72, 0.5), (69, 0.5), (67, 1.0), (69, 1.0)]),
        ([50, 55, 60, 64, 69], [38, 41, 43, 45], [(72, 0.5), (74, 0.5), (76, 1.0), (74, 1.0), (72, 1.0)]),
        ([52, 57, 62, 66, 71], [40, 43, 45, 47], [(74, 0.5), (76, 0.5), (78, 1.0), (76, 1.0), (74, 1.0)]),
        ([52, 57, 62, 66, 71], [40, 47, 45, 43], [(71, 0.5), (74, 0.5), (76, 1.0), (74, 1.0), (71, 1.0)]),
        ([50, 55, 60, 64, 69], [38, 41, 45, 48], [(72, 0.5), (69, 0.5), (67, 0.5), (65, 0.5), (67, 1.0), (69, 1.0)]),
        ([50, 55, 60, 64, 69], [38, 45, 43, 41], [(74, 1.5), (72, 0.5), (69, 1.0), (62, 1.0)]),
    ]

    # 6. Bossa Nova Jazz in Eb Major
    bossa_eb = [
        ([55, 58, 62, 65], [39, 46, 43, 46], [(70, 1.5), (67, 0.5), (65, 1.0), (63, 1.0)]),
        ([55, 58, 62, 65], [39, 46, 43, 44], [(72, 0.5), (70, 0.5), (67, 1.0), (65, 1.0), (67, 1.0)]),
        ([53, 56, 60, 63], [41, 48, 44, 48], [(68, 1.5), (67, 0.5), (65, 1.0), (63, 1.0)]),
        ([53, 57, 62, 66], [46, 41, 46, 45], [(70, 0.5), (68, 0.5), (67, 1.0), (65, 1.0), (62, 1.0)]),
        ([55, 58, 62, 65], [39, 46, 43, 48], [(67, 1.0), (70, 0.5), (74, 0.5), (72, 1.0), (70, 1.0)]),
        ([52, 55, 58, 62], [48, 43, 48, 47], [(70, 0.5), (67, 0.5), (64, 1.0), (62, 1.0), (64, 1.0)]),
        ([53, 56, 60, 63], [41, 48, 44, 46], [(65, 1.0), (68, 0.5), (72, 0.5), (70, 1.0), (68, 1.0)]),
        ([53, 58, 62, 65], [46, 41, 46, 43], [(67, 1.5), (65, 0.5), (63, 2.0)]),
    ]

    jazz_specs = [
        ("jazz_blues_f_swing.mid", "F Jazz Blues Swing", 132, f_blues_bars * 2),
        ("jazz_ii_v_i_c_major.mid", "C Major ii-V-I Swing", 128, c_ii_v_i_8 * 2),
        ("jazz_minor_swing_dm.mid", "D Minor Jazz Swing", 142, dm_minor_swing * 2),
        ("jazz_blues_bb_bebop.mid", "Bb Bebop Turnaround", 148, bb_bebop * 2),
        ("jazz_modal_dorian_groove.mid", "D Dorian Modal Jazz", 120, modal_dorian * 2),
        ("jazz_bossa_nova_eb.mid", "Eb Bossa Nova Jazz", 108, bossa_eb * 2),
    ]

    for filename, title, bpm, prog in jazz_specs:
        out_path = jazz_dir / filename
        if overwrite or not out_path.exists():
            sc = _build_jazz_etude(title, bpm, prog)
            sc.write("midi", fp=str(out_path))
        entries.append(
            {
                "style": "jazz",
                "filename": filename,
                "title": title,
                "source": "AI Music Studio Curated CC0 Jazz Etude",
                "license": "CC0-1.0 (Public Domain Dedication)",
            }
        )
    return entries


def prepare_sample_dataset(overwrite: bool = False) -> Dict[str, int]:
    """Export curated music21 corpus works and jazz etudes into data/raw/<style>/."""
    import music21 as m21

    ensure_directories()
    manifest: List[dict] = []
    counts: Dict[str, int] = {s: 0 for s in STYLES}

    for style, items in CORPUS_SELECTIONS.items():
        style_dir = RAW_DATA_DIR / style
        for corpus_path, out_name, title in items:
            out_path = style_dir / out_name
            if overwrite or not out_path.exists():
                try:
                    score = m21.corpus.parse(corpus_path)
                    try:
                        score.write("midi", fp=str(out_path))
                    except Exception:
                        # Strip malformed repeat expressions in older corpus scores before MIDI export
                        for el in list(score.recurse().getElementsByClass("RepeatMark")):
                            if el.activeSite is not None:
                                el.activeSite.remove(el)
                        score.write("midi", fp=str(out_path))
                except Exception as exc:
                    logger.warning("Failed exporting corpus item %s: %s", corpus_path, exc)
                    continue
            if out_path.exists():
                counts[style] += 1
                manifest.append(
                    {
                        "style": style,
                        "filename": out_name,
                        "title": title,
                        "source": f"music21.corpus ({corpus_path})",
                        "license": "Public Domain musical work / music21 BSD-3 corpus",
                    }
                )

    jazz_entries = _create_jazz_corpus_midis(RAW_DATA_DIR / "jazz", overwrite=overwrite)
    for entry in jazz_entries:
        if (RAW_DATA_DIR / "jazz" / entry["filename"]).exists():
            counts["jazz"] += 1
            manifest.append(entry)

    manifest_path = RAW_DATA_DIR / "DATASET_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    licenses_md = RAW_DATA_DIR / "LICENSES.md"
    licenses_md.write_text(
        """# MIDI Dataset Licenses & Attribution

## Included Starter Dataset
1. **Classical & Piano Works** (`data/raw/classical/`, `data/raw/piano/`):
   - Exported from the `music21` built-in corpus (J.S. Bach, W.A. Mozart, F. Chopin, Clara Schumann, Robert Schumann, A. Corelli, G.F. Handel, C.P.E. Bach, F. Schubert).
   - Underlying musical compositions are in the **Public Domain**; `music21` corpus files are distributed under the **BSD 3-Clause License**.
2. **Jazz Works** (`data/raw/jazz/`):
   - Scott Joplin (*Maple Leaf Rag*) and Irving Berlin (*Alexander's Ragtime Band*) exported from `music21.corpus` (Public Domain).
   - Curated Jazz Blues, ii-V-I Swing, Minor Swing, Bebop, Modal Dorian, and Bossa Nova etudes generated as **CC0-1.0 (Public Domain Dedication)**.

## Expanding with Larger Public Datasets
You can drop any `.mid` or `.midi` files into `data/raw/classical/`, `data/raw/jazz/`, or `data/raw/piano/` (or upload them in the AI Music Studio UI):
- **MAESTRO Dataset (Classical Piano, CC BY-NC-SA 4.0)**: https://magenta.tensorflow.org/datasets/maestro
- **Lakh MIDI Dataset (Multi-genre, CC-BY 4.0)**: https://colinraffel.com/projects/lmd/
- **Weimar Jazz Database (Solo Jazz Transcriptions, Open Research License)**: https://jazzomat.hfm-weimar.de/dbformat/dboverview.html
- **Classical Music MIDI (Public Domain compositions)**: https://www.kunstderfuge.com/ or https://bitmidi.com/
""",
        encoding="utf-8",
    )

    return counts


def list_dataset_files() -> Dict[str, List[Path]]:
    """Return all .mid/.midi files organized by style directory."""
    ensure_directories()
    result: Dict[str, List[Path]] = {}
    for style in STYLES:
        style_dir = RAW_DATA_DIR / style
        files = sorted(
            [p for p in style_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mid", ".midi"}]
        )
        result[style] = files
    return result


def add_uploaded_midi(style: str, filename: str, file_bytes: bytes) -> Path:
    """Save a user-uploaded MIDI file into the appropriate style directory."""
    ensure_directories()
    if style not in STYLES:
        raise ValueError(f"Unsupported style '{style}'. Expected one of {STYLES}.")
    safe_name = Path(filename).name
    if not safe_name.lower().endswith((".mid", ".midi")):
        safe_name += ".mid"
    target = RAW_DATA_DIR / style / safe_name
    target.write_bytes(file_bytes)
    return target


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summary = prepare_sample_dataset(overwrite=False)
    print("Dataset prepared:", summary)

