# 🎹 AI Music Studio

An end-to-end Deep Learning music composition web application that learns musical patterns (notes, pitches, durations, offsets, and chords) from multi-genre MIDI datasets using a **Style-Conditioned LSTM Recurrent Neural Network**, generates original musical sequences, exports standard MIDI files, and synthesizes studio-quality playable audio.

---

## ✨ Key Features

- **Curated Multi-Style MIDI Dataset**: Organized across `Classical`, `Jazz`, and `Piano` with 29 built-in starter MIDI compositions (`music21` public-domain corpus + CC0 jazz etudes) and support for uploading custom `.mid`/`.midi` files.
- **`music21` Symbolic Preprocessing**: Extracts note pitches, chords, durations, quantized rhythmic offsets/steps, and rests while gracefully skipping corrupted or malformed MIDI files.
- **Style-Conditioned Deep LSTM**: Dual-input TensorFlow/Keras architecture combining token embeddings and style embeddings through stacked LSTM layers with `BatchNormalization`, `Dropout`, and `ReduceLROnPlateau`.
- **Interactive AI Music Generation**: Control **Music Style** (`Classical`, `Jazz`, `Piano`), **Generation Length**, **Creativity / Temperature**, **Tempo (BPM)**, **Instrument Voice**, and optional **Random Seed**.
- **MIDI & Audio Rendering**: Converts generated sequences to `.mid` via `music21` and renders stereo 44.1 kHz `.wav` audio (using **FluidSynth** + SoundFont if installed, or the built-in NumPy/SciPy polyphonic studio synthesizer; plus optional `.mp3` export when `ffmpeg` is available).
- **Dark-Themed Studio Web UI**: Built with Streamlit & Plotly featuring a live dashboard, interactive Piano Roll viewer, real-time training loss/accuracy charts, dataset explorer, audio player (Play/Pause/Seek), history archive, and one-click MIDI/WAV/MP3 downloads.

---

## 📁 Project Structure

```text
Ai music/
├── app.py                        # Streamlit "AI Music Studio" web application
├── requirements.txt              # Python dependencies
├── run_studio.bat                # Windows one-click launcher
├── README.md                     # Setup, training & usage guide
├── .streamlit/config.toml        # Dark studio theme configuration
├── data/
│   ├── raw/
│   │   ├── classical/            # Classical MIDI files
│   │   ├── jazz/                 # Jazz MIDI files
│   │   ├── piano/                # Solo Piano MIDI files
│   │   ├── DATASET_MANIFEST.json # Attribution & source metadata
│   │   └── LICENSES.md           # Licensing & external dataset guide
│   └── processed/
│       ├── processed_data.npz    # Cached training tensors (X, y, style_ids)
│       ├── vocab.json            # Token mappings & style seed phrases
│       └── dataset_stats.csv     # Per-file extraction stats & status
├── models/
│   ├── music_lstm.keras          # Trained Keras LSTM weights
│   ├── model_metadata.json       # Hyperparameters & final metrics
│   └── training_history.csv      # Epoch-by-epoch loss & accuracy log
├── outputs/
│   ├── midi/                     # Generated .mid compositions
│   ├── audio/                    # Rendered .wav / .mp3 audio tracks
│   └── history.json              # Persistent track history
├── src/
│   ├── config.py                 # Paths, styles & model defaults
│   ├── dataset.py                # Dataset export, organization & upload helper
│   ├── preprocess.py             # music21 MIDI parsing & sequence builder
│   ├── model.py                  # Style-conditioned LSTM Keras model
│   ├── train.py                  # Training loop, callbacks & metrics logging
│   ├── generate.py               # Autoregressive sampling & MIDI export
│   ├── audio.py                  # FluidSynth + built-in polyphonic WAV synth
│   └── history.py                # Generated track history manager
└── tests/
    └── test_pipeline.py          # End-to-end automated verification tests
```

---

## 🛠️ Installation & Setup

### 1. Create / Activate Python Environment
This workspace includes a `.venv` virtual environment (Python 3.12). If setting up on another machine:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Optional Audio Enhancements
- **Built-in Synthesizer (Zero Extra Setup)**: Works out-of-the-box using NumPy & SciPy (`44.1 kHz` stereo harmonic piano/instrument synthesis).
- **FluidSynth (Optional)**: Install `fluidsynth` on your system `PATH` and place a `.sf2` SoundFont (e.g., `FluidR3_GM.sf2`) inside a `soundfonts/` folder to render with SoundFont samples automatically.
- **FFmpeg (Optional)**: Install `ffmpeg` on `PATH` to enable automatic `.mp3` downloads alongside `.wav` and `.mid`.

---

## 🎼 Dataset Setup & Licenses

To regenerate or verify the included starter dataset:

```powershell
.\.venv\Scripts\python.exe -m src.dataset
```

- **Classical & Piano**: Exported from `music21.corpus` (Public Domain musical works by J.S. Bach, W.A. Mozart, F. Chopin, Clara & Robert Schumann, A. Corelli, G.F. Handel, C.P.E. Bach, F. Schubert; distributed under `music21` BSD-3-Clause).
- **Jazz**: Scott Joplin & Irving Berlin works from `music21.corpus` plus CC0-1.0 multi-part jazz progressions (Blues, ii-V-I Swing, Minor Swing, Bebop, Dorian Modal, Bossa Nova).
- **Expanding the Dataset**: Drop additional `.mid`/`.midi` files into `data/raw/classical/`, `data/raw/jazz/`, or `data/raw/piano/`, or upload them directly in the **Dataset & MIDI Explorer** tab. See [`data/raw/LICENSES.md`](data/raw/LICENSES.md) for external dataset links (MAESTRO, Lakh MIDI, Weimar Jazz Database).

---

## 🧠 Preprocessing & Model Training

### Step 1: Preprocess MIDI Files
```powershell
.\.venv\Scripts\python.exe -m src.preprocess
```
Extracts notes, chords, durations, and beat offsets into `data/processed/processed_data.npz`, `vocab.json`, and `dataset_stats.csv`.

### Step 2: Train the LSTM Model
```powershell
.\.venv\Scripts\python.exe -m src.train
```
Trains the style-conditioned 2-layer LSTM (`models/music_lstm.keras`) and saves epoch-by-epoch loss/accuracy to `models/training_history.csv`. You can also adjust **Epochs**, **Batch Size**, **LSTM Units**, and **Learning Rate** interactively inside the web UI's **Train & Loss Analytics** tab.

---

## 🚀 Running AI Music Studio

Launch the web application with either:

- **One-click launcher**: Double-click `run_studio.bat`
- **Command line**:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open the URL displayed in the terminal (typically `http://localhost:8501`).

### Using the Studio
1. **Generate Studio**: Choose **Music Style** (`Classical`, `Jazz`, `Piano`), **Generation Length**, **Creativity (Temperature)**, **Tempo (BPM)**, and **Instrument Voice**, then click **Compose New AI Track**. Play/pause the audio directly in the browser, inspect the Piano Roll, and download `.mid` or `.wav`/`.mp3`.
2. **Train & Loss Analytics**: Configure hyperparameters, preprocess new datasets, monitor live training progress, and visualize Training vs. Validation Loss and Accuracy curves.
3. **Dataset & MIDI Explorer**: Upload custom `.mid` files and inspect extracted note/chord/duration statistics and skipped corrupted files.
4. **Generated History**: Replay, download, or manage all previously generated compositions.

---

## ✅ Running Verification Tests

```powershell
.\.venv\Scripts\python.exe -m tests.test_pipeline
```
Verifies dataset availability, corrupted MIDI error handling, preprocessed tensor shapes, and end-to-end AI generation + MIDI/WAV synthesis across all three styles.

---

## ☁️ Deploying to Streamlit Community Cloud

This repository is pre-configured for **Streamlit Community Cloud** (`share.streamlit.io`):

- **`requirements.txt`** installs `tensorflow-cpu` on Linux containers for fast builds alongside `music21`, `streamlit`, `mido`, `plotly`, and `scipy`.
- **`packages.txt`** installs `fluidsynth`, `fluid-soundfont-gm`, and `ffmpeg` automatically on Linux so both SoundFont WAV and MP3 audio rendering work in the cloud.
- **`models/music_lstm.keras`** and **`data/processed/`** are committed so the deployed app starts in **Trained & Ready** state immediately.

### Deployment Steps
1. Push this repository to a **GitHub** repository (public or private):
   ```powershell
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → select your repository and branch (`main`), set **Main file path** to `app.py`, and select **Python 3.12** (under Advanced settings).
4. Click **Deploy!**


