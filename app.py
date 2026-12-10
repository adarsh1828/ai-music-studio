"""AI Music Studio - Deep Learning MIDI Music Generation Web Application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.audio import convert_wav_to_mp3_if_available, synthesize_midi_to_wav
from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LSTM_UNITS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RAW_DATA_DIR,
    STYLE_DEFAULT_BPM,
    STYLE_DISPLAY,
    STYLES,
    TRAINING_HISTORY_PATH,
    VOCAB_JSON_PATH,
    ensure_directories,
    ensure_model_file,
)
from src.dataset import add_uploaded_midi, list_dataset_files, prepare_sample_dataset
from src.generate import INSTRUMENT_MAP, generate_music
from src.history import add_history_entry, delete_history_entry, load_history
from src.preprocess import load_dataset_stats, preprocess_dataset
from src.train import train_model

ensure_directories()
ensure_model_file()

st.set_page_config(
    page_title="AI Music Studio",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Dark Studio CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #17153B 0%, #0A0D14 45%, #07090F 100%);
        color: #F1F5F9;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1320 0%, #090C14 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.18);
    }
    .studio-header {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.20) 0%, rgba(14, 165, 233, 0.14) 100%);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(12px);
    }
    .studio-title {
        font-size: 2.0rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #E2E8F0 0%, #A78BFA 50%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .studio-subtitle {
        color: #94A3B8;
        font-size: 0.96rem;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }
    .metric-card {
        background: rgba(18, 24, 38, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 0.2rem;
    }
    .deck-card {
        background: linear-gradient(145deg, rgba(22, 28, 45, 0.92), rgba(12, 16, 28, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-top: 0.8rem;
        margin-bottom: 1rem;
    }
    .style-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(139, 92, 246, 0.22);
        border: 1px solid rgba(139, 92, 246, 0.45);
        color: #DDD6FE;
        margin-right: 0.4rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7C3AED 0%, #2563EB 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.1);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_vocab_safe() -> Optional[dict]:
    if VOCAB_JSON_PATH.exists():
        try:
            return json.loads(VOCAB_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _load_model_metadata_safe() -> Optional[dict]:
    if MODEL_METADATA_PATH.exists():
        try:
            return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _load_training_history_df() -> pd.DataFrame:
    if TRAINING_HISTORY_PATH.exists():
        try:
            return pd.read_csv(TRAINING_HISTORY_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _creativity_badge(temp: float) -> str:
    if temp <= 0.55:
        return "Structured (Tight to learned motifs)"
    if temp <= 0.95:
        return "Balanced (Coherent & melodic)"
    if temp <= 1.25:
        return "Expressive (Adventurous harmonies)"
    return "Experimental (High harmonic freedom)"


def _render_piano_roll(piano_roll: list[dict], title: str) -> go.Figure:
    fig = go.Figure()
    if piano_roll:
        df = pd.DataFrame(piano_roll)
        colors = ["#38BDF8" if k == "note" else "#A78BFA" for k in df["kind"]]
        fig.add_trace(
            go.Bar(
                x=df["duration"],
                y=df["pitch"],
                base=df["offset"],
                orientation="h",
                marker=dict(color=colors, line=dict(width=0.5, color="#0F172A")),
                hovertemplate="Beat: %{base:.2f}<br>MIDI Pitch: %{y}<br>Duration: %{x:.2f} beats<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#E2E8F0")),
        template="plotly_dark",
        paper_bgcolor="rgba(12,16,28,0.6)",
        plot_bgcolor="rgba(15,23,42,0.7)",
        xaxis_title="Time (Beats)",
        yaxis_title="MIDI Pitch",
        height=300,
        margin=dict(l=45, r=20, t=42, b=38),
        showlegend=False,
    )
    return fig


def _render_loss_charts(hist_df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    loss_fig = go.Figure()
    acc_fig = go.Figure()
    if not hist_df.empty:
        loss_fig.add_trace(
            go.Scatter(
                x=hist_df["epoch"],
                y=hist_df["loss"],
                mode="lines+markers",
                name="Training Loss",
                line=dict(color="#8B5CF6", width=3),
            )
        )
        if "val_loss" in hist_df.columns and hist_df["val_loss"].notna().any():
            loss_fig.add_trace(
                go.Scatter(
                    x=hist_df["epoch"],
                    y=hist_df["val_loss"],
                    mode="lines+markers",
                    name="Validation Loss",
                    line=dict(color="#38BDF8", width=2.5, dash="dot"),
                )
            )

        acc_fig.add_trace(
            go.Scatter(
                x=hist_df["epoch"],
                y=hist_df["accuracy"] * 100.0,
                mode="lines+markers",
                name="Train Accuracy (%)",
                line=dict(color="#10B981", width=3),
            )
        )
        if "val_accuracy" in hist_df.columns and hist_df["val_accuracy"].notna().any():
            acc_fig.add_trace(
                go.Scatter(
                    x=hist_df["epoch"],
                    y=hist_df["val_accuracy"] * 100.0,
                    mode="lines+markers",
                    name="Val Accuracy (%)",
                    line=dict(color="#F59E0B", width=2.5, dash="dot"),
                )
            )

    for fig, title, ytitle in [
        (loss_fig, "Categorical Cross-Entropy Loss", "Loss"),
        (acc_fig, "Next-Note Prediction Accuracy (%)", "Accuracy (%)"),
    ]:
        fig.update_layout(
            title=dict(text=title, font=dict(size=14, color="#E2E8F0")),
            template="plotly_dark",
            paper_bgcolor="rgba(12,16,28,0.65)",
            plot_bgcolor="rgba(15,23,42,0.75)",
            xaxis_title="Epoch",
            yaxis_title=ytitle,
            height=300,
            margin=dict(l=45, r=20, t=42, b=38),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
    return loss_fig, acc_fig


# --- Header ---
st.markdown(
    """
    <div class="studio-header">
        <p class="studio-title">🎹 AI Music Studio</p>
        <p class="studio-subtitle">
            End-to-End Deep Learning MIDI Composition Engine • Style-Conditioned LSTM • Real-Time Audio Synthesis
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Gather live studio state ---
files_by_style = list_dataset_files()
total_midis = sum(len(v) for v in files_by_style.values())
vocab_info = _load_vocab_safe()
model_meta = _load_model_metadata_safe()
history_items = load_history()
model_ready = MODEL_PATH.exists() and VOCAB_JSON_PATH.exists()

# --- Sidebar Studio Status ---
with st.sidebar:
    st.markdown("### 🎛️ Studio Rack")
    st.markdown(
        f"**Model Status:** {'🟢 Trained & Ready' if model_ready else '🟡 Needs Training'}"
    )
    if model_meta:
        st.caption(
            f"LSTM Units: `{model_meta.get('lstm_units', '-')}` • "
            f"Epochs: `{model_meta.get('completed_epochs', '-')}` • "
            f"Best Val Loss: `{model_meta.get('best_val_loss', '-')}`"
        )
    st.divider()
    st.markdown("**Dataset Inventory**")
    for s in STYLES:
        st.write(f"• {STYLE_DISPLAY[s]}: **{len(files_by_style.get(s, []))}** MIDIs")
    if vocab_info:
        st.caption(
            f"Vocab: `{vocab_info.get('vocab_size')}` tokens • "
            f"Sequences: `{vocab_info.get('total_sequences'):,}`"
        )
    st.divider()
    st.markdown("**Quick Actions**")
    if st.button("📦 Restore / Verify Sample MIDIs", use_container_width=True):
        with st.spinner("Preparing curated public-domain MIDI dataset..."):
            counts = prepare_sample_dataset(overwrite=False)
        st.success(f"Dataset verified: {counts}")
        st.rerun()

# --- Top Dashboard KPI Cards ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">MIDI Corpus</div>
            <div class="metric-value">{total_midis} Files</div>
            <div class="metric-delta">Classical • Jazz • Piano</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    vocab_sz = vocab_info.get("vocab_size", 0) if vocab_info else 0
    seq_cnt = vocab_info.get("total_sequences", 0) if vocab_info else 0
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">Musical Vocabulary</div>
            <div class="metric-value">{vocab_sz:,} Tokens</div>
            <div class="metric-delta">{seq_cnt:,} training sequences</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    loss_val = model_meta.get("final_loss") if model_meta else None
    acc_val = model_meta.get("final_accuracy") if model_meta else None
    loss_txt = f"{loss_val:.3f}" if isinstance(loss_val, (int, float)) else "Untrained"
    acc_txt = f"Accuracy: {acc_val * 100:.1f}%" if isinstance(acc_val, (int, float)) else "Train model in Tab 2"
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">LSTM Training Loss</div>
            <div class="metric-value">{loss_txt}</div>
            <div class="metric-delta">{acc_txt}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">Generated Creations</div>
            <div class="metric-value">{len(history_items)} Tracks</div>
            <div class="metric-delta">MIDI & Studio WAV Ready</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")

# --- Main Navigation Tabs ---
tab_generate, tab_train, tab_dataset, tab_history = st.tabs(
    [
        "🎼 Generate Studio",
        "🧠 Train & Loss Analytics",
        "📂 Dataset & MIDI Explorer",
        "🎧 Generated History",
    ]
)

# ==============================================================================
# TAB 1: GENERATE STUDIO
# ==============================================================================
with tab_generate:
    if not model_ready:
        st.warning(
            "No trained LSTM model was found yet. Open **Train & Loss Analytics** to preprocess and train the model first."
        )

    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        st.subheader("Composition Controls")
        style_choice = st.selectbox(
            "Music Style",
            options=STYLES,
            format_func=lambda s: f"{STYLE_DISPLAY[s]}",
            help="Conditions the LSTM embedding and seed motif on the selected musical genre.",
        )

        gen_length = st.slider(
            "Generation Length (Musical Events)",
            min_value=40,
            max_value=320,
            value=120,
            step=10,
            help="Number of notes, chords, and rests to compose.",
        )

        temperature = st.slider(
            "Creativity / Randomness (Temperature)",
            min_value=0.20,
            max_value=1.60,
            value=0.85,
            step=0.05,
            help="Lower values stay closer to learned motifs; higher values increase harmonic surprise.",
        )
        st.caption(f"Mode: **{_creativity_badge(temperature)}**")

        c_bpm, c_inst = st.columns(2)
        with c_bpm:
            bpm = st.slider(
                "Tempo (BPM)",
                min_value=60,
                max_value=180,
                value=STYLE_DEFAULT_BPM.get(style_choice, 110),
                step=2,
            )
        with c_inst:
            instrument_name = st.selectbox(
                "Synth / MIDI Voice",
                options=list(INSTRUMENT_MAP.keys()),
                index=0,
            )

        seed_text = st.text_input(
            "Random Seed (optional)",
            value="",
            placeholder="Leave blank for unique composition",
        )

        generate_clicked = st.button(
            "✨ Compose New AI Track",
            type="primary",
            use_container_width=True,
            disabled=not model_ready,
        )

    with right_col:
        st.subheader("Studio Output Deck")
        if generate_clicked:
            parsed_seed: Optional[int] = None
            if seed_text.strip():
                try:
                    parsed_seed = int(seed_text.strip())
                except ValueError:
                    st.error("Random Seed must be an integer (e.g. 42).")
                    st.stop()

            try:
                with st.spinner("Composing neural music sequence and rendering studio audio..."):
                    result = generate_music(
                        style=style_choice,
                        length=gen_length,
                        temperature=temperature,
                        bpm=bpm,
                        instrument_name=instrument_name,
                        random_seed=parsed_seed,
                    )
                    wav_path, synth_engine = synthesize_midi_to_wav(
                        Path(result["midi_path"]),
                        instrument_name=instrument_name,
                    )
                    mp3_path = convert_wav_to_mp3_if_available(wav_path)
                    result["wav_path"] = str(wav_path)
                    result["mp3_path"] = str(mp3_path) if mp3_path else None
                    result["synth_engine"] = synth_engine
                    add_history_entry(result)
                    st.session_state["latest_track"] = result
                st.success(
                    f"Generated **{result['track_id']}** ({result['notes_rendered']} notes/chords, ~{result['duration_seconds']}s)!"
                )
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

        active_track = st.session_state.get("latest_track")
        if active_track is None and history_items:
            active_track = history_items[0]

        if active_track and Path(active_track.get("wav_path", "")).exists():
            st.markdown(
                f"""<div class="deck-card">
                    <span class="style-pill">{active_track.get('style_display', active_track.get('style', '').title())}</span>
                    <span class="style-pill">{active_track.get('instrument', 'Grand Piano')}</span>
                    <span class="style-pill">{active_track.get('bpm', 110)} BPM</span>
                    <span class="style-pill">Temp {active_track.get('temperature', 0.85)}</span>
                    <h4 style="margin-top:0.65rem;margin-bottom:0.2rem;color:#F8FAFC;">
                        {active_track.get('track_id')}
                    </h4>
                    <p style="color:#94A3B8;font-size:0.86rem;margin-bottom:0.6rem;">
                        Events: {active_track.get('length_events')} • Rendered Notes: {active_track.get('notes_rendered')} • Engine: {active_track.get('synth_engine', 'Studio Synth')}
                    </p>
                </div>""",
                unsafe_allow_html=True,
            )

            wav_bytes = Path(active_track["wav_path"]).read_bytes()
            st.audio(wav_bytes, format="audio/wav")

            dl_cols = st.columns(3 if active_track.get("mp3_path") else 2)
            with dl_cols[0]:
                midi_file = Path(active_track["midi_path"])
                if midi_file.exists():
                    st.download_button(
                        "⬇️ Download MIDI (.mid)",
                        data=midi_file.read_bytes(),
                        file_name=midi_file.name,
                        mime="audio/midi",
                        use_container_width=True,
                    )
            with dl_cols[1]:
                st.download_button(
                    "⬇️ Download Audio (.wav)",
                    data=wav_bytes,
                    file_name=Path(active_track["wav_path"]).name,
                    mime="audio/wav",
                    use_container_width=True,
                )
            if active_track.get("mp3_path") and Path(active_track["mp3_path"]).exists():
                with dl_cols[2]:
                    mp3_file = Path(active_track["mp3_path"])
                    st.download_button(
                        "⬇️ Download Audio (.mp3)",
                        data=mp3_file.read_bytes(),
                        file_name=mp3_file.name,
                        mime="audio/mpeg",
                        use_container_width=True,
                    )

            if active_track.get("piano_roll"):
                st.plotly_chart(
                    _render_piano_roll(
                        active_track["piano_roll"],
                        f"Generated Piano Roll — {active_track['track_id']}",
                    ),
                    use_container_width=True,
                )
        else:
            st.info(
                "Configure your desired **Style**, **Length**, and **Creativity** on the left, then click **Compose New AI Track** to generate and listen to new music."
            )

# ==============================================================================
# TAB 2: TRAIN & LOSS ANALYTICS
# ==============================================================================
with tab_train:
    st.subheader("Deep Learning Training Console")
    cfg_col, chart_col = st.columns([1.0, 1.6], gap="large")

    with cfg_col:
        st.markdown("**Hyperparameters**")
        selected_styles = st.multiselect(
            "Styles to Include",
            options=STYLES,
            default=STYLES,
            format_func=lambda s: STYLE_DISPLAY[s],
        )
        epochs_cfg = st.slider("Epochs", min_value=5, max_value=60, value=DEFAULT_EPOCHS, step=5)
        batch_cfg = st.select_slider("Batch Size", options=[32, 64, 128, 256], value=DEFAULT_BATCH_SIZE)
        lstm_cfg = st.select_slider("LSTM Hidden Units", options=[96, 128, 160, 256], value=DEFAULT_LSTM_UNITS)
        lr_cfg = st.select_slider(
            "Learning Rate",
            options=[0.0005, 0.001, 0.0015, 0.002, 0.003],
            value=DEFAULT_LEARNING_RATE,
        )

        b1, b2 = st.columns(2)
        with b1:
            prep_btn = st.button("🔄 Preprocess MIDIs", use_container_width=True)
        with b2:
            train_btn = st.button("🚀 Train LSTM Model", type="primary", use_container_width=True)

        if prep_btn:
            if not selected_styles:
                st.error("Please select at least one musical style.")
            else:
                try:
                    with st.spinner("Parsing MIDI files with music21 and building sequence tensors..."):
                        prep_res = preprocess_dataset(styles=selected_styles)
                    st.success(
                        f"Preprocessed {prep_res['valid_files']} files ({prep_res['corrupted_files']} skipped) → "
                        f"{prep_res['total_sequences']:,} sequences, vocab size {prep_res['vocab_size']}."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Preprocessing error: {exc}")

        if train_btn:
            if not selected_styles:
                st.error("Please select at least one musical style.")
            else:
                try:
                    progress_bar = st.progress(0.0, text="Preparing training data...")
                    status_box = st.empty()

                    if not VOCAB_JSON_PATH.exists():
                        preprocess_dataset(styles=selected_styles)

                    def _on_epoch(ep: int, tot: int, rec: dict, elapsed: float) -> None:
                        pct = min(1.0, ep / max(1, tot))
                        progress_bar.progress(
                            pct,
                            text=f"Epoch {ep}/{tot} — Loss: {rec['loss']:.4f} | Val Loss: {rec['val_loss']:.4f} | Acc: {rec['accuracy']*100:.1f}%",
                        )
                        status_box.caption(f"Elapsed: {elapsed:.1f}s")

                    meta = train_model(
                        epochs=epochs_cfg,
                        batch_size=batch_cfg,
                        lstm_units=lstm_cfg,
                        learning_rate=lr_cfg,
                        progress_callback=_on_epoch,
                    )
                    progress_bar.progress(1.0, text="Training Complete!")
                    st.success(
                        f"Model saved! Final Loss: {meta['final_loss']} • "
                        f"Best Val Loss: {meta['best_val_loss']} • "
                        f"Time: {meta['training_seconds']}s"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    with chart_col:
        hist_df = _load_training_history_df()
        if not hist_df.empty:
            loss_fig, acc_fig = _render_loss_charts(hist_df)
            st.plotly_chart(loss_fig, use_container_width=True)
            st.plotly_chart(acc_fig, use_container_width=True)
            with st.expander("View Epoch-by-Epoch Training Metrics Table"):
                st.dataframe(hist_df, use_container_width=True, hide_index=True)
        else:
            st.info("No training history recorded yet. Click **Train LSTM Model** to begin training.")

        if model_meta:
            with st.expander("Trained Model Architecture & Metadata"):
                st.json(model_meta)

# ==============================================================================
# TAB 3: DATASET & MIDI EXPLORER
# ==============================================================================
with tab_dataset:
    st.subheader("MIDI Dataset Management & Exploration")
    up_col, info_col = st.columns([1.0, 1.3], gap="large")

    with up_col:
        st.markdown("**Add Custom MIDI Files**")
        target_style = st.selectbox(
            "Target Style Folder",
            options=STYLES,
            format_func=lambda s: STYLE_DISPLAY[s],
            key="upload_style",
        )
        uploaded_files = st.file_uploader(
            "Upload .mid / .midi files",
            type=["mid", "midi"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            saved = 0
            for uf in uploaded_files:
                add_uploaded_midi(target_style, uf.name, uf.read())
                saved += 1
            st.success(f"Saved {saved} MIDI file(s) to `data/raw/{target_style}/`. Re-preprocess & retrain to learn from them!")

        st.markdown("**Dataset Sources & Licensing**")
        st.caption(
            "Built-in starter dataset exports public-domain works from `music21.corpus` "
            "(Bach, Mozart, Chopin, Clara & Robert Schumann, Handel, Corelli, Schubert, Scott Joplin) "
            "plus CC0 jazz etudes. See `data/raw/LICENSES.md` for full attributions and links to MAESTRO, Lakh MIDI, and Weimar Jazz Database."
        )

    with info_col:
        stats_df = load_dataset_stats()
        if not stats_df.empty:
            filter_style = st.multiselect(
                "Filter by Style",
                options=STYLES,
                default=STYLES,
                format_func=lambda s: STYLE_DISPLAY[s],
            )
            view_df = stats_df[stats_df["style"].isin(filter_style)] if filter_style else stats_df
            corrupted_cnt = int((view_df["status"] != "OK").sum()) if "status" in view_df.columns else 0
            if corrupted_cnt > 0:
                st.warning(f"{corrupted_cnt} corrupted/invalid MIDI file(s) were safely skipped during preprocessing.")
            display_cols = [c for c in ["style", "file", "status", "notes", "chords", "events", "unique_pitches", "avg_duration", "total_beats", "error"] if c in view_df.columns]
            st.dataframe(view_df[display_cols], use_container_width=True, hide_index=True, height=380)
        else:
            st.info("Run **Preprocess MIDIs** in the Train tab to inspect extracted note, pitch, duration, and chord metrics.")

# ==============================================================================
# TAB 4: GENERATED HISTORY
# ==============================================================================
with tab_history:
    st.subheader("Generated Music History")
    if not history_items:
        st.info("No tracks generated yet. Head to **Generate Studio** to create your first AI composition!")
    else:
        for idx, item in enumerate(history_items):
            tid = item.get("track_id", f"track_{idx}")
            wav_p = Path(item.get("wav_path", ""))
            mid_p = Path(item.get("midi_path", ""))
            mp3_p = Path(item["mp3_path"]) if item.get("mp3_path") else None

            with st.container(border=True):
                h1, h2 = st.columns([3.0, 1.0])
                with h1:
                    st.markdown(
                        f"**{tid}** &nbsp;•&nbsp; `{item.get('style_display', item.get('style', '').title())}` "
                        f"&nbsp;•&nbsp; `{item.get('instrument', 'Grand Piano')}` "
                        f"&nbsp;•&nbsp; `{item.get('bpm', 110)} BPM` "
                        f"&nbsp;•&nbsp; Temp `{item.get('temperature', 0.85)}` "
                        f"&nbsp;•&nbsp; {item.get('notes_rendered', 0)} notes (~{item.get('duration_seconds', 0)}s)"
                    )
                with h2:
                    if st.button("🗑️ Delete", key=f"del_{tid}_{idx}", use_container_width=True):
                        delete_history_entry(tid)
                        st.rerun()

                if wav_p.exists():
                    wav_bytes = wav_p.read_bytes()
                    st.audio(wav_bytes, format="audio/wav")
                    b_cols = st.columns(3 if (mp3_p and mp3_p.exists()) else 2)
                    with b_cols[0]:
                        if mid_p.exists():
                            st.download_button(
                                "⬇️ MIDI",
                                data=mid_p.read_bytes(),
                                file_name=mid_p.name,
                                mime="audio/midi",
                                key=f"dl_mid_{tid}_{idx}",
                                use_container_width=True,
                            )
                    with b_cols[1]:
                        st.download_button(
                            "⬇️ WAV",
                            data=wav_bytes,
                            file_name=wav_p.name,
                            mime="audio/wav",
                            key=f"dl_wav_{tid}_{idx}",
                            use_container_width=True,
                        )
                    if mp3_p and mp3_p.exists():
                        with b_cols[2]:
                            st.download_button(
                                "⬇️ MP3",
                                data=mp3_p.read_bytes(),
                                file_name=mp3_p.name,
                                mime="audio/mpeg",
                                key=f"dl_mp3_{tid}_{idx}",
                                use_container_width=True,
                            )
                else:
                    st.caption("Audio file missing on disk.")

