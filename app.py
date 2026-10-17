# app.py

import os
import tempfile
import numpy as np
import cv2
import streamlit as st
import config
from image_processor import load_and_preprocess_image
from hilbert_mapper import generate_hilbert_path
from audio_synthesizer import generate_fdm_audio, generate_melodic_audio, save_stereo_audio, MUSICAL_SCALES

# ---------------------------------------------------------
# Page Configuration & Modern Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Sight to Sound | Image Sonification",
    page_icon="🎵",
    layout="centered"  # valid values are "centered" or "wide" ("center" raises an error)
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Special+Elite&family=Courier+Prime:wght@400;700&display=swap');

    :root {
        --fg: #33ff66;              /* phosphor green */
        --fg-dim: #1f9940;
        --bg: #0a0f0a;
        --bg-panel: #0f1a0f;
        --glow: rgba(51, 255, 102, 0.35);
    }

    /* ---------- Base typewriter font (not applied to <span> so icon fonts keep working) ---------- */
    html, body, [class*="css"],
    .stApp, .stApp p, .stApp label, .stApp li, .stApp small,
    .stApp button, .stApp input, .stApp textarea {
        font-family: 'Courier Prime', 'Courier New', monospace;
    }

    /* ---------- Page: dark CRT screen ---------- */
    .stApp {
        background-color: var(--bg);
        color: var(--fg);
        text-shadow: 0 0 4px var(--glow);
    }

    [data-testid="stHeader"] { background: transparent; }

    /* Scanlines overlay (clicks pass through it) */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        background: repeating-linear-gradient(
            to bottom,
            rgba(0, 0, 0, 0) 0px,
            rgba(0, 0, 0, 0) 2px,
            rgba(0, 0, 0, 0.18) 3px
        );
        pointer-events: none;
        z-index: 9999;
    }

    /* ---------- Headings ---------- */
    h1, h2, h3, h4, h5 {
        font-family: 'Special Elite', 'Courier New', monospace !important;
        color: var(--fg) !important;
        letter-spacing: 1px;
        font-weight: 400 !important;
    }

    /* Typing animation only on the MAIN page title (the sidebar title stays normal) */
    [data-testid="stMain"] h1,
    section.main h1 {
        width: fit-content;
        max-width: 100%;
        overflow: hidden;
        white-space: nowrap;
        border-right: 0.6em solid var(--fg);   /* block cursor */
        animation: typing 2.5s steps(14, end), blink 0.8s step-end infinite;
    }

    @keyframes typing {
        from { width: 0; }
        to   { width: 100%; }
    }

    @keyframes blink {
        50% { border-color: transparent; }
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background-color: #070b07;
        border-right: 2px dashed var(--fg-dim);
    }

    /* ---------- Cards ---------- */
    .mode-card {
        background: var(--bg-panel);
        padding: 1rem 1.2rem;
        border-radius: 0;
        border: 2px dashed var(--fg-dim);
        box-shadow: 4px 4px 0 var(--fg-dim);
        margin-bottom: 1rem;
    }

    /* ---------- Buttons (boxy, pressable) ---------- */
    .stButton > button,
    .stDownloadButton > button {
        font-family: 'Special Elite', 'Courier New', monospace;
        background-color: transparent;
        color: var(--fg);
        border: 2px solid var(--fg);
        border-radius: 0;
        padding: 0.6rem 1.5rem;
        box-shadow: 4px 4px 0 var(--fg);
        transition: all 0.1s;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: var(--fg);
        color: var(--bg);
        border-color: var(--fg);
    }

    .stButton > button:active,
    .stDownloadButton > button:active {
        box-shadow: 0 0 0 var(--fg);
        transform: translate(4px, 4px);
    }

    /* ---------- Inputs: file uploader, select box, alerts, divider ---------- */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-panel);
        border: 2px dashed var(--fg);
        border-radius: 0;
    }

    [data-baseweb="select"] > div {
        background-color: var(--bg-panel);
        border: 2px solid var(--fg-dim);
        border-radius: 0;
    }

    [data-testid="stAlert"] {
        background-color: var(--bg-panel);
        border: 2px solid var(--fg-dim);
        border-radius: 0;
        color: var(--fg);
    }

    [data-testid="stSlider"] div[role="slider"] {
        background-color: var(--fg);
        border-radius: 0;
        box-shadow: 0 0 6px var(--glow);
    }

    hr {
        border: none !important;
        border-top: 2px dashed var(--fg-dim) !important;
    }

    /* ---------- Image: slightly pixelated, framed ---------- */
    [data-testid="stImage"] img {
        border: 2px solid var(--fg);
        image-rendering: pixelated;
    }
    </style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Sidebar Settings
# ---------------------------------------------------------
st.sidebar.title(" Sonification Settings")

mode = st.sidebar.radio(
    "Select Audio Mode",
    [" Melodic Scale Mode", " Ambient FDM Mode"],
    help="Melodic mode produces distinct, musical melodies. Ambient FDM mode produces rich, continuous audio textures."
)

scale_choice = "Minor Pentatonic"
if mode == " Melodic Scale Mode":
    scale_choice = st.sidebar.selectbox("Musical Scale", list(MUSICAL_SCALES.keys()))

hilbert_order = st.sidebar.slider(
    "Hilbert Order (N)", 
    min_value=4, 
    max_value=7, 
    value=config.DEFAULT_HILBERT_ORDER,
    help="Higher grid size increases spatial detail and audio duration."
)

grid_dim = 1 << hilbert_order
st.sidebar.info(f"**Grid Resolution:** {grid_dim} × {grid_dim}\n\n**Steps:** {grid_dim*grid_dim:,}")

# ---------------------------------------------------------
# Main UI Header & Explanations
# ---------------------------------------------------------
st.title("Sight to Sound")
st.markdown("Transform visual patterns and images into distinct auditory landscapes using **Hilbert Curve Trajectories**.")

col_exp1, col_exp2 = st.columns(2)

with col_exp1:
    st.markdown("""
    <div class="mode-card">
        <h4> Melodic Scale Mode</h4>
        <p><strong>How to use:</strong> Best for high-contrast images, shapes, patterns, and geometric artwork.</p>
        <p><small>Maps pixel brightness directly to distinct musical notes (plucks/marimba) on quantized scales so every image plays a unique melody.</small></p>
    </div>
    """, unsafe_allow_html=True)

with col_exp2:
    st.markdown("""
    <div class="mode-card">
        <h4> Ambient FDM Mode</h4>
        <p><strong>How to use:</strong> Best for rich photos, gradients, landscapes, and complex textures.</p>
        <p><small>Uses Frequency-Division Multiplexing to play multi-frequency polyphonic chords along the Hilbert curve with stereo panning.</small></p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------
# File Upload & Processing
# ---------------------------------------------------------
uploaded_file = st.file_uploader("Upload an Image (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_image_path = tmp_file.name

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(" Input Image")
        img_grid = load_and_preprocess_image(tmp_image_path, target_dim=grid_dim)
        st.image(img_grid, caption=f"Processed Hilbert Grid ({grid_dim}x{grid_dim})", use_container_width=True)

    with col2:
        st.subheader(" Audio Output")
        
        if st.button(" Synthesize Audio"):
            with st.spinner("Generating spatial trajectory & synthesizing audio..."):
                path = generate_hilbert_path(hilbert_order)
                
                # Select Mode Synthesis
                if mode == " Melodic Scale Mode":
                    audio_data = generate_melodic_audio(img_grid, path, scale_name=scale_choice)
                else:
                    audio_data = generate_fdm_audio(img_grid, path)
                
                tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                save_stereo_audio(tmp_wav.name, audio_data)
                
                st.success("Audio synthesis complete!")
                
                with open(tmp_wav.name, "rb") as audio_file:
                    audio_bytes = audio_file.read()
                    
                st.audio(audio_bytes, format="audio/wav")
                
                st.download_button(
                    label=" Download Audio (WAV)",
                    data=audio_bytes,
                    file_name="sight_to_sound_output.wav",
                    mime="audio/wav"
                )
                
                os.unlink(tmp_wav.name)

    os.unlink(tmp_image_path)