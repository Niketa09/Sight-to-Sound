# main.py

import config
from image_processor import load_and_preprocess_image
from hilbert_mapper import generate_hilbert_path
from audio_synthesizer import generate_fdm_audio, save_stereo_audio

def run_pipeline(image_path: str, output_audio_path: str, hilbert_order: int = config.DEFAULT_HILBERT_ORDER):
    grid_dim = 1 << hilbert_order
    print(f"[*] Processing image: {image_path}")
    print(f"[*] Resizing to {grid_dim}x{grid_dim} grid for Hilbert Order {hilbert_order}...")
    
    # 1. Preprocess image
    img = load_and_preprocess_image(image_path, target_dim=grid_dim)
    
    # 2. Generate Hilbert path
    print("[*] Generating Hilbert space-filling curve trajectory...")
    path = generate_hilbert_path(hilbert_order)
    
    # 3. Synthesize FDM polyphonic audio with stereo panning & envelopes
    print("[*] Synthesizing FDM polyphonic chords along Hilbert path...")
    audio_data = generate_fdm_audio(img, path)
    
    # 4. Save output
    save_stereo_audio(output_audio_path, audio_data)
    print(f"[+] Enhanced stereo audio successfully saved to: {output_audio_path}")

if __name__ == "__main__":
    run_pipeline("image.jpg", "output_fdm_sound.wav", hilbert_order=5)