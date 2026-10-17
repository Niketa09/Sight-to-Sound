# audio_synthesizer.py

import numpy as np
import scipy.io.wavfile as wav
import config

# Musical Scale Frequencies (Hz) across multiple octaves
MUSICAL_SCALES = {
    "Minor Pentatonic": [130.81, 155.56, 174.61, 196.00, 233.08, 261.63, 311.13, 349.23, 392.00, 466.16, 523.25, 622.25],
    "Dorian": [146.83, 164.81, 174.61, 196.00, 220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00, 440.00],
    "Major Scale": [130.81, 146.83, 164.81, 174.61, 196.00, 220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00],
    "Ambient Ether": [110.00, 164.81, 220.00, 277.18, 329.63, 440.00, 554.37, 659.25, 880.00, 1108.73]
}

def generate_fdm_audio(img: np.ndarray, hilbert_path: list[tuple[int, int]]) -> np.ndarray:
    """Mode 1: Polyphonic Ambient Mode using Frequency-Division Multiplexing (FDM)."""
    h, w = img.shape
    sample_rate = config.AUDIO_SAMPLE_RATE
    dt = config.STEP_DURATION
    samples_per_step = int(sample_rate * dt)
    
    total_samples = len(hilbert_path) * samples_per_step
    audio_buffer = np.zeros((total_samples, 2), dtype=np.float32)
    
    num_bins = config.CHORD_POLYPHONY
    freqs = np.logspace(np.log10(config.MIN_FREQ), np.log10(config.MAX_FREQ), num_bins)
    time_steps = np.arange(samples_per_step) / sample_rate
    
    for idx, (x, y) in enumerate(hilbert_path):
        start_sample = idx * samples_per_step
        end_sample = start_sample + samples_per_step
        
        y_indices = np.linspace(max(0, y - num_bins // 2), min(h - 1, y + num_bins // 2), num_bins).astype(int)
        pixel_slice = img[y_indices, x].astype(float)
        amplitudes = pixel_slice / 255.0
        
        step_wave_left = np.zeros(samples_per_step, dtype=np.float32)
        step_wave_right = np.zeros(samples_per_step, dtype=np.float32)
        
        for f, amp in zip(freqs, amplitudes):
            if amp > 0.05:
                # Sine + Subtle 2nd Harmonic for warmth
                sine_wave = amp * (0.8 * np.sin(2.0 * np.pi * f * time_steps) + 0.2 * np.sin(4.0 * np.pi * f * time_steps))
                
                pan = x / max(1, w - 1)
                gain_left = np.cos(pan * np.pi / 2)
                gain_right = np.sin(pan * np.pi / 2)
                
                step_wave_left += sine_wave * gain_left
                step_wave_right += sine_wave * gain_right
                
        window = np.hanning(samples_per_step)
        step_wave_left *= window
        step_wave_right *= window
        
        audio_buffer[start_sample:end_sample, 0] += step_wave_left
        audio_buffer[start_sample:end_sample, 1] += step_wave_right
        
    max_val = np.max(np.abs(audio_buffer))
    if max_val > 0:
        audio_buffer /= max_val
        
    return audio_buffer


def generate_melodic_audio(img: np.ndarray, hilbert_path: list[tuple[int, int]], scale_name: str = "Minor Pentatonic") -> np.ndarray:
    """Mode 2: Quantized Melodic Mode mapping pixels to distinct musical notes."""
    h, w = img.shape
    sample_rate = config.AUDIO_SAMPLE_RATE
    dt = config.STEP_DURATION * 1.2  # Slightly longer step for rhythmic musical clarity
    samples_per_step = int(sample_rate * dt)
    
    scale_freqs = MUSICAL_SCALES.get(scale_name, MUSICAL_SCALES["Minor Pentatonic"])
    num_notes = len(scale_freqs)
    
    total_samples = len(hilbert_path) * samples_per_step
    audio_buffer = np.zeros((total_samples, 2), dtype=np.float32)
    
    time_steps = np.arange(samples_per_step) / sample_rate
    
    for idx, (x, y) in enumerate(hilbert_path):
        start_sample = idx * samples_per_step
        end_sample = start_sample + samples_per_step
        
        pixel_val = img[y, x]
        if pixel_val < 15:  # Silence dark background pixels
            continue
            
        brightness_norm = pixel_val / 255.0
        # Map pixel brightness to quantized note on musical scale
        note_idx = int(brightness_norm * (num_notes - 1))
        freq = scale_freqs[note_idx]
        
        # Triangle-like waveform for synth organ/marimba timbre
        harmonic1 = np.sin(2.0 * np.pi * freq * time_steps)
        harmonic2 = 0.3 * np.sin(2.0 * np.pi * (freq * 2) * time_steps)
        note_wave = brightness_norm * (harmonic1 + harmonic2)
        
        # Exponential decay envelope (pluck/marimba effect)
        decay = np.exp(-4.0 * time_steps / dt)
        note_wave *= decay
        
        # Stereo panning based on X-axis coordinate
        pan = x / max(1, w - 1)
        audio_buffer[start_sample:end_sample, 0] += note_wave * np.cos(pan * np.pi / 2)
        audio_buffer[start_sample:end_sample, 1] += note_wave * np.sin(pan * np.pi / 2)

    max_val = np.max(np.abs(audio_buffer))
    if max_val > 0:
        audio_buffer /= max_val
        
    return audio_buffer


def save_stereo_audio(filename: str, audio_data: np.ndarray):
    """Saves float32 audio data to a 16-bit PCM WAV file."""
    audio_int16 = (audio_data * 32767).astype(np.int16)
    wav.write(filename, config.AUDIO_SAMPLE_RATE, audio_int16)