#Global audio & FDM chord settings
# config.py

AUDIO_SAMPLE_RATE = 44100  # Hz
STEP_DURATION = 0.04       # Duration per Hilbert step in seconds (40ms)

# Frequency mapping bounds (Logarithmic human hearing range)
MIN_FREQ = 150.0   # Low frequencies (bottom of local patch)
MAX_FREQ = 3500.0  # High frequencies (top of local patch)

# FDM Polyphony: Number of simultaneous frequency bins per step
CHORD_POLYPHONY = 8 

# Hilbert grid order N (Grid size: 2^N x 2^N)
# N = 5 -> 32x32 = 1,024 steps (Ideal balance for chordal texture)
DEFAULT_HILBERT_ORDER = 5