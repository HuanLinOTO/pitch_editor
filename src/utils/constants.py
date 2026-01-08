# Constants for the Pitch Editor

# Audio Parameters
SAMPLE_RATE = 44100
HOP_SIZE = 512
WIN_SIZE = 2048
N_FFT = 2048
NUM_MELS = 128
FMIN = 40
FMAX = 16000

# Time calculation
FRAME_DURATION = HOP_SIZE / SAMPLE_RATE  # ~11.6ms per frame

# MIDI Note mapping
MIDI_A4 = 69
FREQ_A4 = 440.0

# Piano roll display
MIN_MIDI_NOTE = 36  # C2
MAX_MIDI_NOTE = 96  # C7
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# UI Colors (Dark theme)
COLOR_BACKGROUND = "#1a1a2e"
COLOR_GRID = "#2d2d44"
COLOR_GRID_BAR = "#3d3d5c"
COLOR_NOTE_NORMAL = "#9b59b6"
COLOR_NOTE_SELECTED = "#e74c3c"
COLOR_NOTE_HOVER = "#3498db"
COLOR_PITCH_CURVE = "#ffffff"
COLOR_WAVEFORM = "#3498db"
COLOR_RULER_BG = "#252538"
COLOR_RULER_TEXT = "#888888"

# Note colors by pitch class
NOTE_COLORS = {
    0: "#e74c3c",   # C - Red
    1: "#e74c3c",   # C#
    2: "#f39c12",   # D - Orange
    3: "#f39c12",   # D#
    4: "#2ecc71",   # E - Green
    5: "#3498db",   # F - Blue
    6: "#3498db",   # F#
    7: "#9b59b6",   # G - Purple
    8: "#9b59b6",   # G#
    9: "#e91e63",   # A - Pink
    10: "#e91e63",  # A#
    11: "#00bcd4",  # B - Cyan
}

# Piano roll settings
DEFAULT_PIXELS_PER_SECOND = 100
DEFAULT_PIXELS_PER_SEMITONE = 20
MIN_PIXELS_PER_SECOND = 20
MAX_PIXELS_PER_SECOND = 500
MIN_PIXELS_PER_SEMITONE = 10
MAX_PIXELS_PER_SEMITONE = 50

# Playback
BUFFER_SIZE = 1024
