"""Data models for Pitch Editor."""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Note:
    """Represents a single note/pitch segment."""
    start_frame: int  # Start frame index
    end_frame: int    # End frame index
    midi_note: float  # MIDI note number (can be fractional for pitch bend)
    
    # Original F0 values for this segment
    f0_values: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Pitch offset in semitones (user adjustment)
    pitch_offset: float = 0.0
    
    # Fine pitch curve (per-frame adjustments in cents)
    pitch_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Display properties
    selected: bool = False
    color: str = "#9b59b6"
    
    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame
    
    @property
    def adjusted_midi_note(self) -> float:
        return self.midi_note + self.pitch_offset
    
    def get_adjusted_f0(self) -> np.ndarray:
        """Get F0 values with pitch offset applied."""
        if len(self.f0_values) == 0:
            return np.array([])
        
        # Convert semitone offset to frequency ratio
        ratio = 2 ** (self.pitch_offset / 12)
        adjusted = self.f0_values * ratio
        
        # Apply fine pitch curve if available
        if len(self.pitch_curve) == len(self.f0_values):
            cents_ratio = 2 ** (self.pitch_curve / 1200)
            adjusted = adjusted * cents_ratio
        
        return adjusted
    
    def contains_frame(self, frame: int) -> bool:
        return self.start_frame <= frame < self.end_frame


@dataclass
class AudioData:
    """Container for audio data and extracted features."""
    # Raw audio
    waveform: np.ndarray = field(default_factory=lambda: np.array([]))
    sample_rate: int = 44100
    
    # Extracted features
    mel_spectrogram: np.ndarray = field(default_factory=lambda: np.array([]))
    f0: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Voiced/unvoiced mask
    voiced_mask: np.ndarray = field(default_factory=lambda: np.array([]))
    
    @property
    def duration(self) -> float:
        """Duration in seconds."""
        if len(self.waveform) == 0:
            return 0.0
        return len(self.waveform) / self.sample_rate
    
    @property
    def num_frames(self) -> int:
        """Number of frames (based on mel spectrogram)."""
        if len(self.mel_spectrogram) == 0:
            return 0
        return self.mel_spectrogram.shape[0]


@dataclass
class Project:
    """Project data container."""
    name: str = "Untitled"
    file_path: Optional[str] = None
    
    # Audio data
    audio: AudioData = field(default_factory=AudioData)
    
    # Notes extracted from audio
    notes: List[Note] = field(default_factory=list)
    
    # Project settings
    tempo: float = 120.0
    time_signature: tuple = (4, 4)
    
    # Edit history (for undo/redo)
    modified: bool = False
    
    # Global pitch offset (semitones)
    global_pitch_offset: float = 0.0
    
    # Formant shift (semitones)
    formant_shift: float = 0.0
    
    # Volume (dB)
    volume: float = 0.0
    
    # Pan (-1 to 1)
    pan: float = 0.0
    
    def get_note_at_frame(self, frame: int) -> Optional[Note]:
        """Get the note at a specific frame."""
        for note in self.notes:
            if note.contains_frame(frame):
                return note
        return None
    
    def get_notes_in_range(self, start_frame: int, end_frame: int) -> List[Note]:
        """Get all notes that overlap with the given range."""
        return [
            note for note in self.notes
            if note.start_frame < end_frame and note.end_frame > start_frame
        ]
    
    def get_adjusted_f0(self) -> np.ndarray:
        """Get the full F0 array with all adjustments applied."""
        if len(self.audio.f0) == 0:
            return np.array([])
        
        # Start with original F0
        adjusted_f0 = self.audio.f0.copy()
        
        # Apply global pitch offset
        global_ratio = 2 ** (self.global_pitch_offset / 12)
        adjusted_f0 = adjusted_f0 * global_ratio
        
        # Apply per-note adjustments with smooth transitions
        # First pass: calculate target ratios for each frame
        frame_ratios = np.ones(len(adjusted_f0))
        
        for note in self.notes:
            if note.pitch_offset != 0:
                note_ratio = 2 ** (note.pitch_offset / 12)
                start = note.start_frame
                end = min(note.end_frame, len(adjusted_f0))
                frame_ratios[start:end] = note_ratio
        
        # Apply smoothing at transitions
        # Use a small window to smooth sudden ratio changes
        smooth_frames = 5  # Number of frames to smooth over (~58ms at 512 hop, 44100 sr)
        
        # Find transition points (where ratio changes)
        ratio_diff = np.diff(frame_ratios)
        transition_indices = np.where(np.abs(ratio_diff) > 0.001)[0]
        
        # Smooth each transition
        for idx in transition_indices:
            # Create a smooth transition over smooth_frames
            start_idx = max(0, idx - smooth_frames // 2)
            end_idx = min(len(frame_ratios), idx + smooth_frames // 2 + 2)
            
            if end_idx - start_idx > 1:
                # Get values before and after transition
                val_before = frame_ratios[start_idx]
                val_after = frame_ratios[end_idx - 1] if end_idx < len(frame_ratios) else frame_ratios[-1]
                
                # Linear interpolation for smooth transition
                transition_len = end_idx - start_idx
                smooth_values = np.linspace(val_before, val_after, transition_len)
                frame_ratios[start_idx:end_idx] = smooth_values
        
        # Apply ratios only to voiced regions
        mask = self.audio.voiced_mask
        adjusted_f0 = np.where(mask, adjusted_f0 * frame_ratios, adjusted_f0)
        
        return adjusted_f0
