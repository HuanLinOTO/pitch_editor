"""Pitch detection utilities."""

import numpy as np
import parselmouth
from typing import Tuple, Optional
from scipy.ndimage import median_filter

from ..utils.constants import (
    SAMPLE_RATE, HOP_SIZE, FMIN, FMAX,
    MIDI_A4, FREQ_A4
)


def extract_f0_parselmouth(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    hop_size: int = HOP_SIZE,
    f0_min: float = FMIN,
    f0_max: float = FMAX,
    voicing_threshold: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract F0 using Parselmouth (Praat).
    
    Args:
        waveform: Audio waveform
        sample_rate: Sample rate
        hop_size: Hop size in samples
        f0_min: Minimum F0
        f0_max: Maximum F0
        voicing_threshold: Voicing threshold
    
    Returns:
        Tuple of (f0, voiced_mask)
        - f0: F0 values [T], 0 for unvoiced
        - voiced_mask: Boolean mask [T], True for voiced frames
    """
    # Create Praat Sound object
    sound = parselmouth.Sound(waveform, sampling_frequency=sample_rate)
    
    # Extract pitch
    pitch = sound.to_pitch_ac(
        time_step=hop_size / sample_rate,
        pitch_floor=f0_min,
        pitch_ceiling=f0_max,
        voicing_threshold=voicing_threshold,
    )
    
    # Get F0 values
    pitch_values = pitch.selected_array['frequency']
    
    # Calculate expected number of frames
    expected_frames = int(np.ceil(len(waveform) / hop_size))
    
    # Adjust length
    if len(pitch_values) < expected_frames:
        f0 = np.zeros(expected_frames, dtype=np.float32)
        f0[:len(pitch_values)] = pitch_values
    else:
        f0 = pitch_values[:expected_frames].astype(np.float32)
    
    # Create voiced mask
    voiced_mask = f0 > 0
    
    return f0, voiced_mask


def smooth_f0(
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    median_filter_size: int = 3,
) -> np.ndarray:
    """
    Smooth F0 values.
    
    Args:
        f0: F0 values
        voiced_mask: Voiced/unvoiced mask
        median_filter_size: Size of median filter
    
    Returns:
        Smoothed F0 values
    """
    f0_smoothed = f0.copy()
    
    if median_filter_size > 1:
        # Apply median filter only to voiced regions
        f0_voiced = f0_smoothed.copy()
        f0_voiced[~voiced_mask] = np.nan
        
        # Find voiced segments
        voiced_indices = np.where(voiced_mask)[0]
        if len(voiced_indices) > 0:
            # Simple median filter
            for i in voiced_indices:
                start = max(0, i - median_filter_size // 2)
                end = min(len(f0), i + median_filter_size // 2 + 1)
                window = f0[start:end]
                window_voiced = window[window > 0]
                if len(window_voiced) > 0:
                    f0_smoothed[i] = np.median(window_voiced)
    
    return f0_smoothed


def f0_to_midi(f0: np.ndarray, reference_pitch: float = FREQ_A4) -> np.ndarray:
    """
    Convert F0 to MIDI note numbers.
    
    Args:
        f0: F0 values in Hz
        reference_pitch: Reference pitch for A4
    
    Returns:
        MIDI note numbers (fractional), NaN for unvoiced
    """
    midi = np.full_like(f0, np.nan)
    voiced = f0 > 0
    midi[voiced] = 12 * np.log2(f0[voiced] / reference_pitch) + MIDI_A4
    return midi


def midi_to_f0(midi: np.ndarray, reference_pitch: float = FREQ_A4) -> np.ndarray:
    """
    Convert MIDI note numbers to F0.
    
    Args:
        midi: MIDI note numbers
        reference_pitch: Reference pitch for A4
    
    Returns:
        F0 values in Hz
    """
    f0 = reference_pitch * (2 ** ((midi - MIDI_A4) / 12))
    return f0


def segment_notes(
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    min_note_frames: int = 5,
    pitch_change_threshold: float = 0.5,  # semitones
) -> list:
    """
    Segment F0 into discrete notes.
    
    Args:
        f0: F0 values
        voiced_mask: Voiced/unvoiced mask
        min_note_frames: Minimum note duration in frames
        pitch_change_threshold: Threshold for pitch change detection
    
    Returns:
        List of (start_frame, end_frame, median_midi) tuples
    """
    from ..models import Note
    
    notes = []
    midi = f0_to_midi(f0)
    
    # Find voiced segments
    voiced_changes = np.diff(voiced_mask.astype(int))
    voiced_starts = np.where(voiced_changes == 1)[0] + 1
    voiced_ends = np.where(voiced_changes == -1)[0] + 1
    
    # Handle edge cases
    if voiced_mask[0]:
        voiced_starts = np.concatenate([[0], voiced_starts])
    if voiced_mask[-1]:
        voiced_ends = np.concatenate([voiced_ends, [len(voiced_mask)]])
    
    # Process each voiced segment
    for start, end in zip(voiced_starts, voiced_ends):
        if end - start < min_note_frames:
            continue
        
        segment_midi = midi[start:end]
        segment_f0 = f0[start:end]
        
        # Simple note segmentation based on pitch stability
        current_start = 0
        current_midi = []
        
        for i, m in enumerate(segment_midi):
            if np.isnan(m):
                continue
            
            if not current_midi:
                current_midi = [m]
                current_start = i
            else:
                # Check if pitch changed significantly
                median_pitch = np.median(current_midi)
                if abs(m - median_pitch) > pitch_change_threshold:
                    # Create note from current segment
                    if len(current_midi) >= min_note_frames:
                        note = Note(
                            start_frame=start + current_start,
                            end_frame=start + i,
                            midi_note=float(np.median(current_midi)),
                            f0_values=segment_f0[current_start:i].copy(),
                        )
                        notes.append(note)
                    current_midi = [m]
                    current_start = i
                else:
                    current_midi.append(m)
        
        # Handle last segment
        if len(current_midi) >= min_note_frames:
            note = Note(
                start_frame=start + current_start,
                end_frame=end,
                midi_note=float(np.median(current_midi)),
                f0_values=segment_f0[current_start:].copy(),
            )
            notes.append(note)
    
    return notes


def interpolate_f0(
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    method: str = 'linear'
) -> np.ndarray:
    """
    Interpolate F0 values for unvoiced regions.
    
    Args:
        f0: F0 values
        voiced_mask: Voiced/unvoiced mask
        method: Interpolation method ('linear', 'nearest', 'zero')
    
    Returns:
        Interpolated F0 values
    """
    f0_interp = f0.copy()
    
    if method == 'zero':
        return f0_interp
    
    voiced_indices = np.where(voiced_mask)[0]
    
    if len(voiced_indices) == 0:
        return f0_interp
    
    if method == 'linear':
        # Linear interpolation
        f0_interp = np.interp(
            np.arange(len(f0)),
            voiced_indices,
            f0[voiced_indices]
        )
    elif method == 'nearest':
        # Nearest neighbor
        for i in range(len(f0)):
            if not voiced_mask[i]:
                distances = np.abs(voiced_indices - i)
                nearest_idx = voiced_indices[np.argmin(distances)]
                f0_interp[i] = f0[nearest_idx]
    
    return f0_interp
