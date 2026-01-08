"""Audio processing utilities."""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional

from ..utils.constants import SAMPLE_RATE, HOP_SIZE, WIN_SIZE, N_FFT, NUM_MELS, FMIN, FMAX


def load_audio(file_path: str | Path, target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """
    Load an audio file.
    
    Args:
        file_path: Path to the audio file
        target_sr: Target sample rate
    
    Returns:
        Tuple of (waveform, sample_rate)
    """
    # Try soundfile first (faster for WAV files)
    try:
        waveform, sr = sf.read(str(file_path))
        # Convert to mono if needed
        if len(waveform.shape) > 1:
            waveform = np.mean(waveform, axis=1)
        # Resample if needed
        if sr != target_sr:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return waveform.astype(np.float32), sr
    except Exception:
        # Fall back to librosa for other formats
        waveform, sr = librosa.load(str(file_path), sr=target_sr, mono=True)
        return waveform.astype(np.float32), sr


def save_audio(file_path: str | Path, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """
    Save audio to file.
    
    Args:
        file_path: Output file path
        waveform: Audio waveform
        sample_rate: Sample rate
    """
    # Normalize to prevent clipping
    if np.abs(waveform).max() > 1.0:
        waveform = waveform / np.abs(waveform).max() * 0.95
    
    sf.write(str(file_path), waveform, sample_rate)


def get_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = NUM_MELS,
    n_fft: int = N_FFT,
    hop_size: int = HOP_SIZE,
    win_size: int = WIN_SIZE,
    fmin: float = FMIN,
    fmax: float = FMAX,
    power: float = 1.0,
) -> np.ndarray:
    """
    Extract mel spectrogram from waveform.
    
    Args:
        waveform: Audio waveform
        sample_rate: Sample rate
        n_mels: Number of mel bins
        n_fft: FFT size
        hop_size: Hop size
        win_size: Window size
        fmin: Minimum frequency
        fmax: Maximum frequency
        power: Exponent for the magnitude spectrogram
    
    Returns:
        Mel spectrogram [T, n_mels] in log scale (natural log)
    """
    # Compute mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=power,
    )
    
    # Convert to log scale (natural log for the vocoder)
    mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))
    
    # Transpose to [T, n_mels]
    mel = mel.T
    
    return mel.astype(np.float32)


def get_stft_spectrogram(
    waveform: np.ndarray,
    n_fft: int = N_FFT,
    hop_size: int = HOP_SIZE,
    win_size: int = WIN_SIZE,
) -> np.ndarray:
    """
    Get STFT spectrogram for visualization.
    
    Returns:
        Magnitude spectrogram [T, F] in dB scale
    """
    stft = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_size, win_length=win_size)
    mag = np.abs(stft)
    mag_db = librosa.amplitude_to_db(mag, ref=np.max)
    return mag_db.T


def resample_waveform(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample waveform to target sample rate."""
    if orig_sr == target_sr:
        return waveform
    return librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr)


def normalize_waveform(waveform: np.ndarray, target_db: float = -3.0) -> np.ndarray:
    """
    Normalize waveform to target dB level.
    
    Args:
        waveform: Input waveform
        target_db: Target peak level in dB
    
    Returns:
        Normalized waveform
    """
    peak = np.abs(waveform).max()
    if peak == 0:
        return waveform
    
    target_peak = 10 ** (target_db / 20)
    return waveform * (target_peak / peak)


def apply_volume(waveform: np.ndarray, volume_db: float) -> np.ndarray:
    """Apply volume adjustment in dB."""
    gain = 10 ** (volume_db / 20)
    return waveform * gain


def apply_pan(waveform: np.ndarray, pan: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply pan to mono waveform.
    
    Args:
        waveform: Mono waveform
        pan: Pan value (-1 = left, 0 = center, 1 = right)
    
    Returns:
        Tuple of (left_channel, right_channel)
    """
    # Constant power panning
    angle = (pan + 1) * np.pi / 4  # 0 to pi/2
    left = waveform * np.cos(angle)
    right = waveform * np.sin(angle)
    return left, right


def samples_to_frames(samples: int, hop_size: int = HOP_SIZE) -> int:
    """Convert sample index to frame index."""
    return samples // hop_size


def frames_to_samples(frames: int, hop_size: int = HOP_SIZE) -> int:
    """Convert frame index to sample index."""
    return frames * hop_size


def seconds_to_frames(seconds: float, hop_size: int = HOP_SIZE, sample_rate: int = SAMPLE_RATE) -> int:
    """Convert seconds to frame index."""
    return int(seconds * sample_rate / hop_size)


def frames_to_seconds(frames: int, hop_size: int = HOP_SIZE, sample_rate: int = SAMPLE_RATE) -> float:
    """Convert frame index to seconds."""
    return frames * hop_size / sample_rate
