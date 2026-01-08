"""Core modules for Pitch Editor."""

from .audio_processor import (
    load_audio,
    save_audio,
    get_mel_spectrogram,
    get_stft_spectrogram,
    resample_waveform,
    normalize_waveform,
    apply_volume,
    apply_pan,
    samples_to_frames,
    frames_to_samples,
    seconds_to_frames,
    frames_to_seconds,
)

from .pitch_detector import (
    extract_f0_parselmouth,
    smooth_f0,
    f0_to_midi,
    midi_to_f0,
    segment_notes,
    interpolate_f0,
)

from .vocoder import (
    PCNSFHifiGAN,
    load_vocoder,
)

from .audio_player import (
    AudioPlayer,
    RealtimeSynthPlayer,
)
