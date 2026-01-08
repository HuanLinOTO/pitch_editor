"""Test audio loading and note detection."""

import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import numpy as np
from src.core import (
    load_audio, get_mel_spectrogram,
    extract_f0_parselmouth, smooth_f0, segment_notes
)
from src.models import Project, AudioData


def test_real_audio():
    """Test with a real audio file."""
    print("Testing with real audio file...")
    
    # Use the sample WAV file
    wav_path = Path(__file__).parent.parent.parent.parent.parent / "vocoders" / "wavs" / "gt_01.wav"
    
    if not wav_path.exists():
        print(f"  ⚠ Test file not found: {wav_path}")
        return False
    
    print(f"  Loading: {wav_path}")
    
    # Load audio
    waveform, sr = load_audio(wav_path)
    print(f"  ✓ Audio loaded: {len(waveform)} samples, {sr} Hz, {len(waveform)/sr:.2f}s")
    
    # Extract mel spectrogram
    mel = get_mel_spectrogram(waveform, sr)
    print(f"  ✓ Mel spectrogram: {mel.shape}")
    
    # Extract F0
    f0, voiced = extract_f0_parselmouth(waveform, sr)
    f0 = smooth_f0(f0, voiced)
    
    voiced_ratio = np.sum(voiced) / len(voiced) * 100
    mean_f0 = np.mean(f0[voiced]) if np.any(voiced) else 0
    print(f"  ✓ F0 extraction: {len(f0)} frames, {voiced_ratio:.1f}% voiced, mean F0 = {mean_f0:.1f} Hz")
    
    # Segment notes
    audio_data = AudioData(
        waveform=waveform,
        sample_rate=sr,
        mel_spectrogram=mel,
        f0=f0,
        voiced_mask=voiced
    )
    
    notes = segment_notes(f0, voiced)
    print(f"  ✓ Note segmentation: {len(notes)} notes detected")
    
    # Print note details
    print("\n  Detected notes:")
    for i, note in enumerate(notes[:10]):  # First 10 notes
        from src.core.audio_processor import frames_to_seconds
        start_sec = frames_to_seconds(note.start_frame)
        end_sec = frames_to_seconds(note.end_frame)
        duration = end_sec - start_sec
        
        # Convert MIDI to note name
        midi = int(round(note.midi_note))
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        note_name = note_names[midi % 12]
        octave = midi // 12 - 1
        
        print(f"    {i+1}. {note_name}{octave} ({note.midi_note:.1f}) @ {start_sec:.2f}s-{end_sec:.2f}s ({duration*1000:.0f}ms)")
    
    if len(notes) > 10:
        print(f"    ... and {len(notes) - 10} more notes")
    
    return True


def test_vocoder_synthesis():
    """Test vocoder synthesis."""
    print("\nTesting vocoder synthesis...")
    
    from src.core import load_vocoder, save_audio
    
    model_dir = Path(__file__).parent.parent.parent.parent.parent / "pc_nsf_hifigan_model" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
    
    if not (model_dir / "model.ckpt").exists():
        print(f"  ⚠ Vocoder model not found")
        return True
    
    # Load vocoder
    vocoder = load_vocoder(model_dir)
    
    # Load test audio
    wav_path = Path(__file__).parent.parent.parent.parent.parent / "vocoders" / "wavs" / "gt_01.wav"
    waveform, sr = load_audio(wav_path)
    
    # Get mel and f0
    mel = get_mel_spectrogram(waveform, sr)
    f0, voiced = extract_f0_parselmouth(waveform, sr)
    f0 = smooth_f0(f0, voiced)
    
    # Synthesize
    print("  Synthesizing audio...")
    output = vocoder.infer(mel, f0)
    print(f"  ✓ Output: {len(output)} samples ({len(output)/sr:.2f}s)")
    
    # Save output
    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    
    output_path = output_dir / "reconstructed.wav"
    save_audio(output_path, output, sr)
    print(f"  ✓ Saved: {output_path}")
    
    # Test pitch shift
    print("  Testing +4 semitone shift...")
    output_shifted = vocoder.infer_with_pitch_shift(mel, f0, pitch_shift=4.0)
    print(f"  ✓ Shifted output: {len(output_shifted)} samples")
    
    # Save shifted output
    shifted_path = output_dir / "shifted_+4.wav"
    save_audio(shifted_path, output_shifted, sr)
    print(f"  ✓ Saved: {shifted_path}")
    
    # Test -4 semitone shift
    print("  Testing -4 semitone shift...")
    output_down = vocoder.infer_with_pitch_shift(mel, f0, pitch_shift=-4.0)
    down_path = output_dir / "shifted_-4.wav"
    save_audio(down_path, output_down, sr)
    print(f"  ✓ Saved: {down_path}")
    
    print(f"\n  Output files saved to: {output_dir}")
    
    return True


def main():
    print("=" * 60)
    print("Audio Processing Test Suite")
    print("=" * 60)
    
    all_passed = True
    
    if not test_real_audio():
        all_passed = False
    
    if not test_vocoder_synthesis():
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed! ✓")
    else:
        print("Some tests failed! ✗")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
