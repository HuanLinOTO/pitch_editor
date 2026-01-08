"""Test script for basic functionality."""

import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from src.utils.constants import SAMPLE_RATE, HOP_SIZE
        print(f"  ✓ Constants: SAMPLE_RATE={SAMPLE_RATE}, HOP_SIZE={HOP_SIZE}")
    except Exception as e:
        print(f"  ✗ Constants: {e}")
        return False
    
    try:
        from src.utils.config import Config, get_config
        print("  ✓ Config")
    except Exception as e:
        print(f"  ✗ Config: {e}")
        return False
    
    try:
        from src.models import Project, AudioData, Note
        print("  ✓ Models")
    except Exception as e:
        print(f"  ✗ Models: {e}")
        return False
    
    try:
        from src.core import load_audio, get_mel_spectrogram, extract_f0_parselmouth
        print("  ✓ Core audio processor")
    except Exception as e:
        print(f"  ✗ Core audio processor: {e}")
        return False
    
    try:
        from src.core import PCNSFHifiGAN
        print("  ✓ Vocoder")
    except Exception as e:
        print(f"  ✗ Vocoder: {e}")
        return False
    
    return True


def test_audio_processing():
    """Test audio processing functionality."""
    print("\nTesting audio processing...")
    
    import numpy as np
    from src.core import get_mel_spectrogram, extract_f0_parselmouth
    
    # Create a simple sine wave
    sample_rate = 44100
    duration = 1.0
    frequency = 440.0  # A4
    
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    waveform = np.sin(2 * np.pi * frequency * t).astype(np.float32)
    
    # Test mel spectrogram extraction
    try:
        mel = get_mel_spectrogram(waveform, sample_rate)
        print(f"  ✓ Mel spectrogram shape: {mel.shape}")
    except Exception as e:
        print(f"  ✗ Mel spectrogram: {e}")
        return False
    
    # Test F0 extraction
    try:
        f0, voiced = extract_f0_parselmouth(waveform, sample_rate)
        mean_f0 = np.mean(f0[voiced])
        print(f"  ✓ F0 extraction: mean F0 = {mean_f0:.1f} Hz (expected ~440 Hz)")
    except Exception as e:
        print(f"  ✗ F0 extraction: {e}")
        return False
    
    return True


def test_vocoder():
    """Test vocoder loading."""
    print("\nTesting vocoder...")
    
    from pathlib import Path
    from src.core import load_vocoder
    
    model_dir = Path(__file__).parent.parent.parent / "pc_nsf_hifigan_model" / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
    
    if not (model_dir / "model.ckpt").exists():
        print(f"  ⚠ Vocoder model not found at {model_dir}")
        return True  # Not a failure, just not available
    
    try:
        vocoder = load_vocoder(model_dir)
        print(f"  ✓ Vocoder loaded successfully")
        print(f"    Sample rate: {vocoder.sample_rate}")
        print(f"    Hop size: {vocoder.hop_size}")
        print(f"    Pitch controllable: {vocoder.pitch_controllable}")
    except Exception as e:
        print(f"  ✗ Vocoder loading: {e}")
        return False
    
    return True


def test_ui():
    """Test UI can be created."""
    print("\nTesting UI creation...")
    
    try:
        from PyQt6.QtWidgets import QApplication
        from src.ui import MainWindow
        
        # Create app without showing
        app = QApplication.instance()
        if app is None:
            app = QApplication([])
        
        window = MainWindow()
        print("  ✓ MainWindow created successfully")
        
        # Don't show, just verify it can be created
        window.close()
        
    except Exception as e:
        print(f"  ✗ UI creation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


def main():
    """Run all tests."""
    print("=" * 50)
    print("Pitch Editor Test Suite")
    print("=" * 50)
    
    all_passed = True
    
    if not test_imports():
        all_passed = False
    
    if not test_audio_processing():
        all_passed = False
    
    if not test_vocoder():
        all_passed = False
    
    if not test_ui():
        all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("All tests passed! ✓")
    else:
        print("Some tests failed! ✗")
    print("=" * 50)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
