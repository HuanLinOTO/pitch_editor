"""Configuration management for the Pitch Editor."""

import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    sample_rate: int = 44100
    hop_size: int = 512
    win_size: int = 2048
    n_fft: int = 2048
    num_mels: int = 128
    fmin: int = 40
    fmax: int = 16000


@dataclass
class UIConfig:
    """UI configuration."""
    pixels_per_second: float = 100.0
    pixels_per_semitone: float = 20.0
    show_pitch_curve: bool = True
    show_waveform: bool = True
    theme: str = "dark"
    ui_brightness: float = 0.0


@dataclass
class EditorConfig:
    """Editor configuration."""
    snap_to_grid: bool = True
    grid_division: int = 4  # 1/4 note
    tempo: float = 120.0
    time_signature: tuple = (4, 4)
    reference_pitch: float = 440.0
    chromatic_mode: bool = True


@dataclass
class VocoderConfig:
    """Vocoder configuration."""
    model_path: str = ""
    device: str = "cuda"
    mel_base: str = "e"


@dataclass
class Config:
    """Main configuration container."""
    audio: AudioConfig = None
    ui: UIConfig = None
    editor: EditorConfig = None
    vocoder: VocoderConfig = None
    
    def __post_init__(self):
        if self.audio is None:
            self.audio = AudioConfig()
        if self.ui is None:
            self.ui = UIConfig()
        if self.editor is None:
            self.editor = EditorConfig()
        if self.vocoder is None:
            self.vocoder = VocoderConfig()
    
    def save(self, path: Path):
        """Save configuration to file."""
        data = {
            "audio": asdict(self.audio),
            "ui": asdict(self.ui),
            "editor": asdict(self.editor),
            "vocoder": asdict(self.vocoder),
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> 'Config':
        """Load configuration from file."""
        if not path.exists():
            return cls()
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        config = cls()
        if 'audio' in data:
            config.audio = AudioConfig(**data['audio'])
        if 'ui' in data:
            config.ui = UIConfig(**data['ui'])
        if 'editor' in data:
            config.editor = EditorConfig(**data['editor'])
        if 'vocoder' in data:
            config.vocoder = VocoderConfig(**data['vocoder'])
        
        return config


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        config_path = Path(__file__).parent.parent.parent / "config.json"
        _config = Config.load(config_path)
    return _config


def save_config():
    """Save the current configuration."""
    global _config
    if _config is not None:
        config_path = Path(__file__).parent.parent.parent / "config.json"
        _config.save(config_path)
