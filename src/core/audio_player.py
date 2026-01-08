"""Audio playback module using sounddevice."""

import logging
import numpy as np
import sounddevice as sd
from typing import Optional, Callable
from threading import Thread, Event
import time

logger = logging.getLogger(__name__)


class AudioPlayer:
    """Real-time audio player with position tracking."""
    
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.waveform: Optional[np.ndarray] = None
        self.position: int = 0  # Current position in samples
        self.is_playing = False
        self.is_paused = False
        
        self._stop_event = Event()
        self._play_thread: Optional[Thread] = None
        self._position_callback: Optional[Callable[[float], None]] = None
        self._finish_callback: Optional[Callable[[], None]] = None
        
        # Stream settings
        self.block_size = 1024
        self._stream: Optional[sd.OutputStream] = None
    
    def set_waveform(self, waveform: np.ndarray, sample_rate: int = None):
        """Set the waveform to play."""
        self.stop()
        self.waveform = waveform.astype(np.float32)
        if sample_rate:
            self.sample_rate = sample_rate
        self.position = 0
    
    def set_position_callback(self, callback: Callable[[float], None]):
        """Set callback for position updates (receives time in seconds)."""
        self._position_callback = callback
    
    def set_finish_callback(self, callback: Callable[[], None]):
        """Set callback for when playback finishes."""
        self._finish_callback = callback
    
    def play(self, start_time: float = None):
        """Start playback from current position or specified time."""
        if self.waveform is None:
            return
        
        if start_time is not None:
            self.position = int(start_time * self.sample_rate)
        
        if self.is_playing and not self.is_paused:
            return
        
        self.is_playing = True
        self.is_paused = False
        self._stop_event.clear()
        
        self._play_thread = Thread(target=self._play_loop, daemon=True)
        self._play_thread.start()
    
    def pause(self):
        """Pause playback."""
        if self.is_playing:
            self.is_paused = True
            self._stop_event.set()
            if self._stream:
                self._stream.stop()
    
    def resume(self):
        """Resume playback after pause."""
        if self.is_paused:
            self.is_paused = False
            self.play()
    
    def stop(self):
        """Stop playback and reset position."""
        self.is_playing = False
        self.is_paused = False
        self._stop_event.set()
        
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        
        if self._play_thread and self._play_thread.is_alive():
            self._play_thread.join(timeout=0.5)
        
        self.position = 0
    
    def seek(self, time: float):
        """Seek to a specific time in seconds."""
        self.position = max(0, min(int(time * self.sample_rate), len(self.waveform) - 1))
        if self._position_callback:
            self._position_callback(time)
    
    def get_position(self) -> float:
        """Get current position in seconds."""
        return self.position / self.sample_rate
    
    def get_duration(self) -> float:
        """Get total duration in seconds."""
        if self.waveform is None:
            return 0.0
        return len(self.waveform) / self.sample_rate
    
    def _play_loop(self):
        """Main playback loop."""
        if self.waveform is None:
            return
        
        def callback(outdata, frames, time_info, status):
            if self._stop_event.is_set():
                raise sd.CallbackStop()
            
            end_pos = min(self.position + frames, len(self.waveform))
            chunk = self.waveform[self.position:end_pos]
            
            if len(chunk) < frames:
                # Pad with zeros at the end
                outdata[:len(chunk), 0] = chunk
                outdata[len(chunk):, 0] = 0
                self._stop_event.set()
            else:
                outdata[:, 0] = chunk
            
            self.position = end_pos
        
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32,
                blocksize=self.block_size,
                callback=callback
            )
            
            self._stream.start()
            
            # Update position callback periodically
            while not self._stop_event.is_set():
                if self._position_callback:
                    try:
                        self._position_callback(self.get_position())
                    except Exception as e:
                        logger.error(f"Position callback error: {e}")
                time.sleep(0.03)  # ~30 fps update
                
                # Check if finished
                if self.position >= len(self.waveform):
                    break
            
            self._stream.stop()
            self._stream.close()
            self._stream = None
            
        except Exception as e:
            logger.error(f"Audio playback error: {e}")
        
        finally:
            self.is_playing = False
            self.is_paused = False
            
            if self.position >= len(self.waveform) - self.block_size:
                # Reached the end
                self.position = 0
                if self._finish_callback:
                    try:
                        self._finish_callback()
                    except Exception as e:
                        logger.error(f"Finish callback error: {e}")


class RealtimeSynthPlayer:
    """Player that synthesizes audio in real-time using vocoder."""
    
    def __init__(self, vocoder, sample_rate: int = 44100, hop_size: int = 512):
        self.vocoder = vocoder
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        
        self.mel: Optional[np.ndarray] = None
        self.f0: Optional[np.ndarray] = None
        self.position: int = 0  # in frames
        self.is_playing = False
        
        self._stop_event = Event()
        self._player = AudioPlayer(sample_rate)
    
    def set_data(self, mel: np.ndarray, f0: np.ndarray):
        """Set mel spectrogram and F0 for synthesis."""
        self.mel = mel
        self.f0 = f0
        self.position = 0
    
    def play_range(self, start_frame: int, end_frame: int, 
                   position_callback: Callable[[float], None] = None,
                   finish_callback: Callable[[], None] = None):
        """Play a specific range by synthesizing it first."""
        if self.mel is None or self.f0 is None:
            return
        
        # Synthesize the range
        mel_slice = self.mel[:, start_frame:end_frame]
        f0_slice = self.f0[start_frame:end_frame]
        
        # Synthesize
        waveform = self.vocoder.infer(mel_slice, f0_slice)
        
        # Play
        self._player.set_waveform(waveform, self.sample_rate)
        if position_callback:
            # Offset the position
            start_time = start_frame * self.hop_size / self.sample_rate
            self._player.set_position_callback(
                lambda t: position_callback(t + start_time)
            )
        if finish_callback:
            self._player.set_finish_callback(finish_callback)
        
        self._player.play()
    
    def stop(self):
        """Stop playback."""
        self._player.stop()
