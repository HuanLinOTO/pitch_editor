"""Pitch ruler widget (left side of piano roll)."""

from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QFont

from ...utils.constants import (
    MIN_MIDI_NOTE, MAX_MIDI_NOTE, NOTE_NAMES,
    COLOR_RULER_BG, COLOR_RULER_TEXT, DEFAULT_PIXELS_PER_SEMITONE
)


class PitchRuler(QWidget):
    """Widget displaying pitch labels on the left side."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixels_per_semitone = DEFAULT_PIXELS_PER_SEMITONE
        self.offset_y = 0.0
        
        self.setFixedWidth(50)
        self.setMinimumHeight(100)
    
    def set_pixels_per_semitone(self, pps: float):
        """Update vertical zoom."""
        self.pixels_per_semitone = pps
        self.update()
    
    def set_offset_y(self, offset: float):
        """Set vertical scroll offset."""
        self.offset_y = offset
        self.update()
    
    def paintEvent(self, event):
        """Paint the pitch ruler."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Background
        painter.fillRect(self.rect(), QColor(COLOR_RULER_BG))
        
        # Draw pitch labels
        font = QFont("Arial", 9)
        painter.setFont(font)
        
        height = self.height()
        width = self.width()
        
        for midi in range(MIN_MIDI_NOTE, MAX_MIDI_NOTE + 1):
            y = self._midi_to_y(midi) - self.offset_y
            
            if y < -20 or y > height + 20:
                continue
            
            note_in_octave = midi % 12
            octave = midi // 12 - 1
            note_name = NOTE_NAMES[note_in_octave]
            
            # Draw line
            if note_in_octave == 0:  # C
                painter.setPen(QPen(QColor("#444444"), 1))
                painter.drawLine(width - 10, int(y), width, int(y))
                
                # Draw note name with octave
                painter.setPen(QPen(QColor(COLOR_RULER_TEXT), 1))
                label = f"{note_name}{octave}"
                painter.drawText(5, int(y + 4), label)
            elif note_in_octave in [2, 4, 5, 7, 9, 11]:  # White keys
                painter.setPen(QPen(QColor("#333333"), 1))
                painter.drawLine(width - 5, int(y), width, int(y))
        
        # Draw border
        painter.setPen(QPen(QColor("#333333"), 1))
        painter.drawLine(width - 1, 0, width - 1, height)
    
    def _midi_to_y(self, midi: float) -> float:
        """Convert MIDI note to Y coordinate."""
        return (MAX_MIDI_NOTE - midi) * self.pixels_per_semitone


class TimeRuler(QWidget):
    """Widget displaying time/beat labels at the top."""
    
    clicked = None  # pyqtSignal would go here for seeking
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pixels_per_second = 100.0
        self.offset_x = 0.0
        self.tempo = 120.0
        self.time_mode = "beats"  # "beats" or "time"
        
        self.setFixedHeight(30)
        self.setMinimumWidth(100)
    
    def set_pixels_per_second(self, pps: float):
        """Update horizontal zoom."""
        self.pixels_per_second = pps
        self.update()
    
    def set_offset_x(self, offset: float):
        """Set horizontal scroll offset."""
        self.offset_x = offset
        self.update()
    
    def set_tempo(self, tempo: float):
        """Set the tempo."""
        self.tempo = tempo
        self.update()
    
    def set_time_mode(self, mode: str):
        """Set display mode ('beats' or 'time')."""
        self.time_mode = mode
        self.update()
    
    def paintEvent(self, event):
        """Paint the time ruler."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Background
        painter.fillRect(self.rect(), QColor(COLOR_RULER_BG))
        
        width = self.width()
        height = self.height()
        
        font = QFont("Arial", 9)
        painter.setFont(font)
        
        if self.time_mode == "beats":
            self._draw_beats(painter, width, height)
        else:
            self._draw_time(painter, width, height)
        
        # Bottom border
        painter.setPen(QPen(QColor("#333333"), 1))
        painter.drawLine(0, height - 1, width, height - 1)
    
    def _draw_beats(self, painter: QPainter, width: int, height: int):
        """Draw beat markers."""
        beat_duration = 60.0 / self.tempo
        
        # Calculate visible range
        start_time = self.offset_x / self.pixels_per_second
        end_time = start_time + width / self.pixels_per_second
        
        start_beat = int(start_time / beat_duration)
        end_beat = int(end_time / beat_duration) + 2
        
        for beat in range(max(0, start_beat), end_beat):
            time = beat * beat_duration
            x = (time - start_time) * self.pixels_per_second
            
            if x < -50 or x > width + 50:
                continue
            
            bar = beat // 4 + 1
            beat_in_bar = beat % 4 + 1
            
            if beat_in_bar == 1:
                # Bar line
                painter.setPen(QPen(QColor("#888888"), 1))
                painter.drawLine(int(x), height - 15, int(x), height)
                
                # Label
                painter.setPen(QPen(QColor(COLOR_RULER_TEXT), 1))
                painter.drawText(int(x + 3), 15, str(bar))
            else:
                # Beat line
                painter.setPen(QPen(QColor("#444444"), 1))
                painter.drawLine(int(x), height - 8, int(x), height)
                
                # Sub-label
                painter.setPen(QPen(QColor("#666666"), 1))
                painter.drawText(int(x + 2), 15, f".{beat_in_bar}")
    
    def _draw_time(self, painter: QPainter, width: int, height: int):
        """Draw time markers."""
        # Calculate visible range
        start_time = self.offset_x / self.pixels_per_second
        end_time = start_time + width / self.pixels_per_second
        
        # Determine tick interval based on zoom
        if self.pixels_per_second > 200:
            tick_interval = 0.1
        elif self.pixels_per_second > 50:
            tick_interval = 0.5
        else:
            tick_interval = 1.0
        
        start_tick = int(start_time / tick_interval)
        end_tick = int(end_time / tick_interval) + 2
        
        for tick in range(max(0, start_tick), end_tick):
            time = tick * tick_interval
            x = (time - start_time) * self.pixels_per_second
            
            if x < -50 or x > width + 50:
                continue
            
            is_second = abs(time - round(time)) < 0.01
            
            if is_second:
                # Second line
                painter.setPen(QPen(QColor("#888888"), 1))
                painter.drawLine(int(x), height - 15, int(x), height)
                
                # Label
                minutes = int(time) // 60
                seconds = int(time) % 60
                painter.setPen(QPen(QColor(COLOR_RULER_TEXT), 1))
                painter.drawText(int(x + 3), 15, f"{minutes}:{seconds:02d}")
            else:
                # Sub-tick line
                painter.setPen(QPen(QColor("#444444"), 1))
                painter.drawLine(int(x), height - 8, int(x), height)
