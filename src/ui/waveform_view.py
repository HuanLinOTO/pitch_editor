"""Waveform view widget."""

from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import Qt, pyqtSignal, QRectF
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QPainterPath
import numpy as np
from typing import Optional

from ..utils.constants import (
    COLOR_BACKGROUND, COLOR_WAVEFORM, SAMPLE_RATE,
    DEFAULT_PIXELS_PER_SECOND
)
from ..models import Project


class WaveformView(QWidget):
    """Widget for displaying audio waveform."""
    
    cursor_moved = pyqtSignal(float)  # time in seconds
    selection_changed = pyqtSignal(float, float)  # start_time, end_time
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.project: Optional[Project] = None
        self.pixels_per_second = DEFAULT_PIXELS_PER_SECOND
        
        # Display cache
        self._waveform_cache: Optional[np.ndarray] = None
        self._cache_width = 0
        
        # Selection
        self.selection_start: Optional[float] = None
        self.selection_end: Optional[float] = None
        
        # Cursor
        self.cursor_time = 0.0
        
        # View offset (for scrolling)
        self.offset_x = 0.0
        
        self.setMinimumHeight(80)
        self.setMaximumHeight(150)
        self.setMouseTracking(True)
    
    def set_project(self, project: Project):
        """Set the project to display."""
        self.project = project
        self._waveform_cache = None
        self.update()
    
    def set_pixels_per_second(self, pps: float):
        """Update the horizontal zoom."""
        self.pixels_per_second = pps
        self._waveform_cache = None
        self.update()
    
    def set_offset(self, offset_x: float):
        """Set horizontal scroll offset."""
        self.offset_x = offset_x
        self.update()
    
    def set_cursor_time(self, time: float):
        """Set playback cursor position."""
        self.cursor_time = time
        self.update()
    
    def paintEvent(self, event):
        """Paint the waveform."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Background
        painter.fillRect(self.rect(), QColor(COLOR_BACKGROUND))
        
        if self.project is None or len(self.project.audio.waveform) == 0:
            return
        
        # Get waveform data
        waveform = self.project.audio.waveform
        sample_rate = self.project.audio.sample_rate
        duration = len(waveform) / sample_rate
        
        # Calculate visible range
        width = self.width()
        height = self.height()
        
        # Draw selection
        if self.selection_start is not None and self.selection_end is not None:
            sel_x1 = (self.selection_start - self.offset_x / self.pixels_per_second) * self.pixels_per_second
            sel_x2 = (self.selection_end - self.offset_x / self.pixels_per_second) * self.pixels_per_second
            painter.fillRect(
                QRectF(sel_x1, 0, sel_x2 - sel_x1, height),
                QColor(100, 100, 255, 50)
            )
        
        # Draw waveform
        self._draw_waveform(painter, waveform, sample_rate, width, height)
        
        # Draw center line
        painter.setPen(QPen(QColor("#444444"), 1))
        painter.drawLine(0, height // 2, width, height // 2)
        
        # Draw cursor
        cursor_x = (self.cursor_time - self.offset_x / self.pixels_per_second) * self.pixels_per_second
        if 0 <= cursor_x <= width:
            painter.setPen(QPen(QColor("#ff0000"), 2))
            painter.drawLine(int(cursor_x), 0, int(cursor_x), height)
    
    def _draw_waveform(self, painter: QPainter, waveform: np.ndarray, 
                       sample_rate: int, width: int, height: int):
        """Draw the waveform."""
        # Calculate samples per pixel
        visible_duration = width / self.pixels_per_second
        start_time = self.offset_x / self.pixels_per_second
        end_time = start_time + visible_duration
        
        start_sample = max(0, int(start_time * sample_rate))
        end_sample = min(len(waveform), int(end_time * sample_rate))
        
        if end_sample <= start_sample:
            return
        
        visible_samples = end_sample - start_sample
        samples_per_pixel = max(1, visible_samples // width)
        
        # Downsample for display
        path = QPainterPath()
        center_y = height / 2
        
        for x in range(width):
            sample_start = start_sample + int(x * samples_per_pixel)
            sample_end = min(sample_start + samples_per_pixel, len(waveform))
            
            if sample_start >= len(waveform):
                break
            
            chunk = waveform[sample_start:sample_end]
            if len(chunk) == 0:
                continue
            
            # Get min/max for this pixel column
            min_val = np.min(chunk)
            max_val = np.max(chunk)
            
            y_min = center_y - min_val * center_y * 0.9
            y_max = center_y - max_val * center_y * 0.9
            
            if x == 0:
                path.moveTo(x, y_min)
            path.lineTo(x, y_min)
            path.lineTo(x, y_max)
        
        painter.setPen(QPen(QColor(COLOR_WAVEFORM), 1))
        painter.drawPath(path)
    
    def mousePressEvent(self, event):
        """Handle mouse press for selection."""
        if event.button() == Qt.MouseButton.LeftButton:
            time = self.offset_x / self.pixels_per_second + event.pos().x() / self.pixels_per_second
            self.selection_start = time
            self.selection_end = time
            self.update()
    
    def mouseMoveEvent(self, event):
        """Handle mouse move for selection."""
        time = self.offset_x / self.pixels_per_second + event.pos().x() / self.pixels_per_second
        self.cursor_moved.emit(time)
        
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.selection_end = time
            self.update()
    
    def mouseReleaseEvent(self, event):
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self.selection_start is not None and self.selection_end is not None:
                # Normalize selection
                start = min(self.selection_start, self.selection_end)
                end = max(self.selection_start, self.selection_end)
                self.selection_start = start
                self.selection_end = end
                self.selection_changed.emit(start, end)
