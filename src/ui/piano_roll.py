"""Piano Roll widget for pitch editing."""

import logging
from PyQt6.QtWidgets import (
    QWidget, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsPathItem, QGraphicsLineItem, QGraphicsTextItem,
    QApplication, QMenu
)
from PyQt6.QtCore import Qt, QRectF, QPointF, pyqtSignal, QLineF
from PyQt6.QtGui import (
    QPainter, QPen, QBrush, QColor, QPainterPath, QFont,
    QWheelEvent, QMouseEvent, QKeyEvent, QTransform
)
import numpy as np
from typing import Optional, List, Tuple

from ..utils.constants import (
    MIN_MIDI_NOTE, MAX_MIDI_NOTE, NOTE_NAMES, NOTE_COLORS,
    COLOR_BACKGROUND, COLOR_GRID, COLOR_GRID_BAR, COLOR_PITCH_CURVE,
    COLOR_NOTE_NORMAL, COLOR_NOTE_SELECTED, COLOR_NOTE_HOVER,
    DEFAULT_PIXELS_PER_SECOND, DEFAULT_PIXELS_PER_SEMITONE,
    MIN_PIXELS_PER_SECOND, MAX_PIXELS_PER_SECOND,
    MIN_PIXELS_PER_SEMITONE, MAX_PIXELS_PER_SEMITONE,
    HOP_SIZE, SAMPLE_RATE
)
from ..models import Note, Project

logger = logging.getLogger(__name__)


class NoteItem(QGraphicsRectItem):
    """Graphical item representing a note in the piano roll."""
    
    def __init__(self, note: Note, scene: 'PianoRollScene', parent=None):
        super().__init__(parent)
        self.note = note
        self.scene_ref = scene
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsMovable, False)  # We handle movement manually
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        
        self._dragging = False
        self._drag_start_pos = QPointF()
        self._original_pitch_offset = 0.0
        self._original_y = 0.0
        
        self.update_appearance()
    
    def update_appearance(self):
        """Update the visual appearance based on note state."""
        midi_note = int(self.note.adjusted_midi_note) % 12
        base_color = NOTE_COLORS.get(midi_note, COLOR_NOTE_NORMAL)
        
        if self.note.selected:
            color = QColor(COLOR_NOTE_SELECTED)
        else:
            color = QColor(base_color)
        
        self.setBrush(QBrush(color))
        self.setPen(QPen(color.darker(120), 1))
    
    def hoverEnterEvent(self, event):
        if not self.note.selected:
            self.setBrush(QBrush(QColor(COLOR_NOTE_HOVER)))
        super().hoverEnterEvent(event)
    
    def hoverLeaveEvent(self, event):
        self.update_appearance()
        super().hoverLeaveEvent(event)
    
    def mousePressEvent(self, event):
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                self._dragging = True
                self._drag_start_pos = event.scenePos()
                self._original_pitch_offset = self.note.pitch_offset
                self._original_y = self.rect().y()
                
                # Select this note
                self.note.selected = True
                self.update_appearance()
                if self.scene_ref:
                    self.scene_ref.note_selected.emit(self.note)
            super().mousePressEvent(event)
        except Exception as e:
            logger.error(f"Error in NoteItem.mousePressEvent: {e}")
    
    def mouseMoveEvent(self, event):
        try:
            if self._dragging and self.scene_ref:
                # Calculate vertical movement in semitones
                delta_y = event.scenePos().y() - self._drag_start_pos.y()
                delta_semitones = -delta_y / self.scene_ref.pixels_per_semitone
                
                # Update note pitch offset
                self.note.pitch_offset = self._original_pitch_offset + delta_semitones
                
                # Update visual position
                new_y = self._original_y + delta_y
                rect = self.rect()
                self.setRect(rect.x(), new_y, rect.width(), rect.height())
                
                # Emit signal
                self.scene_ref.pitch_edited.emit()
            else:
                super().mouseMoveEvent(event)
        except Exception as e:
            logger.error(f"Error in NoteItem.mouseMoveEvent: {e}")
    
    def mouseReleaseEvent(self, event):
        try:
            was_dragging = self._dragging
            self._dragging = False
            
            if was_dragging and self.scene_ref:
                # Schedule scene rebuild after event processing is done
                # This avoids deleting the item while it's still processing events
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(0, self.scene_ref.rebuild_scene)
            else:
                super().mouseReleaseEvent(event)
        except Exception as e:
            logger.error(f"Error in NoteItem.mouseReleaseEvent: {e}")


class PitchCurveItem(QGraphicsPathItem):
    """Graphical item for the pitch curve within a note."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPen(QPen(QColor(COLOR_PITCH_CURVE), 1.5))
        self.setZValue(10)  # Above note rectangles


class PianoRollScene(QGraphicsScene):
    """Scene for the piano roll view."""
    
    note_selected = pyqtSignal(Note)
    note_moved = pyqtSignal(Note, float, int)  # note, new_midi, new_frame
    pitch_edited = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.project: Optional[Project] = None
        self.pixels_per_second = DEFAULT_PIXELS_PER_SECOND
        self.pixels_per_semitone = DEFAULT_PIXELS_PER_SEMITONE
        
        # Items
        self.note_items: List[NoteItem] = []
        self.pitch_curve_items: List[PitchCurveItem] = []
        self.grid_lines: List[QGraphicsLineItem] = []
        
        # Selection
        self.selected_notes: List[Note] = []
        
        self.setBackgroundBrush(QBrush(QColor(COLOR_BACKGROUND)))
    
    def set_project(self, project: Project):
        """Set the project to display."""
        self.project = project
        self.rebuild_scene()
    
    def rebuild_scene(self):
        """Rebuild the entire scene."""
        self.clear()
        self.note_items.clear()
        self.pitch_curve_items.clear()
        self.grid_lines.clear()
        self.cursor_line = None  # Clear cursor line reference since scene is cleared
        
        if self.project is None:
            return
        
        # Calculate scene dimensions
        duration = self.project.audio.duration
        width = duration * self.pixels_per_second
        height = (MAX_MIDI_NOTE - MIN_MIDI_NOTE) * self.pixels_per_semitone
        
        self.setSceneRect(0, 0, max(width, 1000), height)
        
        # Draw grid
        self._draw_grid()
        
        # Draw notes
        self._draw_notes()
        
        # Draw pitch curves
        self._draw_pitch_curves()
    
    def _draw_grid(self):
        """Draw the background grid."""
        if self.project is None:
            return
        
        duration = self.project.audio.duration
        width = duration * self.pixels_per_second
        height = (MAX_MIDI_NOTE - MIN_MIDI_NOTE) * self.pixels_per_semitone
        
        # Horizontal lines (pitch)
        pen_normal = QPen(QColor(COLOR_GRID), 0.5)
        pen_bar = QPen(QColor(COLOR_GRID_BAR), 1)
        
        for midi in range(MIN_MIDI_NOTE, MAX_MIDI_NOTE + 1):
            y = self._midi_to_y(midi)
            note_in_octave = midi % 12
            
            if note_in_octave == 0:  # C
                pen = pen_bar
            else:
                pen = pen_normal
            
            line = self.addLine(0, y, width, y, pen)
            self.grid_lines.append(line)
        
        # Vertical lines (time)
        tempo = self.project.tempo
        beat_duration = 60.0 / tempo  # seconds per beat
        
        beat = 0
        while beat * beat_duration < duration:
            x = beat * beat_duration * self.pixels_per_second
            
            if beat % 4 == 0:  # Bar line
                pen = pen_bar
            else:
                pen = pen_normal
            
            line = self.addLine(x, 0, x, height, pen)
            self.grid_lines.append(line)
            beat += 1
    
    def _draw_notes(self):
        """Draw note rectangles."""
        if self.project is None:
            return
        
        for note in self.project.notes:
            item = self._create_note_item(note)
            self.addItem(item)
            self.note_items.append(item)
    
    def _create_note_item(self, note: Note) -> NoteItem:
        """Create a note item."""
        # Calculate position
        start_time = note.start_frame * HOP_SIZE / SAMPLE_RATE
        end_time = note.end_frame * HOP_SIZE / SAMPLE_RATE
        
        x = start_time * self.pixels_per_second
        width = (end_time - start_time) * self.pixels_per_second
        y = self._midi_to_y(note.adjusted_midi_note)
        height = self.pixels_per_semitone
        
        item = NoteItem(note, self)
        item.setRect(QRectF(x, y - height / 2, width, height))
        
        return item
    
    def _draw_pitch_curves(self):
        """Draw pitch variation curves within notes - white line showing actual pitch."""
        if self.project is None:
            return
        
        f0 = self.project.audio.f0
        if len(f0) == 0:
            return
        
        # Convert F0 to MIDI
        from ..core.pitch_detector import f0_to_midi
        midi_values = f0_to_midi(f0)
        
        # White pen for pitch curve (like Melodyne)
        curve_pen = QPen(QColor("#FFFFFF"), 1.5)
        curve_pen.setCosmetic(True)  # Constant width regardless of zoom
        
        # Create path for continuous pitch curve within each note
        for note in self.project.notes:
            if note.duration_frames < 2:
                continue
            
            path = QPainterPath()
            first_point = True
            
            for i in range(note.start_frame, min(note.end_frame, len(midi_values))):
                if np.isnan(midi_values[i]) or midi_values[i] <= 0:
                    first_point = True
                    continue
                
                time = i * HOP_SIZE / SAMPLE_RATE
                x = time * self.pixels_per_second
                
                # Original pitch value (not snapped to note)
                midi = midi_values[i] + note.pitch_offset + self.project.global_pitch_offset
                y = self._midi_to_y(midi)
                
                if first_point:
                    path.moveTo(x, y)
                    first_point = False
                else:
                    path.lineTo(x, y)
            
            if not path.isEmpty():
                curve_item = PitchCurveItem()
                curve_item.setPath(path)
                curve_item.setPen(curve_pen)
                self.addItem(curve_item)
                self.pitch_curve_items.append(curve_item)
    
    def _midi_to_y(self, midi: float) -> float:
        """Convert MIDI note to Y coordinate."""
        return (MAX_MIDI_NOTE - midi) * self.pixels_per_semitone
    
    def _y_to_midi(self, y: float) -> float:
        """Convert Y coordinate to MIDI note."""
        return MAX_MIDI_NOTE - y / self.pixels_per_semitone
    
    def _x_to_time(self, x: float) -> float:
        """Convert X coordinate to time in seconds."""
        return x / self.pixels_per_second
    
    def _time_to_x(self, time: float) -> float:
        """Convert time in seconds to X coordinate."""
        return time * self.pixels_per_second
    
    def update_zoom(self, pixels_per_second: float, pixels_per_semitone: float):
        """Update zoom levels."""
        self.pixels_per_second = pixels_per_second
        self.pixels_per_semitone = pixels_per_semitone
        self.rebuild_scene()


class PianoRollView(QGraphicsView):
    """View widget for the piano roll."""
    
    zoom_changed = pyqtSignal(float, float)  # pixels_per_second, pixels_per_semitone
    cursor_moved = pyqtSignal(float)  # time in seconds
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.scene_ = PianoRollScene(self)
        self.setScene(self.scene_)
        
        # View settings
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        
        # Enable viewport updates for smooth rendering
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)
        
        # Zoom parameters
        self.pixels_per_second = DEFAULT_PIXELS_PER_SECOND
        self.pixels_per_semitone = DEFAULT_PIXELS_PER_SEMITONE
        
        # Playback cursor
        self.cursor_time = 0.0
        self.cursor_line: Optional[QGraphicsLineItem] = None
    
    def set_project(self, project: Project):
        """Set the project to display."""
        self.scene_.set_project(project)
        self._update_cursor()
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle zoom with mouse wheel."""
        modifiers = event.modifiers()
        delta = event.angleDelta().y()
        
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            # Horizontal zoom (time)
            factor = 1.1 if delta > 0 else 0.9
            self.pixels_per_second = np.clip(
                self.pixels_per_second * factor,
                MIN_PIXELS_PER_SECOND,
                MAX_PIXELS_PER_SECOND
            )
            self.scene_.update_zoom(self.pixels_per_second, self.pixels_per_semitone)
            self.zoom_changed.emit(self.pixels_per_second, self.pixels_per_semitone)
        elif modifiers & Qt.KeyboardModifier.ShiftModifier:
            # Vertical zoom (pitch)
            factor = 1.1 if delta > 0 else 0.9
            self.pixels_per_semitone = np.clip(
                self.pixels_per_semitone * factor,
                MIN_PIXELS_PER_SEMITONE,
                MAX_PIXELS_PER_SEMITONE
            )
            self.scene_.update_zoom(self.pixels_per_second, self.pixels_per_semitone)
            self.zoom_changed.emit(self.pixels_per_second, self.pixels_per_semitone)
        else:
            # Normal scroll
            super().wheelEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Track cursor position."""
        pos = self.mapToScene(event.pos())
        time = pos.x() / self.pixels_per_second
        self.cursor_moved.emit(time)
        super().mouseMoveEvent(event)
    
    def set_cursor_time(self, time: float):
        """Set the playback cursor position."""
        self.cursor_time = time
        self._update_cursor()
    
    def _update_cursor(self):
        """Update the cursor line position."""
        # Safely remove old cursor line
        try:
            if self.cursor_line is not None:
                # Check if cursor_line still belongs to our scene
                item_scene = self.cursor_line.scene()
                if item_scene is not None and item_scene == self.scene_:
                    self.scene_.removeItem(self.cursor_line)
                self.cursor_line = None
        except RuntimeError:
            # Object already deleted
            self.cursor_line = None
        
        x = self.cursor_time * self.pixels_per_second
        height = self.scene_.sceneRect().height()
        if height <= 0:
            height = 1000  # Default height
        
        pen = QPen(QColor("#ff0000"), 2)
        self.cursor_line = self.scene_.addLine(x, 0, x, height, pen)
        self.cursor_line.setZValue(100)
    
    def center_on_time(self, time: float):
        """Center the view on a specific time."""
        x = time * self.pixels_per_second
        self.centerOn(x, self.sceneRect().height() / 2)
