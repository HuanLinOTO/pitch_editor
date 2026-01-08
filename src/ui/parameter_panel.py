"""Parameter panel widget."""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QSpinBox,
    QDoubleSpinBox, QGroupBox, QComboBox, QCheckBox, QPushButton,
    QFormLayout, QFrame
)
from PyQt6.QtCore import Qt, pyqtSignal
from typing import Optional

from ..models import Project


class ParameterPanel(QWidget):
    """Right-side parameter panel."""
    
    # Signals
    tempo_changed = pyqtSignal(float)
    time_signature_changed = pyqtSignal(int, int)
    grid_changed = pyqtSignal(int)
    snap_changed = pyqtSignal(bool)
    
    pitch_changed = pyqtSignal(float)  # semitones
    formant_changed = pyqtSignal(float)  # semitones
    volume_changed = pyqtSignal(float)  # dB
    pan_changed = pyqtSignal(float)  # -1 to 1
    
    chromatic_changed = pyqtSignal(bool)
    scale_changed = pyqtSignal(str, str)  # root, scale_type
    reference_pitch_changed = pyqtSignal(float)
    
    preview_requested = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: Optional[Project] = None
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        # Time settings
        time_group = QGroupBox("Time")
        time_layout = QFormLayout(time_group)
        
        # Beat/Time toggle
        self.time_mode_combo = QComboBox()
        self.time_mode_combo.addItems(["Beats", "Time"])
        time_layout.addRow("Display:", self.time_mode_combo)
        
        # Tempo
        self.tempo_spin = QDoubleSpinBox()
        self.tempo_spin.setRange(20, 300)
        self.tempo_spin.setValue(120)
        self.tempo_spin.setSuffix(" BPM")
        self.tempo_spin.valueChanged.connect(self._on_tempo_changed)
        time_layout.addRow("Tempo:", self.tempo_spin)
        
        # Time signature
        sig_layout = QHBoxLayout()
        self.beat_spin = QSpinBox()
        self.beat_spin.setRange(1, 16)
        self.beat_spin.setValue(4)
        sig_layout.addWidget(self.beat_spin)
        sig_layout.addWidget(QLabel("/"))
        self.beat_value_spin = QSpinBox()
        self.beat_value_spin.setRange(1, 16)
        self.beat_value_spin.setValue(4)
        sig_layout.addWidget(self.beat_value_spin)
        time_layout.addRow("Beat:", sig_layout)
        
        # Grid
        self.grid_combo = QComboBox()
        self.grid_combo.addItems(["1/1", "1/2", "1/4", "1/8", "1/16", "1/32"])
        self.grid_combo.setCurrentIndex(2)
        time_layout.addRow("Grid:", self.grid_combo)
        
        # Snap
        self.snap_check = QCheckBox("Snap Cycle")
        self.snap_check.setChecked(True)
        time_layout.addRow("", self.snap_check)
        
        layout.addWidget(time_group)
        
        # Pitch settings
        pitch_group = QGroupBox("Pitch")
        pitch_layout = QFormLayout(pitch_group)
        
        # Mode
        mode_layout = QHBoxLayout()
        self.chromatic_check = QCheckBox("Chromatic")
        self.chromatic_check.setChecked(True)
        self.scale_check = QCheckBox("Scale")
        mode_layout.addWidget(self.chromatic_check)
        mode_layout.addWidget(self.scale_check)
        pitch_layout.addRow("", mode_layout)
        
        # Reference pitch
        ref_layout = QHBoxLayout()
        ref_layout.addWidget(QLabel("Reference (A4):"))
        self.reference_spin = QSpinBox()
        self.reference_spin.setRange(400, 480)
        self.reference_spin.setValue(440)
        self.reference_spin.setSuffix(" Hz")
        ref_layout.addWidget(self.reference_spin)
        pitch_layout.addRow("", ref_layout)
        
        # Scale selection
        scale_layout = QHBoxLayout()
        self.root_combo = QComboBox()
        self.root_combo.addItems(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])
        scale_layout.addWidget(self.root_combo)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(["Major", "Minor", "Dorian", "Phrygian", "Lydian", "Mixolydian"])
        scale_layout.addWidget(self.scale_combo)
        pitch_layout.addRow("Scale:", scale_layout)
        
        # Show detected scales button
        self.detect_scale_btn = QPushButton("Show Detected Scales")
        pitch_layout.addRow("", self.detect_scale_btn)
        
        # Options
        self.show_colors_check = QCheckBox("Show Scale Colors")
        pitch_layout.addRow("", self.show_colors_check)
        
        self.snap_semitones_check = QCheckBox("Snap To Semitones")
        pitch_layout.addRow("", self.snap_semitones_check)
        
        # Double click snap
        dbl_layout = QHBoxLayout()
        dbl_layout.addWidget(QLabel("Double Click Snap:"))
        self.dbl_click_combo = QComboBox()
        self.dbl_click_combo.addItems(["Pitch Center", "Note Center", "Off"])
        dbl_layout.addWidget(self.dbl_click_combo)
        pitch_layout.addRow("", dbl_layout)
        
        layout.addWidget(pitch_group)
        
        # Main Voice settings
        voice_group = QGroupBox("Main Voice")
        voice_layout = QFormLayout(voice_group)
        
        # Pitch adjustment
        self.pitch_slider = self._create_labeled_slider(-24, 24, 0, " st")
        self.pitch_slider.valueChanged.connect(self._on_pitch_changed)
        voice_layout.addRow("Pitch:", self.pitch_slider)
        
        # Formant adjustment
        self.formant_slider = self._create_labeled_slider(-12, 12, 0, " st")
        self.formant_slider.valueChanged.connect(self._on_formant_changed)
        voice_layout.addRow("Formants:", self.formant_slider)
        
        # Volume adjustment
        self.volume_slider = self._create_labeled_slider(0, 200, 100, " %")
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        voice_layout.addRow("Volume:", self.volume_slider)
        
        # Pan adjustment
        self.pan_slider = self._create_labeled_slider(-100, 100, 0, "")
        self.pan_slider.valueChanged.connect(self._on_pan_changed)
        voice_layout.addRow("Pan:", self.pan_slider)
        
        layout.addWidget(voice_group)
        
        # UI settings
        ui_group = QGroupBox("UI")
        ui_layout = QFormLayout(ui_group)
        
        self.brightness_slider = self._create_labeled_slider(-100, 100, 0, " %")
        ui_layout.addRow("Brightness:", self.brightness_slider)
        
        layout.addWidget(ui_group)
        
        # Preview button
        self.preview_btn = QPushButton("Set Preview-Sound / Auto-Cycle")
        self.preview_btn.clicked.connect(self.preview_requested.emit)
        layout.addWidget(self.preview_btn)
        
        layout.addStretch()
        
        # Set fixed width
        self.setFixedWidth(280)
    
    def _create_labeled_slider(self, min_val: int, max_val: int, 
                               default: int, suffix: str) -> QWidget:
        """Create a slider with value label."""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(default)
        
        label = QLabel(f"{default}{suffix}")
        label.setMinimumWidth(50)
        
        def update_label(value):
            label.setText(f"{value}{suffix}")
        
        slider.valueChanged.connect(update_label)
        
        layout.addWidget(slider)
        layout.addWidget(label)
        
        widget.slider = slider
        widget.label = label
        widget.valueChanged = slider.valueChanged
        
        return widget
    
    def set_project(self, project: Project):
        """Set the project."""
        self.project = project
        self._update_from_project()
    
    def _update_from_project(self):
        """Update UI from project values."""
        if self.project is None:
            return
        
        self.tempo_spin.setValue(self.project.tempo)
        self.pitch_slider.slider.setValue(int(self.project.global_pitch_offset))
        self.formant_slider.slider.setValue(int(self.project.formant_shift))
        self.volume_slider.slider.setValue(int((10 ** (self.project.volume / 20)) * 100))
        self.pan_slider.slider.setValue(int(self.project.pan * 100))
    
    def _on_tempo_changed(self, value: float):
        if self.project:
            self.project.tempo = value
        self.tempo_changed.emit(value)
    
    def _on_pitch_changed(self, value: int):
        if self.project:
            self.project.global_pitch_offset = float(value)
        self.pitch_changed.emit(float(value))
    
    def _on_formant_changed(self, value: int):
        if self.project:
            self.project.formant_shift = float(value)
        self.formant_changed.emit(float(value))
    
    def _on_volume_changed(self, value: int):
        # Convert percentage to dB
        if value > 0:
            db = 20 * np.log10(value / 100)
        else:
            db = -60
        if self.project:
            self.project.volume = db
        self.volume_changed.emit(db)
    
    def _on_pan_changed(self, value: int):
        pan = value / 100.0
        if self.project:
            self.project.pan = pan
        self.pan_changed.emit(pan)


# Need numpy for volume calculation
import numpy as np
