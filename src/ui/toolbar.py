"""Toolbar widget."""

from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QToolBar, QToolButton, QPushButton,
    QComboBox, QLabel, QSpacerItem, QSizePolicy, QButtonGroup
)
from PyQt6.QtCore import Qt, pyqtSignal, QSize
from PyQt6.QtGui import QIcon, QAction
from typing import Optional
import os


class ToolBar(QToolBar):
    """Main toolbar for the pitch editor."""
    
    # Playback signals
    play_clicked = pyqtSignal()
    pause_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()
    rewind_clicked = pyqtSignal()
    forward_clicked = pyqtSignal()
    loop_toggled = pyqtSignal(bool)
    
    # Tool signals
    tool_changed = pyqtSignal(str)  # "select", "pencil", "line", "cut"
    
    # Edit signals
    undo_clicked = pyqtSignal()
    redo_clicked = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setMovable(False)
        self.setIconSize(QSize(24, 24))
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the toolbar UI."""
        # Playback controls
        self.stop_btn = QToolButton()
        self.stop_btn.setText("■")
        self.stop_btn.setToolTip("Stop")
        self.stop_btn.clicked.connect(self.stop_clicked.emit)
        self.addWidget(self.stop_btn)
        
        self.rewind_btn = QToolButton()
        self.rewind_btn.setText("⏮")
        self.rewind_btn.setToolTip("Rewind")
        self.rewind_btn.clicked.connect(self.rewind_clicked.emit)
        self.addWidget(self.rewind_btn)
        
        self.play_btn = QToolButton()
        self.play_btn.setText("▶")
        self.play_btn.setToolTip("Play")
        self.play_btn.setCheckable(True)
        self.play_btn.clicked.connect(self._on_play_clicked)
        self.addWidget(self.play_btn)
        
        self.forward_btn = QToolButton()
        self.forward_btn.setText("⏭")
        self.forward_btn.setToolTip("Forward")
        self.forward_btn.clicked.connect(self.forward_clicked.emit)
        self.addWidget(self.forward_btn)
        
        self.loop_btn = QToolButton()
        self.loop_btn.setText("🔁")
        self.loop_btn.setToolTip("Loop")
        self.loop_btn.setCheckable(True)
        self.loop_btn.toggled.connect(self.loop_toggled.emit)
        self.addWidget(self.loop_btn)
        
        self.addSeparator()
        
        # Mode label
        self.addWidget(QLabel("Mode:"))
        
        # Tool buttons
        self.tool_group = QButtonGroup(self)
        
        self.select_btn = QToolButton()
        self.select_btn.setText("↕")
        self.select_btn.setToolTip("Pitch Tool (drag to adjust pitch)")
        self.select_btn.setCheckable(True)
        self.select_btn.setChecked(True)
        self.tool_group.addButton(self.select_btn)
        self.addWidget(self.select_btn)
        
        self.pencil_btn = QToolButton()
        self.pencil_btn.setText("✏")
        self.pencil_btn.setToolTip("Pencil Tool (draw pitch curve)")
        self.pencil_btn.setCheckable(True)
        self.tool_group.addButton(self.pencil_btn)
        self.addWidget(self.pencil_btn)
        
        self.line_btn = QToolButton()
        self.line_btn.setText("⟋")
        self.line_btn.setToolTip("Line Tool")
        self.line_btn.setCheckable(True)
        self.tool_group.addButton(self.line_btn)
        self.addWidget(self.line_btn)
        
        self.cut_btn = QToolButton()
        self.cut_btn.setText("✂")
        self.cut_btn.setToolTip("Cut Tool")
        self.cut_btn.setCheckable(True)
        self.tool_group.addButton(self.cut_btn)
        self.addWidget(self.cut_btn)
        
        self.tool_group.buttonClicked.connect(self._on_tool_changed)
        
        self.addSeparator()
        
        # View controls
        self.addWidget(QLabel("View:"))
        
        self.show_pitch_btn = QToolButton()
        self.show_pitch_btn.setText("○")
        self.show_pitch_btn.setToolTip("Show Pitch Curve")
        self.show_pitch_btn.setCheckable(True)
        self.show_pitch_btn.setChecked(True)
        self.addWidget(self.show_pitch_btn)
        
        self.show_notes_btn = QToolButton()
        self.show_notes_btn.setText("♪")
        self.show_notes_btn.setToolTip("Show Notes")
        self.show_notes_btn.setCheckable(True)
        self.show_notes_btn.setChecked(True)
        self.addWidget(self.show_notes_btn)
        
        self.addSeparator()
        
        # Notes button
        self.notes_btn = QPushButton("Notes")
        self.notes_btn.setToolTip("Note editing options")
        self.addWidget(self.notes_btn)
        
        # Edit button
        self.edit_btn = QPushButton("Edit")
        self.edit_btn.setToolTip("Edit menu")
        self.addWidget(self.edit_btn)
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(spacer)
    
    def _on_play_clicked(self, checked: bool):
        """Handle play button click."""
        if checked:
            self.play_clicked.emit()
        else:
            self.pause_clicked.emit()
    
    def _on_tool_changed(self, button: QToolButton):
        """Handle tool selection change."""
        tools = {
            self.select_btn: "select",
            self.pencil_btn: "pencil",
            self.line_btn: "line",
            self.cut_btn: "cut",
        }
        tool = tools.get(button, "select")
        self.tool_changed.emit(tool)
    
    def set_playing(self, playing: bool):
        """Update play button state."""
        self.play_btn.setChecked(playing)
        self.play_btn.setText("⏸" if playing else "▶")
