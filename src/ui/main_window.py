"""Main window for the Pitch Editor application."""

import os
import sys
import logging
import traceback
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QFileDialog,
    QMessageBox,
    QProgressDialog,
    QApplication,
    QMenuBar,
    QMenu,
    QStatusBar,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QObject
from PyQt6.QtGui import QAction, QKeySequence
import numpy as np

from .toolbar import ToolBar
from .piano_roll import PianoRollView
from .waveform_view import WaveformView
from .parameter_panel import ParameterPanel
from .widgets import PitchRuler, TimeRuler
from ..models import Project, AudioData, Note
from ..core import (
    load_audio,
    save_audio,
    get_mel_spectrogram,
    extract_f0_parselmouth,
    smooth_f0,
    segment_notes,
    load_vocoder,
    frames_to_seconds,
    AudioPlayer,
    RealtimeSynthPlayer,
)
from ..utils.constants import SAMPLE_RATE, HOP_SIZE

logger = logging.getLogger(__name__)


class AudioProcessWorker(QObject):
    """Worker for background audio processing."""

    finished = pyqtSignal(object)  # AudioData
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def run(self):
        try:
            # Load audio
            self.progress.emit(10, "Loading audio...")
            waveform, sr = load_audio(self.file_path)

            # Extract mel spectrogram
            self.progress.emit(30, "Extracting mel spectrogram...")
            mel = get_mel_spectrogram(waveform, sr)

            # Extract F0
            self.progress.emit(50, "Detecting pitch...")
            f0, voiced_mask = extract_f0_parselmouth(waveform, sr)

            # Smooth F0
            self.progress.emit(70, "Smoothing pitch curve...")
            f0 = smooth_f0(f0, voiced_mask)

            # Create AudioData
            audio_data = AudioData(
                waveform=waveform,
                sample_rate=sr,
                mel_spectrogram=mel,
                f0=f0,
                voiced_mask=voiced_mask,
            )

            self.progress.emit(100, "Done!")
            self.finished.emit(audio_data)

        except Exception as e:
            self.error.emit(str(e))


class SynthesisWorker(QObject):
    """Worker for audio synthesis."""

    finished = pyqtSignal(object)  # waveform
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, vocoder, mel: np.ndarray, f0: np.ndarray):
        super().__init__()
        self.vocoder = vocoder
        self.mel = mel
        self.f0 = f0

    def run(self):
        print("SynthesisWorker: Running synthesis")
        try:
            self.progress.emit(50, "Synthesizing audio...")
            print("SynthesisWorker: Starting inference")
            waveform = self.vocoder.infer(self.mel, self.f0)
            self.progress.emit(100, "Done!")
            self.finished.emit(waveform)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.project: Optional[Project] = None
        self.vocoder = None
        self.vocoder_loaded = False

        # Audio player
        self.audio_player = AudioPlayer(SAMPLE_RATE)
        self.audio_player.set_position_callback(self._on_player_position)
        self.audio_player.set_finish_callback(self._on_player_finished)

        # Synth player for preview
        self.synth_player: Optional[RealtimeSynthPlayer] = None

        # Playback state
        self.is_playing = False
        self.playback_position = 0.0  # seconds
        self._pending_scene_rebuild = False  # Flag for deferred scene rebuild

        # Position update timer (for UI updates when playing)
        self.position_timer = QTimer()
        self.position_timer.timeout.connect(self._on_position_update)

        # Workers
        self.process_thread: Optional[QThread] = None
        self.synth_thread: Optional[QThread] = None

        self._setup_ui()
        self._setup_menus()
        self._connect_signals()

        # Load vocoder
        self._load_vocoder()

        self.setWindowTitle("Pitch Editor - Untitled")
        self.resize(1400, 900)

    def _setup_ui(self):
        """Set up the main UI."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left side: Editor area
        editor_widget = QWidget()
        editor_layout = QVBoxLayout(editor_widget)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        editor_layout.setSpacing(0)

        # Toolbar
        self.toolbar = ToolBar()
        editor_layout.addWidget(self.toolbar)

        # Time ruler
        self.time_ruler = TimeRuler()

        # Piano roll area with pitch ruler
        piano_area = QWidget()
        piano_layout = QHBoxLayout(piano_area)
        piano_layout.setContentsMargins(0, 0, 0, 0)
        piano_layout.setSpacing(0)

        # Pitch ruler
        self.pitch_ruler = PitchRuler()
        piano_layout.addWidget(self.pitch_ruler)

        # Piano roll
        self.piano_roll = PianoRollView()
        piano_layout.addWidget(self.piano_roll)

        # Vertical splitter for piano roll and waveform
        splitter = QSplitter(Qt.Orientation.Vertical)

        # Top: time ruler + piano area
        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)

        # Time ruler row (with spacer for pitch ruler)
        time_ruler_row = QHBoxLayout()
        time_ruler_row.setContentsMargins(0, 0, 0, 0)
        time_ruler_row.setSpacing(0)

        ruler_spacer = QWidget()
        ruler_spacer.setFixedWidth(50)  # Same as pitch ruler
        time_ruler_row.addWidget(ruler_spacer)
        time_ruler_row.addWidget(self.time_ruler)

        top_layout.addLayout(time_ruler_row)
        top_layout.addWidget(piano_area)

        splitter.addWidget(top_widget)

        # Bottom: waveform view
        self.waveform_view = WaveformView()
        splitter.addWidget(self.waveform_view)

        splitter.setSizes([700, 100])

        editor_layout.addWidget(splitter)

        main_layout.addWidget(editor_widget)

        # Right side: Parameter panel
        self.param_panel = ParameterPanel()
        main_layout.addWidget(self.param_panel)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _setup_menus(self):
        """Set up the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")

        open_action = QAction("Open...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._on_open)
        file_menu.addAction(open_action)

        save_action = QAction("Save", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self._on_save)
        file_menu.addAction(save_action)

        export_action = QAction("Export Audio...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self._on_export)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = menubar.addMenu("Edit")

        undo_action = QAction("Undo", self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        edit_menu.addAction(undo_action)

        redo_action = QAction("Redo", self)
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        edit_menu.addAction(redo_action)

        edit_menu.addSeparator()

        select_all_action = QAction("Select All", self)
        select_all_action.setShortcut(QKeySequence.StandardKey.SelectAll)
        edit_menu.addAction(select_all_action)

        # View menu
        view_menu = menubar.addMenu("View")

        zoom_in_action = QAction("Zoom In", self)
        zoom_in_action.setShortcut(QKeySequence.StandardKey.ZoomIn)
        view_menu.addAction(zoom_in_action)

        zoom_out_action = QAction("Zoom Out", self)
        zoom_out_action.setShortcut(QKeySequence.StandardKey.ZoomOut)
        view_menu.addAction(zoom_out_action)

        # Help menu
        help_menu = menubar.addMenu("Help")

        about_action = QAction("About", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    def _connect_signals(self):
        """Connect signals."""
        # Toolbar
        self.toolbar.play_clicked.connect(self._on_play)
        self.toolbar.pause_clicked.connect(self._on_pause)
        self.toolbar.stop_clicked.connect(self._on_stop)
        self.toolbar.rewind_clicked.connect(self._on_rewind)
        self.toolbar.forward_clicked.connect(self._on_forward)

        # Parameter panel
        self.param_panel.pitch_changed.connect(self._on_pitch_changed)
        self.param_panel.preview_requested.connect(self._on_preview)
        self.param_panel.tempo_changed.connect(self._on_tempo_changed)

        # Piano roll
        self.piano_roll.zoom_changed.connect(self._on_zoom_changed)

        # Sync scroll
        self.piano_roll.horizontalScrollBar().valueChanged.connect(
            self._on_horizontal_scroll
        )
        self.piano_roll.verticalScrollBar().valueChanged.connect(
            self._on_vertical_scroll
        )

    def _load_vocoder(self):
        """Load the vocoder model."""
        # Look for model in common locations
        possible_paths = [
            Path(__file__).parent.parent.parent.parent
            / "pc_nsf_hifigan_model"
            / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02",
            Path(__file__).parent.parent.parent / "models",
            Path.home() / ".pitch_editor" / "models",
        ]

        for model_dir in possible_paths:
            model_path = model_dir / "model.ckpt"
            if model_path.exists():
                try:
                    self.vocoder = load_vocoder(model_dir)
                    self.vocoder_loaded = True
                    # Initialize synth player
                    self.synth_player = RealtimeSynthPlayer(
                        self.vocoder, SAMPLE_RATE, HOP_SIZE
                    )
                    self.status_bar.showMessage(f"Vocoder loaded from {model_dir}")
                    return
                except Exception as e:
                    print(f"Failed to load vocoder from {model_dir}: {e}")

        self.status_bar.showMessage(
            "Warning: Vocoder not loaded. Export will not work."
        )

    def _on_open(self):
        """Open audio file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg);;All Files (*)",
        )

        if not file_path:
            return

        self._load_audio_file(file_path)

    def _load_audio_file(self, file_path: str):
        """Load an audio file in background."""
        # Show progress dialog
        self._progress = QProgressDialog("Loading audio...", "Cancel", 0, 100, self)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(0)
        self._progress.show()

        # Create worker and thread
        self.process_thread = QThread()
        self._worker = AudioProcessWorker(file_path)
        self._worker.moveToThread(self.process_thread)

        # Store file_path for later
        self._loading_file_path = file_path

        # Connect signals
        self.process_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_load_progress)
        self._worker.finished.connect(self._on_audio_load_finished)
        self._worker.error.connect(self._on_audio_load_error)
        self._progress.canceled.connect(self._on_load_canceled)

        self.process_thread.start()

    def _on_load_progress(self, value: int, message: str):
        """Handle loading progress update."""
        if hasattr(self, "_progress") and self._progress is not None:
            try:
                self._progress.setValue(value)
                self._progress.setLabelText(message)
            except (RuntimeError, AttributeError):
                pass  # Widget may have been deleted

    def _on_audio_load_finished(self, audio_data):
        """Handle audio loading finished."""
        # Clean up progress dialog
        if hasattr(self, "_progress") and self._progress:
            self._progress.close()
            self._progress = None

        # Stop thread
        if self.process_thread:
            self.process_thread.quit()
            self.process_thread.wait()

        # Continue with processing
        self._on_audio_loaded(audio_data, self._loading_file_path)

    def _on_audio_load_error(self, error_msg: str):
        """Handle audio loading error."""
        # Clean up progress dialog
        if hasattr(self, "_progress") and self._progress:
            self._progress.close()
            self._progress = None

        # Stop thread
        if self.process_thread:
            self.process_thread.quit()
            self.process_thread.wait()

        QMessageBox.critical(self, "Error", f"Failed to load audio: {error_msg}")

    def _on_load_canceled(self):
        """Handle loading canceled."""
        # Stop thread
        if self.process_thread:
            self.process_thread.quit()
            self.process_thread.wait()

        self.status_bar.showMessage("Loading canceled")

    def _on_audio_loaded(self, audio_data: AudioData, file_path: str):
        """Handle loaded audio data."""
        # Create project
        self.project = Project(
            name=Path(file_path).stem, file_path=file_path, audio=audio_data
        )

        # Segment notes
        self.status_bar.showMessage("Segmenting notes...")
        notes = segment_notes(audio_data.f0, audio_data.voiced_mask)
        self.project.notes = notes

        # Set up audio player with original waveform
        self.audio_player.set_waveform(audio_data.waveform, audio_data.sample_rate)

        # Set up synth player
        if self.synth_player:
            self.synth_player.set_data(audio_data.mel_spectrogram, audio_data.f0)

        # Update views
        self.piano_roll.set_project(self.project)
        self.waveform_view.set_project(self.project)
        self.param_panel.set_project(self.project)
        self.time_ruler.set_tempo(self.project.tempo)

        self.setWindowTitle(f"Pitch Editor - {self.project.name}")
        self.status_bar.showMessage(
            f"Loaded: {file_path} ({len(notes)} notes detected)"
        )

    def _on_save(self):
        """Save project."""
        if self.project is None:
            return

        # TODO: Implement project save
        QMessageBox.information(self, "Info", "Project save not yet implemented")

    def _on_export(self):
        """Export processed audio."""
        if self.project is None:
            QMessageBox.warning(self, "Warning", "No project loaded")
            return

        if not self.vocoder_loaded:
            QMessageBox.warning(self, "Warning", "Vocoder not loaded. Cannot export.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Audio",
            f"{self.project.name}_processed.wav",
            "WAV Files (*.wav);;All Files (*)",
        )

        if not file_path:
            return

        self._export_audio(file_path)

    def _export_audio(self, file_path: str):
        """Export audio with pitch modifications."""
        # Show progress dialog
        progress = QProgressDialog("Synthesizing audio...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()

        # Get adjusted F0
        f0 = self.project.get_adjusted_f0()
        mel = self.project.audio.mel_spectrogram

        # Ensure mel and f0 have matching lengths
        mel_len = mel.shape[0]
        f0_len = len(f0)

        if mel_len != f0_len:
            min_len = min(mel_len, f0_len)
            mel = mel[:min_len]
            f0 = f0[:min_len]

        # Create worker
        self.synth_thread = QThread()
        self.synth_worker = SynthesisWorker(self.vocoder, mel, f0)
        self.synth_worker.moveToThread(self.synth_thread)

        # Store progress dialog reference to prevent garbage collection
        self._export_progress = progress
        self._export_file_path = file_path

        def on_progress(v, s):
            try:
                if self._export_progress:
                    self._export_progress.setValue(v)
                    self._export_progress.setLabelText(s)
            except RuntimeError:
                pass

        def on_finished(waveform):
            try:
                # Apply volume and save
                from ..core import apply_volume

                waveform = apply_volume(waveform, self.project.volume)
                save_audio(self._export_file_path, waveform, SAMPLE_RATE)
                self.status_bar.showMessage(f"Exported: {self._export_file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Save failed: {e}")
            finally:
                if self._export_progress:
                    self._export_progress.close()
                    self._export_progress = None
                self.synth_worker = None  # Clear reference

        def on_error(e):
            QMessageBox.critical(self, "Error", f"Synthesis failed: {e}")
            if self._export_progress:
                self._export_progress.close()
                self._export_progress = None
            self.synth_worker = None  # Clear reference

        self.synth_thread.started.connect(self.synth_worker.run)
        self.synth_worker.progress.connect(on_progress)
        self.synth_worker.finished.connect(on_finished)
        self.synth_worker.finished.connect(self.synth_thread.quit)
        self.synth_worker.finished.connect(self.synth_worker.deleteLater)
        self.synth_worker.error.connect(on_error)
        self.synth_worker.error.connect(self.synth_thread.quit)
        self.synth_thread.finished.connect(self.synth_thread.deleteLater)

        self.synth_thread.start()

    def _on_play(self):
        """Start playback."""
        if self.project is None:
            return

        self.is_playing = True
        self.toolbar.set_playing(True)

        # Start audio playback
        self.audio_player.play(self.playback_position)
        self.position_timer.start(30)  # Update UI at ~33 fps

    def _on_pause(self):
        """Pause playback."""
        self.is_playing = False
        self.toolbar.set_playing(False)
        self.audio_player.pause()
        self.position_timer.stop()
        
        # Handle deferred scene rebuild
        if self._pending_scene_rebuild:
            self._pending_scene_rebuild = False
            if self.project:
                self.piano_roll.scene_.rebuild_scene()

    def _on_stop(self):
        """Stop playback."""
        self.is_playing = False
        self.toolbar.set_playing(False)
        self.audio_player.stop()
        self.position_timer.stop()
        self.playback_position = 0.0
        self._update_cursor()
        
        # Handle deferred scene rebuild
        if self._pending_scene_rebuild:
            self._pending_scene_rebuild = False
            if self.project:
                self.piano_roll.scene_.rebuild_scene()

    def _on_rewind(self):
        """Rewind playback."""
        was_playing = self.is_playing
        if was_playing:
            self._on_pause()

        self.playback_position = max(0, self.playback_position - 5.0)
        self.audio_player.seek(self.playback_position)
        self._update_cursor()

        if was_playing:
            self._on_play()

    def _on_forward(self):
        """Forward playback."""
        if self.project:
            was_playing = self.is_playing
            if was_playing:
                self._on_pause()

            duration = self.project.audio.duration
            self.playback_position = min(duration, self.playback_position + 5.0)
            self.audio_player.seek(self.playback_position)
            self._update_cursor()

            if was_playing:
                self._on_play()

    def _on_player_position(self, time: float):
        """Callback from audio player with current position."""
        self.playback_position = time

    def _on_player_finished(self):
        """Callback when audio playback finishes."""
        # Schedule UI update on main thread
        QTimer.singleShot(0, self._on_stop)

    def _on_position_update(self):
        """Update UI with current playback position."""
        if self.is_playing:
            self._update_cursor()

    def _update_cursor(self):
        """Update cursor position in views."""
        try:
            self.piano_roll.set_cursor_time(self.playback_position)
            self.waveform_view.set_cursor_time(self.playback_position)
        except (RuntimeError, AttributeError) as e:
            logger.warning(f"Error updating cursor: {e}")

    def _on_pitch_changed(self, semitones: float):
        """Handle global pitch change."""
        if self.project:
            self.project.global_pitch_offset = semitones
            self._safe_rebuild_scene()

    def _safe_rebuild_scene(self):
        """Safely rebuild scene, deferring if playback is active."""
        if not self.is_playing:
            try:
                self.piano_roll.scene_.rebuild_scene()
            except (RuntimeError, AttributeError) as e:
                logger.warning(f"Error rebuilding scene: {e}")
        else:
            # Schedule rebuild after playback stops
            self._pending_scene_rebuild = True

    def _on_preview(self):
        """Preview current selection with pitch modifications using vocoder."""
        if self.project is None:
            QMessageBox.warning(self, "Warning", "No project loaded")
            return

        if not self.vocoder_loaded or self.synth_player is None:
            QMessageBox.warning(self, "Warning", "Vocoder not loaded. Cannot preview.")
            return

        # Stop any current playback
        self.audio_player.stop()
        if self.synth_player:
            self.synth_player.stop()

        # Get adjusted F0 from project
        f0_adjusted = self.project.get_adjusted_f0()
        mel = self.project.audio.mel_spectrogram

        # Ensure mel and f0 have matching lengths
        mel_len = mel.shape[0]
        f0_len = len(f0_adjusted)

        if mel_len != f0_len:
            # Align lengths by taking the minimum
            min_len = min(mel_len, f0_len)
            mel = mel[:min_len]
            f0_adjusted = f0_adjusted[:min_len]

        # Show progress
        self.status_bar.showMessage("Synthesizing preview...")
        QApplication.processEvents()

        try:
            # Synthesize with modified pitch
            waveform = self.vocoder.infer(mel, f0_adjusted)

            # Play the synthesized audio
            self.audio_player.set_waveform(waveform, SAMPLE_RATE)
            self.playback_position = 0.0
            self.is_playing = True
            self.toolbar.set_playing(True)
            self.audio_player.play(0)
            self.position_timer.start(30)

            self.status_bar.showMessage("Playing preview with pitch modifications")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Preview synthesis failed: {e}")
            self.status_bar.showMessage("Preview failed")

    def _on_tempo_changed(self, tempo: float):
        """Handle tempo change."""
        self.time_ruler.set_tempo(tempo)
        if self.project:
            self._safe_rebuild_scene()

    def _on_zoom_changed(self, pps: float, pps_semitone: float):
        """Handle zoom change."""
        self.time_ruler.set_pixels_per_second(pps)
        self.pitch_ruler.set_pixels_per_semitone(pps_semitone)
        self.waveform_view.set_pixels_per_second(pps)

    def _on_horizontal_scroll(self, value: int):
        """Sync horizontal scroll."""
        # Update time ruler
        offset = value  # This is in scene coordinates
        self.time_ruler.set_offset_x(offset)
        self.waveform_view.set_offset(offset)

    def _on_vertical_scroll(self, value: int):
        """Sync vertical scroll."""
        self.pitch_ruler.set_offset_y(value)

    def _on_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Pitch Editor",
            "Pitch Editor\n\n"
            "A Melodyne-like pitch editing software\n"
            "based on PC-NSF-HiFiGAN vocoder.\n\n"
            "Model weights are provided by OpenVPI Community\n"
            "under CC BY-NC-SA 4.0 license.",
        )

    def keyPressEvent(self, event):
        """Handle keyboard shortcuts."""
        key = event.key()
        modifiers = event.modifiers()

        # Space: Play/Pause toggle
        if key == Qt.Key.Key_Space:
            if self.is_playing:
                self._on_pause()
            else:
                self._on_play()
            return

        # Home: Go to start
        if key == Qt.Key.Key_Home:
            self._on_stop()
            return

        # End: Go to end
        if key == Qt.Key.Key_End and self.project:
            self.playback_position = self.project.audio.duration
            self._update_cursor()
            return

        # Left arrow: Rewind
        if key == Qt.Key.Key_Left:
            step = 1.0 if modifiers & Qt.KeyboardModifier.ShiftModifier else 0.1
            self.playback_position = max(0, self.playback_position - step)
            self.audio_player.seek(self.playback_position)
            self._update_cursor()
            return

        # Right arrow: Forward
        if key == Qt.Key.Key_Right and self.project:
            step = 1.0 if modifiers & Qt.KeyboardModifier.ShiftModifier else 0.1
            self.playback_position = min(
                self.project.audio.duration, self.playback_position + step
            )
            self.audio_player.seek(self.playback_position)
            self._update_cursor()
            return

        # Delete: Reset selected notes pitch
        if key == Qt.Key.Key_Delete and self.project:
            for note in self.project.notes:
                if note.selected:
                    note.pitch_offset = 0.0
            self._safe_rebuild_scene()
            return

        # Escape: Deselect all
        if key == Qt.Key.Key_Escape and self.project:
            for note in self.project.notes:
                note.selected = False
            self._safe_rebuild_scene()
            return

        # Up arrow: Move selected notes up (semitone)
        if key == Qt.Key.Key_Up and self.project:
            step = 1.0 if not (modifiers & Qt.KeyboardModifier.ShiftModifier) else 0.1
            for note in self.project.notes:
                if note.selected:
                    note.pitch_offset += step
            self._safe_rebuild_scene()
            return

        # Down arrow: Move selected notes down (semitone)
        if key == Qt.Key.Key_Down and self.project:
            step = 1.0 if not (modifiers & Qt.KeyboardModifier.ShiftModifier) else 0.1
            for note in self.project.notes:
                if note.selected:
                    note.pitch_offset -= step
            self._safe_rebuild_scene()
            return

        super().keyPressEvent(event)

    def closeEvent(self, event):
        """Handle window close."""
        if self.project and self.project.modified:
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved changes. Do you want to save before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )

            if reply == QMessageBox.StandardButton.Save:
                self._on_save()
            elif reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return

        # Clean up audio
        self.audio_player.stop()
        if self.synth_player:
            self.synth_player.stop()

        # Clean up threads
        if self.process_thread and self.process_thread.isRunning():
            self.process_thread.quit()
            self.process_thread.wait()

        if self.synth_thread and self.synth_thread.isRunning():
            self.synth_thread.quit()
            self.synth_thread.wait()

        event.accept()
