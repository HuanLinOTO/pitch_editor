"""Main entry point for the Pitch Editor application."""

import sys
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPalette, QColor

from src.ui import MainWindow


def setup_dark_theme(app: QApplication):
    """Set up a dark theme for the application."""
    app.setStyle("Fusion")
    
    palette = QPalette()
    
    # Base colors
    palette.setColor(QPalette.ColorRole.Window, QColor(30, 30, 40))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(200, 200, 200))
    palette.setColor(QPalette.ColorRole.Base, QColor(25, 25, 35))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(35, 35, 45))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(50, 50, 60))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(200, 200, 200))
    palette.setColor(QPalette.ColorRole.Text, QColor(200, 200, 200))
    palette.setColor(QPalette.ColorRole.Button, QColor(45, 45, 55))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(200, 200, 200))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.Link, QColor(100, 150, 255))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(100, 100, 150))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    
    # Disabled colors
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(100, 100, 100))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(100, 100, 100))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(100, 100, 100))
    
    app.setPalette(palette)
    
    # Additional stylesheet for fine-tuning
    app.setStyleSheet("""
        QToolTip {
            color: #c8c8c8;
            background-color: #32323c;
            border: 1px solid #444;
            padding: 4px;
        }
        QMenuBar {
            background-color: #1e1e28;
            color: #c8c8c8;
        }
        QMenuBar::item:selected {
            background-color: #404050;
        }
        QMenu {
            background-color: #28283c;
            color: #c8c8c8;
            border: 1px solid #444;
        }
        QMenu::item:selected {
            background-color: #404050;
        }
        QToolBar {
            background-color: #1e1e28;
            border: none;
            spacing: 3px;
            padding: 3px;
        }
        QToolButton {
            background-color: #32323c;
            border: 1px solid #444;
            border-radius: 3px;
            padding: 5px;
            min-width: 24px;
            min-height: 24px;
        }
        QToolButton:hover {
            background-color: #404050;
        }
        QToolButton:checked {
            background-color: #505060;
            border: 1px solid #666;
        }
        QPushButton {
            background-color: #32323c;
            border: 1px solid #444;
            border-radius: 3px;
            padding: 5px 15px;
        }
        QPushButton:hover {
            background-color: #404050;
        }
        QPushButton:pressed {
            background-color: #505060;
        }
        QScrollBar:vertical {
            background-color: #1e1e28;
            width: 12px;
            margin: 0px;
        }
        QScrollBar::handle:vertical {
            background-color: #404050;
            min-height: 20px;
            border-radius: 6px;
            margin: 2px;
        }
        QScrollBar::handle:vertical:hover {
            background-color: #505060;
        }
        QScrollBar:horizontal {
            background-color: #1e1e28;
            height: 12px;
            margin: 0px;
        }
        QScrollBar::handle:horizontal {
            background-color: #404050;
            min-width: 20px;
            border-radius: 6px;
            margin: 2px;
        }
        QScrollBar::handle:horizontal:hover {
            background-color: #505060;
        }
        QScrollBar::add-line, QScrollBar::sub-line {
            width: 0px;
            height: 0px;
        }
        QGroupBox {
            border: 1px solid #444;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 3px;
        }
        QSlider::groove:horizontal {
            border: 1px solid #444;
            height: 6px;
            background: #28283c;
            margin: 2px 0;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #606070;
            border: 1px solid #888;
            width: 14px;
            margin: -4px 0;
            border-radius: 7px;
        }
        QSlider::handle:horizontal:hover {
            background: #707080;
        }
        QComboBox {
            background-color: #32323c;
            border: 1px solid #444;
            border-radius: 3px;
            padding: 3px 10px;
        }
        QComboBox::drop-down {
            border: none;
            width: 20px;
        }
        QComboBox::down-arrow {
            border: none;
        }
        QSpinBox, QDoubleSpinBox {
            background-color: #28283c;
            border: 1px solid #444;
            border-radius: 3px;
            padding: 2px 5px;
        }
        QStatusBar {
            background-color: #1e1e28;
            color: #888;
        }
        QSplitter::handle {
            background-color: #1e1e28;
        }
        QSplitter::handle:vertical {
            height: 4px;
        }
    """)


def main():
    """Main entry point."""
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    app.setApplicationName("Pitch Editor")
    app.setOrganizationName("PitchEditor")
    
    # Set up dark theme
    setup_dark_theme(app)
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Load file from command line argument if provided
    if len(sys.argv) > 1:
        from pathlib import Path
        file_path = Path(sys.argv[1])
        if file_path.exists() and file_path.suffix.lower() in ['.wav', '.mp3', '.flac', '.ogg']:
            # Delay loading to allow window to fully show
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(100, lambda: window._load_audio_file(str(file_path)))
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
