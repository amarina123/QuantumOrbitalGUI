from PyQt6.QtWidgets import QApplication
import sys

from gui.main_window import MainWindow
from gui.theme import apply_application_theme

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Quantum Photonics Multi-Module Workbench")
    app.setOrganizationName("Quantum Photonics Workbench")
    apply_application_theme(app)

    window = MainWindow()
    window.setWindowTitle("Quantum Photonics Multi-Module Workbench")
    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.setMaximumSize(
            max(640, available.width() - 8),
            max(480, available.height() - 8),
        )
        width = min(1180, max(720, available.width() - 24))
        height = min(780, max(540, available.height() - 24))
        window.resize(width, height)
        window.move(
            available.x() + max(0, (available.width() - width) // 2),
            available.y() + max(0, (available.height() - height) // 2),
        )
    else:
        window.resize(800, 600)
    window.show()

    # Execute the application event loop
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
