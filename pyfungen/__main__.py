import argparse
import logging
import signal
import sys

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

from .daq import NIBackend, SimBackend
from .gui import MainWindow


def main():
    parser = argparse.ArgumentParser(
        prog="pyfungen", description="Arbitrary waveform generator for NI cDAQ analog outputs")
    parser.add_argument("--sim", action="store_true", help="run without NI hardware or driver")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    app = QApplication(sys.argv[:1])
    window = MainWindow(SimBackend() if args.sim else NIBackend(),
                        QSettings("pyfungen", "pyfungen"))
    window.show()
    # Ctrl+C, closing the terminal (SIGHUP) or a polite kill (SIGTERM) close the window
    # normally, so the outputs get zeroed.
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: window.close())
    tick = QTimer(interval=200)  # lets Python see the signal while Qt is idle
    tick.timeout.connect(lambda: None)
    tick.start()
    try:
        return app.exec()
    finally:
        window.shutdown()


if __name__ == "__main__":
    sys.exit(main())
