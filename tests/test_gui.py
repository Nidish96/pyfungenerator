import os
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QDeadlineTimer, QEventLoop, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox

from pyfungen import theme
from pyfungen.daq import SimBackend
from pyfungen.engine import IDLE, RUNNING
from pyfungen.gui import MainWindow
from pyfungen.waveforms import SOURCES


@pytest.fixture
def win():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(SimBackend())
    w.ramp.setValue(0.02)
    w.latency.setValue(0.1)
    w.show()
    w.app = app
    yield w
    w.close()
    assert w.engine.state == IDLE


def spin(w, cond, ms=5000):
    end = QDeadlineTimer(ms)
    while not cond():
        assert not end.hasExpired(), "timed out"
        w.app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)


def tick(w, *rows):
    for r in rows:
        w.table.item(r, 0).setCheckState(Qt.CheckState.Checked)


def test_run_cycle(win):
    win.start()
    assert win.error_label.isVisible()  # nothing ticked
    tick(win, 0, 1)
    win.start()
    spin(win, lambda: win.stop_btn.isEnabled() and win.engine.state == RUNNING)
    assert not win.error_label.isVisible() and not win.apply_btn.isEnabled()
    win.live_box.setChecked(False)
    win.editor.level.setValue(2)
    assert win.apply_btn.isVisible() and win.apply_btn.isEnabled()
    win.apply()
    spin(win, lambda: abs(win.engine.recent(1)).max() > 1.9)  # the one ticked last
    assert abs(win.engine.recent(0)).max() <= 1
    first = win.engine._thread
    win.restart()
    spin(win, lambda: win.engine._thread is not first and win.engine.state == RUNNING)
    win.reset()
    spin(win, lambda: win.engine.state == IDLE and win.start_btn.isEnabled())
    assert win.backend.zeroed == 3  # two stops and the reset itself
    assert win.ticked_names() == ["SimMod1/ao0", "SimMod1/ao1"]
    win.start()
    spin(win, lambda: win.engine.state == RUNNING)
    win.close()  # closing while running must zero too
    assert set(win.backend.level.values()) == {0.0}


def test_every_waveform_form_and_preview(win):
    for label in SOURCES:
        win.editor.waveform.setCurrentText(label)
        win._update_preview()
        description = SOURCES[label].description
        assert description and description in win.editor.waveform.toolTip()
        item = win.editor.waveform.findText(label)
        assert description in win.editor.waveform.itemData(item, Qt.ItemDataRole.ToolTipRole)
        assert ("⚠" in win.info.text()) == (label == "Arbitrary (file)")
    win.editor.waveform.setCurrentText("Sine")
    win.editor.level.setValue(11)
    win._update_preview()
    assert "exceeds" in win.info.text()


def test_channels_keep_separate_settings(win):
    win.editor.waveform.setCurrentText("Chirp")
    win.table.setCurrentCell(1, 0)
    assert win.editor.waveform.currentText() == "Sine"
    win.table.setCurrentCell(0, 0)
    assert win.editor.waveform.currentText() == "Chirp"
    tick(win, 1, 2)
    win.table.setCurrentCell(0, 1)
    win.copy_to_ticked()
    assert [c.waveform for c in win.configs.values()] == ["Chirp"] * 3 + ["Sine"]


def test_theme_switches_while_running_and_is_remembered(win, tmp_path):
    win.settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    tick(win, 0)
    win.start()
    spin(win, lambda: win.engine.state == RUNNING)
    thread = win.engine._thread
    for name, colors in (("Dark", theme.DARK), ("Light", theme.LIGHT), ("Dark", theme.DARK)):
        win.theme_box.setCurrentText(name)
        assert win.app.palette().window().color().name() == colors.window
        assert win.time_plot.backgroundBrush().color().name() == colors.plot
        assert colors.ok in win.state_label.styleSheet()
    assert win.engine._thread is thread and win.engine.state == RUNNING
    again = MainWindow(SimBackend(), win.settings)
    assert again.theme_box.currentText() == "Dark" and again.colors is theme.DARK
    again.close()


def test_rate_and_block_size_reach_the_engine(win):
    win.rate.setValue(20_000)
    win.block.setValue(500)
    assert "Blocks of 500 samples (0.025 s)" in win.timing.text()
    tick(win, 0)
    win.start()
    spin(win, lambda: win.engine.state == RUNNING and len(win.engine._recent))
    assert win.engine.rate == 20_000 and win.engine._recent[0].shape == (1, 500)
    assert not win.block.isEnabled() and not win.rate.isEnabled()


def test_edits_reach_the_running_output_without_apply(win):
    tick(win, 0)
    win.start()
    spin(win, lambda: win.engine.state == RUNNING)
    freq = win.editor.form.rows["freq"]
    freq.setFocus()
    freq.selectAll()
    QTest.keyClicks(freq, "250")
    assert win.applied[0].params["freq"] == 100  # half-typed values are not sent
    QTest.keyClick(freq, Qt.Key.Key_Return)
    assert win.applied[0].params["freq"] == 250
    win.editor.level.setValue(3)
    spin(win, lambda: abs(win.engine.recent(0)[-1000:]).max() > 2.9)
    win.editor.level.setValue(20)  # over the limit: refused, output unaffected
    assert "previous settings" in win.error_label.text() and win.applied[0].level == 3
    win.editor.level.setValue(3)
    assert not win.error_label.isVisible() and win.engine.state == RUNNING


def test_ticking_a_channel_selects_it_for_editing(win):
    tick(win, 2)
    assert win.table.currentRow() == 2 and win.editor.heading.text() == "SimMod1/ao2"
    assert win.editor.enabled_box.isChecked()
    win.editor.level.setValue(4)
    assert "4 V" in win.table.item(2, 2).text() and "0 V" in win.table.item(0, 2).text()
    win.table.setCurrentCell(1, 1)
    assert not win.editor.enabled_box.isChecked()  # shows that this one is not output
    win.editor.enabled_box.click()
    assert win.ticked_names() == ["SimMod1/ao1", "SimMod1/ao2"]


def test_starts_at_zero_level_and_says_so(win):
    win._update_preview()
    assert win.editor.level.value() == 0 and "Raise Level" in win.info.text()
    win.editor.level.stepUp()
    assert win.editor.level.value() == pytest.approx(0.1)
    win._update_preview()
    assert "Raise Level" not in win.info.text()


def test_wheel_only_changes_a_focused_field(win):
    box = win.editor.findChild(QDoubleSpinBox)
    win.activateWindow()
    spin(win, win.isActiveWindow)
    win.start_btn.setFocus()
    before = box.value()
    for focused in (False, True):
        if focused:
            box.setFocus()
        pos = QPointF(5, 5)
        win.app.sendEvent(box, QWheelEvent(
            pos, box.mapToGlobal(pos), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
        assert (box.value() != before) == focused


SIGNALLED = """
import os, signal, sys
from PySide6.QtCore import Qt, QTimer
from pyfungen import __main__ as m
class Backend(m.SimBackend):
    def zero(self, *a):
        super().zero(*a); print("zeroed", flush=True)
class Window(m.MainWindow):
    def __init__(self, backend, settings):
        super().__init__(backend)
        self.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        self.start()
        QTimer.singleShot(500, lambda: os.kill(os.getpid(), signal.{name}))
m.SimBackend, m.MainWindow = Backend, Window
sys.argv = ["pyfungen", "--sim"]
sys.exit(m.main())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_signals_zero_the_outputs(name):
    done = subprocess.run([sys.executable, "-c", SIGNALLED.replace("{name}", name)],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and "zeroed" in done.stdout, done.stderr
